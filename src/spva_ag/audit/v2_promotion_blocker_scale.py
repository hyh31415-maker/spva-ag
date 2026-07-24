"""Scalable, evidence-bound v2 promotion blocker closure batches.

The planner compresses a frozen promotion authority into source/version/blocker
families and parent inventories.  Typed validators then cover explicit
record-by-reason pairs.  The batch may hash only configured affected parents;
it never parses raw target content or authorizes a split or training run.
"""

from __future__ import annotations

import csv
import html
import json
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from spva_ag.audit.v2_promotion_blocker_closure import (
    CLOSURE_SCHEMA,
    COVARIATE_SCHEMA,
    ClosureError,
    PUBLICATION_COMMIT_MARKER,
    _artifact,
    _atomic_publish_pair,
    _covariate_row,
    _git_head,
    _safe_local_root,
    _stream_hashes,
    _verify_frozen_authority,
    _verify_parent_promotion,
    _write_parquet,
)
from spva_ag.audit.v2_sample_audit_core import json_sha, sha256_path


FAMILY_QUEUE_SCHEMA = pa.schema(
    [
        ("queue_id", pa.string()),
        ("parent_promotion_manifest_sha256", pa.string()),
        ("source_id", pa.string()),
        ("source_version", pa.string()),
        ("blocker_signature_sha256", pa.string()),
        ("record_set_sha256", pa.string()),
        ("parent_set_sha256", pa.string()),
        ("parent_record_binding_sha256", pa.string()),
        ("unresolved_records", pa.int64()),
        ("selected_records", pa.int64()),
        ("currently_canonical_records", pa.int64()),
        ("parent_files", pa.int64()),
        ("blocker_count", pa.int64()),
        ("blocker_codes", pa.list_(pa.string())),
        ("blocker_families", pa.list_(pa.string())),
        ("lane_id", pa.string()),
        ("priority_tier", pa.int64()),
        ("priority_rank", pa.int64()),
        ("records_per_parent", pa.float64()),
        ("queue_status", pa.string()),
        ("verification_mode", pa.string()),
        ("requires_private_access", pa.bool_()),
        ("raw_target_read_required", pa.bool_()),
        ("selected_closure_family_ids", pa.list_(pa.string())),
    ]
)

PARENT_INVENTORY_SCHEMA = pa.schema(
    [
        ("queue_id", pa.string()),
        ("source_id", pa.string()),
        ("source_version", pa.string()),
        ("source_sha256", pa.string()),
        ("source_relative_path", pa.string()),
        ("unresolved_records", pa.int64()),
        ("record_set_sha256", pa.string()),
        ("selected_closure_family_ids", pa.list_(pa.string())),
    ]
)

EVIDENCE_CLAIM_SCHEMA = pa.schema(
    [
        ("packet_id", pa.string()),
        ("claim_id", pa.string()),
        ("validator_id", pa.string()),
        ("source_id", pa.string()),
        ("blocker_family", pa.string()),
        ("evidence_state", pa.string()),
        ("decision_state", pa.string()),
        ("rule_id", pa.string()),
        ("rule_version", pa.string()),
        ("applies_to_record_set_sha256", pa.string()),
        ("affected_record_count", pa.int64()),
        ("evidence_refs_json", pa.string()),
        ("extracted_value", pa.string()),
        ("expected_value", pa.string()),
    ]
)

SCALE_CLOSURE_SCHEMA = pa.schema(
    [
        *CLOSURE_SCHEMA,
        pa.field("closure_family_id", pa.string()),
        pa.field("evidence_packet_id", pa.string()),
        pa.field("required_evidence_claim_ids", pa.list_(pa.string())),
    ]
)

RECONCILIATION_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("input_records", pa.int64()),
        ("unresolved_records_before", pa.int64()),
        ("blocker_pairs_before", pa.int64()),
        ("blocker_pairs_closed", pa.int64()),
        ("records_with_all_blockers_closed", pa.int64()),
        ("predicted_unresolved_records_after", pa.int64()),
        ("batch_status", pa.string()),
    ]
)


@dataclass(frozen=True)
class EvidenceResult:
    """Typed validator coverage and claims for one closure family."""

    validator_id: str
    record_ids: frozenset[str]
    claims: tuple[Mapping[str, Any], ...]
    opaque_parent_files_hashed: int = 0


@dataclass(frozen=True)
class ValidatorContext:
    """Immutable inputs shared by the static validator registry."""

    repo_root: Path
    source_raw_root: Path
    parent_root: Path
    parent_manifest: Mapping[str, Any]
    frozen_roots: Mapping[str, Path]
    blocker_registry: Mapping[str, Any]
    family: Mapping[str, Any]
    selected_rows: tuple[Mapping[str, Any], ...]
    shared_cache: dict[str, Any]

    @property
    def packet_id(self) -> str:
        return str(self.family["packet_id"])

    @property
    def source_id(self) -> str:
        return str(self.family["selector"]["source_id"])

    @property
    def record_ids(self) -> frozenset[str]:
        return frozenset(str(row["record_id"]) for row in self.selected_rows)

    @property
    def record_set_sha256(self) -> str:
        return _record_set_sha256(self.record_ids)


def _artifact_path(
    root: Path, manifest: Mapping[str, Any], artifact_name: str
) -> Path:
    artifacts = manifest.get("artifacts")
    artifact = artifacts.get(artifact_name) if isinstance(artifacts, Mapping) else None
    if not isinstance(artifact, Mapping):
        raise ClosureError(f"parent artifact is absent: {artifact_name}")
    relative = Path(str(artifact.get("path") or ""))
    if relative.name != str(relative) or relative.is_absolute():
        raise ClosureError("parent artifact path is unsafe")
    return root / relative


def _record_set_sha256(record_ids: Sequence[str] | frozenset[str]) -> str:
    return json_sha({"record_ids": sorted(map(str, record_ids))})


def _parent_set_sha256(parents: Sequence[tuple[str, str]]) -> str:
    return json_sha(
        {
            "parents": [
                {"source_sha256": source_sha, "source_relative_path": path}
                for source_sha, path in sorted(set(parents))
            ]
        }
    )


def _parent_record_binding_sha256(
    parents: Sequence[tuple[str, str, Sequence[str]]],
) -> str:
    """Bind each parent identity to its own record membership."""

    return json_sha(
        {
            "parent_record_bindings": [
                {
                    "source_sha256": source_sha,
                    "source_relative_path": path,
                    "record_set_sha256": _record_set_sha256(record_ids),
                }
                for source_sha, path, record_ids in sorted(
                    parents, key=lambda item: (item[0], item[1])
                )
            ]
        }
    )


def _blocker_signature_sha256(
    source_id: str, source_version: str, blocker_codes: Sequence[str]
) -> str:
    return json_sha(
        {
            "source_id": source_id,
            "source_version": source_version,
            "blocker_codes": sorted(map(str, blocker_codes)),
        }
    )


def _load_batch_config(
    path: Path, *, repo_root: Path
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise ClosureError("blocker batch config schema is invalid")
    execution = payload["execution"]
    forbidden = (
        "raw_target_parent_content_parsing_allowed",
        "formal_split_creation_allowed",
        "training_allowed",
        "e16_evaluator_allowed",
        "e23_calibration_allowed",
    )
    if any(bool(execution[name]) for name in forbidden):
        raise ClosureError("blocker batch execution boundary was widened")
    if execution["opaque_parent_hash_scan_allowed"] is not True:
        raise ClosureError("affected-parent opaque hashing must remain explicit")

    registry_binding = payload["blocker_family_registry"]
    relative = Path(str(registry_binding["relative_path"]))
    registry_path = (repo_root / relative).resolve()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not registry_path.is_relative_to(repo_root.resolve())
        or not registry_path.is_file()
        or sha256_path(registry_path) != str(registry_binding["sha256"])
    ):
        raise ClosureError("blocker family registry binding failed")
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    if not isinstance(registry, Mapping) or registry.get("schema_version") != 1:
        raise ClosureError("blocker family registry schema is invalid")
    safety = registry["safety"]
    if (
        safety["unknown_reason_code_action"] != "reject_planner"
        or safety["unknown_source_lane_action"] != "retain_quarantine"
        or safety["raw_target_read_required"] is not False
        or any(
            bool(safety[name])
            for name in (
                "formal_split_creation_allowed",
                "training_allowed",
                "e16_evaluator_allowed",
                "e23_calibration_allowed",
            )
        )
    ):
        raise ClosureError("blocker family registry safety boundary was widened")
    return payload, registry


def _source_lane(source_id: str, registry: Mapping[str, Any]) -> Mapping[str, Any]:
    for lane in registry["queue_lanes"]:
        source_ids = set(map(str, lane.get("source_ids", ())))
        prefix = str(lane.get("source_prefix") or "")
        if source_id in source_ids or (prefix and source_id.startswith(prefix)):
            return lane
    return registry["default_lane"]


def _derive_family_queue(
    *,
    parent_root: Path,
    parent_manifest: Mapping[str, Any],
    parent_manifest_sha256: str,
    registry: Mapping[str, Any],
    closure_families: Sequence[Mapping[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, tuple[Mapping[str, Any], ...]],
    dict[str, Mapping[str, Any]],
]:
    """Reconcile r8 and compress unresolved rows into schedulable families."""

    promotion_path = _artifact_path(parent_root, parent_manifest, "promotion_records")
    statistics_path = _artifact_path(
        parent_root, parent_manifest, "source_reason_statistics"
    )
    reconciliation_path = _artifact_path(
        parent_root, parent_manifest, "source_reconciliation"
    )
    reason_registry = {
        str(reason): str(family)
        for reason, family in registry["reason_codes"].items()
    }
    configured = {
        str(item["family_id"]): item for item in closure_families
    }
    if len(configured) != len(closure_families):
        raise ClosureError("closure family id is duplicated")

    groups: dict[tuple[str, str, tuple[str, ...]], list[dict[str, Any]]] = defaultdict(
        list
    )
    pair_counts: Counter[tuple[str, str]] = Counter()
    source_counts: Counter[str] = Counter()
    columns = [
        "record_id",
        "source_id",
        "source_version",
        "source_sha256",
        "source_relative_path",
        "datetime",
        "latitude",
        "longitude",
        "depth_m",
        "promotion_status",
        "unresolved_reason_codes",
        "candidate_leakage_component_id",
        "duplicate_component_id",
        "canonical_record_id",
        "is_canonical",
        "permanent_e16_exclusion",
    ]
    parquet = pq.ParquetFile(promotion_path)
    for batch in parquet.iter_batches(columns=columns, batch_size=65536):
        for row in batch.to_pylist():
            if str(row["promotion_status"]) != "unresolved_quarantine":
                continue
            source_id = str(row["source_id"])
            source_version = str(row["source_version"])
            reasons = tuple(sorted(set(map(str, row["unresolved_reason_codes"]))))
            unknown = sorted(set(reasons) - set(reason_registry))
            if unknown:
                raise ClosureError(f"unmapped blocker reason code(s): {unknown}")
            normalized = dict(row)
            normalized["unresolved_reason_codes"] = list(reasons)
            groups[(source_id, source_version, reasons)].append(normalized)
            source_counts[source_id] += 1
            for reason in reasons:
                pair_counts[(source_id, reason)] += 1

    frozen_stats = Counter()
    for row in pq.read_table(statistics_path).to_pylist():
        if str(row["promotion_status"]) == "unresolved_quarantine":
            frozen_stats[(str(row["source_id"]), str(row["reason_code"]))] = int(
                row["record_count"]
            )
    if pair_counts != frozen_stats:
        raise ClosureError("promotion rows and source reason statistics disagree")
    reconciliation = {
        str(row["source_id"]): row
        for row in pq.read_table(reconciliation_path).to_pylist()
    }
    if any(
        source_counts[source] != int(row["unresolved_quarantine"])
        for source, row in reconciliation.items()
    ):
        raise ClosureError("source reconciliation unresolved count drifted")

    queue_rows: list[dict[str, Any]] = []
    parent_rows: list[dict[str, Any]] = []
    selected_rows: dict[str, tuple[Mapping[str, Any], ...]] = {}
    matched_configured: set[str] = set()
    selected_record_ids: set[str] = set()
    for (source_id, source_version, reasons), rows in groups.items():
        record_ids = [str(row["record_id"]) for row in rows]
        parents: dict[tuple[str, str], list[str]] = defaultdict(list)
        for row in rows:
            parents[
                (str(row["source_sha256"]), str(row["source_relative_path"]))
            ].append(str(row["record_id"]))
        record_set = _record_set_sha256(record_ids)
        parent_set = _parent_set_sha256(list(parents))
        parent_record_binding = _parent_record_binding_sha256(
            [
                (source_sha, path, ids)
                for (source_sha, path), ids in parents.items()
            ]
        )
        signature = _blocker_signature_sha256(source_id, source_version, reasons)
        queue_id = json_sha(
            {
                "schema": "v2_source_blocker_family_queue_v1",
                "parent_promotion_manifest_sha256": parent_manifest_sha256,
                "source_id": source_id,
                "source_version": source_version,
                "record_set_sha256": record_set,
                "parent_set_sha256": parent_set,
                "parent_record_binding_sha256": parent_record_binding,
                "blocker_signature_sha256": signature,
            }
        )
        selected_ids: list[str] = []
        selected_ids_by_parent: dict[tuple[str, str], list[str]] = defaultdict(list)
        selected_count = 0
        for family_id, family in configured.items():
            selector = family["selector"]
            if (
                source_id == str(selector["source_id"])
                and source_version == str(selector["source_version"])
                and signature == str(selector["expected_blocker_signature_sha256"])
            ):
                if family_id in matched_configured:
                    raise ClosureError("closure family selector matched more than once")
                configured_parents = selector.get("parents")
                select_all_parents = selector.get("select_all_parents")
                if select_all_parents not in {None, True}:
                    raise ClosureError("select_all_parents must be true when declared")
                if select_all_parents is True and configured_parents is not None:
                    raise ClosureError(
                        "all-parent and explicit-parent selectors cannot coexist"
                    )
                if select_all_parents is True:
                    parent_selectors = set(parents)
                elif configured_parents is None:
                    parent_selectors = {
                        (
                            str(selector["source_sha256"]),
                            str(selector["source_relative_path"]),
                        )
                    }
                else:
                    parent_selectors = {
                        (str(parent["source_sha256"]), str(parent["source_relative_path"]))
                        for parent in configured_parents
                    }
                family_rows = [
                    row
                    for row in rows
                    if (
                        str(row["source_sha256"]),
                        str(row["source_relative_path"]),
                    )
                    in parent_selectors
                ]
                if not family_rows:
                    continue
                expected_family_reasons = tuple(
                    sorted(
                        map(
                            str,
                            selector.get(
                                "expected_unresolved_reason_codes",
                                selector.get("reason_codes", ()),
                            ),
                        )
                    )
                )
                if expected_family_reasons != reasons:
                    raise ClosureError(
                        "closure family expected blocker signature drifted"
                    )
                family_record_set = _record_set_sha256(
                    [str(row["record_id"]) for row in family_rows]
                )
                family_parent_set = _parent_set_sha256(
                    [
                        (
                            str(row["source_sha256"]),
                            str(row["source_relative_path"]),
                        )
                        for row in family_rows
                    ]
                )
                family_parents: dict[tuple[str, str], list[str]] = defaultdict(list)
                for row in family_rows:
                    family_parents[
                        (
                            str(row["source_sha256"]),
                            str(row["source_relative_path"]),
                        )
                    ].append(str(row["record_id"]))
                family_parent_record_binding = _parent_record_binding_sha256(
                    [
                        (source_sha, path, ids)
                        for (source_sha, path), ids in family_parents.items()
                    ]
                )
                if family_record_set != str(selector["expected_record_set_sha256"]):
                    raise ClosureError("closure family record-set binding drifted")
                if family_parent_set != str(selector["expected_parent_set_sha256"]):
                    raise ClosureError("closure family parent-set binding drifted")
                if family_parent_record_binding != str(
                    selector["expected_parent_record_binding_sha256"]
                ):
                    raise ClosureError(
                        "closure family parent-to-record binding drifted"
                    )
                if len(family_rows) != int(selector["expected_unresolved_records"]):
                    raise ClosureError("closure family record count drifted")
                if any(
                    (
                        str(row["source_sha256"]),
                        str(row["source_relative_path"]),
                    )
                    not in parent_selectors
                    for row in family_rows
                ):
                    raise ClosureError("closure family explicit parent selector drifted")
                family_record_ids = {str(row["record_id"]) for row in family_rows}
                if selected_record_ids & family_record_ids:
                    raise ClosureError("closure family selectors overlap records")
                selected_record_ids.update(family_record_ids)
                selected_ids.append(family_id)
                selected_count += len(family_rows)
                matched_configured.add(family_id)
                selected_rows[family_id] = tuple(family_rows)
                for parent in parent_selectors:
                    selected_ids_by_parent[parent].append(family_id)
        lane = _source_lane(source_id, registry)
        if selected_ids:
            queue_status = (
                "selected_for_closure_batch"
                if selected_count == len(rows)
                else "partially_selected_for_closure_batch"
            )
        else:
            queue_status = str(lane["queue_status"])
        lane_id = "selected_closure_batch" if selected_ids else str(lane["lane_id"])
        priority_tier = 1 if selected_ids else int(lane["priority_tier"])
        queue_rows.append(
            {
                "queue_id": queue_id,
                "parent_promotion_manifest_sha256": parent_manifest_sha256,
                "source_id": source_id,
                "source_version": source_version,
                "blocker_signature_sha256": signature,
                "record_set_sha256": record_set,
                "parent_set_sha256": parent_set,
                "parent_record_binding_sha256": parent_record_binding,
                "unresolved_records": len(rows),
                "selected_records": selected_count,
                "currently_canonical_records": sum(
                    bool(row["is_canonical"]) for row in rows
                ),
                "parent_files": len(parents),
                "blocker_count": len(reasons),
                "blocker_codes": list(reasons),
                "blocker_families": sorted({reason_registry[x] for x in reasons}),
                "lane_id": lane_id,
                "priority_tier": priority_tier,
                "priority_rank": 0,
                "records_per_parent": len(rows) / len(parents),
                "queue_status": queue_status,
                "verification_mode": str(lane["verification_mode"]),
                "requires_private_access": bool(lane["requires_private_access"]),
                "raw_target_read_required": False,
                "selected_closure_family_ids": sorted(selected_ids),
            }
        )
        for (source_sha, source_path), ids in sorted(parents.items()):
            parent_rows.append(
                {
                    "queue_id": queue_id,
                    "source_id": source_id,
                    "source_version": source_version,
                    "source_sha256": source_sha,
                    "source_relative_path": source_path,
                    "unresolved_records": len(ids),
                    "record_set_sha256": _record_set_sha256(ids),
                    "selected_closure_family_ids": sorted(
                        selected_ids_by_parent[(source_sha, source_path)]
                    ),
                }
            )
    if matched_configured != set(configured):
        raise ClosureError("one or more configured closure families matched no queue row")
    ordered = sorted(
        queue_rows,
        key=lambda row: (
            int(row["priority_tier"]),
            -float(row["records_per_parent"]),
            int(row["blocker_count"]),
            str(row["source_id"]),
            str(row["blocker_signature_sha256"]),
        ),
    )
    for rank, row in enumerate(ordered, start=1):
        row["priority_rank"] = rank
    return ordered, parent_rows, selected_rows, reconciliation


def _verify_parent_safety_guards(
    *, parent_root: Path, parent_manifest: Mapping[str, Any]
) -> Mapping[str, int]:
    """Re-prove monotonic gates from the reviewed parent promotion."""

    path = _artifact_path(parent_root, parent_manifest, "promotion_records")
    counts: Counter[str] = Counter()
    pangaea_near_unresolved = 0
    pangaea_near_closed = 0
    clivar_private_unresolved = 0
    clivar_private_closed = 0
    clivar_overlap_unresolved = 0
    clivar_overlap_closed = 0
    columns = [
        "source_id",
        "promotion_status",
        "unresolved_reason_codes",
        "closed_reason_codes",
        "permanent_e16_exclusion",
    ]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=65536):
        for row in batch.to_pylist():
            source_id = str(row["source_id"])
            unresolved = set(map(str, row["unresolved_reason_codes"]))
            closed = set(map(str, row["closed_reason_codes"]))
            if source_id.startswith("pangaea_"):
                counts["pangaea"] += 1
                reason = "near_duplicate_resolution_unavailable"
                if reason in unresolved and reason not in closed:
                    pangaea_near_unresolved += 1
                elif reason in closed and reason not in unresolved:
                    pangaea_near_closed += 1
                else:
                    raise ClosureError("PANGAEA near-duplicate gate was weakened")
            elif source_id == "clivar_doc_20220722":
                counts["clivar"] += 1
                permission_reasons = {
                    "permission_gate_not_closed",
                    "private_research_use_permission_pending_hash_bound_evidence",
                }
                if permission_reasons <= unresolved and not permission_reasons & closed:
                    clivar_private_unresolved += 1
                elif permission_reasons <= closed and not permission_reasons & unresolved:
                    clivar_private_closed += 1
                else:
                    raise ClosureError("CLIVAR private permission gate was weakened")
                overlap = "cross_source_overlap_resolution_pending"
                if overlap in unresolved and overlap not in closed:
                    clivar_overlap_unresolved += 1
                elif overlap in closed and overlap not in unresolved:
                    clivar_overlap_closed += 1
            elif source_id == "bco_dmo_927300":
                counts["bco_dmo_927300"] += 1
                if row["permanent_e16_exclusion"] is not True:
                    raise ClosureError("927300 permanent E16 exclusion drifted")
    if (
        counts["pangaea"] != 6513
        or pangaea_near_unresolved + pangaea_near_closed != 6513
        or counts["clivar"] != 7082
        or clivar_private_unresolved + clivar_private_closed != 7082
        or clivar_overlap_unresolved + clivar_overlap_closed != 2124
        or counts["bco_dmo_927300"] != 17
    ):
        raise ClosureError("parent promotion safety guard counts drifted")
    return {
        "pangaea_near_duplicate_unresolved_records": pangaea_near_unresolved,
        "pangaea_near_duplicate_closed_records": pangaea_near_closed,
        "clivar_private_unresolved_records": clivar_private_unresolved,
        "clivar_private_closed_records": clivar_private_closed,
        "clivar_overlap_unresolved_records": clivar_overlap_unresolved,
        "clivar_overlap_closed_records": clivar_overlap_closed,
        "bco_dmo_927300_permanent_e16_excluded_records": counts[
            "bco_dmo_927300"
        ],
    }


def _claim(
    context: ValidatorContext,
    *,
    validator_id: str,
    claim_id: str,
    blocker_family: str,
    extracted_value: str,
    expected_value: str,
    evidence_refs: Sequence[str],
    record_ids: frozenset[str] | None = None,
) -> Mapping[str, Any]:
    covered = context.record_ids if record_ids is None else record_ids
    if not covered <= context.record_ids:
        raise ClosureError("claim coverage escapes the selected family")
    return {
        "packet_id": context.packet_id,
        "claim_id": claim_id,
        "validator_id": validator_id,
        "source_id": context.source_id,
        "blocker_family": blocker_family,
        "evidence_state": "semantically_verified",
        "decision_state": "closed_verified",
        "rule_id": validator_id,
        "rule_version": "1",
        "applies_to_record_set_sha256": _record_set_sha256(covered),
        "affected_record_count": len(covered),
        "evidence_refs_json": json.dumps(sorted(evidence_refs), separators=(",", ":")),
        "extracted_value": extracted_value,
        "expected_value": expected_value,
    }


def _official_metadata_row(
    context: ValidatorContext,
) -> tuple[Mapping[str, str], Path]:
    evidence = context.family["evidence"]["official_metadata"]
    root = context.frozen_roots[str(evidence["authority_id"])]
    path = root / str(evidence["relative_file"])
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if str(row.get(str(evidence["key_field"]), "")) == context.source_id
    ]
    if len(rows) != 1:
        raise ClosureError("official metadata source row is not unique")
    row = rows[0]
    for field, expected in evidence["expected_fields"].items():
        if str(row.get(str(field), "")) != str(expected):
            raise ClosureError(f"official metadata field drifted: {field}")
    return row, path


def _validate_official_metadata_fields(context: ValidatorContext) -> EvidenceResult:
    validator_id = "official_metadata_fields_v1"
    row, path = _official_metadata_row(context)
    provider_version = str(context.family["assertions"]["provider_version"])
    if str(row["official_version"]) != provider_version:
        raise ClosureError("provider version assertion exceeds official metadata")
    license_id = str(row["license_or_terms"])
    rules = context.blocker_registry.get("permission_license_rules")
    license_rule = rules.get(license_id) if isinstance(rules, Mapping) else None
    if (
        not isinstance(license_rule, Mapping)
        or license_rule.get("research_model_training_allowed") is not True
        or license_rule.get("attribution_required") is not True
    ):
        raise ClosureError("license use matrix does not authorize research training")
    permission_value = (
        f"{license_id};research_model_training_allowed;attribution_required"
    )
    if permission_value != str(
        context.family["assertions"]["permission_and_license"]
    ):
        raise ClosureError("permission assertion exceeds the license use matrix")
    refs = [f"official_metadata:{path.name}:{sha256_path(path)}"]
    claims = (
        _claim(
            context,
            validator_id=validator_id,
            claim_id="source_version_and_state",
            blocker_family="version_snapshot",
            extracted_value=f"{row['official_version']}|{row['version_date']}|{row['data_state']}",
            expected_value=provider_version,
            evidence_refs=refs,
        ),
        _claim(
            context,
            validator_id=validator_id,
            claim_id="permission_and_license",
            blocker_family="license_permission",
            extracted_value=permission_value,
            expected_value=permission_value,
            evidence_refs=[
                *refs,
                "blocker_registry:permission_license_rules:"
                + str(context.blocker_registry["registry_id"]),
            ],
        ),
    )
    return EvidenceResult(validator_id, context.record_ids, tuple(claims))


def _normalize_evidence_text(value: str) -> str:
    normalized = (
        value.replace("\\u003c", "<")
        .replace("\\u003e", ">")
        .replace("\\n", " ")
        .replace("\\r", " ")
        .replace('\\"', '"')
    )
    normalized = re.sub(r"<[^>]+>", " ", html.unescape(normalized))
    return re.sub(r"\s+", " ", normalized).strip()


METHOD_CLAIM_RULES: Mapping[str, tuple[re.Pattern[str], str, str]] = {
    "filtration_0_2um_nucleopore_pre_measurement_v1": (
        re.compile(
            r"Samples filtered through 0\.2[µμ] nucleopore filters prior to measurement\.",
            re.IGNORECASE,
        ),
        "provider_all_samples_0.2_um_nucleopore_filtration",
        "protocol",
    ),
    "milli_q_salinity_refractive_blank_v1": (
        re.compile(
            r"Milli-Q water used as reference with salinity-based offsets "
            r"\(refractive index\) correction applied\.",
            re.IGNORECASE,
        ),
        "provider_Milli-Q_reference_with_salinity_refractive_index_offset",
        "protocol",
    ),
    "wpi_ultrapath_2_03m_measurement_v1": (
        re.compile(
            r"Absorption measured using a WPI ultrapath spectrophotometer\..*?"
            r"pathlength in meters \(2\.03 m in this case\)\.",
            re.IGNORECASE,
        ),
        "WPI_UltraPath_spectrophotometer_2.03_m_pathlength",
        "protocol",
    ),
    "formula_2_303_napierian_v1": (
        re.compile(
            r"ag calculated as 2\.303\*A/r where A is the measured absorbance "
            r"and r is the pathlength in meters \(2\.03 m in this case\)\.",
            re.IGNORECASE,
        ),
        "provider_formula_2.303_times_decadic_absorbance_over_pathlength_yields_napierian_m_inverse",
        "log_basis",
    ),
    "formula_meter_inverse_unit_v1": (
        re.compile(
            r"ag calculated as 2\.303\*A/r where A is the measured absorbance "
            r"and r is the pathlength in meters \(2\.03 m in this case\)\.",
            re.IGNORECASE,
        ),
        "m^-1",
        "unit",
    ),
    "baseline_a700_scattering_v1": (
        re.compile(
            r"ag data are corrected for scattering using A at 700 nm\.",
            re.IGNORECASE,
        ),
        "provider_scattering_correction_using_absorbance_at_700_nm",
        "protocol",
    ),
    "primary_file_identity_bco_v1": (
        re.compile(
            r'"filename":"CDOM_Absorp\.csv".*?"bytesize":1894504.*?'
            r'"value":"d66538e1478041abff9fcd94517c6ab9"',
            re.IGNORECASE,
        ),
        "CDOM_Absorp.csv;bytes=1894504;md5=d66538e1478041abff9fcd94517c6ab9",
        "version_snapshot",
    ),
    "filtration_921060_0_2um_whatman_v1": (
        re.compile(
            r"filtered through 0\.2 [µμ]m Whatman Polycap 36 AS nylon membrane "
            r"cartridge filters",
            re.IGNORECASE,
        ),
        "provider_surface_water_0.2_um_Whatman_Polycap_36_AS_nylon_filtration",
        "protocol",
    ),
    "measurement_921060_dual_spectrophotometer_1cm_v1": (
        re.compile(
            r"Absorbance \( A \(λ\)\).*?250[–-]800 nm.*?1-cm-pathlength quartz "
            r"spectrophotometric cuvette.*?Shimadzu UV-2501PC.*?Agilent 8453",
            re.IGNORECASE,
        ),
        "provider_Shimadzu_UV-2501PC_or_Agilent_8453_1_cm_pathlength",
        "protocol",
    ),
    "blank_921060_milliq_subtraction_v1": (
        re.compile(
            r"Milli-Q water as blanks\..*?average absorbance spectra of blanks "
            r"were subtracted from the absorbance spectra of the sample water\.",
            re.IGNORECASE,
        ),
        "provider_Milli-Q_blank_spectra_subtracted_from_sample_absorbance",
        "protocol",
    ),
    "baseline_921060_690_710nm_v1": (
        re.compile(
            r"corrected for potential offsets and instrument drift by subtracting "
            r"the average absorbance at 690[–-]710 nm",
            re.IGNORECASE,
        ),
        "provider_offset_and_drift_correction_mean_absorbance_690_710_nm",
        "protocol",
    ),
    "formula_921060_ln10_napierian_v1": (
        re.compile(
            r"converted to Napierian absorption coefficients.*?"
            r"a g\(λ\)= A \(λ\) ln10/ L.*?L \(m\) is the pathlength",
            re.IGNORECASE,
        ),
        "provider_ln10_times_decadic_absorbance_over_pathlength_yields_napierian_m_inverse",
        "log_basis",
    ),
    "formula_921060_meter_inverse_unit_v1": (
        re.compile(
            r"Napierian absorption coefficients \( a g\(λ\); m[−-]1\).*?"
            r"a g\(λ\)= A \(λ\) ln10/ L",
            re.IGNORECASE,
        ),
        "m^-1",
        "unit",
    ),
    "pathlength_921060_0_01m_v1": (
        re.compile(
            r"in a 1-cm-pathlength quartz spectrophotometric cuvette",
            re.IGNORECASE,
        ),
        "0.01_m",
        "protocol",
    ),
    "primary_file_identity_bco_921060_v1": (
        re.compile(
            r'"filename":"921060_v1_Gulf_of_Finland_CDOM_Absorption_'
            r'Coefficients\.csv".*?"bytesize":861458.*?'
            r'"value":"d15c164648b6fe78ffaa1fd1b739b094"',
            re.IGNORECASE,
        ),
        "921060_v1_Gulf_of_Finland_CDOM_Absorption_Coefficients.csv;bytes=861458;md5=d15c164648b6fe78ffaa1fd1b739b094",
        "version_snapshot",
    ),
}


def _validate_official_method_claims(context: ValidatorContext) -> EvidenceResult:
    validator_id = "official_method_claims_v1"
    evidence = context.family["evidence"]["official_method"]
    root = context.frozen_roots[str(evidence["authority_id"])]
    path = root / str(evidence["relative_file"])
    normalized = _normalize_evidence_text(path.read_text(encoding="utf-8"))
    claims: list[Mapping[str, Any]] = []
    for configured in evidence["claims"]:
        parser_id = str(configured["parser_id"])
        rule = METHOD_CLAIM_RULES.get(parser_id)
        if rule is None:
            raise ClosureError(f"official method claim parser is unknown: {parser_id}")
        pattern, canonical_value, blocker_family = rule
        match = pattern.search(normalized)
        if match is None:
            raise ClosureError(f"official typed method claim is absent: {parser_id}")
        assertion_name = str(configured["assertion"])
        if (
            str(configured["expected_value"]) != canonical_value
            or str(context.family["assertions"][assertion_name]) != canonical_value
        ):
            raise ClosureError(
                f"official method claim exceeds parser output: {parser_id}"
            )
        fragment_sha = json_sha({"normalized_fragment": match.group(0)})
        claims.append(
            _claim(
                context,
                validator_id=validator_id,
                claim_id=str(configured["claim_id"]),
                blocker_family=blocker_family,
                extracted_value=canonical_value,
                expected_value=canonical_value,
                evidence_refs=[
                    f"official_method:{path.name}:{sha256_path(path)}#fragment={fragment_sha}"
                ],
            )
        )
    return EvidenceResult(validator_id, context.record_ids, tuple(claims))


def _strip_outer_braces(value: str) -> str:
    result = value.strip()
    while result.startswith("{") and result.endswith("}"):
        depth = 0
        closes_at_end = False
        for index, char in enumerate(result):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    closes_at_end = index == len(result) - 1
                    break
        if not closes_at_end:
            break
        result = result[1:-1].strip()
    return result


def _parse_bibliography_fields(
    text: str, citation_key: str
) -> tuple[str, Mapping[str, str]]:
    match = re.search(
        rf"@(?P<kind>[A-Za-z]+)\s*\{{\s*{re.escape(citation_key)}\s*,(?P<body>.*?)\n\}}",
        text,
        flags=re.DOTALL,
    )
    if match is None:
        raise ClosureError(f"bibliography key is absent: {citation_key}")
    fields: dict[str, str] = {}
    for line in match.group("body").splitlines():
        field = re.match(r"\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*\{(.*)\}\s*,?\s*$", line)
        if field:
            fields[field.group(1).casefold()] = _strip_outer_braces(field.group(2))
    return match.group("kind").casefold(), fields


def _bib_author_from_responsible_creators(value: str) -> str:
    creators = json.loads(value)
    if not isinstance(creators, list) or not creators:
        raise ClosureError("official responsible creators are malformed")
    names: list[str] = []
    for creator in creators:
        parts = str(creator).split()
        if len(parts) < 2:
            raise ClosureError("official responsible creator is not a full name")
        names.append(f"{parts[-1]}, {' '.join(parts[:-1])}")
    return " and ".join(names)


def _validate_bibliography_exact_metadata(context: ValidatorContext) -> EvidenceResult:
    validator_id = "bibliography_exact_metadata_v1"
    evidence = context.family["evidence"]["bibliography"]
    path = (context.repo_root / str(evidence["relative_path"])).resolve()
    if (
        not path.is_relative_to(context.repo_root.resolve())
        or not path.is_file()
        or sha256_path(path) != str(evidence["expected_sha256"])
    ):
        raise ClosureError("bibliography hash binding failed")
    kind, fields = _parse_bibliography_fields(
        path.read_text(encoding="utf-8"), str(evidence["citation_key"])
    )
    if kind != str(evidence["expected_entry_type"]).casefold():
        raise ClosureError("bibliography entry type drifted")
    official, official_path = _official_metadata_row(context)
    publisher_by_provider = {
        "BCO-DMO": "Biological and Chemical Oceanography Data Management Office (BCO-DMO)"
    }
    provider = str(official["provider"])
    if provider not in publisher_by_provider:
        raise ClosureError("official provider lacks a controlled publisher mapping")
    derived_fields = {
        "author": _bib_author_from_responsible_creators(
            str(official["responsible_creators"])
        ),
        "title": str(official["official_title"]),
        "publisher": publisher_by_provider[provider],
        "year": str(official["version_date"]).split("-", maxsplit=1)[0],
        "version": str(official["official_version"]),
        "url": str(official["landing_page"]),
        "note": "Persistent identifier: " + str(official["persistent_identifier"]),
    }
    if str(official["proposed_bib_key"]) != str(evidence["citation_key"]):
        raise ClosureError("official proposed bibliography key drifted")
    configured_fields = {
        str(field).casefold(): str(value)
        for field, value in evidence["expected_fields"].items()
    }
    if configured_fields != derived_fields:
        raise ClosureError("configured bibliography mapping differs from official metadata")
    for field, expected in derived_fields.items():
        if fields.get(field) != expected:
            raise ClosureError(f"bibliography field drifted: {field}")
    claim = _claim(
        context,
        validator_id=validator_id,
        claim_id="verified_bibliography_mapping",
        blocker_family="citation",
        extracted_value=str(evidence["citation_key"]),
        expected_value=str(context.family["assertions"]["bibliography_key"]),
        evidence_refs=[
            f"bibliography:{path.name}:{sha256_path(path)}",
            f"official_metadata:{official_path.name}:{sha256_path(official_path)}",
        ],
    )
    return EvidenceResult(validator_id, context.record_ids, (claim,))


def _validate_opaque_parent_equivalence(context: ValidatorContext) -> EvidenceResult:
    validator_id = "opaque_parent_equivalence_v1"
    selector = context.family["selector"]
    root = context.source_raw_root.resolve()
    relative = Path(str(selector["source_relative_path"]))
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root):
        raise ClosureError("affected raw parent path is unsafe")
    expected = context.family["evidence"]["local_parent"]
    size, sha256, md5 = _stream_hashes(path)
    if (
        size != int(expected["bytes"])
        or sha256 != str(expected["sha256"])
        or md5 != str(expected["provider_md5"])
        or sha256 != str(selector["source_sha256"])
    ):
        raise ClosureError("affected parent snapshot equivalence failed")
    claim = _claim(
        context,
        validator_id=validator_id,
        claim_id="byte_exact_snapshot_equivalence",
        blocker_family="version_snapshot",
        extracted_value=f"bytes={size};sha256={sha256};provider_md5={md5}",
        expected_value=str(context.family["assertions"]["snapshot_equivalence"]),
        evidence_refs=[f"opaque_parent:{relative.as_posix()}:{sha256}"],
    )
    return EvidenceResult(
        validator_id, context.record_ids, (claim,), opaque_parent_files_hashed=1
    )


def _validate_frozen_sample_scope(context: ValidatorContext) -> EvidenceResult:
    validator_id = "frozen_sample_scope_v1"
    evidence = context.family["evidence"]["frozen_sample_scope"]
    root = context.frozen_roots[str(evidence["authority_id"])]
    expected_fields = {str(k): str(v) for k, v in evidence["expected_fields"].items()}
    columns = ["observation_id_sha256", "source_id", *expected_fields]
    selected: list[Mapping[str, Any]] = []
    parquet = pq.ParquetFile(root / "observations.parquet")
    for batch in parquet.iter_batches(columns=columns, batch_size=65536):
        selected.extend(
            row
            for row in batch.to_pylist()
            if str(row["source_id"]) == context.source_id
        )
    if len(selected) != int(evidence["expected_source_records"]):
        raise ClosureError("frozen source observation count drifted")
    for row in selected:
        for field, expected in expected_fields.items():
            if str(row[field]) != expected:
                raise ClosureError(f"frozen sample scope field drifted: {field}")
    frozen_ids = {str(row["observation_id_sha256"]) for row in selected}
    if not context.record_ids <= frozen_ids:
        raise ClosureError("selected records escape frozen sample scope")
    parent_rows: list[Mapping[str, Any]] = []
    parent_file = pq.ParquetFile(root / "parent_file_audit.parquet")
    for batch in parent_file.iter_batches(batch_size=65536):
        parent_rows.extend(
            row
            for row in batch.to_pylist()
            if str(row["source_id"]) == context.source_id
            and str(row["relative_path"])
            == str(context.family["selector"]["source_relative_path"])
        )
    if len(parent_rows) != 1:
        raise ClosureError("frozen affected parent is not unique")
    expected_parent = context.family["evidence"]["local_parent"]
    if (
        int(parent_rows[0]["bytes"]) != int(expected_parent["bytes"])
        or str(parent_rows[0]["sha256"]) != str(expected_parent["sha256"])
        or int(parent_rows[0]["observation_count"]) != len(selected)
    ):
        raise ClosureError("frozen affected parent binding drifted")
    scope_value = "provider_dataset_level_method_bound_to_byte_equivalent_primary_file"
    target_unit = str(expected_fields["normalized_unit"])
    if (
        str(context.family["assertions"]["protocol"]) != scope_value
        or str(context.family["assertions"]["target_unit"]) != target_unit
    ):
        raise ClosureError("frozen scope assertion exceeds the sample authority")
    refs = [
        f"observations:{sha256_path(root / 'observations.parquet')}",
        f"parent_file_audit:{sha256_path(root / 'parent_file_audit.parquet')}",
    ]
    claims = (
        _claim(
            context,
            validator_id=validator_id,
            claim_id="frozen_record_applicability_scope",
            blocker_family="protocol",
            extracted_value=context.record_set_sha256,
            expected_value=str(
                context.family["selector"]["expected_record_set_sha256"]
            ),
            evidence_refs=refs,
        ),
        _claim(
            context,
            validator_id=validator_id,
            claim_id="protocol_scope",
            blocker_family="protocol",
            extracted_value=scope_value,
            expected_value=scope_value,
            evidence_refs=refs,
        ),
        _claim(
            context,
            validator_id=validator_id,
            claim_id="frozen_target_unit_mapping",
            blocker_family="unit",
            extracted_value=target_unit,
            expected_value=target_unit,
            evidence_refs=refs,
        ),
    )
    return EvidenceResult(validator_id, context.record_ids, claims)


def _validate_frozen_absorbance_conversion_scope(
    context: ValidatorContext,
) -> EvidenceResult:
    """Bind a deferred, explicit absorbance conversion without reading targets."""

    validator_id = "frozen_absorbance_conversion_scope_v1"
    evidence = context.family["evidence"]["frozen_sample_scope"]
    root = context.frozen_roots[str(evidence["authority_id"])]
    expected_fields = {str(k): str(v) for k, v in evidence["expected_fields"].items()}
    columns = ["observation_id_sha256", "source_id", *expected_fields]
    selected: list[Mapping[str, Any]] = []
    parquet = pq.ParquetFile(root / "observations.parquet")
    for batch in parquet.iter_batches(columns=columns, batch_size=65536):
        selected.extend(
            row
            for row in batch.to_pylist()
            if str(row["source_id"]) == context.source_id
        )
    if len(selected) != int(evidence["expected_source_records"]):
        raise ClosureError("frozen absorbance source observation count drifted")
    for row in selected:
        for field, expected in expected_fields.items():
            if str(row[field]) != expected:
                raise ClosureError(
                    f"frozen absorbance conversion field drifted: {field}"
                )
    frozen_ids = {str(row["observation_id_sha256"]) for row in selected}
    if context.record_ids != frozen_ids:
        raise ClosureError("absorbance conversion record scope is not source-complete")

    parent_rows: list[Mapping[str, Any]] = []
    parent_file = pq.ParquetFile(root / "parent_file_audit.parquet")
    for batch in parent_file.iter_batches(batch_size=65536):
        parent_rows.extend(
            row
            for row in batch.to_pylist()
            if str(row["source_id"]) == context.source_id
            and str(row["relative_path"])
            == str(context.family["selector"]["source_relative_path"])
        )
    if len(parent_rows) != 1:
        raise ClosureError("frozen absorbance parent is not unique")
    expected_parent = context.family["evidence"]["local_parent"]
    if (
        int(parent_rows[0]["bytes"]) != int(expected_parent["bytes"])
        or str(parent_rows[0]["sha256"]) != str(expected_parent["sha256"])
        or int(parent_rows[0]["observation_count"]) != len(selected)
    ):
        raise ClosureError("frozen absorbance parent binding drifted")

    transform = str(context.family["assertions"]["target_materialization_transform"])
    protocol = str(context.family["assertions"]["protocol"])
    pathlength_m = str(context.family["assertions"]["pathlength_m"])
    if (
        expected_fields.get("raw_unit") != "absorbance"
        or expected_fields.get("normalized_unit")
        != "unavailable_no_pathlength_conversion_performed"
        or expected_fields.get("napierian_decadic_semantics")
        != "unresolved_conversion_authority"
        or transform
        != "multiply_decadic_absorbance_by_ln10_over_0.01_m_at_target_materialization"
        or protocol
        != "provider_conversion_formula_bound_row_level_instrument_assignment_unresolved"
        or pathlength_m != "0.01_m"
        or str(context.family["assertions"]["target_unit"]) != "m^-1"
    ):
        raise ClosureError("absorbance conversion assertion exceeds frozen evidence")
    refs = [
        f"observations:{sha256_path(root / 'observations.parquet')}",
        f"parent_file_audit:{sha256_path(root / 'parent_file_audit.parquet')}",
    ]
    claims = (
        _claim(
            context,
            validator_id=validator_id,
            claim_id="frozen_record_applicability_scope",
            blocker_family="protocol",
            extracted_value=context.record_set_sha256,
            expected_value=str(context.family["selector"]["expected_record_set_sha256"]),
            evidence_refs=refs,
        ),
        _claim(
            context,
            validator_id=validator_id,
            claim_id="raw_absorbance_source_mapping",
            blocker_family="unit",
            extracted_value="absorbance|conversion_not_previously_performed",
            expected_value="absorbance|conversion_not_previously_performed",
            evidence_refs=refs,
        ),
        _claim(
            context,
            validator_id=validator_id,
            claim_id="target_materialization_transform",
            blocker_family="unit",
            extracted_value=transform,
            expected_value=transform,
            evidence_refs=refs,
        ),
        _claim(
            context,
            validator_id=validator_id,
            claim_id="protocol_scope",
            blocker_family="protocol",
            extracted_value=protocol,
            expected_value=protocol,
            evidence_refs=refs,
        ),
    )
    return EvidenceResult(validator_id, context.record_ids, claims)


def _load_seabass_snapshot_bindings(
    context: ValidatorContext,
    *,
    root: Path,
    evidence: Mapping[str, Any],
) -> Mapping[str, tuple[str, int]]:
    unified_root = context.frozen_roots["unified_sample_audit"]
    unified_parent_path = unified_root / "parent_file_audit.parquet"
    cache_key = "seabass_metadata_snapshot_bindings:" + json_sha(
        {
            "metadata_root": str(root.resolve()),
            "evidence_contract": evidence,
            "unified_root": str(unified_root.resolve()),
            "unified_parent_sha256": sha256_path(unified_parent_path),
        }
    )
    cached = context.shared_cache.get(cache_key)
    if isinstance(cached, Mapping):
        return cached

    manifest_path = root / str(evidence["manifest_file"])
    metadata_path = root / str(evidence["metadata_file"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    declarations = manifest.get("declarations")
    counts = manifest.get("counts")
    if (
        manifest.get("status") != "passed_metadata_decomposition_only"
        or manifest.get("source_id") != "seabass_local_archive"
        or not isinstance(declarations, Mapping)
        or not isinstance(counts, Mapping)
        or declarations.get("all_selected_parent_files_rehashed") is not True
        or declarations.get("header_metadata_parsed") is not True
        or declarations.get("target_data_rows_parsed") is not False
        or declarations.get("target_values_read") is not False
        or declarations.get("approved_for_modeling") is not False
        or int(counts.get("parent_files", -1))
        != int(evidence["expected_parent_files"])
        or int(counts.get("parent_bytes", -1))
        != int(evidence["expected_parent_bytes"])
        or str(manifest.get("selected_parent_authority_sha256"))
        != str(evidence["selected_parent_authority_sha256"])
    ):
        raise ClosureError("SeaBASS metadata snapshot manifest contract drifted")

    metadata: dict[str, tuple[str, int]] = {}
    total_bytes = 0
    with metadata_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            relative = str(row["relative_path"])
            if relative in metadata:
                raise ClosureError("SeaBASS metadata parent path is duplicated")
            if (
                str(row["source_id"]) != "seabass_local_archive"
                or row["matches_target_structure_authority"] is not True
                or row["approved_for_modeling"] is not False
                or row["blind_or_confirmatory_validation_authority"] is not False
            ):
                raise ClosureError("SeaBASS metadata parent trust boundary drifted")
            size = int(row["bytes"])
            metadata[relative] = (str(row["sha256"]), size)
            total_bytes += size
    if (
        len(metadata) != int(evidence["expected_parent_files"])
        or total_bytes != int(evidence["expected_parent_bytes"])
    ):
        raise ClosureError("SeaBASS metadata parent inventory does not reconcile")

    unified: dict[str, tuple[str, int, int, str]] = {}
    parent_file = pq.ParquetFile(unified_parent_path)
    columns = [
        "source_id",
        "relative_path",
        "sha256",
        "bytes",
        "observation_count",
        "scan_status",
    ]
    for batch in parent_file.iter_batches(columns=columns, batch_size=65536):
        for row in batch.to_pylist():
            if str(row["source_id"]) != "seabass_local_archive":
                continue
            relative = str(row["relative_path"])
            if relative in unified:
                raise ClosureError("unified SeaBASS parent path is duplicated")
            unified[relative] = (
                str(row["sha256"]),
                int(row["bytes"]),
                int(row["observation_count"]),
                str(row["scan_status"]),
            )
    projected = {
        relative: (values[0], values[1])
        for relative, values in unified.items()
        if relative in metadata
    }
    expected_extras = {
        str(row["relative_path"]): (
            str(row["sha256"]),
            int(row["bytes"]),
            0,
            "metadata_only_excluded_before_target_pool",
        )
        for row in evidence["allowed_unified_metadata_only_extras"]
    }
    actual_extras = {
        relative: values
        for relative, values in unified.items()
        if relative not in metadata
    }
    if projected != metadata or actual_extras != expected_extras:
        raise ClosureError(
            "SeaBASS header metadata and unified sample parent identities differ"
        )
    context.shared_cache[cache_key] = metadata
    return metadata


def _validate_seabass_metadata_snapshot_equivalence(
    context: ValidatorContext,
) -> EvidenceResult:
    """Close only snapshot identity from the frozen header-only authority."""

    validator_id = "seabass_metadata_snapshot_equivalence_v1"
    evidence = context.family["evidence"]["seabass_metadata_snapshot"]
    root = context.frozen_roots[str(evidence["authority_id"])]
    bindings = _load_seabass_snapshot_bindings(
        context, root=root, evidence=evidence
    )
    selected_parents: dict[str, str] = {}
    for row in context.selected_rows:
        relative = str(row["source_relative_path"])
        source_sha = str(row["source_sha256"])
        previous = selected_parents.setdefault(relative, source_sha)
        if previous != source_sha:
            raise ClosureError("selected SeaBASS parent maps to multiple hashes")
    if not selected_parents:
        raise ClosureError("SeaBASS snapshot family selected no parent")
    for relative, source_sha in selected_parents.items():
        binding = bindings.get(relative)
        if binding is None or binding[0] != source_sha:
            raise ClosureError("selected SeaBASS parent escapes frozen snapshot")
    source_version = str(context.family["selector"]["source_version"])
    if any(
        str(row["source_version"]) != source_version
        for row in context.selected_rows
    ):
        raise ClosureError("SeaBASS snapshot source version drifted")

    assertion = str(context.family["assertions"]["snapshot_equivalence"])
    expected_assertion = (
        "selected_parent_sha256_and_bytes_match_frozen_seabass_header_metadata_"
        "and_unified_sample_authorities"
    )
    if assertion != expected_assertion:
        raise ClosureError("SeaBASS snapshot assertion exceeds frozen evidence")
    manifest_path = root / str(evidence["manifest_file"])
    metadata_path = root / str(evidence["metadata_file"])
    unified_parent_path = (
        context.frozen_roots["unified_sample_audit"] / "parent_file_audit.parquet"
    )
    refs = [
        f"seabass_metadata_manifest:{sha256_path(manifest_path)}",
        f"seabass_file_metadata:{sha256_path(metadata_path)}",
        f"unified_parent_file_audit:{sha256_path(unified_parent_path)}",
    ]
    claims = (
        _claim(
            context,
            validator_id=validator_id,
            claim_id="seabass_metadata_snapshot_authority",
            blocker_family="version_snapshot",
            extracted_value=(
                f"parents={len(selected_parents)};version={source_version}"
            ),
            expected_value=assertion,
            evidence_refs=refs,
        ),
        _claim(
            context,
            validator_id=validator_id,
            claim_id="byte_exact_snapshot_equivalence",
            blocker_family="version_snapshot",
            extracted_value=assertion,
            expected_value=assertion,
            evidence_refs=refs,
        ),
        _claim(
            context,
            validator_id=validator_id,
            claim_id="frozen_record_applicability_scope",
            blocker_family="version_snapshot",
            extracted_value=context.record_set_sha256,
            expected_value=str(context.family["selector"]["expected_record_set_sha256"]),
            evidence_refs=refs,
        ),
    )
    return EvidenceResult(validator_id, context.record_ids, claims)


def _validate_duplicate_leakage_governance(
    context: ValidatorContext,
) -> EvidenceResult:
    validator_id = "duplicate_leakage_governance_v1"
    evidence = context.family["evidence"]["duplicate_leakage"]
    selected_components = {
        str(row["duplicate_component_id"]) for row in context.selected_rows
    }
    if "" in selected_components:
        raise ClosureError("selected record has no duplicate component")
    if evidence["selected_records_must_be_current_canonical"] is True and any(
        not bool(row["is_canonical"]) for row in context.selected_rows
    ):
        raise ClosureError("selected closure record is not the current canonical")
    expected_e16 = bool(evidence["permanent_e16_exclusion"])
    if any(
        bool(row["permanent_e16_exclusion"]) != expected_e16
        for row in context.selected_rows
    ):
        raise ClosureError("selected record permanent E16 disposition drifted")
    if (
        bool(evidence["cross_partition_allowed"])
        or bool(evidence["formal_split_authority"])
    ):
        raise ClosureError("duplicate evidence attempted to allow a formal split crossing")
    promotion_path = _artifact_path(
        context.parent_root, context.parent_manifest, "promotion_records"
    )
    component_leakage: dict[str, set[str]] = defaultdict(set)
    parquet = pq.ParquetFile(promotion_path)
    columns = ["duplicate_component_id", "candidate_leakage_component_id"]
    for batch in parquet.iter_batches(columns=columns, batch_size=65536):
        for row in batch.to_pylist():
            component = str(row["duplicate_component_id"])
            if component in selected_components:
                component_leakage[component].add(
                    str(row["candidate_leakage_component_id"])
                )
    if set(component_leakage) != selected_components or any(
        len(ids) != 1 or "" in ids for ids in component_leakage.values()
    ):
        raise ClosureError("duplicate component crosses leakage components")
    selected_leakage = {
        str(row["candidate_leakage_component_id"])
        for row in context.selected_rows
    }
    if len(selected_leakage) != 1:
        raise ClosureError("selected source leakage component is not unique")
    leakage_path = _artifact_path(
        context.parent_root, context.parent_manifest, "source_leakage_components"
    )
    leakage_rows = [
        row
        for row in pq.read_table(leakage_path).to_pylist()
        if str(row["component_id"]) in selected_leakage
    ]
    if len(leakage_rows) != 1:
        raise ClosureError("selected leakage authority row is not unique")
    leakage = leakage_rows[0]
    if (
        set(map(str, leakage["source_ids"]))
        != set(map(str, evidence["required_source_component"]))
        or bool(leakage["cross_formal_partition_allowed"])
        != bool(evidence["cross_partition_allowed"])
        or bool(leakage["formal_split_authority"])
        != bool(evidence["formal_split_authority"])
    ):
        raise ClosureError("selected source leakage governance drifted")
    unified_root = context.frozen_roots["unified_sample_audit"]
    claim = _claim(
        context,
        validator_id=validator_id,
        claim_id="duplicate_canonical_and_leakage_containment",
        blocker_family="duplicate",
        extracted_value=str(next(iter(selected_leakage))),
        expected_value=str(
            context.family["assertions"]["duplicate_near_duplicate_evidence"]
        ),
        evidence_refs=[
            f"promotion_records:{sha256_path(promotion_path)}",
            f"source_leakage_components:{sha256_path(leakage_path)}",
            f"duplicate_clusters:{sha256_path(unified_root / 'duplicate_clusters.parquet')}",
            f"near_duplicate_components:{sha256_path(unified_root / 'near_duplicate_components.parquet')}",
        ],
    )
    return EvidenceResult(validator_id, context.record_ids, (claim,))


Validator = Callable[[ValidatorContext], EvidenceResult]
VALIDATORS: Mapping[str, Validator] = {
    "official_metadata_fields_v1": _validate_official_metadata_fields,
    "official_method_claims_v1": _validate_official_method_claims,
    "bibliography_exact_metadata_v1": _validate_bibliography_exact_metadata,
    "opaque_parent_equivalence_v1": _validate_opaque_parent_equivalence,
    "frozen_sample_scope_v1": _validate_frozen_sample_scope,
    "frozen_absorbance_conversion_scope_v1": (
        _validate_frozen_absorbance_conversion_scope
    ),
    "seabass_metadata_snapshot_equivalence_v1": (
        _validate_seabass_metadata_snapshot_equivalence
    ),
    "duplicate_leakage_governance_v1": _validate_duplicate_leakage_governance,
}


def _closure_rows_for_family(
    *,
    family: Mapping[str, Any],
    selected_rows: Sequence[Mapping[str, Any]],
    results: Mapping[str, EvidenceResult],
    parent_manifest_sha256: str,
    evidence_bundle_id: str,
) -> list[dict[str, Any]]:
    selector = family["selector"]
    expected_reasons = set(
        map(
            str,
            selector.get(
                "expected_unresolved_reason_codes",
                selector.get("reason_codes", ()),
            ),
        )
    )
    close_reasons = set(
        map(str, selector.get("close_reason_codes", expected_reasons))
    )
    if not close_reasons or not close_reasons <= expected_reasons:
        raise ClosureError("closure reasons escape the expected blocker signature")
    required_validators = tuple(map(str, family["required_validators"]))
    if set(results) != set(required_validators):
        raise ClosureError("closure family validator result set is incomplete")
    requirements = family["reason_requirements"]
    if set(map(str, requirements)) != close_reasons:
        raise ClosureError("closure reason requirement mapping is incomplete")
    claim_results: dict[str, EvidenceResult] = {}
    for result in results.values():
        for claim in result.claims:
            claim_id = str(claim["claim_id"])
            if claim_id in claim_results:
                raise ClosureError("typed evidence claim id is duplicated")
            claim_results[claim_id] = result
    assertions = family["assertions"]
    rows: list[dict[str, Any]] = []
    for record in sorted(selected_rows, key=lambda row: str(row["record_id"])):
        record_id = str(record["record_id"])
        observed = set(map(str, record["unresolved_reason_codes"]))
        if observed != expected_reasons:
            raise ClosureError("selected row blocker signature drifted")
        for reason in sorted(close_reasons):
            needed = tuple(map(str, requirements[reason]))
            if not needed or not set(needed) <= set(claim_results):
                raise ClosureError("reason references an unknown or empty claim set")
            if any(record_id not in claim_results[name].record_ids for name in needed):
                continue
            rows.append(
                {
                    "record_id": record_id,
                    "source_id": str(selector["source_id"]),
                    "blocker_code": reason,
                    "closure_status": "closed_with_complete_hash_bound_evidence",
                    "evidence_bundle_id": evidence_bundle_id,
                    "parent_promotion_manifest_sha256": parent_manifest_sha256,
                    "source_version": str(record["source_version"]),
                    "source_sha256": str(record["source_sha256"]),
                    "snapshot_equivalence": str(assertions["snapshot_equivalence"]),
                    "permission_and_license": str(
                        assertions["permission_and_license"]
                    ),
                    "bibliography_key": str(assertions["bibliography_key"]),
                    "target_unit": str(assertions["target_unit"]),
                    "napierian_decadic_semantics": str(
                        assertions["napierian_decadic_semantics"]
                    ),
                    "measurement": str(assertions["measurement"]),
                    "filtration": str(assertions["filtration"]),
                    "blank_correction": str(assertions["blank_correction"]),
                    "baseline_correction": str(assertions["baseline_correction"]),
                    "protocol": str(assertions["protocol"]),
                    "duplicate_near_duplicate_evidence": str(
                        assertions["duplicate_near_duplicate_evidence"]
                    ),
                    "candidate_leakage_component_id": str(
                        record["candidate_leakage_component_id"]
                    ),
                    "cross_partition_allowed": bool(
                        assertions["cross_partition_allowed"]
                    ),
                    "permanent_e16_exclusion": bool(
                        assertions["permanent_e16_exclusion"]
                    ),
                    "evidence_complete": True,
                    "closure_family_id": str(family["family_id"]),
                    "evidence_packet_id": str(family["packet_id"]),
                    "required_evidence_claim_ids": list(needed),
                }
            )
    return rows


def _semantic_evidence_checks(emitted_claim_ids: set[str]) -> Mapping[str, bool]:
    """Derive semantic completion flags only from claims used by emitted rows."""

    def emitted(*claim_ids: str) -> bool:
        return bool(emitted_claim_ids) and set(claim_ids) <= emitted_claim_ids

    source_snapshot_closed = emitted(
        "source_version_and_state",
        "official_primary_file_identity",
        "byte_exact_snapshot_equivalence",
        "frozen_record_applicability_scope",
    ) or emitted(
        "seabass_metadata_snapshot_authority",
        "byte_exact_snapshot_equivalence",
        "frozen_record_applicability_scope",
    )
    target_unit_closed = emitted(
        "formula_target_unit", "frozen_target_unit_mapping"
    ) or emitted(
        "formula_target_unit",
        "raw_absorbance_source_mapping",
        "target_materialization_transform",
    )

    return {
        "source_version_snapshot_equivalence_closed": source_snapshot_closed,
        "permission_license_closed": emitted("permission_and_license"),
        "bibliography_mapping_closed": emitted("verified_bibliography_mapping"),
        "target_unit_closed": target_unit_closed,
        "napierian_decadic_semantics_closed": emitted(
            "napierian_decadic_semantics"
        ),
        "measurement_filtration_blank_baseline_protocol_closed": emitted(
            "measurement",
            "filtration",
            "blank_correction",
            "baseline_correction",
            "protocol_scope",
        ),
        "exact_near_duplicate_evidence_closed": emitted(
            "duplicate_canonical_and_leakage_containment"
        ),
    }


def run_blocker_closure_batch(
    *,
    config_path: Path,
    repo_root: Path,
    local_root: Path,
    source_raw_root: Path,
    closure_output: Path,
    covariate_output: Path,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Plan and publish one immutable delta closure/covariate authority pair."""

    config, registry = _load_batch_config(config_path, repo_root=repo_root)
    dependency_relatives = [
        Path(str(relative)) for relative in config["code"]["dependencies"]
    ]
    if (
        not dependency_relatives
        or len(set(dependency_relatives)) != len(dependency_relatives)
        or any(
            relative.is_absolute() or ".." in relative.parts
            for relative in dependency_relatives
        )
    ):
        raise ClosureError("code dependencies must be unique repository-relative paths")
    dependency_sha256s = {
        relative.as_posix(): sha256_path(repo_root / relative)
        for relative in dependency_relatives
    }
    closure_output = _safe_local_root(
        repo_root=repo_root,
        local_root=local_root,
        output=closure_output,
        relative_root="v2/audits",
    )
    covariate_output = _safe_local_root(
        repo_root=repo_root,
        local_root=local_root,
        output=covariate_output,
        relative_root="v2/covariates",
    )
    if closure_output.exists() or covariate_output.exists():
        raise ClosureError("refusing to overwrite closure or covariate authority")
    parent_root, parent_manifest = _verify_parent_promotion(
        local_root, config["parent_promotion"]
    )
    frozen_roots: dict[str, Path] = {}
    frozen_manifests: dict[str, Mapping[str, Any]] = {}
    for name, authority in config["frozen_authorities"].items():
        root, manifest = _verify_frozen_authority(local_root, authority)
        frozen_roots[str(name)] = root
        frozen_manifests[str(name)] = manifest

    closure_families = list(config["closure_families"])
    packet_ids = [str(family.get("packet_id") or "") for family in closure_families]
    if any(not packet_id for packet_id in packet_ids) or len(set(packet_ids)) != len(
        packet_ids
    ):
        raise ClosureError("closure evidence packet ids must be nonempty and unique")
    queue_rows, parent_inventory, selected, reconciliation = _derive_family_queue(
        parent_root=parent_root,
        parent_manifest=parent_manifest,
        parent_manifest_sha256=str(config["parent_promotion"]["manifest_sha256"]),
        registry=registry,
        closure_families=closure_families,
    )
    safety_counts = _verify_parent_safety_guards(
        parent_root=parent_root, parent_manifest=parent_manifest
    )
    all_claims: list[Mapping[str, Any]] = []
    all_closures: list[dict[str, Any]] = []
    covariate_rows: list[dict[str, Any]] = []
    packet_summaries: list[dict[str, Any]] = []
    shared_validator_cache: dict[str, Any] = {}
    opaque_parent_files_hashed = 0
    surface_depth_max_m = float(config["covariate_policy"]["surface_depth_max_m"])
    for family in closure_families:
        family_id = str(family["family_id"])
        selected_rows = selected[family_id]
        context = ValidatorContext(
            repo_root=repo_root,
            source_raw_root=source_raw_root,
            parent_root=parent_root,
            parent_manifest=parent_manifest,
            frozen_roots=frozen_roots,
            blocker_registry=registry,
            family=family,
            selected_rows=selected_rows,
            shared_cache=shared_validator_cache,
        )
        validator_ids = tuple(map(str, family["required_validators"]))
        unknown = sorted(set(validator_ids) - set(VALIDATORS))
        if unknown:
            raise ClosureError(f"closure family uses unknown validator(s): {unknown}")
        results = {name: VALIDATORS[name](context) for name in validator_ids}
        for result in results.values():
            if not result.record_ids <= context.record_ids:
                raise ClosureError("validator coverage escapes the family record set")
            expected_record_set = _record_set_sha256(result.record_ids)
            for claim in result.claims:
                if (
                    str(claim["applies_to_record_set_sha256"])
                    != expected_record_set
                    or int(claim["affected_record_count"]) != len(result.record_ids)
                ):
                    raise ClosureError("typed claim coverage is not validator-bound")
        claims = [claim for result in results.values() for claim in result.claims]
        if len({str(claim["claim_id"]) for claim in claims}) != len(claims):
            raise ClosureError("typed evidence claim id is duplicated within a packet")
        all_claims.extend(claims)
        opaque_parent_files_hashed += sum(
            result.opaque_parent_files_hashed for result in results.values()
        )
        packet_summary = {
            "schema": "v2_promotion_evidence_packet_v1",
            "packet_id": context.packet_id,
            "family_id": family_id,
            "source_id": context.source_id,
            "local_snapshot_id": str(family["selector"]["source_version"]),
            "provider_version": str(family["assertions"]["provider_version"]),
            "parent_promotion_manifest_sha256": str(
                config["parent_promotion"]["manifest_sha256"]
            ),
            "record_set_sha256": context.record_set_sha256,
            "record_count": len(context.record_ids),
            "parent_set_sha256": str(
                family["selector"]["expected_parent_set_sha256"]
            ),
            "parent_record_binding_sha256": str(
                family["selector"]["expected_parent_record_binding_sha256"]
            ),
            "expected_unresolved_reason_codes": sorted(
                map(
                    str,
                    family["selector"].get(
                        "expected_unresolved_reason_codes",
                        family["selector"].get("reason_codes", ()),
                    ),
                )
            ),
            "close_reason_codes": sorted(
                map(
                    str,
                    family["selector"].get(
                        "close_reason_codes",
                        family["selector"].get("reason_codes", ()),
                    ),
                )
            ),
            "validator_ids": sorted(results),
            "claim_ids": sorted(str(claim["claim_id"]) for claim in claims),
            "claims_sha256": json_sha(claims),
            "target_values_read": False,
            "target_values_persisted": False,
            "formal_split_authority": False,
            "training_allowed": False,
        }
        evidence_bundle_id = json_sha(packet_summary)
        packet_summary["evidence_bundle_id"] = evidence_bundle_id
        packet_summaries.append(packet_summary)
        family_closures = _closure_rows_for_family(
            family=family,
            selected_rows=selected_rows,
            results=results,
            parent_manifest_sha256=str(
                config["parent_promotion"]["manifest_sha256"]
            ),
            evidence_bundle_id=evidence_bundle_id,
        )
        all_closures.extend(family_closures)
        closed_by_record: dict[str, set[str]] = defaultdict(set)
        for closure in family_closures:
            closed_by_record[str(closure["record_id"])].add(
                str(closure["blocker_code"])
            )
        covariate_rows.extend(
            _covariate_row(row, surface_depth_max_m=surface_depth_max_m)
            for row in selected_rows
            if bool(row["is_canonical"])
            and set(map(str, row["unresolved_reason_codes"]))
            <= closed_by_record[str(row["record_id"])]
        )

    closure_pairs = {
        (str(row["record_id"]), str(row["blocker_code"])) for row in all_closures
    }
    if len(closure_pairs) != len(all_closures):
        raise ClosureError("delta closure contains a duplicate record/reason pair")
    if len({str(row["record_id"]) for row in covariate_rows}) != len(covariate_rows):
        raise ClosureError("delta covariate record id is duplicated")
    closure_record_ids = {str(row["record_id"]) for row in all_closures}
    covariate_record_ids = {str(row["record_id"]) for row in covariate_rows}
    if not covariate_record_ids <= closure_record_ids:
        raise ClosureError("delta covariate records escape the closure record set")
    record_sets = {
        "closed_blocker_records": {
            "count": len(closure_record_ids),
            "sha256": _record_set_sha256(closure_record_ids),
        },
        "promotable_covariate_records": {
            "count": len(covariate_record_ids),
            "sha256": _record_set_sha256(covariate_record_ids),
        },
    }
    emitted_claim_pair_counts: Counter[str] = Counter()
    emitted_claim_record_ids: dict[str, set[str]] = defaultdict(set)
    for closure in all_closures:
        for claim_id in closure["required_evidence_claim_ids"]:
            emitted_claim_pair_counts[str(claim_id)] += 1
            emitted_claim_record_ids[str(claim_id)].add(str(closure["record_id"]))
    evidence_coverage = {
        claim_id: {
            "closed_blocker_pairs": emitted_claim_pair_counts[claim_id],
            "records": len(emitted_claim_record_ids[claim_id]),
            "record_set_sha256": _record_set_sha256(
                emitted_claim_record_ids[claim_id]
            ),
        }
        for claim_id in sorted(emitted_claim_pair_counts)
    }
    emitted_claim_ids = set(emitted_claim_pair_counts)

    required_columns = list(map(str, config["covariate_policy"]["required_columns"]))
    if (
        required_columns != COVARIATE_SCHEMA.names[1:]
        or config["covariate_policy"]["target_or_carbon_columns_allowed"] is not False
    ):
        raise ClosureError("target-free covariate profile boundary was widened")

    unresolved_rows_by_source: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rows in selected.values():
        for row in rows:
            unresolved_rows_by_source[str(row["source_id"])].append(row)
    source_closed_counts: Counter[str] = Counter(
        str(row["source_id"]) for row in all_closures
    )
    reconciliation_rows: list[dict[str, Any]] = []
    promotion_path = _artifact_path(parent_root, parent_manifest, "promotion_records")
    all_unresolved_by_source: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    columns = ["record_id", "source_id", "promotion_status", "unresolved_reason_codes"]
    for batch in pq.ParquetFile(promotion_path).iter_batches(
        columns=columns, batch_size=65536
    ):
        for row in batch.to_pylist():
            if str(row["promotion_status"]) == "unresolved_quarantine":
                all_unresolved_by_source[str(row["source_id"])].append(row)
    for source_id, frozen in sorted(reconciliation.items()):
        rows = all_unresolved_by_source[source_id]
        before_pairs = sum(len(row["unresolved_reason_codes"]) for row in rows)
        fully_closed = 0
        remaining_records = 0
        for row in rows:
            remaining = {
                str(reason)
                for reason in row["unresolved_reason_codes"]
                if (str(row["record_id"]), str(reason)) not in closure_pairs
            }
            if remaining:
                remaining_records += 1
            else:
                fully_closed += 1
        reconciliation_rows.append(
            {
                "source_id": source_id,
                "input_records": int(frozen["input_records"]),
                "unresolved_records_before": len(rows),
                "blocker_pairs_before": before_pairs,
                "blocker_pairs_closed": source_closed_counts[source_id],
                "records_with_all_blockers_closed": fully_closed,
                "predicted_unresolved_records_after": remaining_records,
                "batch_status": (
                    "delta_closure_applied"
                    if source_closed_counts[source_id]
                    else "retained_unresolved_not_selected"
                ),
            }
        )

    closure_staging = Path(
        tempfile.mkdtemp(
            prefix=f".{closure_output.name}.staging-", dir=closure_output.parent
        )
    )
    covariate_staging = Path(
        tempfile.mkdtemp(
            prefix=f".{covariate_output.name}.staging-", dir=covariate_output.parent
        )
    )
    try:
        queue_path = closure_staging / "source_blocker_family_queue.parquet"
        parent_path = closure_staging / "closure_parent_inventory.parquet"
        claims_path = closure_staging / "evidence_claims.parquet"
        closure_path = closure_staging / "record_blocker_closures.parquet"
        reconciliation_path = closure_staging / "source_closure_reconciliation.parquet"
        packet_path = closure_staging / "evidence_packet_manifest.json"
        covariate_path = covariate_staging / "covariates.parquet"
        _write_parquet(queue_path, queue_rows, FAMILY_QUEUE_SCHEMA)
        _write_parquet(parent_path, parent_inventory, PARENT_INVENTORY_SCHEMA)
        _write_parquet(claims_path, all_claims, EVIDENCE_CLAIM_SCHEMA)
        _write_parquet(closure_path, all_closures, SCALE_CLOSURE_SCHEMA)
        _write_parquet(
            reconciliation_path, reconciliation_rows, RECONCILIATION_SCHEMA
        )
        packet_payload = {
            "schema_version": 1,
            "schema": "v2_promotion_evidence_packet_collection_v1",
            "parent_promotion_manifest_sha256": str(
                config["parent_promotion"]["manifest_sha256"]
            ),
            "blocker_family_registry_sha256": str(
                config["blocker_family_registry"]["sha256"]
            ),
            "packets": packet_summaries,
            "target_values_read": False,
            "target_values_persisted": False,
            "formal_split_authority": False,
            "training_allowed": False,
        }
        packet_path.write_text(
            json.dumps(packet_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _write_parquet(covariate_path, covariate_rows, COVARIATE_SCHEMA)

        closure_artifacts = {
            "source_blocker_family_queue": _artifact(
                queue_path,
                row_count=len(queue_rows),
                grain="source_version_blocker_signature_queue",
                schema=FAMILY_QUEUE_SCHEMA,
            ),
            "closure_parent_inventory": _artifact(
                parent_path,
                row_count=len(parent_inventory),
                grain="queue_parent_file",
                schema=PARENT_INVENTORY_SCHEMA,
            ),
            "evidence_claims": _artifact(
                claims_path,
                row_count=len(all_claims),
                grain="typed_evidence_claim",
                schema=EVIDENCE_CLAIM_SCHEMA,
            ),
            "record_blocker_closures": _artifact(
                closure_path,
                row_count=len(all_closures),
                grain="candidate_record_closed_blocker_delta",
                schema=SCALE_CLOSURE_SCHEMA,
            ),
            "source_closure_reconciliation": _artifact(
                reconciliation_path,
                row_count=len(reconciliation_rows),
                grain="source_delta_closure_reconciliation",
                schema=RECONCILIATION_SCHEMA,
            ),
            "evidence_packet_manifest": {
                "path": packet_path.name,
                "bytes": packet_path.stat().st_size,
                "sha256": sha256_path(packet_path),
                "grain": "typed_evidence_packet_collection",
                "storage_class": "ignored_local_authority",
            },
        }
        bundle_id = json_sha(
            {
                "schema": "v2_blocker_delta_covariate_publication_bundle_v1",
                "closure_artifact_id": str(config["artifact_id"]),
                "covariate_artifact_id": str(config["covariate_authority_id"]),
                "config_sha256": sha256_path(config_path),
                "parent_promotion_manifest_sha256": str(
                    config["parent_promotion"]["manifest_sha256"]
                ),
            }
        )
        closure_manifest = {
            "schema_version": 1,
            "artifact_id": str(config["artifact_id"]),
            "status": "completed_hash_bound_blocker_delta_closure",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_head": _git_head(repo_root),
            "config_sha256": sha256_path(config_path),
            "implementation_sha256": sha256_path(Path(__file__)),
            "cli_sha256": sha256_path(repo_root / str(config["code"]["cli"])),
            "dependency_sha256s": dependency_sha256s,
            "blocker_family_registry_sha256": str(
                config["blocker_family_registry"]["sha256"]
            ),
            "parent_promotion_manifest_sha256": str(
                config["parent_promotion"]["manifest_sha256"]
            ),
            "frozen_parent_manifest_sha256s": {
                name: str(authority["manifest_sha256"])
                for name, authority in config["frozen_authorities"].items()
            },
            "evidence_packet_collection_sha256": sha256_path(packet_path),
            "record_sets": record_sets,
            "evidence_coverage": evidence_coverage,
            "publication_transaction": {
                "bundle_id": bundle_id,
                "commit_marker": PUBLICATION_COMMIT_MARKER,
                "commit_marker_required": True,
                "state_without_marker": "unpublished_incomplete_transaction",
            },
            "counts": {
                "queue_families": len(queue_rows),
                "queue_parent_rows": len(parent_inventory),
                "sources": len(reconciliation_rows),
                "selected_closure_families": len(closure_families),
                "records_with_closed_blockers": len(closure_record_ids),
                "promotable_covariate_records": len(covariate_record_ids),
                "closed_blocker_pairs": len(all_closures),
                "typed_evidence_claims": len(all_claims),
                "opaque_parent_files_hashed": opaque_parent_files_hashed,
                "raw_target_values_parsed": 0,
                "raw_target_values_persisted": 0,
                **safety_counts,
            },
            "artifacts": closure_artifacts,
            "checks": {
                "source_blocker_statistics_reconciled": True,
                "typed_reason_validator_dependencies_complete": True,
                "partial_record_coverage_fail_closed": True,
                "row_wise_closure_release": True,
                **_semantic_evidence_checks(emitted_claim_ids),
                "pangaea_near_duplicate_gate_monotonically_accounted": True,
                "clivar_private_and_overlap_gates_monotonically_accounted": True,
                "bco_dmo_927300_permanent_e16_exclusion": True,
                "formal_split_created": False,
                "training_run": False,
                "e16_evaluator_run": False,
                "e23_calibration_run": False,
            },
            "review": {
                "generated_verdict": "pending_independent_readonly_review",
                "critical": None,
                "important": None,
            },
        }
        closure_manifest_path = closure_staging / "blocker_closure_manifest.json"
        closure_manifest_path.write_text(
            json.dumps(closure_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        covariate_artifact = _artifact(
            covariate_path,
            row_count=len(covariate_rows),
            grain="delta_promotable_record_target_free_covariates",
            schema=COVARIATE_SCHEMA,
        )
        covariate_manifest = {
            "schema_version": 1,
            "artifact_id": str(config["covariate_authority_id"]),
            "status": "completed_target_free_delta_covariate_authority",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_head": _git_head(repo_root),
            "parent_closure_manifest_sha256": sha256_path(closure_manifest_path),
            "parent_promotion_manifest_sha256": str(
                config["parent_promotion"]["manifest_sha256"]
            ),
            "record_set_sha256": record_sets["promotable_covariate_records"][
                "sha256"
            ],
            "publication_transaction": {
                "bundle_id": bundle_id,
                "commit_marker": "closure_authority/" + PUBLICATION_COMMIT_MARKER,
                "commit_marker_required": True,
                "state_without_marker": "unpublished_incomplete_transaction",
            },
            "derivation": str(config["covariate_policy"]["profile"]),
            "surface_depth_max_m": surface_depth_max_m,
            "required_columns": required_columns,
            "artifact": covariate_artifact,
            "counts": {"records": len(covariate_rows)},
            "target_values_read": False,
            "target_values_persisted": False,
            "target_or_carbon_derived_features": False,
            "formal_split_authority": False,
            "training_allowed": False,
        }
        covariate_manifest_path = (
            covariate_staging / "covariate_authority_manifest.json"
        )
        covariate_manifest_path.write_text(
            json.dumps(covariate_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _atomic_publish_pair(
            closure_staging,
            closure_output,
            covariate_staging,
            covariate_output,
            commit_payload={
                "schema_version": 1,
                "status": "committed",
                "bundle_id": bundle_id,
                "closure_manifest_sha256": sha256_path(closure_manifest_path),
                "covariate_manifest_sha256": sha256_path(covariate_manifest_path),
                "covariate_record_set_sha256": record_sets[
                    "promotable_covariate_records"
                ]["sha256"],
                "covariate_record_count": len(covariate_record_ids),
            },
        )
    except Exception:
        shutil.rmtree(closure_staging, ignore_errors=True)
        shutil.rmtree(covariate_staging, ignore_errors=True)
        raise
    return (
        json.loads(
            (closure_output / "blocker_closure_manifest.json").read_text(
                encoding="utf-8"
            )
        ),
        json.loads(
            (covariate_output / "covariate_authority_manifest.json").read_text(
                encoding="utf-8"
            )
        ),
    )
