"""Fail-closed v2 candidate promotion and covariate reconciliation.

This module consumes only frozen sample-lineage, QC, duplicate, and leakage
artifacts.  It never opens a raw target parent and never serializes a target
value.  A later target-materialization transaction may consume the promoted
record locators, but this batch is intentionally limited to promotion and
covariate coverage authority.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from spva_ag.audit.v2_sample_audit_core import (
    build_artifact_record,
    json_sha,
    sha256_path,
    validate_repo_external_subroot,
)


class PromotionError(RuntimeError):
    """Raised when a promotion or reconciliation invariant fails."""


ELIGIBLE = "eligible_for_candidate_model_view"
HARD_EXCLUDED = "hard_excluded"
UNRESOLVED = "unresolved_quarantine"
TERMINAL_STATUSES = {ELIGIBLE, HARD_EXCLUDED, UNRESOLVED}
FROZEN_DISPOSITIONS = {
    "accepted",
    "excluded",
    "quarantined",
    "quarantined_pending_private_permission_and_semantic_resolution",
    "quarantined_pending_source_and_semantic_resolution",
}
PUBLICATION_COMMIT_MARKER = "PUBLICATION_COMMIT.json"


@dataclass(frozen=True)
class CandidateRecord:
    record_id: str
    source_id: str
    frozen_disposition: str
    positive_target_cells: int | None
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class PromotionDecision:
    status: str
    reason_codes: tuple[str, ...]
    unresolved_reason_codes: tuple[str, ...]
    hard_exclusion_reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class CanonicalAssignment:
    component_id: str
    component_kind: str
    canonical_record_id: str
    is_canonical: bool
    member_count: int


class _UnionFind:
    def __init__(self, record_ids: Iterable[str]) -> None:
        ordered = sorted(record_ids)
        self.index = {record_id: i for i, record_id in enumerate(ordered)}
        self.record_ids = ordered
        self.parent = list(range(len(ordered)))
        self.size = [1] * len(ordered)
        self.kinds: dict[int, set[str]] = defaultdict(set)

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left_id: str, right_id: str, kind: str) -> None:
        try:
            left = self.index[left_id]
            right = self.index[right_id]
        except KeyError as exc:
            raise PromotionError(f"duplicate component references unknown record: {exc}") from exc
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            self.kinds[left_root].add(kind)
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]
        self.kinds[left_root].update(self.kinds.pop(right_root, set()))
        self.kinds[left_root].add(kind)


def classify_candidate(
    record: CandidateRecord,
    *,
    unresolved_reason_codes: set[str] | frozenset[str],
    hard_exclusion_reason_codes: set[str] | frozenset[str],
    source_reason_codes: Sequence[str],
    nonblocking_reason_codes: set[str] | frozenset[str] = frozenset(),
) -> PromotionDecision:
    """Assign one of the three terminal states without default inference."""

    if record.frozen_disposition not in FROZEN_DISPOSITIONS:
        raise PromotionError(
            f"unregistered frozen disposition: {record.frozen_disposition}"
        )

    known = (
        set(unresolved_reason_codes)
        | set(hard_exclusion_reason_codes)
        | set(nonblocking_reason_codes)
    )
    observed = set(record.reason_codes) | set(source_reason_codes)
    unknown = sorted(observed - known)
    if unknown:
        raise PromotionError(f"unregistered reason code(s): {unknown}")

    generated_hard: set[str] = set()
    if record.frozen_disposition == "excluded":
        generated_hard.add("frozen_audit_excluded")
    if record.positive_target_cells is not None and record.positive_target_cells <= 0:
        generated_hard.add("no_positive_target_cell_275_500")

    hard = sorted((observed & set(hard_exclusion_reason_codes)) | generated_hard)
    unresolved = sorted(observed & set(unresolved_reason_codes))
    reasons = sorted(observed | generated_hard)
    if hard:
        status = HARD_EXCLUDED
    elif unresolved:
        status = UNRESOLVED
    else:
        status = ELIGIBLE
    return PromotionDecision(
        status=status,
        reason_codes=tuple(reasons),
        unresolved_reason_codes=tuple(unresolved),
        hard_exclusion_reason_codes=tuple(hard),
    )


def source_policy_reason_codes(policy: Mapping[str, Any]) -> tuple[str, ...]:
    """Validate the explicit permission gate and return policy-level blockers."""
    status = str(policy.get("permission_status") or "")
    closed = policy.get("permission_gate_closed")
    if closed not in {True, False}:
        raise PromotionError("source policy permission gate must be an explicit boolean")
    if closed is True and not status.startswith("closed_"):
        raise PromotionError("closed permission gate has a non-closed status")
    if closed is False and status.startswith("closed_"):
        raise PromotionError("open permission gate has a closed status")
    reasons = set(map(str, policy.get("added_reason_codes", ())))
    if closed is False:
        reasons.add("permission_gate_not_closed")
    return tuple(sorted(reasons))


def canonicalize_duplicate_components(
    *,
    record_status: Mapping[str, str],
    record_source: Mapping[str, str],
    components: Iterable[tuple[str, Sequence[str]]],
    source_priority: Mapping[str, int],
) -> dict[str, CanonicalAssignment]:
    """Build exact/near transitive components and one stable representative."""

    if set(record_status) != set(record_source):
        raise PromotionError("record status/source key sets differ")
    bad_status = sorted(set(record_status.values()) - TERMINAL_STATUSES)
    if bad_status:
        raise PromotionError(f"unknown promotion status: {bad_status}")
    union = _UnionFind(record_status)
    for kind, members in components:
        unique = sorted(set(members))
        if len(unique) < 2:
            continue
        anchor = unique[0]
        for member in unique[1:]:
            union.union(anchor, member, kind)

    grouped: dict[int, list[str]] = defaultdict(list)
    for record_id, index in union.index.items():
        grouped[union.find(index)].append(record_id)

    status_priority = {ELIGIBLE: 0, UNRESOLVED: 1, HARD_EXCLUDED: 2}
    result: dict[str, CanonicalAssignment] = {}
    for root, members in grouped.items():
        ordered = sorted(members)
        canonical = min(
            ordered,
            key=lambda record_id: (
                status_priority[record_status[record_id]],
                source_priority.get(record_source[record_id], len(source_priority)),
                record_source[record_id],
                record_id,
            ),
        )
        kinds = sorted(union.kinds.get(root, set()))
        kind = "+".join(kinds) if kinds else "singleton"
        component_id = json_sha(
            {
                "schema": "v2_candidate_duplicate_component_v1",
                "kinds": kinds,
                "members": ordered,
            }
        )
        for record_id in ordered:
            result[record_id] = CanonicalAssignment(
                component_id=component_id,
                component_kind=kind,
                canonical_record_id=canonical,
                is_canonical=record_id == canonical,
                member_count=len(ordered),
            )
    return result


def join_promoted_covariates(
    promotion_rows: Sequence[Mapping[str, Any]],
    covariates: Mapping[str, Mapping[str, Any]],
    *,
    required_columns: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Join covariates for promoted records only and explain every miss."""

    joined: list[dict[str, Any]] = []
    counters: dict[str, Counter[str]] = defaultdict(Counter)
    missing_reasons: dict[str, Counter[str]] = defaultdict(Counter)
    promoted_ids: set[str] = set()
    for promotion in promotion_rows:
        if not bool(promotion["promoted"]):
            continue
        record_id = str(promotion["record_id"])
        source_id = str(promotion["source_id"])
        if record_id in promoted_ids:
            raise PromotionError("promoted record id is duplicated")
        promoted_ids.add(record_id)
        counters[source_id]["promoted"] += 1
        covariate = covariates.get(record_id)
        if covariate is None:
            reason = "record_id_not_in_covariate_authority"
            joined.append(
                {
                    "record_id": record_id,
                    "source_id": source_id,
                    "covariate_join_status": "missing",
                    "covariate_missing_reason": reason,
                }
            )
            counters[source_id]["missing"] += 1
            missing_reasons[source_id][reason] += 1
            continue
        absent = sorted(
            name for name in required_columns if name not in covariate or covariate[name] is None
        )
        if absent:
            reason = "required_covariate_missing:" + ",".join(absent)
            joined.append(
                {
                    "record_id": record_id,
                    "source_id": source_id,
                    "covariate_join_status": "missing",
                    "covariate_missing_reason": reason,
                }
            )
            counters[source_id]["missing"] += 1
            missing_reasons[source_id][reason] += 1
            continue
        row = {
            "record_id": record_id,
            "source_id": source_id,
            "covariate_join_status": "matched",
            "covariate_missing_reason": "none",
        }
        row.update({name: covariate[name] for name in required_columns})
        joined.append(row)
        counters[source_id]["matched"] += 1

    coverage: list[dict[str, Any]] = []
    for source_id in sorted(counters):
        promoted = counters[source_id]["promoted"]
        matched = counters[source_id]["matched"]
        missing = counters[source_id]["missing"]
        if matched + missing != promoted:
            raise PromotionError("covariate source reconciliation failed")
        reasons = missing_reasons[source_id]
        reason = "none" if not reasons else ";".join(sorted(reasons))
        coverage.append(
            {
                "source_id": source_id,
                "promoted_records": promoted,
                "matched_records": matched,
                "missing_records": missing,
                "coverage_fraction": matched / promoted if promoted else None,
                "missing_reason": reason,
            }
        )
    return joined, coverage


def reconcile_promotion_rows(
    rows: Sequence[Mapping[str, Any]], *, joined_record_ids: set[str]
) -> dict[str, Any]:
    """Validate one terminal state per parent and one join child per promoted row."""

    seen: set[str] = set()
    global_counts: Counter[str] = Counter()
    per_source: dict[str, Counter[str]] = defaultdict(Counter)
    promoted_ids: set[str] = set()
    for row in rows:
        record_id = str(row["record_id"])
        if record_id in seen:
            raise PromotionError("promotion record id is duplicated")
        seen.add(record_id)
        status = str(row["promotion_status"])
        if status not in TERMINAL_STATUSES:
            raise PromotionError("promotion row has an invalid terminal status")
        source_id = str(row["source_id"])
        global_counts[status] += 1
        per_source[source_id][status] += 1
        promoted = bool(row["promoted"])
        if promoted != (status == ELIGIBLE):
            raise PromotionError("promoted flag and terminal status disagree")
        if promoted:
            promoted_ids.add(record_id)
    if promoted_ids != joined_record_ids:
        raise PromotionError("covariate child count or record ids do not reconcile")
    output = {
        "input_records": len(rows),
        ELIGIBLE: global_counts[ELIGIBLE],
        HARD_EXCLUDED: global_counts[HARD_EXCLUDED],
        UNRESOLVED: global_counts[UNRESOLVED],
        "promoted_records": len(promoted_ids),
        "covariate_join_rows": len(joined_record_ids),
    }
    if sum(output[name] for name in TERMINAL_STATUSES) != len(rows):
        raise PromotionError("global terminal-state reconciliation failed")
    return {
        "global": output,
        "sources": {
            source_id: {
                "input_records": sum(counts.values()),
                ELIGIBLE: counts[ELIGIBLE],
                HARD_EXCLUDED: counts[HARD_EXCLUDED],
                UNRESOLVED: counts[UNRESOLVED],
            }
            for source_id, counts in sorted(per_source.items())
        },
    }


def atomic_publish_pair(
    audit_staging: Path,
    audit_final: Path,
    view_staging: Path,
    view_final: Path,
    *,
    commit_payload: Mapping[str, Any],
) -> None:
    """Publish two trees with one crash-atomic logical commit marker."""

    for staging in (audit_staging, view_staging):
        if not staging.is_dir():
            raise PromotionError("publication staging directory is missing")
    for final in (audit_final, view_final):
        if final.exists():
            raise PromotionError(f"publication destination already exists: {final.name}")
    marker_payload = dict(commit_payload)
    if marker_payload.get("status") != "committed":
        raise PromotionError("publication commit payload is invalid")
    marker_fd, marker_name = tempfile.mkstemp(
        prefix=f".{audit_final.name}.publication-commit-",
        suffix=".tmp",
        dir=audit_final.parent,
    )
    marker_temp = Path(marker_name)
    with os.fdopen(marker_fd, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(marker_payload, indent=2, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    audit_published = False
    view_published = False
    try:
        os.replace(audit_staging, audit_final)
        audit_published = True
        if view_final.exists():
            raise PromotionError("model-view destination appeared during publication")
        os.replace(view_staging, view_final)
        view_published = True
        marker_final = audit_final / PUBLICATION_COMMIT_MARKER
        if marker_final.exists():
            raise PromotionError("publication commit marker already exists")
        os.replace(marker_temp, marker_final)
    except Exception as exc:
        try:
            if view_published and view_final.exists():
                os.replace(view_final, view_staging)
            if audit_published and audit_final.exists():
                os.replace(audit_final, audit_staging)
        except OSError as rollback_exc:
            raise PromotionError("partial publication rollback failed") from rollback_exc
        if isinstance(exc, PromotionError):
            raise
        raise PromotionError("atomic pair publication failed") from exc
    finally:
        marker_temp.unlink(missing_ok=True)


PROMOTION_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("source_id", pa.string()),
        ("source_version", pa.string()),
        ("lineage_authority", pa.string()),
        ("source_relative_path", pa.string()),
        ("source_sha256", pa.string()),
        ("source_locator", pa.string()),
        ("datetime", pa.string()),
        ("latitude", pa.float64()),
        ("longitude", pa.float64()),
        ("depth_m", pa.float64()),
        ("observed_target_cells", pa.int64()),
        ("positive_observed_cells_source_support", pa.int64()),
        ("positive_target_cells", pa.int64()),
        ("positive_target_gate_status", pa.string()),
        ("frozen_disposition", pa.string()),
        ("promotion_status", pa.string()),
        ("reason_codes", pa.list_(pa.string())),
        ("unresolved_reason_codes", pa.list_(pa.string())),
        ("hard_exclusion_reason_codes", pa.list_(pa.string())),
        ("closed_reason_codes", pa.list_(pa.string())),
        ("permission_status", pa.string()),
        ("candidate_leakage_component_id", pa.string()),
        ("duplicate_component_id", pa.string()),
        ("duplicate_component_kind", pa.string()),
        ("duplicate_component_member_count", pa.int64()),
        ("canonical_record_id", pa.string()),
        ("is_canonical", pa.bool_()),
        ("promoted", pa.bool_()),
        ("permanent_e16_exclusion", pa.bool_()),
        ("formal_split_authority", pa.bool_()),
    ]
)

DUPLICATE_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("source_id", pa.string()),
        ("duplicate_component_id", pa.string()),
        ("duplicate_component_kind", pa.string()),
        ("member_count", pa.int64()),
        ("canonical_record_id", pa.string()),
        ("is_canonical", pa.bool_()),
    ]
)

SOURCE_REASON_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("promotion_status", pa.string()),
        ("reason_code", pa.string()),
        ("record_count", pa.int64()),
    ]
)

SOURCE_RECONCILIATION_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("input_records", pa.int64()),
        ("eligible_for_candidate_model_view", pa.int64()),
        ("hard_excluded", pa.int64()),
        ("unresolved_quarantine", pa.int64()),
        ("promoted_records", pa.int64()),
        ("covariate_join_rows", pa.int64()),
        ("covariate_matched_records", pa.int64()),
        ("covariate_missing_records", pa.int64()),
        ("candidate_model_view_rows", pa.int64()),
    ]
)

LEAKAGE_COMPONENT_SCHEMA = pa.schema(
    [
        ("component_id", pa.string()),
        ("source_count", pa.int64()),
        ("source_ids", pa.list_(pa.string())),
        ("formal_split_authority", pa.bool_()),
        ("cross_formal_partition_allowed", pa.bool_()),
    ]
)

COVARIATE_JOIN_BASE_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("source_id", pa.string()),
        ("covariate_join_status", pa.string()),
        ("covariate_missing_reason", pa.string()),
    ]
)

COVARIATE_COVERAGE_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("promoted_records", pa.int64()),
        ("matched_records", pa.int64()),
        ("missing_records", pa.int64()),
        ("coverage_fraction", pa.float64()),
        ("missing_reason", pa.string()),
    ]
)

MODEL_VIEW_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("source_id", pa.string()),
        ("source_version", pa.string()),
        ("source_relative_path", pa.string()),
        ("source_sha256", pa.string()),
        ("source_locator", pa.string()),
        ("datetime", pa.string()),
        ("latitude", pa.float64()),
        ("longitude", pa.float64()),
        ("depth_m", pa.float64()),
        ("observed_target_cells", pa.int64()),
        ("positive_observed_cells_source_support", pa.int64()),
        ("positive_target_cells", pa.int64()),
        ("positive_target_gate_status", pa.string()),
        ("candidate_leakage_component_id", pa.string()),
        ("duplicate_component_id", pa.string()),
        ("permanent_e16_exclusion", pa.bool_()),
        ("covariate_join_status", pa.string()),
        ("target_values_materialized", pa.bool_()),
        ("formal_split_authority", pa.bool_()),
    ]
)


def _write_parquet(path: Path, rows: Sequence[Mapping[str, Any]], schema: pa.Schema) -> None:
    table = pa.Table.from_pylist(list(rows), schema=schema)
    pq.write_table(table, path, compression="zstd", write_statistics=True)


class _ParquetBatchWriter:
    def __init__(self, path: Path, schema: pa.Schema, batch_size: int) -> None:
        self.path = path
        self.schema = schema
        self.batch_size = batch_size
        self.rows: list[dict[str, Any]] = []
        self.writer = pq.ParquetWriter(path, schema, compression="zstd")
        self.row_count = 0

    def append(self, row: Mapping[str, Any]) -> None:
        self.rows.append(dict(row))
        if len(self.rows) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        table = pa.Table.from_pylist(self.rows, schema=self.schema)
        self.writer.write_table(table)
        self.row_count += len(self.rows)
        self.rows.clear()

    def close(self) -> None:
        self.flush()
        self.writer.close()


def _load_config(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise PromotionError("promotion config schema is invalid")
    base_name = payload.get("base_config")
    if base_name is None:
        return payload
    relative = Path(str(base_name))
    if relative.name != str(base_name) or relative.is_absolute():
        raise PromotionError("promotion base config path is unsafe")
    base_path = path.parent / relative
    expected_sha256 = str(payload.get("base_config_sha256") or "")
    if not base_path.is_file() or sha256_path(base_path) != expected_sha256:
        raise PromotionError("promotion base config hash mismatch")
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if (
        not isinstance(base, Mapping)
        or base.get("schema_version") != 1
        or base.get("base_config") is not None
    ):
        raise PromotionError("promotion base config schema is invalid")
    overrides = payload.get("overrides")
    if not isinstance(overrides, Mapping):
        raise PromotionError("promotion successor overrides are absent")

    def merge(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
        merged = dict(left)
        for key, value in right.items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
                merged[key] = merge(merged[key], value)
            else:
                merged[key] = value
        return merged

    merged = merge(base, overrides)
    merged["_base_config_sha256"] = expected_sha256
    return merged


def _verify_manifest_and_artifacts(
    local_root: Path, authority: Mapping[str, Any]
) -> tuple[Path, Mapping[str, Any]]:
    root = local_root / str(authority["relative_dir"])
    manifest_path = root / str(authority["manifest"])
    if not root.is_dir() or not manifest_path.is_file():
        raise PromotionError(f"authority is missing: {authority['id']}")
    if sha256_path(manifest_path) != str(authority["manifest_sha256"]):
        raise PromotionError(f"authority manifest hash mismatch: {authority['id']}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise PromotionError("authority artifact manifest is missing")
    for name in authority["required_artifacts"]:
        record = artifacts.get(name)
        if not isinstance(record, Mapping):
            raise PromotionError(f"required artifact is absent: {name}")
        relative = str(record.get("path", ""))
        if not relative or Path(relative).name != relative:
            raise PromotionError("authority artifact path is unsafe")
        artifact = root / relative
        expected_bytes = record.get("bytes")
        if (
            not artifact.is_file()
            or (
                expected_bytes is not None
                and artifact.stat().st_size != int(expected_bytes)
            )
            or sha256_path(artifact) != str(record["sha256"])
        ):
            raise PromotionError(f"authority artifact verification failed: {name}")
    return root, manifest


def _iter_unified(root: Path) -> Iterator[dict[str, Any]]:
    columns = [
        "observation_id_sha256",
        "source_id",
        "source_version",
        "source_relative_path",
        "source_sha256",
        "archive_member",
        "source_locator",
        "datetime_utc",
        "latitude",
        "longitude",
        "depth_m",
        "target_grid_cell_count",
        "positive_cell_count",
        "qc_disposition",
        "qc_reasons_json",
    ]
    parquet = pq.ParquetFile(root / "observations.parquet")
    for batch in parquet.iter_batches(columns=columns, batch_size=65536):
        values = batch.to_pydict()
        for index in range(batch.num_rows):
            archive_member = str(values["archive_member"][index] or "")
            locator = str(values["source_locator"][index] or "")
            if archive_member:
                locator = f"{archive_member}|{locator}"
            reason_codes = tuple(json.loads(values["qc_reasons_json"][index]))
            target_gate_failed = (
                "target_range_has_no_positive_observed_cell" in reason_codes
            )
            yield {
                "record_id": str(values["observation_id_sha256"][index]),
                "source_id": str(values["source_id"][index]),
                "source_version": str(values["source_version"][index]),
                "lineage_authority": "bco_nomad_seabass_sample_audit",
                "source_relative_path": str(values["source_relative_path"][index]),
                "source_sha256": str(values["source_sha256"][index]),
                "source_locator": locator,
                "datetime": str(values["datetime_utc"][index] or ""),
                "latitude": values["latitude"][index],
                "longitude": values["longitude"][index],
                "depth_m": values["depth_m"][index],
                "observed_target_cells": int(values["target_grid_cell_count"][index]),
                "positive_observed_cells_source_support": int(
                    values["positive_cell_count"][index]
                ),
                "positive_target_cells": 0 if target_gate_failed else None,
                "positive_target_gate_status": (
                    "failed_frozen_no_positive_target_reason"
                    if target_gate_failed
                    else "passed_frozen_target_reason_gate_exact_count_unavailable"
                ),
                "frozen_disposition": str(values["qc_disposition"][index]),
                "reason_codes": reason_codes,
                "input_candidate_component": "",
                "exact_cluster_id": "",
                "raw_line_keys": (),
                "excel_row": None,
            }


def _iter_jsonl(path: Path) -> Iterator[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PromotionError(f"invalid JSONL at {path.name}:{line_number}") from exc
            if not isinstance(row, Mapping):
                raise PromotionError("JSONL row is not an object")
            yield row


def _iter_pangaea(root: Path) -> Iterator[dict[str, Any]]:
    for row in _iter_jsonl(root / "pangaea_spectrum_lineage.jsonl"):
        raw_line_keys = tuple(
            f"{row['source_id']}|{row['raw_relative_path']}|{line_number}"
            for line_number in row["raw_line_numbers"]
        )
        yield {
            "record_id": str(row["spectrum_id_sha256"]),
            "source_id": str(row["source_id"]),
            "source_version": str(row["local_source_version"]),
            "lineage_authority": "pangaea_sample_lineage_audit",
            "source_relative_path": str(row["raw_relative_path"]),
            "source_sha256": str(row["raw_file_sha256"]),
            "source_locator": str(row["raw_line_set_sha256"]),
            "datetime": str(row.get("datetime") or ""),
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "depth_m": row.get("depth_m"),
            "observed_target_cells": int(row["observed_finite_grid_cells"]),
            "positive_observed_cells_source_support": int(
                row["observed_positive_grid_cells"]
            ),
            "positive_target_cells": int(row["observed_positive_grid_cells"]),
            "positive_target_gate_status": "verified_from_frozen_target_grid_count",
            "frozen_disposition": str(row["qc_disposition"]),
            "reason_codes": tuple(row["reason_codes"]),
            "input_candidate_component": str(row["candidate_split_component_id"]),
            "exact_cluster_id": str(row.get("exact_spectrum_duplicate_cluster_id") or ""),
            "raw_line_keys": raw_line_keys,
            "excel_row": None,
        }


def _iter_clivar(root: Path) -> Iterator[dict[str, Any]]:
    for row in _iter_jsonl(root / "clivar_spectrum_lineage.jsonl"):
        yield {
            "record_id": str(row["observation_id_sha256"]),
            "source_id": str(row["source_id"]),
            "source_version": str(row["source_version"]),
            "lineage_authority": "clivar_private_sample_lineage_audit",
            "source_relative_path": str(row["raw_workbook_relative_path"]),
            "source_sha256": str(row["raw_workbook_sha256"]),
            "source_locator": str(row["raw_locator"]),
            "datetime": str(row.get("datetime") or ""),
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "depth_m": row.get("depth_m"),
            "observed_target_cells": int(row["candidate_finite_cells"]),
            "positive_observed_cells_source_support": int(
                row["candidate_positive_cells"]
            ),
            "positive_target_cells": int(row["candidate_positive_cells"]),
            "positive_target_gate_status": "verified_from_frozen_target_grid_count",
            "frozen_disposition": str(row["qc_disposition"]),
            "reason_codes": tuple(row["reason_codes"]),
            "input_candidate_component": str(row["candidate_leakage_component_id"]),
            "exact_cluster_id": "",
            "raw_line_keys": (),
            "excel_row": int(row["excel_row"]),
        }


def _iter_all_records(authority_roots: Mapping[str, Path]) -> Iterator[dict[str, Any]]:
    yield from _iter_unified(authority_roots["unified"])
    yield from _iter_pangaea(authority_roots["pangaea"])
    yield from _iter_clivar(authority_roots["clivar"])


def _read_source_components(path: Path) -> list[set[str]]:
    components: list[set[str]] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if str(row.get("formal_split_authority", "")).casefold() != "false":
                raise PromotionError("candidate component claims formal split authority")
            cross_allowed = str(
                row.get("cross_formal_partition_allowed", "false")
            ).casefold()
            if cross_allowed != "false":
                raise PromotionError("candidate component permits cross-partition leakage")
            members = json.loads(row["members"])
            components.append(set(map(str, members)))
    return components


def _clivar_overlap_source_edges(root: Path) -> tuple[list[set[str]], set[int]]:
    """Consume candidate-only overlap evidence as leakage edges, never duplicates."""
    components = _read_source_components(root / "clivar_overlap_candidate_component.csv")
    component_scope = set().union(*components)
    edges: list[set[str]] = list(components)
    seen_candidates: set[str] = set()
    pending_left_excel_rows: set[int] = set()
    for row in _iter_jsonl(root / "clivar_seabass_suffix_candidates.jsonl"):
        candidate_id = str(row.get("candidate_id_sha256") or "")
        if not candidate_id or candidate_id in seen_candidates:
            raise PromotionError("CLIVAR overlap candidate id is missing or duplicated")
        seen_candidates.add(candidate_id)
        if (
            row.get("automatic_duplicate_exclusion") is not False
            or row.get("candidate_review_only") is not True
            or row.get("formal_split_authority") is not False
        ):
            raise PromotionError("CLIVAR overlap candidate-only contract changed")
        pair = {str(row["left_source_id"]), str(row["right_source_id"])}
        if not pair <= component_scope:
            raise PromotionError("CLIVAR overlap pair is outside its source component")
        edges.append(pair)
        pending_left_excel_rows.add(int(row["left_excel_row"]))
    if not seen_candidates:
        raise PromotionError("CLIVAR overlap candidate authority is empty")
    return edges, pending_left_excel_rows


def require_overlap_rows_mapped(
    pending_excel_rows: set[int], excel_to_record: Mapping[int, str]
) -> None:
    """Reject overlap candidates that do not map to the frozen CLIVAR lineage."""
    unmapped = sorted(pending_excel_rows - set(excel_to_record))
    if unmapped:
        preview = unmapped[:10]
        raise PromotionError(
            "CLIVAR overlap candidate rows are absent from frozen lineage: "
            f"{preview}"
        )


def merge_source_components(
    member_sets: Iterable[set[str]], *, expected_sources: set[str]
) -> list[list[str]]:
    """Return transitive source components, rejecting incomplete or foreign scope."""
    parents = {source_id: source_id for source_id in expected_sources}

    def find(source_id: str) -> str:
        parent = parents[source_id]
        while parent != parents[parent]:
            parent = parents[parent]
        while source_id != parent:
            next_source = parents[source_id]
            parents[source_id] = parent
            source_id = next_source
        return parent

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[max(left_root, right_root)] = min(left_root, right_root)

    observed: set[str] = set()
    for members in member_sets:
        foreign = set(members) - expected_sources
        if foreign:
            raise PromotionError(f"source leakage component has unknown sources: {sorted(foreign)}")
        ordered = sorted(members)
        if not ordered:
            continue
        observed.update(ordered)
        for member in ordered[1:]:
            union(ordered[0], member)
    if observed != expected_sources:
        missing = sorted(expected_sources - observed)
        raise PromotionError(f"source leakage coverage mismatch; missing={missing}")
    groups: defaultdict[str, list[str]] = defaultdict(list)
    for source_id in sorted(expected_sources):
        groups[find(source_id)].append(source_id)
    return sorted(groups.values())


def _normalized_source_components(
    *,
    authority_roots: Mapping[str, Path],
    pangaea_component_sources: Mapping[str, set[str]],
    clivar_overlap_source_edges: Sequence[set[str]],
    duplicate_components: Sequence[tuple[str, Sequence[str]]],
    record_sources: Mapping[str, str],
    expected_sources: set[str],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    member_sets = _read_source_components(
        authority_roots["unified"] / "candidate_leakage_components.csv"
    )
    member_sets.extend(
        _read_source_components(
            authority_roots["clivar"] / "clivar_candidate_leakage_components.csv"
        )
    )
    member_sets.extend(set(edge) for edge in clivar_overlap_source_edges)
    member_sets.extend(set(sources) for sources in pangaea_component_sources.values())
    for _, record_ids in duplicate_components:
        try:
            duplicate_sources = {record_sources[str(record_id)] for record_id in record_ids}
        except KeyError as exc:
            raise PromotionError("duplicate component contains an unknown record") from exc
        if len(duplicate_sources) > 1:
            member_sets.append(duplicate_sources)
    merged_components = merge_source_components(
        member_sets, expected_sources=expected_sources
    )
    by_source: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for members in merged_components:
        component_id = json_sha(
            {"schema": "v2_candidate_source_leakage_component_v2", "members": members}
        )
        rows.append(
            {
                "component_id": component_id,
                "source_count": len(members),
                "source_ids": members,
                "formal_split_authority": False,
                "cross_formal_partition_allowed": False,
            }
        )
        for source_id in members:
            by_source[source_id] = component_id
    return by_source, rows


def _unified_duplicate_components(root: Path) -> Iterator[tuple[str, Sequence[str]]]:
    table = pq.read_table(
        root / "duplicate_clusters.parquet",
        columns=["kind", "members"],
        filters=[("kind", "in", ["exact_sample", "exact_spectrum"])],
    )
    for row in table.to_pylist():
        if row["kind"] in {"exact_sample", "exact_spectrum"}:
            yield str(row["kind"]), list(map(str, row["members"]))
    near = pq.read_table(root / "near_duplicate_components.parquet", columns=["members"])
    for row in near.to_pylist():
        yield "near_duplicate", list(map(str, row["members"]))


def _clivar_duplicate_components(
    root: Path, excel_to_record: Mapping[int, str]
) -> Iterator[tuple[str, Sequence[str]]]:
    for name, kind in (
        ("clivar_exact_duplicate_clusters.csv", "exact_spectrum"),
        ("clivar_near_duplicate_clusters.csv", "near_duplicate"),
    ):
        with (root / name).open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                excel_rows = list(map(int, json.loads(row["member_excel_rows"])))
                try:
                    members = [excel_to_record[number] for number in excel_rows]
                except KeyError as exc:
                    raise PromotionError("CLIVAR duplicate row is outside lineage") from exc
                yield kind, members


def _pangaea_raw_record_clusters(root: Path) -> dict[str, str]:
    by_line: dict[str, str] = {}
    for row in _iter_jsonl(root / "pangaea_raw_record_lineage.jsonl"):
        cluster_id = str(row.get("exact_raw_record_duplicate_cluster_id") or "")
        if not cluster_id:
            continue
        line_key = (
            f"{row['source_id']}|{row['raw_relative_path']}|{row['raw_line_number']}"
        )
        if line_key in by_line:
            raise PromotionError("PANGAEA raw-record lineage key is duplicated")
        by_line[line_key] = cluster_id
    return by_line


def _source_policy(config: Mapping[str, Any]) -> tuple[dict[str, Mapping[str, Any]], set[str]]:
    by_source: dict[str, Mapping[str, Any]] = {}
    for group in config["source_policy_groups"]:
        for source_id in group["source_ids"]:
            if source_id in by_source:
                raise PromotionError("source policy is duplicated")
            by_source[str(source_id)] = group
    return by_source, set(by_source)


def _portable_git_head(repo_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _artifact(
    path: Path, *, row_count: int, grain: str, schema: pa.Schema
) -> dict[str, Any]:
    return build_artifact_record(
        path=path,
        row_count=row_count,
        grain=grain,
        schema_fields=schema.names,
        storage_class="ignored_local_authority",
        retention_rule="retain_non_destructively_until_explicit_reviewed_supersession",
    )


def run_candidate_promotion(
    *,
    config_path: Path,
    repo_root: Path,
    local_root: Path,
    audit_output: Path,
    model_view_output: Path,
    covariate_authority: Path | Sequence[Path] | None = None,
    closure_authority: Path | Sequence[Path] | None = None,
) -> Mapping[str, Any]:
    """Execute the frozen-lineage promotion batch without opening raw targets."""

    config = _load_config(config_path)
    execution = config["execution"]
    forbidden_execution_flags = (
        "raw_target_parent_reads_allowed",
        "formal_split_creation_allowed",
        "training_allowed",
        "e16_evaluator_allowed",
        "e23_calibration_allowed",
    )
    if any(bool(execution[name]) for name in forbidden_execution_flags):
        raise PromotionError("promotion execution boundary was widened")
    duplicate_policy = config["duplicate_policy"]
    if (
        set(duplicate_policy["exact_kinds"])
        != {"exact_raw_record", "exact_sample", "exact_spectrum"}
        or duplicate_policy["near_components"] is not True
    ):
        raise PromotionError("duplicate policy no longer consumes exact and near authority")
    if config["covariate_policy"]["authority_required_when_promoted"] is not True:
        raise PromotionError("covariate authority gate was weakened")
    closure_policy = config.get("closure_policy")
    closure_policies_value = config.get("closure_policies")
    if closure_policy is not None and closure_policies_value is not None:
        raise PromotionError("single and chained closure policies cannot coexist")
    if closure_policies_value is not None:
        if not isinstance(closure_policies_value, Sequence) or isinstance(
            closure_policies_value, (str, bytes)
        ):
            raise PromotionError("closure policy chain is invalid")
        closure_policies = list(closure_policies_value)
    elif closure_policy is not None:
        closure_policies = [closure_policy]
    else:
        closure_policies = []

    def normalize_authority_paths(
        value: Path | Sequence[Path] | None,
    ) -> list[Path]:
        if value is None:
            return []
        if isinstance(value, Path):
            return [value]
        return [Path(path) for path in value]

    closure_authorities = normalize_authority_paths(closure_authority)
    covariate_authorities = normalize_authority_paths(covariate_authority)
    if not closure_policies and closure_authorities:
        raise PromotionError("closure authority supplied without configured closure policy")
    if len(closure_authorities) != len(closure_policies):
        raise PromotionError("closure authority chain length does not match config")
    if closure_policies and len(covariate_authorities) != len(closure_policies):
        raise PromotionError("closure and covariate authority chains must be paired")
    closures_by_record: dict[str, set[str]] = {}
    closure_source_by_record: dict[str, str] = {}
    closure_manifests: list[Mapping[str, Any]] = []
    closure_bundle_ids: list[str] = []
    closure_covariate_record_sets: list[tuple[str, int]] = []
    expected_covariate_manifest_sha256s: list[str] = []
    for index, (policy, authority_path) in enumerate(
        zip(closure_policies, closure_authorities, strict=True)
    ):
        if not isinstance(policy, Mapping) or policy.get("authority_required") is not True:
            raise PromotionError("closure authority gate was weakened")
        expected_covariate_sha = str(
            policy.get("covariate_manifest_sha256")
            or config["covariate_policy"].get("authority_manifest_sha256")
            or ""
        )
        if not expected_covariate_sha:
            raise PromotionError("closure policy lacks a paired covariate manifest hash")
        if index:
            _verify_closure_chain_successor(
                local_root=local_root,
                previous_policy=closure_policies[index - 1],
                next_policy=policy,
                expected_closure_prefix=[
                    str(item["authority_manifest_sha256"])
                    for item in closure_policies[:index]
                ],
                expected_covariate_prefix=[
                    str(item["covariate_manifest_sha256"])
                    for item in closure_policies[:index]
                ],
            )
        (
            loaded_closures,
            loaded_sources,
            loaded_manifest,
            loaded_bundle_id,
            covariate_record_set_sha256,
            covariate_record_count,
        ) = _load_closure_authority(
            authority_path,
            expected_manifest_sha256=str(policy["authority_manifest_sha256"]),
            expected_parent_promotion_manifest_sha256=str(
                policy["parent_promotion_manifest_sha256"]
            ),
            expected_covariate_manifest_sha256=expected_covariate_sha,
            allowed_sources=set(map(str, policy["allowed_source_ids"])),
            allowed_reason_codes=set(
                map(str, policy["allowed_reason_codes"])
            ),
        )
        for record_id, reasons in loaded_closures.items():
            overlap = closures_by_record.get(record_id, set()) & reasons
            if overlap:
                raise PromotionError("closure authority chain repeats a record/reason pair")
            previous_source = closure_source_by_record.setdefault(
                record_id, loaded_sources[record_id]
            )
            if previous_source != loaded_sources[record_id]:
                raise PromotionError("closure authority chain conflicts on record source")
            closures_by_record.setdefault(record_id, set()).update(reasons)
        closure_manifests.append(loaded_manifest)
        closure_bundle_ids.append(loaded_bundle_id)
        closure_covariate_record_sets.append(
            (covariate_record_set_sha256, covariate_record_count)
        )
        expected_covariate_manifest_sha256s.append(expected_covariate_sha)
    audit_output = validate_repo_external_subroot(
        repo_root=repo_root,
        local_root=local_root,
        path=audit_output,
        allowed_relative_root=Path("v2/audits"),
    )
    model_view_output = validate_repo_external_subroot(
        repo_root=repo_root,
        local_root=local_root,
        path=model_view_output,
        allowed_relative_root=Path("v2/model_views"),
    )
    if audit_output.exists() or model_view_output.exists():
        raise PromotionError("refusing to overwrite promotion or model-view output")

    authority_roots: dict[str, Path] = {}
    parent_manifests: list[dict[str, str]] = []
    for authority in config["authorities"]:
        root, _manifest = _verify_manifest_and_artifacts(local_root, authority)
        authority_roots[str(authority["id"])] = root
        parent_manifests.append(
            {
                "id": str(authority["id"]),
                "manifest": str(authority["manifest"]),
                "sha256": str(authority["manifest_sha256"]),
            }
        )
    cache_binding = config["cache_binding"]
    cache_manifest = local_root / str(cache_binding["relative_path"])
    if (
        not cache_manifest.is_file()
        or sha256_path(cache_manifest) != str(cache_binding["sha256"])
    ):
        raise PromotionError("frozen unified content-cache binding failed")

    by_source_policy, expected_sources = _source_policy(config)
    unresolved_reasons = set(map(str, config["reason_policy"]["unresolved_quarantine"]))
    hard_reasons = set(map(str, config["reason_policy"]["hard_excluded"]))
    nonblocking_reasons = set(map(str, config["reason_policy"]["closed_nonblocking"]))

    decisions: dict[str, PromotionDecision] = {}
    record_sources: dict[str, str] = {}
    pangaea_exact: dict[str, list[str]] = defaultdict(list)
    pangaea_raw_exact: dict[str, set[str]] = defaultdict(set)
    pangaea_component_sources: dict[str, set[str]] = defaultdict(set)
    clivar_excel_to_record: dict[int, str] = {}
    observed_source_counts: Counter[str] = Counter()
    applied_closure_pairs: set[tuple[str, str]] = set()
    input_count = 0
    raw_record_cluster_by_line = _pangaea_raw_record_clusters(
        authority_roots["pangaea"]
    )
    clivar_overlap_edges, clivar_overlap_pending_excel_rows = (
        _clivar_overlap_source_edges(authority_roots["clivar_overlap"])
    )
    for row in _iter_all_records(authority_roots):
        record_id = str(row["record_id"])
        source_id = str(row["source_id"])
        if record_id in decisions:
            raise PromotionError("record id collides across frozen authorities")
        policy = by_source_policy.get(source_id)
        if policy is None:
            raise PromotionError(f"source has no explicit promotion policy: {source_id}")
        policy_reason_codes = set(source_policy_reason_codes(policy))
        if (
            source_id == "clivar_doc_20220722"
            and row["excel_row"] is not None
            and int(row["excel_row"]) in clivar_overlap_pending_excel_rows
        ):
            policy_reason_codes.add("cross_source_overlap_resolution_pending")
        frozen_reason_codes = set(map(str, row["reason_codes"]))
        closed_reason_codes = closures_by_record.get(record_id, set())
        if closed_reason_codes and closure_source_by_record[record_id] != source_id:
            raise PromotionError("blocker closure record/source binding failed")
        observed_reasons = frozen_reason_codes | policy_reason_codes
        if not closed_reason_codes <= observed_reasons:
            raise PromotionError("closure authority references an absent record blocker")
        applied_closure_pairs.update(
            (record_id, reason) for reason in closed_reason_codes
        )
        decision = classify_candidate(
            CandidateRecord(
                record_id=record_id,
                source_id=source_id,
                frozen_disposition=str(row["frozen_disposition"]),
                positive_target_cells=(
                    None
                    if row["positive_target_cells"] is None
                    else int(row["positive_target_cells"])
                ),
                reason_codes=tuple(sorted(frozen_reason_codes - closed_reason_codes)),
            ),
            unresolved_reason_codes=unresolved_reasons,
            hard_exclusion_reason_codes=hard_reasons,
            source_reason_codes=tuple(
                sorted(policy_reason_codes - closed_reason_codes)
            ),
            nonblocking_reason_codes=nonblocking_reasons,
        )
        decisions[record_id] = decision
        record_sources[record_id] = source_id
        observed_source_counts[source_id] += 1
        input_count += 1
        exact_cluster = str(row["exact_cluster_id"])
        if exact_cluster:
            pangaea_exact[exact_cluster].append(record_id)
        for raw_line_key in row["raw_line_keys"]:
            raw_cluster = raw_record_cluster_by_line.get(str(raw_line_key))
            if raw_cluster:
                pangaea_raw_exact[raw_cluster].add(record_id)
        component = str(row["input_candidate_component"])
        if component and row["lineage_authority"] == "pangaea_sample_lineage_audit":
            pangaea_component_sources[component].add(source_id)
        excel_row = row["excel_row"]
        if excel_row is not None:
            if int(excel_row) in clivar_excel_to_record:
                raise PromotionError("CLIVAR Excel row is duplicated")
            clivar_excel_to_record[int(excel_row)] = record_id

    expected_closure_pairs = {
        (record_id, reason)
        for record_id, reasons in closures_by_record.items()
        for reason in reasons
    }
    if applied_closure_pairs != expected_closure_pairs:
        raise PromotionError("blocker closure authority did not apply exactly once")

    if input_count != int(config["expected"]["candidate_records"]):
        raise PromotionError("global frozen candidate count drifted")
    require_overlap_rows_mapped(
        clivar_overlap_pending_excel_rows, clivar_excel_to_record
    )
    if set(observed_source_counts) != expected_sources:
        raise PromotionError("source policy scope and frozen sources differ")
    expected_by_authority = config["expected"]["authority_records"]
    for authority_name, expected_count in expected_by_authority.items():
        actual = sum(
            count
            for source, count in observed_source_counts.items()
            if by_source_policy[source]["authority"] == authority_name
        )
        if actual != int(expected_count):
            raise PromotionError(f"authority record count drifted: {authority_name}")

    duplicate_components: list[tuple[str, Sequence[str]]] = list(
        _unified_duplicate_components(authority_roots["unified"])
    )
    duplicate_components.extend(
        ("exact_spectrum", members)
        for members in pangaea_exact.values()
        if len(members) > 1
    )
    duplicate_components.extend(
        ("exact_raw_record", sorted(members))
        for members in pangaea_raw_exact.values()
        if len(members) > 1
    )
    duplicate_components.extend(
        _clivar_duplicate_components(
            authority_roots["clivar"], clivar_excel_to_record
        )
    )
    source_components, leakage_rows = _normalized_source_components(
        authority_roots=authority_roots,
        pangaea_component_sources=pangaea_component_sources,
        clivar_overlap_source_edges=clivar_overlap_edges,
        duplicate_components=duplicate_components,
        record_sources=record_sources,
        expected_sources=expected_sources,
    )
    required_same_component = set(
        map(str, config["leakage_policy"]["required_same_component"])
    )
    if not required_same_component <= expected_sources:
        raise PromotionError("required leakage family contains an unknown source")
    if len({source_components[source] for source in required_same_component}) != 1:
        raise PromotionError("required 927300 overlap family is not leakage-closed")
    source_priority = {
        source_id: index
        for index, source_id in enumerate(config["duplicate_policy"]["source_priority"])
    }
    if set(source_priority) != expected_sources:
        raise PromotionError("duplicate source priority must enumerate every source")
    canonical = canonicalize_duplicate_components(
        record_status={record_id: decision.status for record_id, decision in decisions.items()},
        record_source=record_sources,
        components=duplicate_components,
        source_priority=source_priority,
    )

    audit_staging = Path(
        tempfile.mkdtemp(prefix=f".{audit_output.name}.staging-", dir=audit_output.parent)
    )
    view_staging = Path(
        tempfile.mkdtemp(
            prefix=f".{model_view_output.name}.staging-", dir=model_view_output.parent
        )
    )
    try:
        promotion_path = audit_staging / "promotion_records.parquet"
        duplicate_path = audit_staging / "duplicate_canonical_representatives.parquet"
        promotion_writer = _ParquetBatchWriter(
            promotion_path, PROMOTION_SCHEMA, int(config["execution"]["batch_size"])
        )
        duplicate_writer = _ParquetBatchWriter(
            duplicate_path, DUPLICATE_SCHEMA, int(config["execution"]["batch_size"])
        )
        source_status_counts: dict[str, Counter[str]] = defaultdict(Counter)
        source_reason_counts: Counter[tuple[str, str, str]] = Counter()
        promoted_metadata: dict[str, dict[str, Any]] = {}
        for row in _iter_all_records(authority_roots):
            record_id = str(row["record_id"])
            source_id = str(row["source_id"])
            base = decisions[record_id]
            assignment = canonical[record_id]
            final_status = base.status
            reason_codes = set(base.reason_codes)
            hard_codes = set(base.hard_exclusion_reason_codes)
            unresolved_codes = set(base.unresolved_reason_codes)
            if final_status == ELIGIBLE and not assignment.is_canonical:
                final_status = HARD_EXCLUDED
                reason_codes.add("duplicate_noncanonical_representative_excluded")
                hard_codes.add("duplicate_noncanonical_representative_excluded")
            promoted = final_status == ELIGIBLE and assignment.is_canonical
            policy = by_source_policy[source_id]
            permanent_e16 = bool(policy["permanent_e16_exclusion"])
            if source_id == "bco_dmo_927300" and not permanent_e16:
                raise PromotionError("BCO-DMO 927300 permanent E16 exclusion changed")
            output = {
                "record_id": record_id,
                "source_id": source_id,
                "source_version": str(row["source_version"]),
                "lineage_authority": str(row["lineage_authority"]),
                "source_relative_path": str(row["source_relative_path"]),
                "source_sha256": str(row["source_sha256"]),
                "source_locator": str(row["source_locator"]),
                "datetime": str(row["datetime"]),
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "depth_m": row["depth_m"],
                "observed_target_cells": int(row["observed_target_cells"]),
                "positive_observed_cells_source_support": int(
                    row["positive_observed_cells_source_support"]
                ),
                "positive_target_cells": (
                    None
                    if row["positive_target_cells"] is None
                    else int(row["positive_target_cells"])
                ),
                "positive_target_gate_status": str(
                    row["positive_target_gate_status"]
                ),
                "frozen_disposition": str(row["frozen_disposition"]),
                "promotion_status": final_status,
                "reason_codes": sorted(reason_codes),
                "unresolved_reason_codes": sorted(unresolved_codes),
                "hard_exclusion_reason_codes": sorted(hard_codes),
                "closed_reason_codes": sorted(
                    closures_by_record.get(record_id, set())
                ),
                "permission_status": str(policy["permission_status"]),
                "candidate_leakage_component_id": source_components[source_id],
                "duplicate_component_id": assignment.component_id,
                "duplicate_component_kind": assignment.component_kind,
                "duplicate_component_member_count": assignment.member_count,
                "canonical_record_id": assignment.canonical_record_id,
                "is_canonical": assignment.is_canonical,
                "promoted": promoted,
                "permanent_e16_exclusion": permanent_e16,
                "formal_split_authority": False,
            }
            promotion_writer.append(output)
            duplicate_writer.append(
                {
                    "record_id": record_id,
                    "source_id": source_id,
                    "duplicate_component_id": assignment.component_id,
                    "duplicate_component_kind": assignment.component_kind,
                    "member_count": assignment.member_count,
                    "canonical_record_id": assignment.canonical_record_id,
                    "is_canonical": assignment.is_canonical,
                }
            )
            source_status_counts[source_id]["input"] += 1
            source_status_counts[source_id][final_status] += 1
            if promoted:
                source_status_counts[source_id]["promoted"] += 1
                promoted_metadata[record_id] = {
                    name: output[name]
                    for name in MODEL_VIEW_SCHEMA.names
                    if name in output
                }
            for reason in sorted(reason_codes):
                source_reason_counts[(source_id, final_status, reason)] += 1
        promotion_writer.close()
        duplicate_writer.close()

        if promoted_metadata and not covariate_authorities:
            raise PromotionError("promoted records require a hash-bound covariate authority")
        if not expected_covariate_manifest_sha256s:
            single_covariate_sha = config["covariate_policy"].get(
                "authority_manifest_sha256"
            )
            if single_covariate_sha:
                expected_covariate_manifest_sha256s = [str(single_covariate_sha)]
        if promoted_metadata and not expected_covariate_manifest_sha256s:
            raise PromotionError(
                "promoted records require a config-pinned covariate manifest hash"
            )
        if covariate_authorities and len(covariate_authorities) != len(
            expected_covariate_manifest_sha256s
        ):
            raise PromotionError("covariate authority chain length does not match config")
        covariate_paths: list[Path] = []
        required_covariates: tuple[str, ...] = ()
        covariate_feature_fields: tuple[pa.Field, ...] = ()
        if covariate_authorities:
            for index, (authority_path, expected_sha) in enumerate(
                zip(
                    covariate_authorities,
                    expected_covariate_manifest_sha256s,
                    strict=True,
                )
            ):
                path, columns, fields = _prepare_covariate_authority(
                    authority_path,
                    forbidden_names=set(
                        config["covariate_policy"]["forbidden_columns"]
                    ),
                    forbidden_tokens=set(
                        config["covariate_policy"]["forbidden_tokens"]
                    ),
                    expected_manifest_sha256=expected_sha,
                    expected_parent_closure_manifest_sha256=(
                        str(closure_policies[index]["authority_manifest_sha256"])
                        if closure_policies
                        else None
                    ),
                    expected_publication_bundle_id=(
                        closure_bundle_ids[index] if closure_bundle_ids else None
                    ),
                    expected_record_set_sha256=(
                        closure_covariate_record_sets[index][0]
                        if closure_covariate_record_sets
                        else None
                    ),
                    expected_record_count=(
                        closure_covariate_record_sets[index][1]
                        if closure_covariate_record_sets
                        else None
                    ),
                )
                if index and (
                    columns != required_covariates
                    or fields != covariate_feature_fields
                ):
                    raise PromotionError(
                        "covariate authority chain feature schemas disagree"
                    )
                covariate_paths.append(path)
                required_covariates = columns
                covariate_feature_fields = fields

        reason_rows = [
            {
                "source_id": source_id,
                "promotion_status": status,
                "reason_code": reason,
                "record_count": count,
            }
            for (source_id, status, reason), count in sorted(source_reason_counts.items())
        ]
        reason_path = audit_staging / "source_reason_statistics.parquet"
        _write_parquet(reason_path, reason_rows, SOURCE_REASON_SCHEMA)
        quarantine_reason_rows = [
            row for row in reason_rows if row["promotion_status"] == UNRESOLVED
        ]
        quarantine_reason_path = audit_staging / "source_quarantine_reason_statistics.parquet"
        _write_parquet(
            quarantine_reason_path, quarantine_reason_rows, SOURCE_REASON_SCHEMA
        )

        leakage_path = audit_staging / "source_leakage_components.parquet"
        _write_parquet(leakage_path, leakage_rows, LEAKAGE_COMPONENT_SCHEMA)

        covariate_join_path = audit_staging / "covariate_join.parquet"
        coverage_path = audit_staging / "covariate_coverage_by_source.parquet"
        model_view_records_path = view_staging / "candidate_records.parquet"
        (
            coverage_rows,
            model_counts_by_source,
            covariate_schema,
            model_view_schema,
            covariate_join_row_count,
            model_view_row_count,
        ) = _stream_promoted_covariates(
            promoted_metadata=promoted_metadata,
            expected_sources=expected_sources,
            covariate_paths=covariate_paths,
            required_covariates=required_covariates,
            covariate_feature_fields=covariate_feature_fields,
            covariate_join_path=covariate_join_path,
            model_view_path=model_view_records_path,
            batch_size=int(config["execution"]["batch_size"]),
            expected_authority_record_sets=closure_covariate_record_sets,
        )
        coverage_by_source = {str(row["source_id"]): row for row in coverage_rows}
        _write_parquet(coverage_path, coverage_rows, COVARIATE_COVERAGE_SCHEMA)

        reconciliation_rows: list[dict[str, Any]] = []
        for source_id in sorted(expected_sources):
            counts = source_status_counts[source_id]
            coverage = coverage_by_source[source_id]
            model_count = model_counts_by_source[source_id]
            if (
                counts[ELIGIBLE] + counts[HARD_EXCLUDED] + counts[UNRESOLVED]
                != counts["input"]
                or int(coverage["promoted_records"]) != counts["promoted"]
                or int(coverage["matched_records"]) + int(coverage["missing_records"])
                != counts["promoted"]
                or model_count != int(coverage["matched_records"])
            ):
                raise PromotionError(f"source reconciliation failed: {source_id}")
            reconciliation_rows.append(
                {
                    "source_id": source_id,
                    "input_records": counts["input"],
                    ELIGIBLE: counts[ELIGIBLE],
                    HARD_EXCLUDED: counts[HARD_EXCLUDED],
                    UNRESOLVED: counts[UNRESOLVED],
                    "promoted_records": counts["promoted"],
                    "covariate_join_rows": int(coverage["promoted_records"]),
                    "covariate_matched_records": int(coverage["matched_records"]),
                    "covariate_missing_records": int(coverage["missing_records"]),
                    "candidate_model_view_rows": model_count,
                }
            )
        reconciliation_path = audit_staging / "source_reconciliation.parquet"
        _write_parquet(
            reconciliation_path, reconciliation_rows, SOURCE_RECONCILIATION_SCHEMA
        )

        totals = {
            "candidate_records": sum(row["input_records"] for row in reconciliation_rows),
            ELIGIBLE: sum(row[ELIGIBLE] for row in reconciliation_rows),
            HARD_EXCLUDED: sum(row[HARD_EXCLUDED] for row in reconciliation_rows),
            UNRESOLVED: sum(row[UNRESOLVED] for row in reconciliation_rows),
            "promoted_records": sum(row["promoted_records"] for row in reconciliation_rows),
            "covariate_join_rows": covariate_join_row_count,
            "covariate_matched_records": sum(
                row["covariate_matched_records"] for row in reconciliation_rows
            ),
            "covariate_missing_records": sum(
                row["covariate_missing_records"] for row in reconciliation_rows
            ),
            "candidate_model_view_rows": model_view_row_count,
            "closed_blocker_pairs": len(applied_closure_pairs),
        }
        if (
            totals[ELIGIBLE] + totals[HARD_EXCLUDED] + totals[UNRESOLVED]
            != totals["candidate_records"]
            or totals["promoted_records"] != totals["covariate_join_rows"]
            or totals["covariate_matched_records"]
            + totals["covariate_missing_records"]
            != totals["covariate_join_rows"]
            or totals["candidate_model_view_rows"]
            != totals["covariate_matched_records"]
        ):
            raise PromotionError("global promotion reconciliation failed")

        artifacts = {
            "promotion_records": _artifact(
                promotion_path,
                row_count=promotion_writer.row_count,
                grain="frozen_candidate_record_promotion_decision",
                schema=PROMOTION_SCHEMA,
            ),
            "duplicate_canonical_representatives": _artifact(
                duplicate_path,
                row_count=duplicate_writer.row_count,
                grain="candidate_record_duplicate_component_membership",
                schema=DUPLICATE_SCHEMA,
            ),
            "source_reason_statistics": _artifact(
                reason_path,
                row_count=len(reason_rows),
                grain="source_status_reason_count",
                schema=SOURCE_REASON_SCHEMA,
            ),
            "source_quarantine_reason_statistics": _artifact(
                quarantine_reason_path,
                row_count=len(quarantine_reason_rows),
                grain="source_quarantine_reason_count",
                schema=SOURCE_REASON_SCHEMA,
            ),
            "source_leakage_components": _artifact(
                leakage_path,
                row_count=len(leakage_rows),
                grain="source_leakage_component",
                schema=LEAKAGE_COMPONENT_SCHEMA,
            ),
            "covariate_join": _artifact(
                covariate_join_path,
                row_count=covariate_join_row_count,
                grain="promoted_record_covariate_join",
                schema=covariate_schema,
            ),
            "covariate_coverage_by_source": _artifact(
                coverage_path,
                row_count=len(coverage_rows),
                grain="source_covariate_join_coverage",
                schema=COVARIATE_COVERAGE_SCHEMA,
            ),
            "source_reconciliation": _artifact(
                reconciliation_path,
                row_count=len(reconciliation_rows),
                grain="source_parent_child_reconciliation",
                schema=SOURCE_RECONCILIATION_SCHEMA,
            ),
        }
        model_artifact = _artifact(
            model_view_records_path,
            row_count=model_view_row_count,
            grain="candidate_model_view_selection_record",
            schema=model_view_schema,
        )
        implementation_path = Path(__file__)
        cli_path = repo_root / str(config["code"]["cli"])
        publication_bundle_id = json_sha(
            {
                "schema": "v2_candidate_promotion_publication_bundle_v1",
                "artifact_id": str(config["artifact_id"]),
                "model_view_id": str(config["model_view_id"]),
                "config_sha256": sha256_path(config_path),
            }
        )
        try:
            replay_config = config_path.resolve().relative_to(
                repo_root.resolve()
            ).as_posix()
        except ValueError as exc:
            raise PromotionError("promotion config must remain inside the repository") from exc
        replay_command = (
            "${PYTHON_3_12} scripts/promote_v2_candidates.py "
            f"--config {replay_config} "
            "--local-root ${SPVA_AG_LOCAL_ROOT} "
            "--audit-output ${FRESH_V2_PROMOTION_OUTPUT_DIR} "
            "--model-view-output ${FRESH_V2_CANDIDATE_MODEL_VIEW_DIR}"
        )
        for index in range(len(covariate_authorities)):
            replay_command += (
                " --covariate-authority "
                f"${{HASH_BOUND_COVARIATE_AUTHORITY_DIR_{index + 1}}}"
            )
        for index in range(len(closure_authorities)):
            replay_command += (
                " --closure-authority "
                f"${{HASH_BOUND_BLOCKER_CLOSURE_AUTHORITY_DIR_{index + 1}}}"
            )
        manifest = {
            "schema_version": 1,
            "artifact_id": str(config["artifact_id"]),
            "status": (
                "completed_no_promoted_records_retraining_locked"
                if totals["promoted_records"] == 0
                else "completed_promotion_and_covariate_reconciliation"
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_head": _portable_git_head(repo_root),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "pyarrow": pa.__version__,
                "pyyaml": getattr(yaml, "__version__", "unavailable"),
            },
            "config_sha256": sha256_path(config_path),
            "base_config_sha256": config.get("_base_config_sha256"),
            "implementation_sha256": sha256_path(implementation_path),
            "cli_sha256": sha256_path(cli_path),
            "ordered_parent_manifests": parent_manifests,
            "cache_manifest_sha256": str(cache_binding["sha256"]),
            "closure_authority_manifest_sha256": (
                str(closure_policies[0]["authority_manifest_sha256"])
                if len(closure_policies) == 1
                else None
            ),
            "closure_authority_manifest_sha256s": [
                str(policy["authority_manifest_sha256"])
                for policy in closure_policies
            ],
            "covariate_authority_manifest_sha256": (
                expected_covariate_manifest_sha256s[0]
                if len(expected_covariate_manifest_sha256s) == 1
                else None
            ),
            "covariate_authority_manifest_sha256s": (
                expected_covariate_manifest_sha256s
            ),
            "replay_command": replay_command,
            "publication_transaction": {
                "bundle_id": publication_bundle_id,
                "commit_marker": PUBLICATION_COMMIT_MARKER,
                "commit_marker_required": True,
                "state_without_marker": "unpublished_incomplete_transaction",
            },
            "counts": totals,
            "artifacts": artifacts,
            "candidate_model_view": {
                "artifact": model_artifact,
                "target_values_materialized": False,
                "training_allowed": False,
                "formal_split_authority": False,
            },
            "checks": {
                "authority_hashes_verified": True,
                "blocker_closure_authority_verified": bool(closure_manifests),
                "blocker_closure_authority_chain_verified": (
                    len(closure_manifests) == len(closure_policies)
                ),
                "blocker_closures_applied_exactly_once": (
                    len(applied_closure_pairs)
                    == sum(len(reasons) for reasons in closures_by_record.values())
                ),
                "closure_covariate_publication_bundle_verified": (
                    not closure_policies
                    or len(closure_bundle_ids) == len(closure_policies)
                ),
                "source_reason_policy_complete": True,
                "source_terminal_states_reconciled": True,
                "duplicate_canonical_representatives_complete": True,
                "pangaea_near_duplicate_authority": (
                    "unavailable_retained_as_explicit_quarantine_reason"
                ),
                "source_leakage_components_cross_partition_allowed": False,
                "required_927300_overlap_family_same_component": True,
                "clivar_overlap_candidates_retained_as_candidate_only": True,
                "covariate_parent_child_reconciled": True,
                "raw_target_parents_opened": False,
                "raw_target_values_persisted": False,
                "formal_split_created": False,
                "training_run": False,
                "e16_evaluator_run": False,
                "e23_calibration_run": False,
                "bco_dmo_927300_permanent_e16_exclusion": True,
            },
            "review": {
                "generated_verdict": "pending_independent_readonly_review",
                "critical": None,
                "important": None,
            },
        }
        manifest_path = audit_staging / "candidate_promotion_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        view_manifest = {
            "schema_version": 1,
            "artifact_id": str(config["model_view_id"]),
            "status": (
                "empty_retraining_locked"
                if model_view_row_count == 0
                else "selection_only"
            ),
            "parent_promotion_manifest_sha256": sha256_path(manifest_path),
            "artifacts": {"candidate_records": model_artifact},
            "counts": {"candidate_records": model_view_row_count},
            "target_values_materialized": False,
            "raw_target_values_persisted": False,
            "formal_split_authority": False,
            "training_allowed": False,
            "e16_evaluator_run": False,
            "e23_calibration_run": False,
            "publication_transaction": {
                "bundle_id": publication_bundle_id,
                "commit_marker": (
                    "promotion_authority/" + PUBLICATION_COMMIT_MARKER
                ),
                "commit_marker_required": True,
                "state_without_marker": "unpublished_incomplete_transaction",
            },
        }
        view_manifest_path = view_staging / "candidate_model_view_manifest.json"
        view_manifest_path.write_text(
            json.dumps(view_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        atomic_publish_pair(
            audit_staging,
            audit_output,
            view_staging,
            model_view_output,
            commit_payload={
                "schema_version": 1,
                "status": "committed",
                "bundle_id": publication_bundle_id,
                "promotion_manifest_sha256": sha256_path(manifest_path),
                "candidate_model_view_manifest_sha256": sha256_path(
                    view_manifest_path
                ),
            },
        )
        return json.loads(
            (audit_output / "candidate_promotion_manifest.json").read_text(
                encoding="utf-8"
            )
        )
    except Exception:
        shutil.rmtree(audit_staging, ignore_errors=True)
        shutil.rmtree(view_staging, ignore_errors=True)
        raise


def _verify_closure_chain_successor(
    *,
    local_root: Path,
    previous_policy: Mapping[str, Any],
    next_policy: Mapping[str, Any],
    expected_closure_prefix: Sequence[str],
    expected_covariate_prefix: Sequence[str],
) -> None:
    """Prove that one delta's reviewed successor is the next delta's parent."""

    successor = previous_policy.get("successor_promotion")
    if not isinstance(successor, Mapping):
        raise PromotionError("intermediate closure policy lacks successor binding")
    relative_root = Path(str(successor.get("relative_dir") or ""))
    manifest_name = Path(str(successor.get("manifest") or ""))
    if (
        not relative_root.parts
        or relative_root.is_absolute()
        or ".." in relative_root.parts
        or manifest_name.name != str(manifest_name)
        or manifest_name.is_absolute()
    ):
        raise PromotionError("intermediate promotion successor path is unsafe")
    root = (local_root / relative_root).resolve()
    if not root.is_relative_to(local_root.resolve()):
        raise PromotionError("intermediate promotion successor escapes local root")
    manifest_path = root / manifest_name
    expected_sha256 = str(successor.get("manifest_sha256") or "")
    if (
        not manifest_path.is_file()
        or sha256_path(manifest_path) != expected_sha256
        or expected_sha256
        != str(next_policy.get("parent_promotion_manifest_sha256") or "")
    ):
        raise PromotionError("closure chain parent/successor hash binding failed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_closure_chain = successor.get(
        "expected_closure_authority_manifest_sha256s"
    )
    expected_covariate_chain = successor.get(
        "expected_covariate_authority_manifest_sha256s"
    )
    actual_expected_closures = list(map(str, expected_closure_prefix))
    actual_expected_covariates = list(map(str, expected_covariate_prefix))
    if (
        not actual_expected_closures
        or len(actual_expected_closures) != len(actual_expected_covariates)
        or actual_expected_closures[-1]
        != str(previous_policy["authority_manifest_sha256"])
        or actual_expected_covariates[-1]
        != str(previous_policy["covariate_manifest_sha256"])
    ):
        raise PromotionError("closure chain expected prefix is invalid")
    if expected_closure_chain is None and expected_covariate_chain is None:
        consumed = (
            len(actual_expected_closures) == 1
            and
            str(manifest.get("closure_authority_manifest_sha256"))
            == actual_expected_closures[0]
            and str(manifest.get("covariate_authority_manifest_sha256"))
            == actual_expected_covariates[0]
        )
    elif isinstance(expected_closure_chain, Sequence) and isinstance(
        expected_covariate_chain, Sequence
    ):
        expected_closures = list(map(str, expected_closure_chain))
        expected_covariates = list(map(str, expected_covariate_chain))
        consumed = (
            expected_closures == actual_expected_closures
            and expected_covariates == actual_expected_covariates
            and
            list(map(str, manifest.get("closure_authority_manifest_sha256s", ())))
            == actual_expected_closures
            and list(
                map(str, manifest.get("covariate_authority_manifest_sha256s", ()))
            )
            == actual_expected_covariates
        )
    else:
        raise PromotionError("intermediate successor chain expectation is incomplete")
    if not consumed:
        raise PromotionError("intermediate promotion did not consume prior delta pair")
    expected_pairs = successor.get("expected_cumulative_closed_blocker_pairs")
    counts = manifest.get("counts")
    if expected_pairs is not None and (
        not isinstance(counts, Mapping)
        or int(counts.get("closed_blocker_pairs", -1)) != int(expected_pairs)
    ):
        raise PromotionError("intermediate promotion closure count drifted")
    transaction = manifest.get("publication_transaction")
    marker_path = root / PUBLICATION_COMMIT_MARKER
    if not isinstance(transaction, Mapping) or not marker_path.is_file():
        raise PromotionError("intermediate promotion publication is incomplete")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if (
        transaction.get("commit_marker_required") is not True
        or str(transaction.get("commit_marker")) != PUBLICATION_COMMIT_MARKER
        or str(marker.get("status")) != "committed"
        or str(marker.get("bundle_id")) != str(transaction.get("bundle_id"))
        or str(marker.get("promotion_manifest_sha256")) != expected_sha256
    ):
        raise PromotionError("intermediate promotion publication marker binding failed")


def _load_closure_authority(
    root: Path,
    *,
    expected_manifest_sha256: str,
    expected_parent_promotion_manifest_sha256: str,
    expected_covariate_manifest_sha256: str,
    allowed_sources: set[str],
    allowed_reason_codes: set[str],
) -> tuple[
    dict[str, set[str]],
    dict[str, str],
    Mapping[str, Any],
    str,
    str,
    int,
]:
    manifest_path = root / "blocker_closure_manifest.json"
    if (
        not manifest_path.is_file()
        or sha256_path(manifest_path) != expected_manifest_sha256
    ):
        raise PromotionError("blocker closure manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        str(manifest.get("parent_promotion_manifest_sha256"))
        != expected_parent_promotion_manifest_sha256
    ):
        raise PromotionError("blocker closure parent promotion binding failed")
    transaction = manifest.get("publication_transaction")
    if (
        not isinstance(transaction, Mapping)
        or transaction.get("commit_marker_required") is not True
        or str(transaction.get("commit_marker")) != PUBLICATION_COMMIT_MARKER
    ):
        raise PromotionError("blocker closure publication contract is incomplete")
    bundle_id = str(transaction.get("bundle_id") or "")
    marker_path = root / PUBLICATION_COMMIT_MARKER
    if not marker_path.is_file():
        raise PromotionError("blocker closure publication marker is absent")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if (
        str(marker.get("status")) != "committed"
        or str(marker.get("bundle_id")) != bundle_id
        or str(marker.get("closure_manifest_sha256"))
        != expected_manifest_sha256
        or str(marker.get("covariate_manifest_sha256"))
        != expected_covariate_manifest_sha256
    ):
        raise PromotionError("blocker closure publication marker binding failed")
    checks = manifest.get("checks")
    predecessor_contract_gates = {
        "pangaea_near_duplicate_gate_unchanged",
        "clivar_private_and_overlap_gates_unchanged",
    }
    monotonic_gates = {
        "pangaea_near_duplicate_gate_monotonically_accounted",
        "clivar_private_and_overlap_gates_monotonically_accounted",
    }
    if (
        not isinstance(checks, Mapping)
        or checks.get("bco_dmo_927300_permanent_e16_exclusion") is not True
        or not (
            all(checks.get(name) is True for name in predecessor_contract_gates)
            or all(checks.get(name) is True for name in monotonic_gates)
        )
    ):
        raise PromotionError("blocker closure mandatory safety checks are incomplete")
    artifacts = manifest.get("artifacts")
    artifact = (
        artifacts.get("record_blocker_closures")
        if isinstance(artifacts, Mapping)
        else None
    )
    if not isinstance(artifact, Mapping):
        raise PromotionError("blocker closure record artifact is absent")
    relative_path = Path(str(artifact.get("path") or ""))
    if (
        not relative_path.parts
        or relative_path.is_absolute()
        or ".." in relative_path.parts
    ):
        raise PromotionError("blocker closure artifact path is unsafe")
    resolved_root = root.resolve()
    path = (resolved_root / relative_path).resolve()
    if not path.is_relative_to(resolved_root):
        raise PromotionError("blocker closure artifact escapes authority root")
    if (
        not path.is_file()
        or path.stat().st_size != int(artifact["bytes"])
        or sha256_path(path) != str(artifact["sha256"])
    ):
        raise PromotionError("blocker closure record artifact hash mismatch")

    required_columns = {
        "record_id",
        "source_id",
        "blocker_code",
        "closure_status",
        "parent_promotion_manifest_sha256",
        "cross_partition_allowed",
        "permanent_e16_exclusion",
        "evidence_complete",
    }
    parquet = pq.ParquetFile(path)
    if not required_columns <= set(parquet.schema_arrow.names):
        raise PromotionError("blocker closure record schema is incomplete")
    closures: dict[str, set[str]] = defaultdict(set)
    closure_sources: dict[str, str] = {}
    seen: set[tuple[str, str]] = set()
    for batch in parquet.iter_batches(
        columns=sorted(required_columns), batch_size=65536
    ):
        for row in batch.to_pylist():
            record_id = str(row["record_id"])
            source_id = str(row["source_id"])
            reason = str(row["blocker_code"])
            pair = (record_id, reason)
            if pair in seen:
                raise PromotionError("blocker closure record/reason pair is duplicated")
            seen.add(pair)
            if source_id not in allowed_sources or reason not in allowed_reason_codes:
                raise PromotionError("blocker closure exceeds configured source/reason scope")
            previous_source = closure_sources.setdefault(record_id, source_id)
            if previous_source != source_id:
                raise PromotionError("blocker closure record maps to multiple sources")
            if (
                str(row["closure_status"])
                != "closed_with_complete_hash_bound_evidence"
                or row["evidence_complete"] is not True
                or row["cross_partition_allowed"] is not False
                or (
                    source_id == "bco_dmo_927300"
                    and row["permanent_e16_exclusion"] is not True
                )
                or str(row["parent_promotion_manifest_sha256"])
                != expected_parent_promotion_manifest_sha256
            ):
                raise PromotionError("blocker closure evidence contract is incomplete")
            closures[record_id].add(reason)
    if not closures:
        raise PromotionError("blocker closure authority has no record closures")
    closure_record_ids = set(closures)
    record_sets = manifest.get("record_sets")
    if record_sets is None:
        covariate_record_set_sha256 = json_sha(
            {"record_ids": sorted(closure_record_ids)}
        )
        covariate_record_count = len(closure_record_ids)
    elif isinstance(record_sets, Mapping):
        closed_records = record_sets.get("closed_blocker_records")
        covariate_records = record_sets.get("promotable_covariate_records")
        if not isinstance(closed_records, Mapping) or not isinstance(
            covariate_records, Mapping
        ):
            raise PromotionError("blocker closure record-set contract is incomplete")
        actual_closed_sha256 = json_sha({"record_ids": sorted(closure_record_ids)})
        if (
            int(closed_records.get("count", -1)) != len(closure_record_ids)
            or str(closed_records.get("sha256")) != actual_closed_sha256
        ):
            raise PromotionError("blocker closure record-set binding failed")
        covariate_record_set_sha256 = str(covariate_records.get("sha256") or "")
        covariate_record_count = int(covariate_records.get("count", -1))
        if (
            len(covariate_record_set_sha256) != 64
            or covariate_record_count < 0
            or covariate_record_count > len(closure_record_ids)
        ):
            raise PromotionError("blocker closure covariate record set is invalid")
    else:
        raise PromotionError("blocker closure record-set contract is malformed")
    marker_record_sha = marker.get("covariate_record_set_sha256")
    marker_record_count = marker.get("covariate_record_count")
    if (marker_record_sha is None) != (marker_record_count is None):
        raise PromotionError("blocker closure marker record-set binding is incomplete")
    if marker_record_sha is not None and (
        str(marker_record_sha) != covariate_record_set_sha256
        or int(marker_record_count) != covariate_record_count
    ):
        raise PromotionError("blocker closure marker record-set binding failed")
    return (
        dict(closures),
        closure_sources,
        manifest,
        bundle_id,
        covariate_record_set_sha256,
        covariate_record_count,
    )


def forbidden_covariate_columns(
    names: Sequence[str], *, forbidden_names: set[str], forbidden_tokens: set[str]
) -> list[str]:
    """Detect explicit, segmented, camel-case, and numeric-suffix target names."""
    forbidden_names_casefold = {name.casefold() for name in forbidden_names}
    forbidden_tokens_casefold = {token.casefold() for token in forbidden_tokens}
    forbidden: list[str] = []
    for name in names:
        casefolded = name.casefold()
        normalized = re.sub(r"[^a-z0-9]+", "", casefolded)
        camel_separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
        camel_separated = re.sub(
            r"(?<=[A-Z])(?=[A-Z][a-z])", "_", camel_separated
        )
        tokens = set(
            re.findall(r"[a-z]+|[0-9]+", camel_separated.casefold())
        )
        blocked = casefolded in forbidden_names_casefold
        if re.fullmatch(r"s[0-9]+(?:[_-]|to)[0-9]+", casefolded):
            blocked = True
        for token in forbidden_tokens_casefold:
            if token in tokens:
                blocked = True
                break
            if len(token) >= 3 and (
                normalized.startswith(token) or normalized.endswith(token)
            ):
                blocked = True
                break
            if token == "ag" and re.search(r"(?:^|[0-9])ag(?:[0-9]|$)", normalized):
                blocked = True
                break
            if token == "ag" and re.match(
                r"^ag(?:mean|value|slope|abs|coefficient)", normalized
            ):
                blocked = True
                break
        if blocked:
            forbidden.append(name)
    return forbidden


def _prepare_covariate_authority(
    root: Path,
    *,
    forbidden_names: set[str],
    forbidden_tokens: set[str],
    expected_manifest_sha256: str | None = None,
    expected_parent_closure_manifest_sha256: str | None = None,
    expected_publication_bundle_id: str | None = None,
    expected_record_set_sha256: str | None = None,
    expected_record_count: int | None = None,
) -> tuple[Path, tuple[str, ...], tuple[pa.Field, ...]]:
    manifest_path = root / "covariate_authority_manifest.json"
    if not manifest_path.is_file():
        raise PromotionError("covariate authority manifest is missing")
    if (
        expected_manifest_sha256 is not None
        and sha256_path(manifest_path) != expected_manifest_sha256
    ):
        raise PromotionError("covariate authority manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if expected_parent_closure_manifest_sha256 is not None and str(
        manifest.get("parent_closure_manifest_sha256")
    ) != expected_parent_closure_manifest_sha256:
        raise PromotionError("covariate authority closure-parent binding failed")
    if expected_publication_bundle_id is not None:
        transaction = manifest.get("publication_transaction")
        if (
            not isinstance(transaction, Mapping)
            or transaction.get("commit_marker_required") is not True
            or str(transaction.get("commit_marker"))
            != "closure_authority/" + PUBLICATION_COMMIT_MARKER
            or str(transaction.get("bundle_id"))
            != expected_publication_bundle_id
        ):
            raise PromotionError("covariate authority publication bundle mismatch")
    manifest_record_sha256 = manifest.get("record_set_sha256")
    manifest_counts = manifest.get("counts")
    if expected_record_set_sha256 is not None:
        if expected_record_count is None:
            raise PromotionError("covariate expected record-set count is absent")
        if manifest_record_sha256 is not None and str(
            manifest_record_sha256
        ) != str(expected_record_set_sha256):
            raise PromotionError("covariate authority record-set hash mismatch")
        if isinstance(manifest_counts, Mapping) and "records" in manifest_counts:
            if int(manifest_counts["records"]) != int(expected_record_count):
                raise PromotionError("covariate authority record count mismatch")
    artifact = manifest.get("artifact")
    required = tuple(map(str, manifest.get("required_columns", ())))
    if not isinstance(artifact, Mapping) or not required:
        raise PromotionError("covariate authority contract is incomplete")
    forbidden = forbidden_covariate_columns(
        required,
        forbidden_names=forbidden_names,
        forbidden_tokens=forbidden_tokens,
    )
    if forbidden:
        raise PromotionError(f"forbidden covariate columns requested: {forbidden}")
    relative_path = Path(str(artifact.get("path") or ""))
    if (
        not relative_path.parts
        or relative_path.is_absolute()
        or ".." in relative_path.parts
    ):
        raise PromotionError("covariate artifact path is unsafe")
    resolved_root = root.resolve()
    path = (resolved_root / relative_path).resolve()
    if not path.is_relative_to(resolved_root):
        raise PromotionError("covariate artifact escapes authority root")
    if (
        not path.is_file()
        or path.stat().st_size != int(artifact["bytes"])
        or sha256_path(path) != str(artifact["sha256"])
    ):
        raise PromotionError("covariate artifact hash verification failed")
    columns = ["record_id", *required]
    parquet_file = pq.ParquetFile(path)
    arrow_schema = parquet_file.schema_arrow
    schema_names = arrow_schema.names
    if any(name not in schema_names for name in columns):
        raise PromotionError("covariate artifact schema is incomplete")
    feature_fields = tuple(arrow_schema.field(name) for name in required)
    return path, required, feature_fields


def _load_covariate_authority(
    root: Path,
    *,
    promoted_record_ids: set[str],
    forbidden_names: set[str],
    forbidden_tokens: set[str],
    expected_manifest_sha256: str | None = None,
) -> tuple[
    dict[str, Mapping[str, Any]], tuple[str, ...], tuple[pa.Field, ...]
]:
    path, required, feature_fields = _prepare_covariate_authority(
        root,
        forbidden_names=forbidden_names,
        forbidden_tokens=forbidden_tokens,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    columns = ["record_id", *required]
    parquet_file = pq.ParquetFile(path)
    rows: dict[str, Mapping[str, Any]] = {}
    for batch in parquet_file.iter_batches(columns=columns, batch_size=65536):
        for row in batch.to_pylist():
            record_id = str(row["record_id"])
            if record_id not in promoted_record_ids:
                continue
            if record_id in rows:
                raise PromotionError("covariate authority record id is duplicated")
            rows[record_id] = row
    return rows, required, feature_fields


def _stream_promoted_covariates(
    *,
    promoted_metadata: Mapping[str, Mapping[str, Any]],
    expected_sources: set[str],
    covariate_paths: Sequence[Path],
    required_covariates: Sequence[str],
    covariate_feature_fields: Sequence[pa.Field],
    covariate_join_path: Path,
    model_view_path: Path,
    batch_size: int,
    expected_authority_record_sets: Sequence[tuple[str, int]] | None = None,
) -> tuple[
    list[dict[str, Any]],
    Counter[str],
    pa.Schema,
    pa.Schema,
    int,
    int,
]:
    """Stream one join child per promoted parent and only matched model rows."""
    covariate_schema = pa.schema(
        [*COVARIATE_JOIN_BASE_SCHEMA, *covariate_feature_fields]
    )
    model_view_schema = pa.schema([*MODEL_VIEW_SCHEMA, *covariate_feature_fields])
    join_writer = _ParquetBatchWriter(
        covariate_join_path, covariate_schema, batch_size
    )
    model_writer = _ParquetBatchWriter(model_view_path, model_view_schema, batch_size)
    source_counts: dict[str, Counter[str]] = {
        source_id: Counter() for source_id in expected_sources
    }
    missing_reasons: dict[str, Counter[str]] = defaultdict(Counter)
    model_counts: Counter[str] = Counter()
    for metadata in promoted_metadata.values():
        source_counts[str(metadata["source_id"])]["promoted"] += 1

    seen_authority_ids: set[str] = set()
    seen_promoted_ids: set[str] = set()

    def append_missing(record_id: str, reason: str) -> None:
        source_id = str(promoted_metadata[record_id]["source_id"])
        join_writer.append(
            {
                "record_id": record_id,
                "source_id": source_id,
                "covariate_join_status": "missing",
                "covariate_missing_reason": reason,
            }
        )
        source_counts[source_id]["missing"] += 1
        missing_reasons[source_id][reason] += 1

    try:
        if expected_authority_record_sets is not None and len(
            expected_authority_record_sets
        ) != len(covariate_paths):
            raise PromotionError("covariate authority record-set chain length mismatch")
        for authority_index, covariate_path in enumerate(covariate_paths):
            columns = ["record_id", *required_covariates]
            parquet_file = pq.ParquetFile(covariate_path)
            authority_record_ids: set[str] = set()
            for batch in parquet_file.iter_batches(
                columns=columns, batch_size=batch_size
            ):
                for covariate in batch.to_pylist():
                    raw_record_id = covariate.get("record_id")
                    if raw_record_id is None or str(raw_record_id) == "":
                        raise PromotionError("covariate authority has an empty record id")
                    record_id = str(raw_record_id)
                    if record_id in seen_authority_ids:
                        raise PromotionError(
                            "covariate authority record id is duplicated"
                        )
                    seen_authority_ids.add(record_id)
                    authority_record_ids.add(record_id)
                    if record_id not in promoted_metadata:
                        continue
                    seen_promoted_ids.add(record_id)
                    absent = sorted(
                        name
                        for name in required_covariates
                        if covariate.get(name) is None
                    )
                    if absent:
                        append_missing(
                            record_id,
                            "required_covariate_missing:" + ",".join(absent),
                        )
                        continue
                    metadata = promoted_metadata[record_id]
                    source_id = str(metadata["source_id"])
                    join_row = {
                        "record_id": record_id,
                        "source_id": source_id,
                        "covariate_join_status": "matched",
                        "covariate_missing_reason": "none",
                    }
                    join_row.update(
                        {name: covariate[name] for name in required_covariates}
                    )
                    join_writer.append(join_row)
                    model_row = dict(metadata)
                    model_row.update(
                        {
                            "covariate_join_status": "matched",
                            "target_values_materialized": False,
                            "formal_split_authority": False,
                        }
                    )
                    model_row.update(
                        {name: covariate[name] for name in required_covariates}
                    )
                    model_writer.append(model_row)
                    source_counts[source_id]["matched"] += 1
                    model_counts[source_id] += 1
            if expected_authority_record_sets is not None:
                expected_sha256, expected_count = expected_authority_record_sets[
                    authority_index
                ]
                actual_sha256 = json_sha(
                    {"record_ids": sorted(authority_record_ids)}
                )
                if (
                    len(authority_record_ids) != int(expected_count)
                    or actual_sha256 != str(expected_sha256)
                ):
                    raise PromotionError(
                        "covariate authority record set differs from its closure pair"
                    )
                if not authority_record_ids <= set(promoted_metadata):
                    raise PromotionError(
                        "paired covariate authority contains a non-promoted record"
                    )
        for record_id in sorted(set(promoted_metadata) - seen_promoted_ids):
            append_missing(record_id, "record_id_not_in_covariate_authority")
    finally:
        join_writer.close()
        model_writer.close()

    if join_writer.row_count != len(promoted_metadata):
        raise PromotionError("promoted-to-covariate parent/child ids do not reconcile")
    coverage_rows: list[dict[str, Any]] = []
    for source_id in sorted(expected_sources):
        counts = source_counts[source_id]
        promoted = counts["promoted"]
        matched = counts["matched"]
        missing = counts["missing"]
        if matched + missing != promoted or model_counts[source_id] != matched:
            raise PromotionError(f"covariate source reconciliation failed: {source_id}")
        reasons = missing_reasons[source_id]
        if promoted == 0:
            reason = "not_applicable_no_promoted_records"
        elif not reasons:
            reason = "none"
        else:
            reason = ";".join(sorted(reasons))
        coverage_rows.append(
            {
                "source_id": source_id,
                "promoted_records": promoted,
                "matched_records": matched,
                "missing_records": missing,
                "coverage_fraction": matched / promoted if promoted else None,
                "missing_reason": reason,
            }
        )
    return (
        coverage_rows,
        model_counts,
        covariate_schema,
        model_view_schema,
        join_writer.row_count,
        model_writer.row_count,
    )
