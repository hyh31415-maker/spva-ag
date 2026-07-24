"""Build the v2 internal-provisional scientific/release eligibility authority.

The migration is deliberately selection-only.  It reads the frozen promotion
authority and a separately captured scientific-evidence manifest, but never
opens a raw target parent.  Scientific training eligibility and permission /
release eligibility remain orthogonal throughout the output schema.
"""

from __future__ import annotations

import inspect
import json
import os
import platform
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from spva_ag.audit.v2_sample_audit_core import (
    build_artifact_record,
    json_sha,
    sha256_path,
)


class InternalProvisionalError(RuntimeError):
    """Raised when the internal-provisional migration cannot fail closed."""


ELIGIBILITY_SCHEMA = pa.schema(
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
        ("frozen_disposition", pa.string()),
        ("candidate_leakage_component_id", pa.string()),
        ("duplicate_component_id", pa.string()),
        ("duplicate_component_kind", pa.string()),
        ("canonical_record_id", pa.string()),
        ("is_canonical", pa.bool_()),
        ("permanent_e16_exclusion", pa.bool_()),
        ("scientific_record_eligibility", pa.bool_()),
        ("scientific_training_eligibility", pa.bool_()),
        ("canonical_training_selection", pa.bool_()),
        ("represented_by_canonical_duplicate", pa.bool_()),
        ("permission_release_eligibility", pa.bool_()),
        ("permission_release_status", pa.string()),
        ("internal_provisional_training_eligibility", pa.bool_()),
        ("research_use_allowed", pa.bool_()),
        ("model_training_allowed", pa.bool_()),
        ("derived_prediction_product_allowed", pa.bool_()),
        ("row_level_redistribution_allowed", pa.bool_()),
        ("publication_allowed", pa.bool_()),
        ("permission_pending", pa.bool_()),
        ("redistribution_pending", pa.bool_()),
        ("publication_pending", pa.bool_()),
        ("scientific_hard_blockers", pa.list_(pa.string())),
        ("scientific_nonblocking_unknowns", pa.list_(pa.string())),
        ("release_blockers", pa.list_(pa.string())),
        ("scientific_closed_reason_codes", pa.list_(pa.string())),
        ("all_reason_codes", pa.list_(pa.string())),
        ("protocol_completeness_status", pa.string()),
        ("wavelength_policy", pa.string()),
        ("duplicate_policy", pa.string()),
        ("release_tier", pa.string()),
        ("disposition_category", pa.string()),
        ("recovery_action", pa.string()),
        ("deterministic_exclusion_switch", pa.bool_()),
        ("formal_publication_release", pa.bool_()),
    ]
)


CATEGORY_REASON_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("disposition_category", pa.string()),
        ("reason_code", pa.string()),
        ("record_count", pa.int64()),
    ]
)


BLOCKER_MATRIX_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("dimension", pa.string()),
        ("disposition", pa.string()),
        ("reason_code", pa.string()),
        ("record_count", pa.int64()),
    ]
)


SOURCE_RECONCILIATION_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("input_records", pa.int64()),
        ("scientifically_eligible_records", pa.int64()),
        ("internal_provisional_training_records", pa.int64()),
        ("permission_release_eligible_records", pa.int64()),
        ("permission_pending_records", pa.int64()),
        ("redistribution_pending_records", pa.int64()),
        ("publication_pending_records", pa.int64()),
        ("represented_by_canonical_duplicate_records", pa.int64()),
        ("recoverable_by_deterministic_transform_records", pa.int64()),
        ("retain_with_mask_or_missingness_records", pa.int64()),
        ("truly_unusable_hard_excluded_records", pa.int64()),
        ("scientifically_unresolved_records", pa.int64()),
        ("scientifically_usable_observed_target_cells", pa.int64()),
        ("candidate_observed_target_cells", pa.int64()),
        ("deterministically_excluded_records", pa.int64()),
    ]
)


TRI_STATE_RIGHTS = {
    "research_use_allowed",
    "model_training_allowed",
    "derived_prediction_product_allowed",
    "row_level_redistribution_allowed",
    "publication_allowed",
}


def _load_yaml(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise InternalProvisionalError(f"config is not a mapping: {path.name}")
    binding = payload.get("extends")
    if binding is None:
        return payload
    if not isinstance(binding, Mapping):
        raise InternalProvisionalError("config extension binding is invalid")
    base_name = str(binding.get("file") or "")
    relative = Path(base_name)
    if not base_name or relative.name != base_name or relative.is_absolute():
        raise InternalProvisionalError("config extension path is unsafe")
    base_path = path.parent / relative
    expected_sha256 = str(binding.get("sha256") or "")
    if not base_path.is_file() or sha256_path(base_path) != expected_sha256:
        raise InternalProvisionalError("config extension hash mismatch")
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if not isinstance(base, Mapping) or base.get("extends") is not None:
        raise InternalProvisionalError("base config extension schema is invalid")
    overrides = payload.get("overrides")
    if not isinstance(overrides, Mapping):
        raise InternalProvisionalError("config extension overrides are absent")

    def merge(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
        merged = dict(left)
        for key, value in right.items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
                merged[key] = merge(merged[key], value)
            else:
                merged[key] = value
        return merged

    merged = merge(base, overrides)
    merged["_config_lineage"] = {
        "base_file": base_name,
        "base_sha256": expected_sha256,
        "mode": "hash_bound_overlay",
    }
    return merged


def _verify_manifest(path: Path, expected_sha256: str) -> Mapping[str, Any]:
    if not path.is_file() or sha256_path(path) != expected_sha256:
        raise InternalProvisionalError(f"manifest hash mismatch: {path.name}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise InternalProvisionalError(f"manifest is not an object: {path.name}")
    return payload


def _artifact_path(root: Path, manifest: Mapping[str, Any], name: str) -> Path:
    artifacts = manifest.get("artifacts")
    record = artifacts.get(name) if isinstance(artifacts, Mapping) else None
    if not isinstance(record, Mapping):
        raise InternalProvisionalError(f"required artifact is absent: {name}")
    relative = Path(str(record.get("path") or ""))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise InternalProvisionalError(f"unsafe artifact path: {name}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise InternalProvisionalError(f"artifact escapes authority: {name}")
    if (
        not path.is_file()
        or path.stat().st_size != int(record.get("bytes", -1))
        or sha256_path(path) != str(record.get("sha256") or "")
    ):
        raise InternalProvisionalError(f"artifact verification failed: {name}")
    return path


def _reason_registry(policy: Mapping[str, Any]) -> dict[str, str]:
    groups = {
        "scientific_hard": policy.get("scientific_hard_reason_codes", ()),
        "scientific_nonblocking": policy.get(
            "scientific_nonblocking_reason_codes", ()
        ),
        "release_only": policy.get("release_only_reason_codes", ()),
    }
    registry: dict[str, str] = {}
    for disposition, reasons in groups.items():
        for reason in map(str, reasons):
            if reason in registry:
                raise InternalProvisionalError(
                    f"reason registered in multiple policy dimensions: {reason}"
                )
            registry[reason] = disposition
    return registry


def _source_rights(
    policy: Mapping[str, Any], permission_status: str
) -> dict[str, bool | None]:
    statuses = policy.get("permission_status_rights")
    rights = statuses.get(permission_status) if isinstance(statuses, Mapping) else None
    if not isinstance(rights, Mapping):
        raise InternalProvisionalError(
            f"unregistered permission status: {permission_status}"
        )
    if set(rights) != TRI_STATE_RIGHTS:
        raise InternalProvisionalError(
            f"permission rights schema drifted: {permission_status}"
        )
    normalized: dict[str, bool | None] = {}
    for field in sorted(TRI_STATE_RIGHTS):
        value = rights[field]
        if value not in {True, False, None}:
            raise InternalProvisionalError(
                f"permission right must be true, false, or null: {field}"
            )
        normalized[field] = value
    return normalized


def _load_scientific_closures(
    evidence_manifest: Mapping[str, Any],
) -> dict[tuple[str, str], set[str]]:
    if evidence_manifest.get("status") != "completed_scientific_evidence_capture":
        raise InternalProvisionalError("scientific evidence authority is incomplete")
    closures: dict[tuple[str, str], set[str]] = defaultdict(set)
    raw = evidence_manifest.get("scientific_reason_closures")
    if not isinstance(raw, list):
        raise InternalProvisionalError("scientific evidence closure list is absent")
    for item in raw:
        if not isinstance(item, Mapping):
            raise InternalProvisionalError("scientific evidence closure is malformed")
        source_id = str(item.get("source_id") or "")
        reason = str(item.get("reason_code") or "")
        applicability = item.get("applicability")
        evidence_ids = item.get("evidence_ids")
        if (
            not source_id
            or not reason
            or not isinstance(applicability, Mapping)
            or not isinstance(evidence_ids, list)
            or not evidence_ids
        ):
            raise InternalProvisionalError("scientific closure lacks typed evidence")
        if applicability.get("target_identity") not in {
            "standard_ag_with_verified_m_inverse_unit",
            "provider_a_lambda_m_inverse",
            "seabass_clivar_workbook_ag_m_inverse_via_hash_bound_family_bridge",
        }:
            raise InternalProvisionalError("scientific closure target applicability drifted")
        source_version = str(applicability.get("source_version") or "")
        if not source_version:
            raise InternalProvisionalError("scientific closure source version is absent")
        closures[(source_id, source_version)].add(reason)
    return closures


def classify_internal_provisional_row(
    row: Mapping[str, Any],
    *,
    policy: Mapping[str, Any],
    scientific_closures: Mapping[tuple[str, str], set[str]],
    baseline_materialization_status: str | None = None,
    canonical_representative_scientifically_eligible: bool | None = None,
) -> dict[str, Any]:
    """Classify one frozen candidate without conflating science and rights."""

    registry = _reason_registry(policy)
    source_id = str(row["source_id"])
    source_version = str(row["source_version"])
    reasons = sorted(set(map(str, row.get("reason_codes") or ())))
    closed = set(scientific_closures.get((source_id, source_version), set()))
    impossible_closures = sorted(closed - set(reasons))
    if impossible_closures:
        raise InternalProvisionalError(
            f"closure not present on source row {source_id}: {impossible_closures}"
        )
    unknown = sorted(set(reasons) - set(registry) - closed)
    if unknown:
        raise InternalProvisionalError(f"unregistered reason code(s): {unknown}")

    hard = sorted(reason for reason in reasons if registry.get(reason) == "scientific_hard")
    soft = sorted(
        reason for reason in reasons if registry.get(reason) == "scientific_nonblocking"
    )
    release = sorted(reason for reason in reasons if registry.get(reason) == "release_only")
    hard = sorted(set(hard) - closed)
    soft = sorted(set(soft) - closed)
    release = sorted(set(release) - closed)
    hard = sorted(set(hard))

    truly_unusable = set(map(str, policy.get("truly_unusable_reason_codes", ())))
    unresolved_science = set(
        map(str, policy.get("scientifically_unresolved_reason_codes", ()))
    )
    deterministic = set(
        map(str, policy.get("deterministic_transform_reason_codes", ()))
    )
    internal_rules = policy.get("internal_provisional_rules", {})
    defer_duplicate_selection = bool(
        isinstance(internal_rules, Mapping)
        and internal_rules.get("duplicate_selection_deferred_to_exact_spectrum_quotient")
    )
    if baseline_materialization_status not in {
        None,
        "retained_internal_provisional",
        "excluded_insufficient_exact_grid_support",
        "excluded_insufficient_safe_training_support",
    }:
        raise InternalProvisionalError("baseline materialization status drifted")
    if (
        not defer_duplicate_selection
        and
        not bool(row["is_canonical"])
        and canonical_representative_scientifically_eligible is None
    ):
        raise InternalProvisionalError(
            "noncanonical record lacks canonical scientific eligibility"
        )
    if baseline_materialization_status == "excluded_insufficient_safe_training_support":
        exhausted_reason = (
            "deterministic_recovery_exhausted_insufficient_safe_training_support"
        )
        hard = sorted({*hard, exhausted_reason})
        reasons = sorted({*reasons, exhausted_reason})
    if (
        not defer_duplicate_selection
        and
        not bool(row["is_canonical"])
        and not hard
        and canonical_representative_scientifically_eligible is False
    ):
        canonical_reason = "canonical_representative_scientifically_ineligible"
        hard = sorted({*hard, canonical_reason})
        reasons = sorted({*reasons, canonical_reason})
    if set(hard) - truly_unusable - unresolved_science:
        raise InternalProvisionalError(
            "scientific hard blocker lacks A/E disposition registration"
        )

    rights = _source_rights(policy, str(row["permission_status"]))
    explicitly_prohibited = (
        rights["research_use_allowed"] is False
        or rights["model_training_allowed"] is False
    )
    scientific = not hard
    represented = (
        scientific and not defer_duplicate_selection and not bool(row["is_canonical"])
    )
    canonical_selection = scientific and (
        defer_duplicate_selection or bool(row["is_canonical"])
    )
    internal_training = canonical_selection and not explicitly_prohibited
    release_eligible = all(rights[field] is True for field in TRI_STATE_RIGHTS)
    pending = rights["research_use_allowed"] is None or rights["model_training_allowed"] is None
    redistribution_pending = rights["row_level_redistribution_allowed"] is None
    publication_pending = (
        rights["publication_allowed"] is None
        or rights["derived_prediction_product_allowed"] is None
    )
    if release_eligible:
        release_status = "permission_release_eligible"
    elif any(rights[field] is False for field in TRI_STATE_RIGHTS):
        release_status = "permission_release_prohibited"
    else:
        release_status = "permission_release_pending"

    protocol_reasons = set(map(str, policy.get("protocol_reason_codes", ())))
    protocol_status = (
        "unknown_nonblocking"
        if protocol_reasons.intersection(soft)
        else "closed_or_not_applicable"
    )
    wavelength_reasons = set(map(str, policy.get("observed_mask_reason_codes", ())))
    wavelength_policy = (
        "bounded_within_observed_hull_interpolation_with_separate_training_mask"
        if wavelength_reasons.intersection(soft)
        else "frozen_observed_grid"
    )
    duplicate_policy = (
        "deferred_to_normalized_exact_spectrum_quotient"
        if defer_duplicate_selection
        else "canonical_sampling_and_complete_candidate_leakage_component_split"
    )
    if set(hard).intersection(truly_unusable):
        disposition_category = "A_truly_unusable_hard_excluded"
        recovery_action = "none"
    elif set(hard).intersection(unresolved_science):
        disposition_category = "E_scientifically_unresolved"
        recovery_action = "requires_new_hash_bound_scientific_evidence"
    elif represented:
        disposition_category = "D_represented_by_canonical_duplicate"
        recovery_action = "use_canonical_record_or_component_weight"
    elif set(reasons).intersection(deterministic):
        disposition_category = "B_recoverable_by_deterministic_transform"
        recovery_action = "aggregate_duplicate_wavelength_by_arithmetic_mean"
    elif baseline_materialization_status == "excluded_insufficient_exact_grid_support":
        disposition_category = "B_recoverable_by_deterministic_transform"
        recovery_action = "within_observed_hull_linear_interpolation_with_separate_mask"
    else:
        disposition_category = "C_retain_with_mask_or_missingness"
        recovery_action = "retain_with_observed_mask_and_covariate_missingness"
    return {
        **rights,
        "scientific_record_eligibility": scientific,
        "scientific_training_eligibility": scientific,
        "canonical_training_selection": canonical_selection,
        "represented_by_canonical_duplicate": represented,
        "permission_release_eligibility": release_eligible,
        "permission_release_status": release_status,
        "internal_provisional_training_eligibility": internal_training,
        "permission_pending": pending,
        "redistribution_pending": redistribution_pending,
        "publication_pending": publication_pending,
        "scientific_hard_blockers": hard,
        "scientific_nonblocking_unknowns": soft,
        "release_blockers": release,
        "scientific_closed_reason_codes": sorted(closed.intersection(reasons)),
        "all_reason_codes": reasons,
        "protocol_completeness_status": protocol_status,
        "wavelength_policy": wavelength_policy,
        "duplicate_policy": duplicate_policy,
        "release_tier": "internal_provisional_permission_pending",
        "disposition_category": disposition_category,
        "recovery_action": recovery_action,
        "deterministic_exclusion_switch": not internal_training,
        "formal_publication_release": False,
    }


def _write_parquet(path: Path, rows: Iterable[Mapping[str, Any]], schema: pa.Schema) -> int:
    writer = pq.ParquetWriter(path, schema, compression="zstd")
    count = 0
    buffer: list[Mapping[str, Any]] = []
    try:
        for row in rows:
            buffer.append(row)
            if len(buffer) >= 50_000:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                count += len(buffer)
                buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
            count += len(buffer)
    finally:
        writer.close()
    return count


def _atomic_publish(staging: Path, final: Path) -> None:
    if final.exists():
        raise InternalProvisionalError(f"refusing to overwrite authority: {final.name}")
    os.replace(staging, final)


def run_internal_provisional_migration(
    *,
    config_path: Path,
    repo_root: Path,
    promotion_root: Path,
    evidence_root: Path,
    baseline_model_view_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Publish a no-overwrite, hash-bound dual-dimensional eligibility authority."""

    config = _load_yaml(config_path)
    if int(config.get("schema_version", -1)) != 1:
        raise InternalProvisionalError("unsupported policy migration schema")
    promotion_manifest_path = promotion_root / str(
        config["parent_promotion"]["manifest"]
    )
    promotion_manifest = _verify_manifest(
        promotion_manifest_path,
        str(config["parent_promotion"]["manifest_sha256"]),
    )
    promotion_path = _artifact_path(
        promotion_root, promotion_manifest, "promotion_records"
    )
    evidence_manifest_path = evidence_root / str(
        config["scientific_evidence"]["manifest"]
    )
    evidence_manifest = _verify_manifest(
        evidence_manifest_path,
        str(config["scientific_evidence"]["manifest_sha256"]),
    )
    closures = _load_scientific_closures(evidence_manifest)
    policy = config["policy"]
    _reason_registry(policy)
    baseline_config = config.get("baseline_model_view")
    if not isinstance(baseline_config, Mapping):
        raise InternalProvisionalError("baseline model-view binding is absent")
    baseline_manifest_path = baseline_model_view_root / str(
        baseline_config["manifest"]
    )
    baseline_manifest = _verify_manifest(
        baseline_manifest_path,
        str(baseline_config["manifest_sha256"]),
    )
    baseline_decisions_path = _artifact_path(
        baseline_model_view_root,
        baseline_manifest,
        "materialization_decisions",
    )
    baseline_decisions = pq.read_table(
        baseline_decisions_path,
        columns=["record_id", "materialization_status"],
    ).to_pydict()
    baseline_status_by_record = dict(
        zip(
            map(str, baseline_decisions["record_id"]),
            map(str, baseline_decisions["materialization_status"]),
            strict=True,
        )
    )
    internal_rules = policy.get("internal_provisional_rules", {})
    defer_duplicate_selection = bool(
        isinstance(internal_rules, Mapping)
        and internal_rules.get("duplicate_selection_deferred_to_exact_spectrum_quotient")
    )
    canonical_eligibility: dict[str, bool] = {}
    if not defer_duplicate_selection:
        promotion_parquet = pq.ParquetFile(promotion_path)
        for batch in promotion_parquet.iter_batches(batch_size=50_000):
            for source_row in batch.to_pylist():
                if not bool(source_row["is_canonical"]):
                    continue
                record_id = str(source_row["record_id"])
                decision = classify_internal_provisional_row(
                    source_row,
                    policy=policy,
                    scientific_closures=closures,
                    baseline_materialization_status=baseline_status_by_record.get(
                        record_id
                    ),
                )
                if record_id in canonical_eligibility:
                    raise InternalProvisionalError("duplicate canonical record ID")
                canonical_eligibility[record_id] = bool(
                    decision["scientific_record_eligibility"]
                )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
    )
    matrix: Counter[tuple[str, str, str, str]] = Counter()
    category_reason_counts: Counter[tuple[str, str, str]] = Counter()
    source_counts: dict[str, Counter[str]] = defaultdict(Counter)
    global_counts: Counter[str] = Counter()
    try:
        eligibility_path = staging / "eligibility_records.parquet"

        def rows() -> Iterable[Mapping[str, Any]]:
            parquet = pq.ParquetFile(promotion_path)
            for batch in parquet.iter_batches(batch_size=50_000):
                for source_row in batch.to_pylist():
                    canonical_status: bool | None = None
                    if not defer_duplicate_selection and not bool(source_row["is_canonical"]):
                        canonical_id = str(source_row["canonical_record_id"])
                        if canonical_id not in canonical_eligibility:
                            raise InternalProvisionalError(
                                "noncanonical record references an absent canonical"
                            )
                        canonical_status = canonical_eligibility[canonical_id]
                    decision = classify_internal_provisional_row(
                        source_row,
                        policy=policy,
                        scientific_closures=closures,
                        baseline_materialization_status=baseline_status_by_record.get(
                            str(source_row["record_id"])
                        ),
                        canonical_representative_scientifically_eligible=canonical_status,
                    )
                    source_id = str(source_row["source_id"])
                    source_counts[source_id]["input"] += 1
                    global_counts["input"] += 1
                    observed_cells = int(source_row["observed_target_cells"] or 0)
                    source_counts[source_id][
                        "candidate_observed_target_cells"
                    ] += observed_cells
                    global_counts["candidate_observed_target_cells"] += observed_cells
                    for flag in (
                        "scientific_record_eligibility",
                        "scientific_training_eligibility",
                        "canonical_training_selection",
                        "represented_by_canonical_duplicate",
                        "internal_provisional_training_eligibility",
                        "permission_release_eligibility",
                        "permission_pending",
                        "redistribution_pending",
                        "publication_pending",
                    ):
                        if bool(decision[flag]):
                            source_counts[source_id][flag] += 1
                            global_counts[flag] += 1
                    category = str(decision["disposition_category"])
                    source_counts[source_id][category] += 1
                    global_counts[category] += 1
                    if bool(decision["scientific_record_eligibility"]):
                        source_counts[source_id][
                            "scientifically_usable_observed_target_cells"
                        ] += observed_cells
                        global_counts[
                            "scientifically_usable_observed_target_cells"
                        ] += observed_cells
                    if bool(decision["deterministic_exclusion_switch"]):
                        source_counts[source_id]["excluded"] += 1
                        global_counts["excluded"] += 1
                    for field, dimension, disposition in (
                        ("scientific_hard_blockers", "scientific", "hard_block"),
                        (
                            "scientific_nonblocking_unknowns",
                            "scientific",
                            "unknown_nonblocking",
                        ),
                        ("release_blockers", "permission_release", "pending_or_blocked"),
                        (
                            "scientific_closed_reason_codes",
                            "scientific",
                            "closed_by_evidence",
                        ),
                    ):
                        for reason in decision[field]:
                            matrix[(source_id, dimension, disposition, reason)] += 1
                    category_reasons = decision["all_reason_codes"] or [
                        "__no_reason_code__"
                    ]
                    for reason in category_reasons:
                        category_reason_counts[
                            (source_id, category, str(reason))
                        ] += 1
                    yield {
                        name: decision[name] if name in decision else source_row.get(name)
                        for name in ELIGIBILITY_SCHEMA.names
                    }

        row_count = _write_parquet(eligibility_path, rows(), ELIGIBILITY_SCHEMA)
        expected_rows = int(config["expected"]["candidate_records"])
        if row_count != expected_rows or global_counts["input"] != expected_rows:
            raise InternalProvisionalError("parent/child candidate reconciliation failed")

        matrix_rows = [
            {
                "source_id": key[0],
                "dimension": key[1],
                "disposition": key[2],
                "reason_code": key[3],
                "record_count": count,
            }
            for key, count in sorted(matrix.items())
        ]
        matrix_path = staging / "source_blocker_matrix.parquet"
        _write_parquet(matrix_path, matrix_rows, BLOCKER_MATRIX_SCHEMA)
        category_reason_rows = [
            {
                "source_id": key[0],
                "disposition_category": key[1],
                "reason_code": key[2],
                "record_count": count,
            }
            for key, count in sorted(category_reason_counts.items())
        ]
        category_reason_path = staging / "source_reason_disposition_matrix.parquet"
        _write_parquet(
            category_reason_path,
            category_reason_rows,
            CATEGORY_REASON_SCHEMA,
        )
        reconciliation_rows = []
        for source_id, counts in sorted(source_counts.items()):
            reconciliation_rows.append(
                {
                    "source_id": source_id,
                    "input_records": counts["input"],
                    "scientifically_eligible_records": counts[
                        "scientific_training_eligibility"
                    ],
                    "internal_provisional_training_records": counts[
                        "internal_provisional_training_eligibility"
                    ],
                    "permission_release_eligible_records": counts[
                        "permission_release_eligibility"
                    ],
                    "permission_pending_records": counts["permission_pending"],
                    "redistribution_pending_records": counts[
                        "redistribution_pending"
                    ],
                    "publication_pending_records": counts["publication_pending"],
                    "represented_by_canonical_duplicate_records": counts[
                        "represented_by_canonical_duplicate"
                    ],
                    "recoverable_by_deterministic_transform_records": counts[
                        "B_recoverable_by_deterministic_transform"
                    ],
                    "retain_with_mask_or_missingness_records": counts[
                        "C_retain_with_mask_or_missingness"
                    ],
                    "truly_unusable_hard_excluded_records": counts[
                        "A_truly_unusable_hard_excluded"
                    ],
                    "scientifically_unresolved_records": counts[
                        "E_scientifically_unresolved"
                    ],
                    "scientifically_usable_observed_target_cells": counts[
                        "scientifically_usable_observed_target_cells"
                    ],
                    "candidate_observed_target_cells": counts[
                        "candidate_observed_target_cells"
                    ],
                    "deterministically_excluded_records": counts["excluded"],
                }
            )
        reconciliation_path = staging / "source_reconciliation.parquet"
        _write_parquet(
            reconciliation_path,
            reconciliation_rows,
            SOURCE_RECONCILIATION_SCHEMA,
        )

        config_sha = sha256_path(config_path)
        implementation_sha = json_sha(
            {
                "module": inspect.getsource(run_internal_provisional_migration),
                "classifier": inspect.getsource(classify_internal_provisional_row),
            }
        )
        objective = config.get("retention_objective")
        if not isinstance(objective, Mapping):
            raise InternalProvisionalError("retention objective is absent")
        candidate_denominator = int(objective["candidate_record_denominator"])
        cell_denominator = int(objective["observed_target_cell_denominator"])
        minimum_fraction = float(
            objective["minimum_scientifically_usable_fraction"]
        )
        scientifically_usable = global_counts["scientific_record_eligibility"]
        usable_fraction = scientifically_usable / candidate_denominator
        usable_cells = global_counts["scientifically_usable_observed_target_cells"]
        usable_cell_fraction = usable_cells / cell_denominator
        if candidate_denominator != row_count:
            raise InternalProvisionalError("retention record denominator drifted")
        if global_counts["candidate_observed_target_cells"] != cell_denominator:
            raise InternalProvisionalError("retention target-cell denominator drifted")
        category_names = (
            "A_truly_unusable_hard_excluded",
            "B_recoverable_by_deterministic_transform",
            "C_retain_with_mask_or_missingness",
            "D_represented_by_canonical_duplicate",
            "E_scientifically_unresolved",
        )
        if sum(global_counts[name] for name in category_names) != row_count:
            raise InternalProvisionalError("five-category reconciliation failed")
        manifest = {
            "schema_version": 1,
            "artifact_id": str(config["artifact_id"]),
            "status": "completed_internal_provisional_policy_migration",
            "release_tier": "internal_provisional_permission_pending",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "parent_promotion_manifest_sha256": sha256_path(promotion_manifest_path),
            "scientific_evidence_manifest_sha256": sha256_path(
                evidence_manifest_path
            ),
            "baseline_model_view_manifest_sha256": sha256_path(
                baseline_manifest_path
            ),
            "config_sha256": config_sha,
            "implementation_sha256": implementation_sha,
            "counts": {
                "candidate_records": row_count,
                "scientifically_eligible_records": global_counts[
                    "scientific_training_eligibility"
                ],
                "scientifically_usable_source_records": scientifically_usable,
                "scientifically_usable_source_record_fraction": usable_fraction,
                "canonical_training_representatives": global_counts[
                    "canonical_training_selection"
                ],
                "internal_provisional_training_records": global_counts[
                    "internal_provisional_training_eligibility"
                ],
                "permission_release_eligible_records": global_counts[
                    "permission_release_eligibility"
                ],
                "permission_pending_records": global_counts["permission_pending"],
                "redistribution_pending_records": global_counts[
                    "redistribution_pending"
                ],
                "publication_pending_records": global_counts["publication_pending"],
                "deterministically_excluded_records": global_counts["excluded"],
                "scientifically_usable_observed_target_cells": usable_cells,
                "scientifically_usable_observed_target_cell_fraction": usable_cell_fraction,
                "candidate_observed_target_cells": global_counts[
                    "candidate_observed_target_cells"
                ],
                "five_category_records": {
                    name: global_counts[name] for name in category_names
                },
            },
            "retention_objective": {
                **objective,
                "minimum_scientifically_usable_records": int(
                    candidate_denominator * minimum_fraction + 0.999999999
                ),
                "scientifically_usable_record_objective_met": usable_fraction
                >= minimum_fraction,
                "scientifically_usable_target_cell_objective_met": usable_cell_fraction
                >= minimum_fraction,
            },
            "artifacts": {
                "eligibility_records": build_artifact_record(
                    path=eligibility_path,
                    row_count=row_count,
                    grain="frozen_candidate_dual_dimension_eligibility",
                    schema_fields=ELIGIBILITY_SCHEMA.names,
                    storage_class="ignored_local_authority",
                    retention_rule="retain_until_explicit_reviewed_supersession",
                ),
                "source_blocker_matrix": build_artifact_record(
                    path=matrix_path,
                    row_count=len(matrix_rows),
                    grain="source_dimension_reason_disposition_count",
                    schema_fields=BLOCKER_MATRIX_SCHEMA.names,
                    storage_class="ignored_local_authority",
                    retention_rule="retain_until_explicit_reviewed_supersession",
                ),
                "source_reason_disposition_matrix": build_artifact_record(
                    path=category_reason_path,
                    row_count=len(category_reason_rows),
                    grain="source_disposition_reason_occurrence_count",
                    schema_fields=CATEGORY_REASON_SCHEMA.names,
                    storage_class="ignored_local_authority",
                    retention_rule="retain_until_explicit_reviewed_supersession",
                ),
                "source_reconciliation": build_artifact_record(
                    path=reconciliation_path,
                    row_count=len(reconciliation_rows),
                    grain="source_dual_dimension_reconciliation",
                    schema_fields=SOURCE_RECONCILIATION_SCHEMA.names,
                    storage_class="ignored_local_authority",
                    retention_rule="retain_until_explicit_reviewed_supersession",
                ),
            },
            "checks": {
                "raw_target_parents_opened": False,
                "scientific_and_permission_dimensions_orthogonal": True,
                "permission_pending_does_not_block_internal_provisional": True,
                "explicit_training_prohibition_blocks_internal_provisional": True,
                "formal_publication_release": False,
                "e16_evaluator_allowed": False,
                "e23_calibration_allowed": False,
            },
            "environment": {
                "python": platform.python_version(),
                "pyarrow": pa.__version__,
            },
        }
        manifest_path = staging / "internal_provisional_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        marker = {
            "status": "committed",
            "manifest": manifest_path.name,
            "manifest_sha256": sha256_path(manifest_path),
        }
        (staging / "PUBLICATION_COMMIT.json").write_text(
            json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _atomic_publish(staging, output_root)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


__all__ = [
    "InternalProvisionalError",
    "classify_internal_provisional_row",
    "run_internal_provisional_migration",
]
