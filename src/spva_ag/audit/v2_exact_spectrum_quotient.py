"""Build the exact-spectrum quotient and leakage authority without target reads."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import shutil
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from spva_ag.audit.v2_sample_audit_core import json_sha, sha256_path


class ExactSpectrumQuotientError(RuntimeError):
    """Raised when the frozen quotient contract cannot be reproduced."""


class _UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        while parent != self.parent[parent]:
            parent = self.parent[parent]
        while value != parent:
            next_value = self.parent[value]
            self.parent[value] = parent
            value = next_value
        return parent

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        low, high = sorted((left_root, right_root))
        self.parent[high] = low


def _load_yaml(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ExactSpectrumQuotientError("quotient config is not a mapping")
    binding = payload.get("extends")
    if binding is None:
        return payload
    if not isinstance(binding, Mapping):
        raise ExactSpectrumQuotientError("quotient config extension is invalid")
    base_name = str(binding.get("file") or "")
    relative = Path(base_name)
    if not base_name or relative.name != base_name or relative.is_absolute():
        raise ExactSpectrumQuotientError("quotient base config path is unsafe")
    base_path = path.parent / relative
    expected_sha256 = str(binding.get("sha256") or "")
    if not base_path.is_file() or sha256_path(base_path) != expected_sha256:
        raise ExactSpectrumQuotientError("quotient base config hash mismatch")
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if not isinstance(base, Mapping) or base.get("extends") is not None:
        raise ExactSpectrumQuotientError("quotient base config schema is invalid")
    overrides = payload.get("overrides")
    if not isinstance(overrides, Mapping):
        raise ExactSpectrumQuotientError("quotient config overrides are absent")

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
        raise ExactSpectrumQuotientError(f"manifest hash mismatch: {path.name}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ExactSpectrumQuotientError("manifest is not an object")
    return payload


def _artifact(root: Path, manifest: Mapping[str, Any], name: str) -> Path:
    artifacts = manifest.get("artifacts")
    record = artifacts.get(name) if isinstance(artifacts, Mapping) else None
    if not isinstance(record, Mapping):
        raise ExactSpectrumQuotientError(f"authority artifact absent: {name}")
    relative = Path(str(record.get("path") or ""))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ExactSpectrumQuotientError("authority artifact path is unsafe")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ExactSpectrumQuotientError("authority artifact escapes root")
    if (
        not path.is_file()
        or path.stat().st_size != int(record.get("bytes", -1))
        or sha256_path(path) != str(record.get("sha256") or "")
    ):
        raise ExactSpectrumQuotientError(f"authority artifact invalid: {name}")
    return path


def _stable_digest(schema: str, members: Iterable[str]) -> str:
    payload = {"schema": schema, "members": sorted(set(map(str, members)))}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _union_group(union_find: _UnionFind, values: Iterable[str]) -> int:
    unique = sorted(set(map(str, values)))
    if len(unique) < 2:
        return 0
    anchor = unique[0]
    for value in unique[1:]:
        union_find.union(anchor, value)
    return len(unique) - 1


def _artifact_record(path: Path, frame: pd.DataFrame, grain: str) -> dict[str, Any]:
    fields = list(frame.columns)
    return {
        "path": path.name,
        "sha256": sha256_path(path),
        "bytes": path.stat().st_size,
        "format": "parquet",
        "row_count": len(frame),
        "schema_fields": fields,
        "schema_sha256": json_sha(fields),
        "grain": grain,
        "storage_class": "ignored_local_authority",
    }


def _validate_supplemental_fingerprint_authority(
    manifest: Mapping[str, Any],
    observations: pd.DataFrame,
    near_components: pd.DataFrame,
    overlap_projection: pd.DataFrame,
    config: Mapping[str, Any],
) -> None:
    """Fail closed on supplemental source, schema, count, and row projection drift."""

    if (
        int(manifest.get("schema_version", -1)) != 1
        or manifest.get("status")
        != "completed_clivar_internal_provisional_training_semantics"
    ):
        raise ExactSpectrumQuotientError(
            "supplemental fingerprint authority is incomplete"
        )
    expected_counts = {
        "records": int(config["expected_records"]),
        "near_components": int(config["expected_near_components"]),
        "overlap_rows": int(config["expected_overlap_rows"]),
        "overlap_exact_normalized_spectrum_matches": int(
            config["expected_exact_overlap_matches"]
        ),
        "overlap_distinct_normalized_spectra": int(
            config["expected_distinct_overlap_pairs"]
        ),
    }
    manifest_counts = manifest.get("counts")
    if not isinstance(manifest_counts, Mapping) or any(
        int(manifest_counts.get(key, -1)) != value
        for key, value in expected_counts.items()
    ):
        raise ExactSpectrumQuotientError(
            "supplemental fingerprint manifest counts drifted"
        )
    if (
        len(observations) != expected_counts["records"]
        or len(near_components) != expected_counts["near_components"]
        or len(overlap_projection) != expected_counts["overlap_rows"]
    ):
        raise ExactSpectrumQuotientError(
            "supplemental fingerprint artifact counts drifted"
        )
    required_observation_columns = {
        "observation_id_sha256",
        "source_id",
        "target_semantics_id",
        "exact_sample_fingerprint_hmac_sha256",
        "exact_spectrum_fingerprint_hmac_sha256",
    }
    if missing := sorted(required_observation_columns - set(observations.columns)):
        raise ExactSpectrumQuotientError(
            f"supplemental fingerprint fields absent: {missing}"
        )
    if (
        observations["observation_id_sha256"].astype(str).duplicated().any()
        or set(observations["source_id"].astype(str))
        != {str(config["expected_source_id"])}
        or set(observations["target_semantics_id"].astype(str))
        != {str(config["expected_target_semantics_id"])}
    ):
        raise ExactSpectrumQuotientError(
            "supplemental fingerprint identity or semantics drifted"
        )
    required_overlap_columns = {
        "left_observation_id_sha256",
        "right_observation_id_sha256",
        "left_excel_row",
        "right_relative_path",
        "exact_normalized_spectrum_match",
    }
    if missing := sorted(required_overlap_columns - set(overlap_projection.columns)):
        raise ExactSpectrumQuotientError(
            f"supplemental overlap projection fields absent: {missing}"
        )
    if any(
        overlap_projection[column].astype(str).duplicated().any()
        for column in (
            "left_observation_id_sha256",
            "right_observation_id_sha256",
            "left_excel_row",
            "right_relative_path",
        )
    ):
        raise ExactSpectrumQuotientError(
            "supplemental overlap projection is not one-to-one"
        )
    supplemental_ids = set(observations["observation_id_sha256"].astype(str))
    if not set(overlap_projection["left_observation_id_sha256"].astype(str)) <= (
        supplemental_ids
    ):
        raise ExactSpectrumQuotientError(
            "supplemental overlap references an unknown left observation"
        )
    exact_matches = int(
        overlap_projection["exact_normalized_spectrum_match"].astype(bool).sum()
    )
    if (
        exact_matches != expected_counts["overlap_exact_normalized_spectrum_matches"]
        or len(overlap_projection) - exact_matches
        != expected_counts["overlap_distinct_normalized_spectra"]
    ):
        raise ExactSpectrumQuotientError(
            "supplemental overlap exact/distinct reconciliation drifted"
        )
    if "members" not in near_components:
        raise ExactSpectrumQuotientError(
            "supplemental near-component members are absent"
        )
    near_members = {
        str(member)
        for members in near_components["members"]
        for member in members
    }
    if not near_members <= supplemental_ids:
        raise ExactSpectrumQuotientError(
            "supplemental near component references an unknown observation"
        )


def _validate_quotient_reconciliation(
    counts: Mapping[str, Any],
    source_reconciliation: pd.DataFrame,
    minimum_scientifically_usable_records: int,
) -> None:
    """Fail closed when record or frozen target-cell accounting drifts."""

    candidate_records = int(counts["candidate_source_records"])
    usable_records = int(counts["scientifically_usable_source_records"])
    unresolved_records = int(counts["scientifically_unresolved"])
    representatives = int(counts["unique_exact_spectrum_representatives"])
    represented = int(counts["exact_spectrum_removed_multiplicity"])
    candidate_cells = int(counts["candidate_observed_target_cells"])
    usable_cells = int(counts["scientifically_usable_observed_target_cells"])
    unresolved_cells = int(counts["scientifically_unresolved_observed_target_cells"])
    representative_cells = int(counts["representative_observed_target_cells"])
    if candidate_records != usable_records + unresolved_records:
        raise ExactSpectrumQuotientError("candidate record reconciliation failed")
    if usable_records != representatives + represented:
        raise ExactSpectrumQuotientError("exact-spectrum record reconciliation failed")
    if candidate_cells != usable_cells + unresolved_cells:
        raise ExactSpectrumQuotientError("frozen target-cell reconciliation failed")
    if representative_cells > usable_cells:
        raise ExactSpectrumQuotientError("representative target-cell count is impossible")
    if usable_records < minimum_scientifically_usable_records:
        raise ExactSpectrumQuotientError(
            "scientific record retention objective is not met"
        )
    source_to_count = {
        "candidate_source_records": "candidate_source_records",
        "scientifically_usable_source_records": "scientifically_usable_source_records",
        "unique_exact_spectrum_representatives": "unique_exact_spectrum_representatives",
        "exact_spectrum_removed_multiplicity": "exact_spectrum_removed_multiplicity",
        "scientifically_unresolved": "scientifically_unresolved",
        "candidate_observed_target_cells": "candidate_observed_target_cells",
        "scientifically_usable_observed_target_cells": (
            "scientifically_usable_observed_target_cells"
        ),
        "scientifically_unresolved_observed_target_cells": (
            "scientifically_unresolved_observed_target_cells"
        ),
        "representative_observed_target_cells": "representative_observed_target_cells",
    }
    for source_column, count_key in source_to_count.items():
        observed = int(
            pd.to_numeric(source_reconciliation[source_column], errors="raise").sum()
        )
        if observed != int(counts[count_key]):
            raise ExactSpectrumQuotientError(
                f"source reconciliation failed: {source_column}"
            )


def build_exact_spectrum_quotient_tables(
    eligibility: pd.DataFrame,
    observations: pd.DataFrame,
    near_components: pd.DataFrame,
    cached_record_ids: set[str],
    target_semantics_by_source: Mapping[str, str],
    conservative_overlap_candidates: pd.DataFrame | None = None,
    targeted_overlap_sources: tuple[str, ...] = (),
) -> dict[str, pd.DataFrame | dict[str, Any]]:
    """Return deterministic record, representative, component, and summary tables."""

    required_eligibility = {
        "record_id",
        "source_id",
        "observed_target_cells",
        "permanent_e16_exclusion",
        "scientific_record_eligibility",
    }
    required_observations = {
        "observation_id_sha256",
        "source_id",
        "exact_sample_fingerprint_hmac_sha256",
        "exact_spectrum_fingerprint_hmac_sha256",
    }
    if missing := sorted(required_eligibility - set(eligibility.columns)):
        raise ExactSpectrumQuotientError(f"eligibility fields absent: {missing}")
    if missing := sorted(required_observations - set(observations.columns)):
        raise ExactSpectrumQuotientError(f"observation fields absent: {missing}")
    eligibility = eligibility.copy()
    observations = observations.copy()
    eligibility["record_id"] = eligibility["record_id"].astype(str)
    observations["observation_id_sha256"] = observations[
        "observation_id_sha256"
    ].astype(str)
    if eligibility["record_id"].duplicated().any():
        raise ExactSpectrumQuotientError("eligibility record IDs are duplicated")
    if observations["observation_id_sha256"].duplicated().any():
        raise ExactSpectrumQuotientError("observation record IDs are duplicated")
    for column in (
        "exact_sample_fingerprint_hmac_sha256",
        "exact_spectrum_fingerprint_hmac_sha256",
    ):
        values = observations[column].astype(str)
        if not values.str.fullmatch(r"[0-9a-f]{64}").all():
            raise ExactSpectrumQuotientError(f"invalid frozen fingerprint: {column}")
    observed_sources = set(observations["source_id"].astype(str))
    missing_semantics = sorted(observed_sources - set(target_semantics_by_source))
    if missing_semantics:
        raise ExactSpectrumQuotientError(
            f"target semantics absent for frozen source(s): {missing_semantics}"
        )
    if any(not str(value).strip() for value in target_semantics_by_source.values()):
        raise ExactSpectrumQuotientError("target semantics identifiers must be nonempty")
    observations["target_semantics_id"] = observations["source_id"].astype(str).map(
        target_semantics_by_source
    )
    observations["normalized_spectrum_identity"] = [
        _stable_digest(
            "v2_normalized_spectrum_identity_v1",
            [str(semantics), str(fingerprint)],
        )
        for semantics, fingerprint in zip(
            observations["target_semantics_id"],
            observations["exact_spectrum_fingerprint_hmac_sha256"],
            strict=True,
        )
    ]

    science = eligibility["scientific_record_eligibility"].astype(bool)
    eligible_ids = set(eligibility.loc[science, "record_id"])
    observation_ids = set(observations["observation_id_sha256"])
    if not eligible_ids.issubset(observation_ids):
        raise ExactSpectrumQuotientError(
            "scientifically eligible records lack unified exact-spectrum fingerprints"
        )
    fingerprint_columns = observations[
        [
            "observation_id_sha256",
            "target_semantics_id",
            "exact_sample_fingerprint_hmac_sha256",
            "exact_spectrum_fingerprint_hmac_sha256",
            "normalized_spectrum_identity",
        ]
    ].rename(
        columns={
            "observation_id_sha256": "record_id",
            "exact_sample_fingerprint_hmac_sha256": "exact_sample_fingerprint",
            "exact_spectrum_fingerprint_hmac_sha256": "exact_spectrum_fingerprint",
        }
    )
    joined = eligibility.merge(
        fingerprint_columns,
        on="record_id",
        how="left",
        validate="one_to_one",
    )
    eligible = joined.loc[joined["scientific_record_eligibility"].astype(bool)].copy()
    if eligible[["exact_sample_fingerprint", "exact_spectrum_fingerprint"]].isna().any().any():
        raise ExactSpectrumQuotientError("eligible fingerprint join is incomplete")

    all_spectrum_nodes = sorted(observations["normalized_spectrum_identity"].unique())
    union_find = _UnionFind(all_spectrum_nodes)
    same_sample_distinct_nodes: set[str] = set()
    exact_sample_edges = 0
    for sample_fingerprint, group in observations.groupby(
        "exact_sample_fingerprint_hmac_sha256", sort=True
    ):
        nodes = group["normalized_spectrum_identity"].astype(str).unique()
        if len(nodes) > 1:
            same_sample_distinct_nodes.update(map(str, nodes))
        exact_sample_edges += _union_group(union_find, nodes)

    conservative_overlap_candidates = (
        pd.DataFrame(columns=["right_relative_path", "left_excel_row"])
        if conservative_overlap_candidates is None
        else conservative_overlap_candidates.copy()
    )
    if not conservative_overlap_candidates.empty:
        required_overlap = {"right_relative_path", "left_excel_row"}
        if missing := sorted(required_overlap - set(conservative_overlap_candidates.columns)):
            raise ExactSpectrumQuotientError(
                f"conservative overlap fields absent: {missing}"
            )
        if conservative_overlap_candidates["left_excel_row"].duplicated().any():
            raise ExactSpectrumQuotientError("CLIVAR overlap placeholders are duplicated")
        projection_columns = {
            "left_observation_id_sha256",
            "right_observation_id_sha256",
        }
        has_row_projection = projection_columns <= set(
            conservative_overlap_candidates.columns
        )
        if has_row_projection:
            for column in sorted(projection_columns):
                if conservative_overlap_candidates[column].astype(str).duplicated().any():
                    raise ExactSpectrumQuotientError(
                        f"CLIVAR overlap projection is not one-to-one: {column}"
                    )
        elif projection_columns.intersection(conservative_overlap_candidates.columns):
            raise ExactSpectrumQuotientError(
                "CLIVAR overlap projection is only partially specified"
            )
    else:
        has_row_projection = False
    right_paths = set(
        conservative_overlap_candidates.get(
            "right_relative_path", pd.Series(dtype=str)
        ).astype(str)
    )
    if right_paths and "source_relative_path" not in observations:
        raise ExactSpectrumQuotientError(
            "source_relative_path is required for conservative overlap projection"
        )
    observation_paths = (
        observations["source_relative_path"].astype(str)
        if "source_relative_path" in observations
        else pd.Series("", index=observations.index, dtype=str)
    )
    matched_right_paths = set(observation_paths) & right_paths
    if matched_right_paths != right_paths:
        raise ExactSpectrumQuotientError(
            "conservative overlap references an unknown SeaBASS parent"
        )
    projected_overlap_nodes: set[str] = set()
    row_projected_edges = 0
    if has_row_projection:
        left_ids = set(
            conservative_overlap_candidates["left_observation_id_sha256"].astype(str)
        )
        right_ids = set(
            conservative_overlap_candidates["right_observation_id_sha256"].astype(str)
        )
        if not (left_ids | right_ids) <= observation_ids:
            raise ExactSpectrumQuotientError(
                "CLIVAR overlap projection references an unknown observation"
            )
        record_to_node = pd.Series(
            observations["normalized_spectrum_identity"].astype(str).to_numpy(),
            index=observations["observation_id_sha256"].astype(str),
        )
        for row in conservative_overlap_candidates.itertuples(index=False):
            left_node = str(record_to_node.loc[str(row.left_observation_id_sha256)])
            right_node = str(record_to_node.loc[str(row.right_observation_id_sha256)])
            projected_overlap_nodes.update((left_node, right_node))
            if left_node != right_node:
                union_find.union(left_node, right_node)
                row_projected_edges += 1
    overlap_family_mask = observations["source_id"].astype(str).isin(
        targeted_overlap_sources
    )
    if not has_row_projection:
        overlap_family_mask |= observation_paths.isin(right_paths)
    overlap_family_nodes = observations.loc[
        overlap_family_mask, "normalized_spectrum_identity"
    ].astype(str).unique()
    overlap_family_nodes = sorted(
        set(map(str, overlap_family_nodes)) | projected_overlap_nodes
    )
    conservative_overlap_edges = _union_group(union_find, overlap_family_nodes)

    record_to_spectrum = pd.Series(
        observations["normalized_spectrum_identity"].astype(str).to_numpy(),
        index=observations["observation_id_sha256"].astype(str),
    )
    near_record_ids: set[str] = set()
    near_edges = 0
    for members in near_components.get("members", pd.Series(dtype=object)):
        member_ids = list(map(str, members))
        unknown = set(member_ids) - observation_ids
        if unknown:
            raise ExactSpectrumQuotientError("near component references unknown records")
        near_record_ids.update(member_ids)
        nodes = record_to_spectrum.loc[member_ids].astype(str).unique()
        near_edges += _union_group(union_find, nodes)

    components_by_root: dict[str, list[str]] = defaultdict(list)
    for node in all_spectrum_nodes:
        components_by_root[union_find.find(node)].append(node)
    component_id_by_node: dict[str, str] = {}
    all_component_size_by_node: dict[str, int] = {}
    for nodes in components_by_root.values():
        component_id = _stable_digest("v2_exact_spectrum_quotient_component_v1", nodes)
        for node in nodes:
            component_id_by_node[node] = component_id
            all_component_size_by_node[node] = len(nodes)

    canonical_by_spectrum: dict[str, str] = {}
    primary_sample_by_spectrum: dict[str, str] = {}
    eligible_multiplicity: dict[str, int] = {}
    for spectrum_identity, group in eligible.groupby(
        "normalized_spectrum_identity", sort=True
    ):
        record_ids = sorted(group["record_id"].astype(str))
        cached = sorted(set(record_ids) & cached_record_ids)
        canonical_by_spectrum[str(spectrum_identity)] = (
            cached[0] if cached else record_ids[0]
        )
        primary_sample_by_spectrum[str(spectrum_identity)] = min(
            group["exact_sample_fingerprint"].astype(str)
        )
        eligible_multiplicity[str(spectrum_identity)] = len(record_ids)

    eligible["canonical_record_id"] = eligible["normalized_spectrum_identity"].map(
        canonical_by_spectrum
    )
    eligible["is_exact_spectrum_representative"] = (
        eligible["record_id"] == eligible["canonical_record_id"]
    )
    representatives = eligible.loc[
        eligible["is_exact_spectrum_representative"]
    ].copy()
    representatives["sample_group_id"] = representatives[
        "normalized_spectrum_identity"
    ].map(primary_sample_by_spectrum)
    group_sizes = representatives.groupby("sample_group_id")[
        "normalized_spectrum_identity"
    ].nunique()
    representatives["sample_group_distinct_spectrum_count"] = representatives[
        "sample_group_id"
    ].map(group_sizes).astype("int64")
    representatives["sample_group_weight"] = (
        1.0 / representatives["sample_group_distinct_spectrum_count"].astype(float)
    )
    representatives["exact_spectrum_multiplicity"] = representatives[
        "normalized_spectrum_identity"
    ].map(eligible_multiplicity).astype("int64")
    representatives["quotient_leakage_component_id"] = representatives[
        "normalized_spectrum_identity"
    ].map(component_id_by_node)
    representatives["quotient_component_all_fingerprint_count"] = representatives[
        "normalized_spectrum_identity"
    ].map(all_component_size_by_node).astype("int64")

    near_spectrum_nodes = set(record_to_spectrum.loc[sorted(near_record_ids)].astype(str))
    representatives["same_sample_distinct_spectrum"] = representatives[
        "normalized_spectrum_identity"
    ].astype(str).isin(same_sample_distinct_nodes)
    representatives["near_overlap_grouped"] = representatives[
        "normalized_spectrum_identity"
    ].astype(str).isin(near_spectrum_nodes)
    representatives["cache_reused"] = representatives["record_id"].isin(cached_record_ids)
    representatives["training_representative"] = True

    # Verify the weighting contract independently of row ordering.
    sums = representatives.groupby("sample_group_id")["sample_group_weight"].sum()
    if not ((sums - 1.0).abs() <= 1.0e-12).all():
        raise ExactSpectrumQuotientError("sample-group weights do not sum to one")

    record_dispositions = joined[
        ["record_id", "source_id", "scientific_record_eligibility"]
    ].copy()
    record_dispositions = record_dispositions.merge(
        eligible[
            [
                "record_id",
                "exact_sample_fingerprint",
                "exact_spectrum_fingerprint",
                "normalized_spectrum_identity",
                "canonical_record_id",
                "is_exact_spectrum_representative",
            ]
        ],
        on="record_id",
        how="left",
        validate="one_to_one",
    )
    rep_flags = representatives.set_index("record_id")
    record_dispositions["exact_spectrum_represented"] = (
        record_dispositions["scientific_record_eligibility"].astype(bool)
        & ~record_dispositions["is_exact_spectrum_representative"].eq(True)
    )
    record_dispositions["same_sample_distinct_spectrum"] = (
        record_dispositions["record_id"]
        .map(rep_flags["same_sample_distinct_spectrum"])
        .eq(True)
    )
    record_dispositions["near_overlap_grouped"] = (
        record_dispositions["record_id"]
        .map(rep_flags["near_overlap_grouped"])
        .eq(True)
    )
    record_dispositions["scientifically_unresolved"] = ~record_dispositions[
        "scientific_record_eligibility"
    ].astype(bool)
    conditions = [
        record_dispositions["scientifically_unresolved"],
        record_dispositions["exact_spectrum_represented"],
        record_dispositions["same_sample_distinct_spectrum"],
        record_dispositions["near_overlap_grouped"],
    ]
    labels = [
        "scientifically_unresolved",
        "exact_spectrum_represented",
        "same_sample_distinct_spectrum",
        "near_overlap_grouped",
    ]
    record_dispositions["primary_disposition"] = "unique_spectrum_retained"
    for condition, label in reversed(list(zip(conditions, labels, strict=True))):
        record_dispositions.loc[condition, "primary_disposition"] = label

    eligible_component_counts = representatives.groupby(
        "quotient_leakage_component_id", sort=True
    ).agg(
        unique_exact_spectrum_representatives=("record_id", "size"),
        scientifically_usable_source_records=("exact_spectrum_multiplicity", "sum"),
        observed_target_cells=("observed_target_cells", "sum"),
        sample_group_weight=("sample_group_weight", "sum"),
        source_count=("source_id", "nunique"),
    ).reset_index()
    component_sources = representatives.groupby("quotient_leakage_component_id")[
        "source_id"
    ].agg(lambda values: sorted(set(map(str, values))))
    eligible_component_counts["source_ids"] = eligible_component_counts[
        "quotient_leakage_component_id"
    ].map(component_sources)

    source_rows: list[dict[str, Any]] = []
    for source_id, source_eligibility in joined.groupby("source_id", sort=True):
        source_dispositions = record_dispositions.loc[
            record_dispositions["source_id"] == source_id
        ]
        source_representatives = representatives.loc[
            representatives["source_id"] == source_id
        ]
        source_science = source_eligibility[
            "scientific_record_eligibility"
        ].astype(bool)
        source_candidate_cells = pd.to_numeric(
            source_eligibility["observed_target_cells"], errors="coerce"
        ).fillna(0)
        source_rows.append(
            {
                "source_id": str(source_id),
                "candidate_source_records": len(source_eligibility),
                "scientifically_usable_source_records": int(source_science.sum()),
                "unique_exact_spectrum_representatives": len(source_representatives),
                "exact_spectrum_removed_multiplicity": int(
                    source_dispositions["exact_spectrum_represented"].sum()
                ),
                "same_sample_distinct_retained": int(
                    source_representatives["same_sample_distinct_spectrum"].sum()
                ),
                "near_overlap_retained": int(
                    source_representatives["near_overlap_grouped"].sum()
                ),
                "scientifically_unresolved": int((~source_science).sum()),
                "candidate_observed_target_cells": int(source_candidate_cells.sum()),
                "scientifically_usable_observed_target_cells": int(
                    source_candidate_cells.loc[source_science].sum()
                ),
                "scientifically_unresolved_observed_target_cells": int(
                    source_candidate_cells.loc[~source_science].sum()
                ),
                "representative_observed_target_cells": int(
                    pd.to_numeric(
                        source_representatives["observed_target_cells"], errors="coerce"
                    ).fillna(0).sum()
                ),
                "cached_representatives": int(source_representatives["cache_reused"].sum()),
                "incremental_target_records": int((~source_representatives["cache_reused"]).sum()),
                "incremental_parent_files": int(
                    source_representatives.loc[
                        ~source_representatives["cache_reused"], "source_relative_path"
                    ].nunique()
                ),
            }
        )
    source_reconciliation = pd.DataFrame(source_rows)
    bco_927300 = representatives.loc[
        representatives["source_id"].astype(str).eq("bco_dmo_927300")
    ]

    counts = {
        "candidate_source_records": len(eligibility),
        "scientifically_usable_source_records": len(eligible),
        "scientifically_usable_source_record_fraction": len(eligible) / len(eligibility),
        "unique_exact_spectrum_representatives": len(representatives),
        "exact_spectrum_removed_multiplicity": len(eligible) - len(representatives),
        "same_sample_distinct_retained": int(
            representatives["same_sample_distinct_spectrum"].sum()
        ),
        "near_overlap_retained": int(representatives["near_overlap_grouped"].sum()),
        "near_only_retained": int(
            (
                representatives["near_overlap_grouped"]
                & ~representatives["same_sample_distinct_spectrum"]
            ).sum()
        ),
        "scientifically_unresolved": int((~science).sum()),
        "quotient_component_count": len(eligible_component_counts),
        "maximum_quotient_component_unique_spectra": int(
            eligible_component_counts["unique_exact_spectrum_representatives"].max()
        ),
        "maximum_quotient_component_source_records": int(
            eligible_component_counts["scientifically_usable_source_records"].max()
        ),
        "all_frozen_unique_normalized_spectrum_nodes": len(all_spectrum_nodes),
        "exact_sample_projected_union_edges": exact_sample_edges,
        "near_projected_union_edges": near_edges,
        "conservative_overlap_projected_union_edges": conservative_overlap_edges,
        "clivar_seabass_row_projected_distinct_spectrum_edges": row_projected_edges,
        "conservative_overlap_family_unique_spectrum_nodes": len(overlap_family_nodes),
        "clivar_overlap_placeholders": len(conservative_overlap_candidates),
        "clivar_overlap_left_observations_projected": (
            len(conservative_overlap_candidates) if has_row_projection else 0
        ),
        "clivar_overlap_seabass_parent_files": len(right_paths),
        "bco_927300_representatives": len(bco_927300),
        "bco_927300_quotient_components": int(
            bco_927300["quotient_leakage_component_id"].nunique()
        ),
        "bco_927300_permanent_e16_exclusions": int(
            bco_927300["permanent_e16_exclusion"].astype(bool).sum()
        ),
        "cached_unique_spectrum_representatives": int(representatives["cache_reused"].sum()),
        "incremental_target_records_to_materialize": int((~representatives["cache_reused"]).sum()),
        "incremental_parent_files": int(
            representatives.loc[
                ~representatives["cache_reused"], "source_relative_path"
            ].nunique()
        ),
        "candidate_observed_target_cells": int(
            pd.to_numeric(
                eligibility["observed_target_cells"], errors="coerce"
            ).fillna(0).sum()
        ),
        "scientifically_usable_observed_target_cells": int(
            pd.to_numeric(eligible["observed_target_cells"], errors="coerce").fillna(0).sum()
        ),
        "scientifically_unresolved_observed_target_cells": int(
            pd.to_numeric(
                joined.loc[~science, "observed_target_cells"], errors="coerce"
            ).fillna(0).sum()
        ),
        "representative_observed_target_cells": int(
            pd.to_numeric(representatives["observed_target_cells"], errors="coerce").fillna(0).sum()
        ),
    }
    return {
        "record_dispositions": record_dispositions.sort_values("record_id").reset_index(drop=True),
        "unique_spectrum_representatives": representatives.sort_values(
            ["quotient_leakage_component_id", "exact_spectrum_fingerprint", "record_id"]
        ).reset_index(drop=True),
        "quotient_components": eligible_component_counts.sort_values(
            "quotient_leakage_component_id"
        ).reset_index(drop=True),
        "source_reconciliation": source_reconciliation,
        "counts": counts,
    }


def run_exact_spectrum_quotient(
    *,
    config_path: Path,
    eligibility_root: Path,
    fingerprint_root: Path,
    baseline_model_view_root: Path,
    conservative_overlap_root: Path,
    supplemental_fingerprint_root: Path | None = None,
    output_root: Path,
) -> dict[str, Any]:
    config = _load_yaml(config_path)
    eligibility_config = config["scientific_eligibility_authority"]
    fingerprint_config = config["frozen_fingerprint_authority"]
    baseline_config = config["baseline_model_view_cache"]
    overlap_config = config["conservative_overlap_authority"]
    supplemental_config = config.get("supplemental_fingerprint_authority")
    eligibility_manifest_path = eligibility_root / str(eligibility_config["manifest"])
    eligibility_manifest = _verify_manifest(
        eligibility_manifest_path, str(eligibility_config["manifest_sha256"])
    )
    fingerprint_manifest_path = fingerprint_root / str(fingerprint_config["manifest"])
    fingerprint_manifest = _verify_manifest(
        fingerprint_manifest_path, str(fingerprint_config["manifest_sha256"])
    )
    if str(fingerprint_manifest.get("implementation_sha256")) != str(
        fingerprint_config["implementation_sha256"]
    ):
        raise ExactSpectrumQuotientError("fingerprint implementation binding drifted")
    baseline_manifest_path = baseline_model_view_root / str(baseline_config["manifest"])
    baseline_manifest = _verify_manifest(
        baseline_manifest_path, str(baseline_config["manifest_sha256"])
    )
    overlap_manifest_path = conservative_overlap_root / str(overlap_config["manifest"])
    overlap_manifest = _verify_manifest(
        overlap_manifest_path, str(overlap_config["manifest_sha256"])
    )
    supplemental_manifest_path: Path | None = None
    supplemental_manifest: Mapping[str, Any] | None = None
    if supplemental_config is not None:
        if supplemental_fingerprint_root is None or not isinstance(
            supplemental_config, Mapping
        ):
            raise ExactSpectrumQuotientError(
                "supplemental fingerprint authority is configured but absent"
            )
        supplemental_manifest_path = supplemental_fingerprint_root / str(
            supplemental_config["manifest"]
        )
        supplemental_manifest = _verify_manifest(
            supplemental_manifest_path,
            str(supplemental_config["manifest_sha256"]),
        )
    eligibility_path = _artifact(
        eligibility_root,
        eligibility_manifest,
        str(eligibility_config["eligibility_artifact"]),
    )
    observations_path = _artifact(
        fingerprint_root,
        fingerprint_manifest,
        str(fingerprint_config["observations_artifact"]),
    )
    near_path = _artifact(
        fingerprint_root,
        fingerprint_manifest,
        str(fingerprint_config["near_components_artifact"]),
    )
    if sha256_path(observations_path) != str(fingerprint_config["observations_sha256"]):
        raise ExactSpectrumQuotientError("observation fingerprint artifact drifted")
    if sha256_path(near_path) != str(fingerprint_config["near_components_sha256"]):
        raise ExactSpectrumQuotientError("near-component artifact drifted")
    baseline_samples_path = _artifact(
        baseline_model_view_root,
        baseline_manifest,
        str(baseline_config["samples_artifact"]),
    )
    overlap_candidates_path = _artifact(
        conservative_overlap_root,
        overlap_manifest,
        str(overlap_config["candidates_artifact"]),
    )
    if sha256_path(overlap_candidates_path) != str(overlap_config["candidates_sha256"]):
        raise ExactSpectrumQuotientError("CLIVAR overlap candidate artifact drifted")
    eligibility = pd.read_parquet(eligibility_path)
    observations = pd.read_parquet(
        observations_path,
        columns=[
            "observation_id_sha256",
            "source_id",
            "source_relative_path",
            "exact_sample_fingerprint_hmac_sha256",
            "exact_spectrum_fingerprint_hmac_sha256",
        ],
    )
    near_components = pd.read_parquet(near_path, columns=["members"])
    overlap_candidates = pd.read_json(overlap_candidates_path, lines=True)
    target_semantics = {
        str(key): str(value)
        for key, value in fingerprint_config["target_semantics_by_source"].items()
    }
    if supplemental_manifest is not None:
        assert supplemental_fingerprint_root is not None
        assert isinstance(supplemental_config, Mapping)
        supplemental_observations_path = _artifact(
            supplemental_fingerprint_root,
            supplemental_manifest,
            str(supplemental_config["observations_artifact"]),
        )
        supplemental_near_path = _artifact(
            supplemental_fingerprint_root,
            supplemental_manifest,
            str(supplemental_config["near_components_artifact"]),
        )
        supplemental_overlap_path = _artifact(
            supplemental_fingerprint_root,
            supplemental_manifest,
            str(supplemental_config["overlap_projection_artifact"]),
        )
        expected_hashes = {
            supplemental_observations_path: str(
                supplemental_config["observations_sha256"]
            ),
            supplemental_near_path: str(
                supplemental_config["near_components_sha256"]
            ),
            supplemental_overlap_path: str(
                supplemental_config["overlap_projection_sha256"]
            ),
        }
        if any(sha256_path(path) != digest for path, digest in expected_hashes.items()):
            raise ExactSpectrumQuotientError(
                "supplemental fingerprint artifact drifted"
            )
        supplemental_observations = pd.read_parquet(
            supplemental_observations_path,
            columns=[
                "observation_id_sha256",
                "source_id",
                "source_relative_path",
                "exact_sample_fingerprint_hmac_sha256",
                "exact_spectrum_fingerprint_hmac_sha256",
                "target_semantics_id",
            ],
        )
        supplemental_near = pd.read_parquet(
            supplemental_near_path, columns=["members"]
        )
        supplemental_overlap = pd.read_parquet(supplemental_overlap_path)
        _validate_supplemental_fingerprint_authority(
            supplemental_manifest,
            supplemental_observations,
            supplemental_near,
            supplemental_overlap,
            supplemental_config,
        )
        observations = pd.concat(
            [observations, supplemental_observations], ignore_index=True
        )
        near_components = pd.concat(
            [near_components, supplemental_near], ignore_index=True
        )
        overlap_candidates = supplemental_overlap
        target_semantics.update(
            {
                str(key): str(value)
                for key, value in supplemental_config[
                    "target_semantics_by_source"
                ].items()
            }
        )
    if len(overlap_candidates) != int(overlap_config["expected_clivar_placeholders"]):
        raise ExactSpectrumQuotientError("CLIVAR overlap placeholder count drifted")
    cached_record_ids = set(
        pd.read_parquet(baseline_samples_path, columns=["sample_id"])[
            "sample_id"
        ].astype(str)
    )
    tables = build_exact_spectrum_quotient_tables(
        eligibility,
        observations,
        near_components,
        cached_record_ids,
        target_semantics,
        overlap_candidates,
        tuple(map(str, overlap_config["targeted_source_members"])),
    )
    counts = dict(tables["counts"])
    if len(eligibility) != int(eligibility_config["expected_candidate_records"]):
        raise ExactSpectrumQuotientError("candidate record count drifted")
    if counts["scientifically_usable_source_records"] != int(
        eligibility_config["expected_scientifically_eligible_records"]
    ):
        raise ExactSpectrumQuotientError("scientific eligibility count drifted")
    if str(eligibility_manifest.get("scientific_evidence_manifest_sha256")) != str(
        eligibility_config["scientific_evidence_manifest_sha256"]
    ):
        raise ExactSpectrumQuotientError("scientific evidence binding drifted")
    if counts["cached_unique_spectrum_representatives"] != int(
        baseline_config["expected_cached_records"]
    ):
        raise ExactSpectrumQuotientError("baseline cache coverage drifted")
    expected_927300 = int(overlap_config["expected_bco_927300_records"])
    if (
        counts["bco_927300_representatives"] != expected_927300
        or counts["bco_927300_permanent_e16_exclusions"] != expected_927300
        or counts["bco_927300_quotient_components"] != 1
    ):
        raise ExactSpectrumQuotientError(
            "BCO-DMO 927300 overlap/E16 containment drifted"
        )
    objective = config["retention_objective"]
    _validate_quotient_reconciliation(
        counts,
        tables["source_reconciliation"],
        int(objective["minimum_scientifically_usable_records"]),
    )
    objective_met = counts["scientifically_usable_source_records"] >= int(
        objective["minimum_scientifically_usable_records"]
    )
    if output_root.exists():
        raise ExactSpectrumQuotientError("output authority exists; overwrite refused")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.", dir=output_root.parent)
    )
    try:
        artifacts: dict[str, Any] = {}
        grains = {
            "record_dispositions": "candidate_record_exact_spectrum_quotient_disposition",
            "unique_spectrum_representatives": "unique_exact_spectrum_training_representative",
            "quotient_components": "projected_exact_sample_near_quotient_component",
            "source_reconciliation": "source_exact_spectrum_quotient_reconciliation",
        }
        for name, grain in grains.items():
            frame = tables[name]
            assert isinstance(frame, pd.DataFrame)
            path = staging / f"{name}.parquet"
            pq.write_table(
                pa.Table.from_pandas(frame, preserve_index=False),
                path,
                compression="zstd",
            )
            artifacts[name] = _artifact_record(path, frame, grain)
        observed_denominator = int(objective["observed_target_cell_denominator"])
        manifest = {
            "schema_version": 1,
            "artifact_id": str(config["artifact_id"]),
            "status": "completed_exact_spectrum_quotient_authority",
            "release_tier": "internal_provisional_permission_pending",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_sha256": sha256_path(config_path),
            "implementation_sha256": json_sha(
                {
                    "build": inspect.getsource(build_exact_spectrum_quotient_tables),
                    "reconcile": inspect.getsource(_validate_quotient_reconciliation),
                    "validate_supplemental": inspect.getsource(
                        _validate_supplemental_fingerprint_authority
                    ),
                    "run": inspect.getsource(run_exact_spectrum_quotient),
                }
            ),
            "parents": {
                "scientific_eligibility_manifest_sha256": sha256_path(
                    eligibility_manifest_path
                ),
                "fingerprint_manifest_sha256": sha256_path(fingerprint_manifest_path),
                "baseline_model_view_manifest_sha256": sha256_path(
                    baseline_manifest_path
                ),
                "conservative_overlap_manifest_sha256": sha256_path(
                    overlap_manifest_path
                ),
                "supplemental_fingerprint_manifest_sha256": (
                    sha256_path(supplemental_manifest_path)
                    if supplemental_manifest_path is not None
                    else None
                ),
            },
            "fingerprint_contract": {
                "encoding": str(fingerprint_config["fingerprint_contract"]),
                "interpretation": str(fingerprint_config["interpretation"]),
                "target_semantics_by_source": dict(
                    target_semantics
                ),
                "complete_wavelength_target_pairs_required": True,
                "raw_target_parents_opened": False,
            },
            "counts": counts,
            "retention_objective": {
                **dict(objective),
                "scientifically_usable_record_objective_met": objective_met,
                "scientifically_usable_observed_target_cell_fraction": counts[
                    "scientifically_usable_observed_target_cells"
                ]
                / observed_denominator,
            },
            "checks": {
                "only_exact_spectrum_removed": True,
                "same_sample_distinct_spectra_retained": True,
                "near_overlap_only_groups_leakage": True,
                "graph_built_before_scientific_filter": True,
                "unresolved_bridge_edges_retained": True,
                "clivar_overlap_placeholders_retained": counts[
                    "clivar_overlap_placeholders"
                ]
                == int(overlap_config["expected_clivar_placeholders"]),
                "bco_927300_overlap_family_retained": counts[
                    "bco_927300_quotient_components"
                ]
                == 1,
                "bco_927300_permanent_e16_exclusion": counts[
                    "bco_927300_permanent_e16_exclusions"
                ]
                == expected_927300,
                "sample_group_weight_sums_equal_one": True,
                "record_and_frozen_target_cell_reconciliation": True,
                "near_component_normalized_to_one": False,
                "raw_target_values_written": False,
                "formal_publication_release": False,
                "e16_evaluator_allowed": False,
                "e23_calibration_allowed": False,
            },
            "artifacts": artifacts,
        }
        manifest_path = staging / "exact_spectrum_quotient_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(staging, output_root)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


__all__ = [
    "ExactSpectrumQuotientError",
    "build_exact_spectrum_quotient_tables",
    "run_exact_spectrum_quotient",
]
