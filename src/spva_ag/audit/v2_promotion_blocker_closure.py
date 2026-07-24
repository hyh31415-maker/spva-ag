"""Evidence-bound blocker closure and covariate authority for v2 wave 1.

The wave reads the frozen r5 promotion decisions and frozen metadata/sample
authorities.  It performs one opaque byte-hash scan of the affected parent but
never parses or persists target values.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from spva_ag.audit.v2_sample_audit_core import (
    build_artifact_record,
    json_sha,
    sha256_path,
    validate_repo_external_subroot,
)


class ClosureError(RuntimeError):
    """Raised when a closure or covariate authority invariant fails."""


PUBLICATION_COMMIT_MARKER = "PUBLICATION_COMMIT.json"

PRIORITY_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("blocker_code", pa.string()),
        ("affected_records", pa.int64()),
        ("unresolved_source_records", pa.int64()),
        ("coverage_fraction", pa.float64()),
        ("universal_for_unresolved_source", pa.bool_()),
        ("source_blocker_count", pa.int64()),
        ("minimum_blockers_per_record", pa.int64()),
        ("priority_tier", pa.int64()),
        ("priority_rank", pa.int64()),
        ("wave1_action", pa.string()),
        ("closure_status", pa.string()),
    ]
)

CLOSURE_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("source_id", pa.string()),
        ("blocker_code", pa.string()),
        ("closure_status", pa.string()),
        ("evidence_bundle_id", pa.string()),
        ("parent_promotion_manifest_sha256", pa.string()),
        ("source_version", pa.string()),
        ("source_sha256", pa.string()),
        ("snapshot_equivalence", pa.string()),
        ("permission_and_license", pa.string()),
        ("bibliography_key", pa.string()),
        ("target_unit", pa.string()),
        ("napierian_decadic_semantics", pa.string()),
        ("measurement", pa.string()),
        ("filtration", pa.string()),
        ("blank_correction", pa.string()),
        ("baseline_correction", pa.string()),
        ("protocol", pa.string()),
        ("duplicate_near_duplicate_evidence", pa.string()),
        ("candidate_leakage_component_id", pa.string()),
        ("cross_partition_allowed", pa.bool_()),
        ("permanent_e16_exclusion", pa.bool_()),
        ("evidence_complete", pa.bool_()),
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
        ("wave1_status", pa.string()),
    ]
)

COVARIATE_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("year", pa.int64()),
        ("month", pa.int64()),
        ("day_of_year", pa.int64()),
        ("season_sin", pa.float64()),
        ("season_cos", pa.float64()),
        ("longitude_sin", pa.float64()),
        ("longitude_cos", pa.float64()),
        ("latitude_abs", pa.float64()),
        ("log1p_depth", pa.float64()),
        ("surface_flag", pa.bool_()),
    ]
)


def _load_config(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise ClosureError("wave-1 closure config schema is invalid")
    execution = payload["execution"]
    forbidden = (
        "raw_target_parent_content_parsing_allowed",
        "formal_split_creation_allowed",
        "training_allowed",
        "e16_evaluator_allowed",
        "e23_calibration_allowed",
    )
    if any(bool(execution[name]) for name in forbidden):
        raise ClosureError("wave-1 execution boundary was widened")
    if execution["opaque_parent_hash_scan_allowed"] is not True:
        raise ClosureError("opaque affected-parent hash scan must remain explicit")
    return payload


def _safe_local_root(
    *, repo_root: Path, local_root: Path, output: Path, relative_root: str
) -> Path:
    return validate_repo_external_subroot(
        repo_root=repo_root,
        local_root=local_root,
        path=output,
        allowed_relative_root=Path(relative_root),
    )


def _verify_file(root: Path, relative: str, expected_sha256: str) -> Path:
    relative_path = Path(relative)
    if (
        not relative_path.parts
        or relative_path.is_absolute()
        or ".." in relative_path.parts
    ):
        raise ClosureError("authority file path is unsafe")
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ClosureError("authority file escapes its frozen root")
    if not path.is_file() or sha256_path(path) != expected_sha256:
        raise ClosureError(f"frozen authority file hash mismatch: {relative}")
    return path


def _verify_frozen_authority(
    local_root: Path, authority: Mapping[str, Any]
) -> tuple[Path, Mapping[str, Any]]:
    root = local_root / str(authority["relative_dir"])
    manifest_path = root / str(authority["manifest"])
    if (
        not root.is_dir()
        or not manifest_path.is_file()
        or sha256_path(manifest_path) != str(authority["manifest_sha256"])
    ):
        raise ClosureError("frozen authority manifest binding failed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, expected in authority.get("required_files", {}).items():
        _verify_file(root, str(relative), str(expected))
    return root, manifest


def _verify_parent_promotion(
    local_root: Path, authority: Mapping[str, Any]
) -> tuple[Path, Mapping[str, Any]]:
    root = local_root / str(authority["relative_dir"])
    manifest_path = root / str(authority["manifest"])
    if (
        not root.is_dir()
        or not manifest_path.is_file()
        or sha256_path(manifest_path) != str(authority["manifest_sha256"])
    ):
        raise ClosureError("parent promotion manifest binding failed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    transaction = manifest.get("publication_transaction")
    if (
        not isinstance(transaction, Mapping)
        or transaction.get("commit_marker_required") is not True
        or str(transaction.get("commit_marker")) != PUBLICATION_COMMIT_MARKER
    ):
        raise ClosureError("parent promotion publication contract is incomplete")
    marker_path = root / PUBLICATION_COMMIT_MARKER
    if not marker_path.is_file():
        raise ClosureError("parent promotion publication marker is absent")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    candidate_manifest_sha256 = str(
        marker.get("candidate_model_view_manifest_sha256") or ""
    )
    if (
        str(marker.get("status")) != "committed"
        or str(marker.get("bundle_id")) != str(transaction.get("bundle_id"))
        or str(marker.get("promotion_manifest_sha256"))
        != str(authority["manifest_sha256"])
        or re.fullmatch(r"[0-9a-f]{64}", candidate_manifest_sha256) is None
    ):
        raise ClosureError("parent promotion publication marker binding failed")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise ClosureError("parent promotion artifact map is absent")
    for name in authority["required_artifacts"]:
        artifact = artifacts.get(str(name))
        if not isinstance(artifact, Mapping):
            raise ClosureError(f"parent promotion artifact is absent: {name}")
        relative = str(artifact.get("path") or "")
        path = _verify_file(root, relative, str(artifact["sha256"]))
        expected_bytes = artifact.get("bytes")
        if expected_bytes is not None and path.stat().st_size != int(expected_bytes):
            raise ClosureError(f"parent promotion artifact byte drift: {name}")
    return root, manifest


def _write_parquet(path: Path, rows: Sequence[Mapping[str, Any]], schema: pa.Schema) -> None:
    table = pa.Table.from_pylist(list(rows), schema=schema)
    pq.write_table(table, path, compression="zstd", write_statistics=True)


def _artifact(
    path: Path, *, row_count: int, grain: str, schema: pa.Schema
) -> dict[str, Any]:
    return build_artifact_record(
        path=path,
        row_count=row_count,
        grain=grain,
        schema_fields=schema.names,
        storage_class="ignored_local_authority",
        retention_rule=(
            "retain_non_destructively_until_explicit_reviewed_supersession"
        ),
    )


def _git_head(repo_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _stream_hashes(path: Path) -> tuple[int, str, str]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            sha256.update(chunk)
            md5.update(chunk)
    return size, sha256.hexdigest(), md5.hexdigest()


def _parse_bibliography_entry(text: str, citation_key: str) -> str:
    match = re.search(
        rf"(?ms)^@[A-Za-z]+\{{{re.escape(citation_key)},.*?(?=^@[A-Za-z]+\{{|\Z)",
        text,
    )
    if match is None:
        raise ClosureError(f"bibliography key is absent: {citation_key}")
    return match.group(0)


def _read_csv_row(path: Path, *, key: str, value: str) -> Mapping[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get(key) == value]
    if len(rows) != 1:
        raise ClosureError(f"expected exactly one metadata row for {value}")
    return rows[0]


def _derive_priority_matrix(
    promotion_path: Path,
    statistics_path: Path,
    reconciliation_path: Path,
    *,
    closed_source: str,
    closed_reasons: set[str],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    record_rows: list[dict[str, Any]] = []
    pair_counts: Counter[tuple[str, str]] = Counter()
    source_record_counts: Counter[str] = Counter()
    per_source_blocker_counts: dict[str, list[int]] = defaultdict(list)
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
        "permanent_e16_exclusion",
    ]
    parquet = pq.ParquetFile(promotion_path)
    for batch in parquet.iter_batches(columns=columns, batch_size=65536):
        for row in batch.to_pylist():
            source_id = str(row["source_id"])
            if str(row["promotion_status"]) != "unresolved_quarantine":
                continue
            reasons = sorted(set(map(str, row["unresolved_reason_codes"])))
            source_record_counts[source_id] += 1
            per_source_blocker_counts[source_id].append(len(reasons))
            for reason in reasons:
                pair_counts[(source_id, reason)] += 1
            row["unresolved_reason_codes"] = reasons
            record_rows.append(row)

    stats = pq.read_table(statistics_path).to_pylist()
    frozen_pairs = Counter(
        {
            (str(row["source_id"]), str(row["reason_code"])): int(
                row["record_count"]
            )
            for row in stats
            if str(row["promotion_status"]) == "unresolved_quarantine"
        }
    )
    if pair_counts != frozen_pairs:
        raise ClosureError("promotion records and source reason statistics disagree")

    reconciliation = pq.read_table(reconciliation_path).to_pylist()
    recon_by_source = {str(row["source_id"]): row for row in reconciliation}
    if sum(source_record_counts.values()) != sum(
        int(row["unresolved_quarantine"]) for row in reconciliation
    ):
        raise ClosureError("source reconciliation unresolved count drifted")
    if any(
        source_record_counts[source] != int(row["unresolved_quarantine"])
        for source, row in recon_by_source.items()
    ):
        raise ClosureError("per-source unresolved count drifted")

    blocker_sets: dict[str, set[str]] = defaultdict(set)
    for source, reason in pair_counts:
        blocker_sets[source].add(reason)

    def priority_tier(source: str) -> int:
        if source == closed_source:
            return 1
        if source.startswith("clivar_"):
            return 4
        if source.startswith("pangaea_"):
            return 3
        return 2

    ranked_sources = sorted(
        source_record_counts,
        key=lambda source: (
            priority_tier(source),
            min(per_source_blocker_counts[source]),
            len(blocker_sets[source]),
            -source_record_counts[source],
            source,
        ),
    )
    rank = {source: index + 1 for index, source in enumerate(ranked_sources)}
    matrix: list[dict[str, Any]] = []
    for (source, reason), count in sorted(pair_counts.items()):
        total = source_record_counts[source]
        closes = source == closed_source and reason in closed_reasons
        matrix.append(
            {
                "source_id": source,
                "blocker_code": reason,
                "affected_records": count,
                "unresolved_source_records": total,
                "coverage_fraction": count / total,
                "universal_for_unresolved_source": count == total,
                "source_blocker_count": len(blocker_sets[source]),
                "minimum_blockers_per_record": min(
                    per_source_blocker_counts[source]
                ),
                "priority_tier": priority_tier(source),
                "priority_rank": rank[source],
                "wave1_action": (
                    "close_with_hash_bound_evidence"
                    if closes
                    else "retain_unresolved"
                ),
                "closure_status": (
                    "closed_in_wave1" if closes else "not_closed_in_wave1"
                ),
            }
        )
    return matrix, record_rows, recon_by_source


def _verify_official_evidence(
    *,
    repo_root: Path,
    metadata_root: Path,
    web_root: Path,
    closure: Mapping[str, Any],
) -> tuple[Mapping[str, str], str, str]:
    source_id = str(closure["source_id"])
    metadata = _read_csv_row(
        metadata_root / "bco_nomad_seabass_official_metadata_summary.csv",
        key="source_id",
        value=source_id,
    )
    for name, expected in closure["official_metadata"].items():
        if str(metadata.get(str(name), "")) != str(expected):
            raise ClosureError(f"official metadata field drifted: {name}")

    html_path = web_root / "bco_dmo_927300_landing.html"
    html = html_path.read_text(encoding="utf-8")
    normalized_html = html.replace('\\"', '"')
    missing = [
        str(fragment)
        for fragment in closure["required_official_html_fragments"]
        if str(fragment) not in html and str(fragment) not in normalized_html
    ]
    if missing:
        raise ClosureError(f"official method evidence fragment is absent: {missing}")

    bibliography = closure["bibliography"]
    bibliography_path = repo_root / str(bibliography["relative_path"])
    bibliography_text = bibliography_path.read_text(encoding="utf-8")
    entry = _parse_bibliography_entry(
        bibliography_text, str(bibliography["citation_key"])
    )
    missing_bib = [
        str(fragment)
        for fragment in bibliography["required_fragments"]
        if str(fragment) not in entry
    ]
    if missing_bib:
        raise ClosureError(f"bibliography metadata is incomplete: {missing_bib}")
    return metadata, sha256_path(html_path), sha256_path(bibliography_path)


def _verify_sample_and_duplicate_evidence(
    *,
    unified_root: Path,
    closure: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    source_id = str(closure["source_id"])
    expected_count = int(closure["expected_records"])
    expected_path = str(closure["source_relative_path"])
    expected_parent = closure["local_parent"]
    semantics = closure["frozen_semantics"]
    columns = [
        "observation_id_sha256",
        "source_id",
        "source_version",
        "source_relative_path",
        "source_sha256",
        "datetime_utc",
        "latitude",
        "longitude",
        "depth_m",
        "raw_unit",
        "normalized_unit",
        "napierian_decadic_semantics",
        "measurement",
        "filtration",
        "blank_correction",
        "baseline_correction",
        "exact_sample_fingerprint_hmac_sha256",
        "exact_spectrum_fingerprint_hmac_sha256",
    ]
    observations_path = unified_root / "observations.parquet"
    observations = pq.ParquetFile(observations_path)
    selected: list[dict[str, Any]] = []
    for batch in observations.iter_batches(columns=columns, batch_size=65536):
        selected.extend(
            row
            for row in batch.to_pylist()
            if str(row["source_id"]) == source_id
        )
    if len(selected) != expected_count:
        raise ClosureError("wave-1 source record count drifted")
    for row in selected:
        if str(row["source_relative_path"]) != expected_path:
            raise ClosureError("wave-1 source parent path drifted")
        if str(row["source_sha256"]) != str(expected_parent["sha256"]):
            raise ClosureError("wave-1 record source hash drifted")
        for name, expected in semantics.items():
            if str(row[name]) != str(expected):
                raise ClosureError(f"frozen sample semantic drifted: {name}")

    parent: list[dict[str, Any]] = []
    parent_parquet = pq.ParquetFile(unified_root / "parent_file_audit.parquet")
    for batch in parent_parquet.iter_batches(batch_size=65536):
        parent.extend(
            row
            for row in batch.to_pylist()
            if str(row["source_id"]) == source_id
            and str(row["relative_path"]) == expected_path
        )
    if len(parent) != 1:
        raise ClosureError("affected parent audit row is not unique")
    if (
        int(parent[0]["bytes"]) != int(expected_parent["bytes"])
        or str(parent[0]["sha256"]) != str(expected_parent["sha256"])
        or int(parent[0]["observation_count"]) != expected_count
    ):
        raise ClosureError("affected parent audit binding drifted")

    record_ids = {str(row["observation_id_sha256"]) for row in selected}
    if len(record_ids) != expected_count:
        raise ClosureError("wave-1 record identifiers are not unique")
    sample_fp = {
        str(row["exact_sample_fingerprint_hmac_sha256"]) for row in selected
    }
    spectrum_fp = {
        str(row["exact_spectrum_fingerprint_hmac_sha256"]) for row in selected
    }
    if "" in sample_fp or "" in spectrum_fp:
        raise ClosureError("wave-1 exact fingerprint is empty")
    if len(sample_fp) != expected_count or len(spectrum_fp) != expected_count:
        raise ClosureError("wave-1 records collide within frozen exact fingerprints")
    sample_counts: Counter[str] = Counter()
    spectrum_counts: Counter[str] = Counter()
    fingerprint_columns = [
        "exact_sample_fingerprint_hmac_sha256",
        "exact_spectrum_fingerprint_hmac_sha256",
    ]
    for batch in observations.iter_batches(
        columns=fingerprint_columns, batch_size=65536
    ):
        values = batch.to_pydict()
        for sample, spectrum in zip(
            values[fingerprint_columns[0]],
            values[fingerprint_columns[1]],
            strict=True,
        ):
            sample = str(sample)
            spectrum = str(spectrum)
            if sample in sample_fp:
                sample_counts[sample] += 1
            if spectrum in spectrum_fp:
                spectrum_counts[spectrum] += 1
    if set(sample_counts.values()) != {1} or set(spectrum_counts.values()) != {1}:
        raise ClosureError("cross-source exact fingerprint collision remains")

    for filename in ("duplicate_clusters.parquet", "near_duplicate_components.parquet"):
        parquet = pq.ParquetFile(unified_root / filename)
        for batch in parquet.iter_batches(columns=["members"], batch_size=65536):
            for members in batch.column(0).to_pylist():
                if record_ids.intersection(map(str, members)):
                    raise ClosureError(
                        f"wave-1 record remains in frozen component: {filename}"
                    )

    required_family = set(map(str, closure["required_leakage_family"]))
    with (unified_root / "candidate_leakage_components.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        components = list(csv.DictReader(stream))
    matched = []
    for row in components:
        members = set(map(str, json.loads(row["members"])))
        if source_id in members:
            matched.append((row, members))
    if len(matched) != 1 or not required_family <= matched[0][1]:
        raise ClosureError("required 927300 leakage family binding failed")
    leakage_row = matched[0][0]
    if str(leakage_row["cross_partition_allowed"]).casefold() != "false":
        raise ClosureError("927300 leakage component permits cross-partition use")
    return selected, str(leakage_row["component_id_sha256"])


def _verify_opaque_parent(
    *, source_raw_root: Path, closure: Mapping[str, Any]
) -> Mapping[str, Any]:
    relative = Path(str(closure["source_relative_path"]))
    root = source_raw_root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ClosureError("affected parent escapes the declared raw root")
    if not path.is_file():
        raise ClosureError("affected parent is absent")
    size, sha256, md5 = _stream_hashes(path)
    expected = closure["local_parent"]
    if (
        size != int(expected["bytes"])
        or sha256 != str(expected["sha256"])
        or md5 != str(expected["provider_md5"])
    ):
        raise ClosureError("local parent is not byte-equivalent to provider evidence")
    return {
        "relative_path": relative.as_posix(),
        "bytes": size,
        "sha256": sha256,
        "provider_md5": md5,
        "scan_mode": "opaque_streaming_hash_only_target_content_not_parsed",
    }


def _covariate_row(
    row: Mapping[str, Any], *, surface_depth_max_m: float
) -> dict[str, Any]:
    try:
        moment = datetime.fromisoformat(str(row["datetime"]).replace("Z", "+00:00"))
        latitude = float(row["latitude"])
        longitude = float(row["longitude"])
        depth = float(row["depth_m"])
    except (TypeError, ValueError) as exc:
        raise ClosureError("promoted covariate parent metadata is incomplete") from exc
    if not all(map(math.isfinite, (latitude, longitude, depth))) or depth < 0:
        raise ClosureError("promoted covariate parent metadata is invalid")
    day_of_year = moment.timetuple().tm_yday
    seasonal_angle = 2.0 * math.pi * (day_of_year - 1) / 365.2425
    longitude_angle = math.radians(longitude)
    return {
        "record_id": str(row["record_id"]),
        "year": moment.year,
        "month": moment.month,
        "day_of_year": day_of_year,
        "season_sin": math.sin(seasonal_angle),
        "season_cos": math.cos(seasonal_angle),
        "longitude_sin": math.sin(longitude_angle),
        "longitude_cos": math.cos(longitude_angle),
        "latitude_abs": abs(latitude),
        "log1p_depth": math.log1p(depth),
        "surface_flag": depth <= surface_depth_max_m,
    }


def _atomic_publish_pair(
    closure_staging: Path,
    closure_output: Path,
    covariate_staging: Path,
    covariate_output: Path,
    *,
    commit_payload: Mapping[str, Any],
) -> None:
    published: list[Path] = []
    try:
        if closure_output.exists() or covariate_output.exists():
            raise ClosureError("refusing to overwrite closure/covariate publication")
        closure_staging.replace(closure_output)
        published.append(closure_output)
        if covariate_output.exists():
            raise ClosureError("covariate publication destination appeared concurrently")
        covariate_staging.replace(covariate_output)
        published.append(covariate_output)
        marker = closure_output / PUBLICATION_COMMIT_MARKER
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(commit_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, marker)
    except Exception:
        for path in reversed(published):
            shutil.rmtree(path, ignore_errors=True)
        shutil.rmtree(closure_staging, ignore_errors=True)
        shutil.rmtree(covariate_staging, ignore_errors=True)
        raise


def run_blocker_closure_wave1(
    *,
    config_path: Path,
    repo_root: Path,
    local_root: Path,
    source_raw_root: Path,
    closure_output: Path,
    covariate_output: Path,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Build fresh closure and covariate authorities without target parsing."""

    config = _load_config(config_path)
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

    closure = config["wave1_closure"]
    source_id = str(closure["source_id"])
    closed_reasons = set(map(str, closure["reason_codes"]))
    matrix, unresolved_rows, reconciliation = _derive_priority_matrix(
        parent_root / "promotion_records.parquet",
        parent_root / "source_reason_statistics.parquet",
        parent_root / "source_reconciliation.parquet",
        closed_source=source_id,
        closed_reasons=closed_reasons,
    )
    source_rows = [row for row in unresolved_rows if row["source_id"] == source_id]
    if len(source_rows) != int(closure["expected_records"]):
        raise ClosureError("wave-1 priority source count drifted")
    if any(set(row["unresolved_reason_codes"]) != closed_reasons for row in source_rows):
        raise ClosureError("wave-1 source blocker combination is no longer exact")
    if any(
        str(row["source_relative_path"]) != str(closure["source_relative_path"])
        for row in source_rows
    ):
        raise ClosureError("r5 parent path and closure path disagree")

    metadata, official_html_sha256, bibliography_sha256 = _verify_official_evidence(
        repo_root=repo_root,
        metadata_root=frozen_roots["official_metadata"],
        web_root=frozen_roots["official_web"],
        closure=closure,
    )
    sample_rows, frozen_leakage_component = _verify_sample_and_duplicate_evidence(
        unified_root=frozen_roots["unified_sample_audit"], closure=closure
    )
    sample_by_id = {
        str(row["observation_id_sha256"]): row for row in sample_rows
    }
    if set(sample_by_id) != {str(row["record_id"]) for row in source_rows}:
        raise ClosureError("r5 and frozen sample record identifiers disagree")
    opaque_parent = _verify_opaque_parent(
        source_raw_root=source_raw_root, closure=closure
    )

    leakage_ids = {
        str(row["candidate_leakage_component_id"]) for row in source_rows
    }
    if len(leakage_ids) != 1 or "" in leakage_ids:
        raise ClosureError("r5 927300 leakage component binding is not unique")
    promotion_leakage_component = next(iter(leakage_ids))
    if any(not bool(row["permanent_e16_exclusion"]) for row in source_rows):
        raise ClosureError("927300 permanent E16 exclusion drifted")
    if closure["permanent_e16_exclusion"] is not True:
        raise ClosureError("wave-1 config weakened the permanent E16 exclusion")

    evidence_summary = {
        "schema": "v2_promotion_blocker_closure_evidence_bundle_v1",
        "source_id": source_id,
        "record_ids": sorted(sample_by_id),
        "closed_reason_codes": sorted(closed_reasons),
        "parent_promotion_manifest_sha256": str(
            config["parent_promotion"]["manifest_sha256"]
        ),
        "official_metadata_manifest_sha256": str(
            config["frozen_authorities"]["official_metadata"]["manifest_sha256"]
        ),
        "official_web_manifest_sha256": str(
            config["frozen_authorities"]["official_web"]["manifest_sha256"]
        ),
        "unified_sample_manifest_sha256": str(
            config["frozen_authorities"]["unified_sample_audit"][
                "manifest_sha256"
            ]
        ),
        "official_html_sha256": official_html_sha256,
        "bibliography_sha256": bibliography_sha256,
        "opaque_parent": opaque_parent,
        "frozen_candidate_leakage_component_id": frozen_leakage_component,
        "promotion_candidate_leakage_component_id": promotion_leakage_component,
        "cross_partition_allowed": False,
        "permanent_e16_exclusion": True,
        "target_values_parsed": False,
        "target_values_persisted": False,
    }
    evidence_bundle_id = json_sha(evidence_summary)

    closure_rows: list[dict[str, Any]] = []
    for row in sorted(source_rows, key=lambda value: str(value["record_id"])):
        sample = sample_by_id[str(row["record_id"])]
        for reason in sorted(closed_reasons):
            closure_rows.append(
                {
                    "record_id": str(row["record_id"]),
                    "source_id": source_id,
                    "blocker_code": reason,
                    "closure_status": "closed_with_complete_hash_bound_evidence",
                    "evidence_bundle_id": evidence_bundle_id,
                    "parent_promotion_manifest_sha256": str(
                        config["parent_promotion"]["manifest_sha256"]
                    ),
                    "source_version": str(row["source_version"]),
                    "source_sha256": str(row["source_sha256"]),
                    "snapshot_equivalence": (
                        "local_sha256_bytes_and_provider_md5_match_frozen_official_file"
                    ),
                    "permission_and_license": str(metadata["license_or_terms"]),
                    "bibliography_key": str(
                        closure["bibliography"]["citation_key"]
                    ),
                    "target_unit": str(sample["normalized_unit"]),
                    "napierian_decadic_semantics": str(
                        sample["napierian_decadic_semantics"]
                    ),
                    "measurement": str(sample["measurement"]),
                    "filtration": (
                        "official_all_water_samples_method_bound_to_byte_equivalent_parent"
                    ),
                    "blank_correction": str(sample["blank_correction"]),
                    "baseline_correction": str(sample["baseline_correction"]),
                    "protocol": (
                        "official_filtration_measurement_blank_baseline_and_ln10_method_verified"
                    ),
                    "duplicate_near_duplicate_evidence": (
                        "unique_exact_fingerprints_and_absent_from_frozen_exact_near_components"
                    ),
                    "candidate_leakage_component_id": promotion_leakage_component,
                    "cross_partition_allowed": False,
                    "permanent_e16_exclusion": True,
                    "evidence_complete": True,
                }
            )

    closed_pairs = {(row["record_id"], row["blocker_code"]) for row in closure_rows}
    reconciliation_rows: list[dict[str, Any]] = []
    unresolved_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in unresolved_rows:
        unresolved_by_source[str(row["source_id"])].append(row)
    for current_source, frozen in sorted(reconciliation.items()):
        rows = unresolved_by_source[current_source]
        before = sum(len(row["unresolved_reason_codes"]) for row in rows)
        fully_closed = 0
        after_unresolved = 0
        for row in rows:
            remaining = {
                reason
                for reason in row["unresolved_reason_codes"]
                if (str(row["record_id"]), reason) not in closed_pairs
            }
            if remaining:
                after_unresolved += 1
            else:
                fully_closed += 1
        closed = before - sum(
            len(
                {
                    reason
                    for reason in row["unresolved_reason_codes"]
                    if (str(row["record_id"]), reason) not in closed_pairs
                }
            )
            for row in rows
        )
        reconciliation_rows.append(
            {
                "source_id": current_source,
                "input_records": int(frozen["input_records"]),
                "unresolved_records_before": len(rows),
                "blocker_pairs_before": before,
                "blocker_pairs_closed": closed,
                "records_with_all_blockers_closed": fully_closed,
                "predicted_unresolved_records_after": after_unresolved,
                "wave1_status": (
                    "closed_all_record_blockers"
                    if current_source == source_id
                    else "retained_unresolved_not_in_wave1"
                ),
            }
        )
    if len(closure_rows) != int(closure["expected_records"]) * len(closed_reasons):
        raise ClosureError("closure row count does not reconcile")

    surface_depth_max_m = float(
        config["covariate_policy"]["surface_depth_max_m"]
    )
    covariate_rows = [
        _covariate_row(row, surface_depth_max_m=surface_depth_max_m)
        for row in sorted(source_rows, key=lambda value: str(value["record_id"]))
    ]
    if len({row["record_id"] for row in covariate_rows}) != len(covariate_rows):
        raise ClosureError("covariate authority record identifier is duplicated")
    required_columns = list(map(str, config["covariate_policy"]["required_columns"]))
    if required_columns != COVARIATE_SCHEMA.names[1:]:
        raise ClosureError("covariate config and schema feature columns disagree")
    if config["covariate_policy"]["target_or_carbon_columns_allowed"] is not False:
        raise ClosureError("target/carbon covariate boundary was widened")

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
        priority_path = closure_staging / "source_blocker_priority_matrix.parquet"
        closure_path = closure_staging / "record_blocker_closures.parquet"
        reconciliation_path = closure_staging / "source_closure_reconciliation.parquet"
        evidence_path = closure_staging / "closure_evidence_bundle.json"
        covariate_path = covariate_staging / "covariates.parquet"
        _write_parquet(priority_path, matrix, PRIORITY_SCHEMA)
        _write_parquet(closure_path, closure_rows, CLOSURE_SCHEMA)
        _write_parquet(
            reconciliation_path, reconciliation_rows, RECONCILIATION_SCHEMA
        )
        evidence_path.write_text(
            json.dumps(evidence_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _write_parquet(covariate_path, covariate_rows, COVARIATE_SCHEMA)

        closure_artifacts = {
            "source_blocker_priority_matrix": _artifact(
                priority_path,
                row_count=len(matrix),
                grain="source_unresolved_blocker_priority",
                schema=PRIORITY_SCHEMA,
            ),
            "record_blocker_closures": _artifact(
                closure_path,
                row_count=len(closure_rows),
                grain="candidate_record_closed_blocker",
                schema=CLOSURE_SCHEMA,
            ),
            "source_closure_reconciliation": _artifact(
                reconciliation_path,
                row_count=len(reconciliation_rows),
                grain="source_wave1_closure_reconciliation",
                schema=RECONCILIATION_SCHEMA,
            ),
            "closure_evidence_bundle": {
                "path": evidence_path.name,
                "bytes": evidence_path.stat().st_size,
                "sha256": sha256_path(evidence_path),
                "grain": "wave1_hash_bound_evidence_bundle",
                "storage_class": "ignored_local_authority",
            },
        }
        bundle_id = json_sha(
            {
                "schema": "v2_blocker_closure_covariate_publication_bundle_v2",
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
            "status": "completed_hash_bound_blocker_closure_wave1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_head": _git_head(repo_root),
            "config_sha256": sha256_path(config_path),
            "implementation_sha256": sha256_path(Path(__file__)),
            "cli_sha256": sha256_path(repo_root / str(config["code"]["cli"])),
            "parent_promotion_manifest_sha256": str(
                config["parent_promotion"]["manifest_sha256"]
            ),
            "frozen_parent_manifest_sha256s": {
                name: str(authority["manifest_sha256"])
                for name, authority in config["frozen_authorities"].items()
            },
            "evidence_bundle_id": evidence_bundle_id,
            "publication_transaction": {
                "bundle_id": bundle_id,
                "commit_marker": PUBLICATION_COMMIT_MARKER,
                "commit_marker_required": True,
                "state_without_marker": "unpublished_incomplete_transaction",
            },
            "counts": {
                "priority_matrix_rows": len(matrix),
                "sources": len(reconciliation_rows),
                "closed_sources": 1,
                "records_with_closed_blockers": len(source_rows),
                "closed_blocker_pairs": len(closure_rows),
                "opaque_parent_files_hashed": 1,
                "raw_target_values_parsed": 0,
                "raw_target_values_persisted": 0,
            },
            "artifacts": closure_artifacts,
            "checks": {
                "source_blocker_statistics_reconciled": True,
                "source_version_snapshot_equivalence_closed": True,
                "permission_license_closed": True,
                "bibliography_mapping_closed": True,
                "target_unit_closed": True,
                "napierian_decadic_semantics_closed": True,
                "measurement_filtration_blank_baseline_protocol_closed": True,
                "exact_near_duplicate_evidence_closed": True,
                "pangaea_near_duplicate_gate_unchanged": True,
                "clivar_private_and_overlap_gates_unchanged": True,
                "required_927300_family_cross_partition_allowed": False,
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
            grain="promotable_record_target_free_covariates",
            schema=COVARIATE_SCHEMA,
        )
        covariate_manifest = {
            "schema_version": 1,
            "artifact_id": str(config["covariate_authority_id"]),
            "status": "completed_target_free_covariate_authority",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_head": _git_head(repo_root),
            "parent_closure_manifest_sha256": sha256_path(closure_manifest_path),
            "parent_promotion_manifest_sha256": str(
                config["parent_promotion"]["manifest_sha256"]
            ),
            "publication_transaction": {
                "bundle_id": bundle_id,
                "commit_marker": (
                    "closure_authority/" + PUBLICATION_COMMIT_MARKER
                ),
                "commit_marker_required": True,
                "state_without_marker": "unpublished_incomplete_transaction",
            },
            "derivation": str(config["covariate_policy"]["derivation"]),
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
