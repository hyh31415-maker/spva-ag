"""Input authority gate for the r11 complete-covariate preparation."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import pyarrow.parquet as pq

from spva_ag.data.v2_complete_covariates import (
    CompleteCovariateError,
    load_complete_covariate_config,
    require_sha256,
    sha256_path,
)


AUDIT_MANIFESTS = {
    "source_registry": (
        "source_registry_r2_satellite_20260714/source_registry_manifest.json",
        "source_registry_manifest_sha256",
        "mapping_complete_metadata_verification_pending",
    ),
    "environment_headers": (
        "environment_netcdf_headers_20260714/netcdf_header_audit_manifest.json",
        "environment_header_manifest_sha256",
        "passed_header_only",
    ),
    "satellite_structure": (
        "satellite_source_structure_20260714/satellite_structure_audit_manifest.json",
        "satellite_structure_manifest_sha256",
        "passed_structure_only",
    ),
    "satellite_coordinates": (
        "satellite_coordinate_encoding_20260714/"
        "satellite_coordinate_encoding_manifest.json",
        "satellite_coordinate_manifest_sha256",
        "passed_coordinate_and_encoding_only",
    ),
    "satellite_values": (
        "satellite_value_qc_20260714/satellite_value_qc_manifest.json",
        "satellite_value_qc_manifest_sha256",
        "passed_full_value_and_declared_qc_scan_only",
    ),
}


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CompleteCovariateError(f"invalid JSON authority: {path.name}") from exc
    if not isinstance(payload, dict):
        raise CompleteCovariateError(f"JSON authority is not an object: {path.name}")
    return payload


def _safe_child(root: Path, relative_path: str, label: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute():
        raise CompleteCovariateError(f"absolute {label} path is forbidden")
    resolved_root = root.resolve()
    resolved = (resolved_root / relative).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise CompleteCovariateError(f"{label} path escapes its authority root") from exc
    return resolved


def _validate_artifacts(root: Path, manifest: Mapping[str, Any], label: str) -> int:
    artifacts = manifest.get("artifacts") or {}
    if not isinstance(artifacts, Mapping) or not artifacts:
        raise CompleteCovariateError(f"{label} manifest has no artifacts")
    verified = 0
    for name, record in artifacts.items():
        if not isinstance(record, Mapping):
            raise CompleteCovariateError(f"invalid {label} artifact: {name}")
        path = root / str(record.get("path", ""))
        require_sha256(path, str(record.get("sha256", "")), f"{label} {name}")
        verified += 1
    return verified


def validate_audit_chain(
    config: Mapping[str, Any], audit_root: Path
) -> tuple[dict[str, Any], Path]:
    authority = config["authority"]
    checks: dict[str, Any] = {}
    source_map_path: Path | None = None
    for label, (relative, hash_key, expected_status) in AUDIT_MANIFESTS.items():
        manifest_path = audit_root / relative
        require_sha256(manifest_path, str(authority[hash_key]), label)
        manifest = _load_json(manifest_path)
        if manifest.get("status") != expected_status:
            raise CompleteCovariateError(f"{label} status is not ready")
        counts = manifest.get("counts") or {}
        if int(counts.get("critical_or_important_findings", 0)) != 0:
            raise CompleteCovariateError(f"{label} retains critical findings")
        verified = _validate_artifacts(manifest_path.parent, manifest, label)
        checks[label] = {
            "status": expected_status,
            "verified_artifacts": verified,
        }
        if label == "source_registry":
            artifact = manifest["artifacts"]["source_file_map"]
            source_map_path = manifest_path.parent / str(artifact["path"])
    if source_map_path is None:
        raise CompleteCovariateError("source registry map was not resolved")
    return checks, source_map_path


def read_public_manifest(path: Path) -> dict[str, tuple[int, str]]:
    rows: dict[str, tuple[int, str]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            relative = str(row["path"]).replace("\\", "/")
            if relative in rows:
                raise CompleteCovariateError("duplicate public manifest path")
            rows[relative] = (int(row["bytes"]), str(row["sha256"]))
    return rows


def validate_public_source_copy(
    *,
    config: Mapping[str, Any],
    public_manifest_path: Path,
    public_summary_path: Path,
    source_map_path: Path,
) -> dict[str, int]:
    authority = config["authority"]
    require_sha256(
        public_manifest_path,
        str(authority["public_raw_manifest_sha256"]),
        "public raw manifest",
    )
    require_sha256(
        public_summary_path,
        str(authority["public_raw_summary_sha256"]),
        "public raw summary",
    )
    summary = _load_json(public_summary_path)
    if summary.get("status") != "complete" or int(summary.get("file_count", -1)) != 52080:
        raise CompleteCovariateError("public raw copy summary is incomplete")
    public = read_public_manifest(public_manifest_path)
    selected = 0
    missing = 0
    size_mismatch = 0
    hash_mismatch = 0
    with source_map_path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            relative = str(row["relative_path"]).replace("\\", "/")
            if not relative.startswith(("environment_covariates/", "satellite/")):
                continue
            selected += 1
            current = public.get(relative)
            if current is None:
                missing += 1
                continue
            if current[0] != int(row["bytes"]):
                size_mismatch += 1
            if current[1] != str(row["sha256"]):
                hash_mismatch += 1
    if missing or size_mismatch or hash_mismatch:
        raise CompleteCovariateError("public source copy disagrees with source registry")
    return {
        "selected_environment_and_satellite_files": selected,
        "missing": missing,
        "size_mismatch": size_mismatch,
        "hash_mismatch": hash_mismatch,
    }


def validate_bgc_manifest(
    config: Mapping[str, Any], manifest_path: Path
) -> dict[str, Any]:
    authority = config["authority"]
    require_sha256(manifest_path, str(authority["bgc_manifest_sha256"]), "BGC manifest")
    manifest = _load_json(manifest_path)
    if manifest.get("config_sha256") != authority["bgc_config_sha256"]:
        raise CompleteCovariateError("BGC manifest uses a different config")
    records = manifest.get("records") or {}
    if not isinstance(records, Mapping) or len(records) != 132:
        raise CompleteCovariateError("BGC manifest must contain 132 batches")
    expected = {(variable, year) for variable in ("o2", "no3", "po4", "si") for year in range(1993, 2026)}
    observed: set[tuple[str, int]] = set()
    for record in records.values():
        if not isinstance(record, Mapping) or record.get("status") != "downloaded_valid":
            raise CompleteCovariateError("BGC manifest retains a non-valid batch")
        observed.add((str(record.get("variable")), int(record.get("year", -1))))
        if record.get("sizes") != {
            "depth": 75,
            "latitude": 681,
            "longitude": 1440,
            "time": 12,
        }:
            raise CompleteCovariateError("BGC batch shape drift")
    if observed != expected:
        raise CompleteCovariateError("BGC variable-year coverage drift")
    return {"batches": len(records), "failed": 0, "status": "downloaded_valid"}


def validate_r11_model_view(
    config: Mapping[str, Any], model_view_root: Path
) -> dict[str, Any]:
    authority = config["authority"]
    manifest_path = model_view_root / "internal_provisional_model_view_manifest.json"
    require_sha256(
        manifest_path,
        str(authority["r11_model_view_manifest_sha256"]),
        "r11 model-view manifest",
    )
    manifest = _load_json(manifest_path)
    if manifest.get("status") != "completed_internal_provisional_model_view_and_split":
        raise CompleteCovariateError("r11 model view status is not complete")
    artifacts = manifest.get("artifacts") or {}
    samples_record = artifacts.get("samples") or {}
    splits_record = artifacts.get("splits") or {}
    samples_path = model_view_root / str(samples_record.get("path", ""))
    splits_path = model_view_root / str(splits_record.get("path", ""))
    require_sha256(samples_path, str(samples_record.get("sha256", "")), "r11 samples")
    require_sha256(
        splits_path, str(authority["r11_split_sha256"]), "r11 split artifact"
    )
    expected = int(authority["r11_expected_representatives"])
    samples = pq.read_table(samples_path, columns=["sample_id"])
    if samples.num_rows != expected or len(set(samples.column(0).to_pylist())) != expected:
        raise CompleteCovariateError("r11 sample identity coverage drift")
    if int(samples_record.get("row_count", -1)) != expected:
        raise CompleteCovariateError("r11 manifest sample count drift")
    return {"representatives": expected, "unique_sample_ids": expected}


def validate_static_bathymetry_authorities(
    config: Mapping[str, Any],
    *,
    static_audit_root: Path | None,
    inland_root: Path | None,
) -> dict[str, Any]:
    """Validate the r2 target-free static support audit and inland sources."""

    if config.get("preparation_id") not in {
        "v2_complete_covariate_r11_20260716_r2",
        "v2_complete_covariate_r11_20260716_r3",
        "v2_complete_covariate_r11_20260716_r4",
        "v2_complete_covariate_r11_20260716_r5",
        "v2_complete_covariate_r11_20260720_r6",
    }:
        return {"required": False}
    if static_audit_root is None or inland_root is None:
        raise CompleteCovariateError("r2 static and inland bathymetry roots are required")

    authority = config["authority"]
    policy = config["bathymetry"]["support_audit"]
    static_manifest_path = static_audit_root / "static_bathymetry_support_manifest.json"
    require_sha256(
        static_manifest_path,
        str(authority["static_bathymetry_support_manifest_sha256"]),
        "static bathymetry support manifest",
    )
    static_manifest = _load_json(static_manifest_path)
    if static_manifest.get("status") != (
        "completed_target_free_static_bathymetry_support_diagnostic"
    ):
        raise CompleteCovariateError("static bathymetry support audit is incomplete")
    if static_manifest.get("config_sha256") != authority["static_bathymetry_support_config_sha256"]:
        raise CompleteCovariateError("static bathymetry support config drift")
    declarations = static_manifest.get("declarations") or {}
    forbidden_true = (
        "target_values_read",
        "formal_test_values_read",
        "training_started",
        "e16_run",
        "e23_run",
        "existing_authorities_modified",
        "unresolved_rows_removed",
    )
    if any(declarations.get(name) is not False for name in forbidden_true):
        raise CompleteCovariateError("static bathymetry audit crossed a forbidden boundary")

    artifact = static_manifest.get("artifact") or {}
    artifact_path = _safe_child(
        static_audit_root,
        str(artifact.get("path", "")),
        "static bathymetry artifact",
    )
    expected_artifact_sha = str(authority["static_bathymetry_support_parquet_sha256"])
    if artifact.get("sha256") != expected_artifact_sha:
        raise CompleteCovariateError("static bathymetry artifact manifest hash drift")
    require_sha256(artifact_path, expected_artifact_sha, "static bathymetry support table")
    if artifact_path.stat().st_size != int(artifact.get("bytes", -1)):
        raise CompleteCovariateError("static bathymetry support byte count mismatch")
    with pq.ParquetFile(artifact_path) as parquet:
        parquet_rows = parquet.metadata.num_rows
        parquet_columns = parquet.schema_arrow.names
    expected_rows = int(policy["expected_rows"])
    expected_columns = [
        "sample_id",
        "coordinate_valid",
        "sample_depth_valid",
        "gebco_elevation_m",
        "gebco_bottom_depth_m",
        "gebco_depth_support",
        "etopo_elevation_m",
        "etopo_bottom_depth_m",
        "etopo_depth_support",
        "inland_source_candidate",
        "inland_bottom_depth_m",
        "inland_depth_support",
        "inland_authority_match_count",
        "gebco_problem",
        "diagnostic_resolution",
    ]
    if (
        parquet_rows != expected_rows
        or int(artifact.get("row_count", -1)) != expected_rows
        or parquet_columns != expected_columns
        or artifact.get("columns") != expected_columns
    ):
        raise CompleteCovariateError("static bathymetry support structure drift")
    coverage = static_manifest.get("coverage") or {}
    for manifest_key, policy_key in (
        ("diagnostic_resolution", "expected_diagnostic_resolution_counts"),
        ("gebco_depth_support", "expected_gebco_support_counts"),
        ("inland_depth_support", "expected_inland_support_counts"),
    ):
        if coverage.get(manifest_key) != policy.get(policy_key):
            raise CompleteCovariateError(f"static bathymetry {manifest_key} coverage drift")

    inland_manifest_path = inland_root / "manifests" / "inland_bathymetry_manifest.json"
    require_sha256(
        inland_manifest_path,
        str(authority["inland_bathymetry_manifest_sha256"]),
        "inland bathymetry manifest",
    )
    inland_manifest = _load_json(inland_manifest_path)
    inland_records = inland_manifest.get("records") or {}
    if (
        inland_manifest.get("status") != "complete"
        or inland_manifest.get("proxy_endpoint_persisted") is not False
        or int(inland_manifest.get("planned_source_count", -1)) != 6
        or int(inland_manifest.get("valid_source_count", -1)) != 6
        or len(inland_records) != 6
        or inland_manifest.get("failed_source_ids") != []
        or inland_manifest.get("missing_source_ids") != []
    ):
        raise CompleteCovariateError("inland bathymetry manifest is incomplete")
    static_inland = (static_manifest.get("input_evidence") or {}).get(
        "inland_sources"
    ) or {}
    if (static_manifest.get("input_evidence") or {}).get(
        "inland_manifest_sha256"
    ) != authority["inland_bathymetry_manifest_sha256"]:
        raise CompleteCovariateError("static audit used a different inland manifest")
    for source_id, record in inland_records.items():
        if not isinstance(record, Mapping) or record.get("status") != "downloaded_valid":
            raise CompleteCovariateError(f"invalid inland bathymetry source: {source_id}")
        source_path = _safe_child(
            inland_root,
            str(record.get("relative_path", "")),
            f"inland bathymetry {source_id}",
        )
        require_sha256(source_path, str(record.get("sha256", "")), f"inland {source_id}")
        if source_path.stat().st_size != int(record.get("bytes", -1)):
            raise CompleteCovariateError(f"inland bathymetry byte drift: {source_id}")
        audit_record = static_inland.get(source_id) or {}
        if (
            audit_record.get("sha256") != record.get("sha256")
            or int(audit_record.get("bytes", -1)) != int(record.get("bytes", -2))
            or audit_record.get("relative_path") != record.get("relative_path")
        ):
            raise CompleteCovariateError(f"static/inland lineage drift: {source_id}")
    return {
        "required": True,
        "rows": expected_rows,
        "inland_sources": len(inland_records),
        "available_bottom_rows": int(
            config["bathymetry"]["model_bottom_depth"]["expected_available_rows"]
        ),
        "explicit_missing_bottom_rows": int(
            config["bathymetry"]["model_bottom_depth"][
                "expected_explicit_missing_rows"
            ]
        ),
    }


def _validate_glorys_batch_files(
    glorys_root: Path, records: Mapping[str, Any]
) -> None:
    for key, record in records.items():
        if not isinstance(record, Mapping):
            raise CompleteCovariateError(f"invalid GLORYS record: {key}")
        if record.get("chunk_key") != key:
            raise CompleteCovariateError(f"GLORYS chunk key drift: {key}")
        relative_path = f"batches/glorys_{key}.parquet"
        if record.get("relative_path") != relative_path:
            raise CompleteCovariateError(f"GLORYS batch path drift: {key}")
        path = glorys_root / relative_path
        require_sha256(path, str(record.get("sha256", "")), f"GLORYS batch {key}")
        if path.stat().st_size != int(record.get("bytes", -1)):
            raise CompleteCovariateError(f"GLORYS byte count mismatch: {key}")
        parquet = pq.ParquetFile(path)
        if parquet.metadata.num_rows != int(record.get("row_count", -1)):
            raise CompleteCovariateError(f"GLORYS row count mismatch: {key}")
        required = {"time_idx", "depth_idx", "lat_idx", "lon_idx", "thetao", "so"}
        if not required.issubset(parquet.schema_arrow.names):
            raise CompleteCovariateError(f"GLORYS schema mismatch: {key}")


def validate_glorys_progress(
    config: Mapping[str, Any], glorys_root: Path
) -> dict[str, Any]:
    manifest_path = glorys_root / "manifests" / "glorys_extraction_manifest.json"
    manifest = _load_json(manifest_path)
    authority = config["authority"]
    if manifest.get("config_sha256") != authority["glorys_point_config_sha256"]:
        raise CompleteCovariateError("GLORYS manifest uses a different config")
    plan = manifest.get("plan") or {}
    if int(plan.get("backend_chunk_count", -1)) != 6055:
        raise CompleteCovariateError("GLORYS plan must retain 6,055 chunks")
    if int(plan.get("sample_rows", -1)) != int(
        authority["r11_expected_representatives"]
    ):
        raise CompleteCovariateError("GLORYS plan sample count drift")
    if plan.get("global_mirror") is not False or plan.get("post_2025_12_access") is not False:
        raise CompleteCovariateError("GLORYS point extraction scope drift")
    records = manifest.get("records") or {}
    if not isinstance(records, Mapping):
        raise CompleteCovariateError("GLORYS records are invalid")
    statuses = Counter(str(record.get("status")) for record in records.values())
    failed = len(records) - statuses.get("downloaded_valid", 0)
    complete = len(records) == 6055 and failed == 0
    materialized_ready = False
    if complete:
        if manifest.get("run_status") != "complete":
            raise CompleteCovariateError("GLORYS manifest is not a completed full run")
        _validate_glorys_batch_files(glorys_root, records)
        materialized = manifest.get("materialized") or {}
        if not isinstance(materialized, Mapping):
            raise CompleteCovariateError("GLORYS materialized record is invalid")
        if materialized.get("path") != "glorys_r11_sample_covariates.parquet":
            raise CompleteCovariateError("GLORYS materialized path drift")
        materialized_path = glorys_root / str(materialized["path"])
        if not materialized_path.is_file():
            raise CompleteCovariateError("complete GLORYS batches lack materialized samples")
        require_sha256(
            materialized_path,
            str(materialized.get("sha256", "")),
            "GLORYS materialized samples",
        )
        parquet = pq.ParquetFile(materialized_path)
        if materialized_path.stat().st_size != int(materialized.get("bytes", -1)):
            raise CompleteCovariateError("GLORYS materialized byte count mismatch")
        expected_rows = int(authority["r11_expected_representatives"])
        if (
            parquet.metadata.num_rows != expected_rows
            or int(materialized.get("row_count", -1)) != expected_rows
        ):
            raise CompleteCovariateError("GLORYS materialized sample count mismatch")
        required = {
            "sample_id",
            "status",
            "copernicus_thetao",
            "copernicus_so",
            "time_idx",
            "lat_idx",
            "lon_idx",
            "target_depth_m",
            "lower_depth_idx",
            "upper_depth_idx",
            "upper_depth_weight",
            "shallow_clamped",
        }
        if not required.issubset(parquet.schema_arrow.names):
            raise CompleteCovariateError("GLORYS materialized schema mismatch")
        materialized_ready = True
    return {
        "completed_chunks": statuses.get("downloaded_valid", 0),
        "planned_chunks": 6055,
        "failed_chunks": failed,
        "materialized_ready": materialized_ready,
        "ready": complete and materialized_ready,
    }


def validate_complete_covariate_inputs(
    *,
    config_path: Path,
    r11_model_view_root: Path,
    glorys_root: Path,
    bgc_manifest_path: Path,
    public_manifest_path: Path,
    public_summary_path: Path,
    audit_root: Path,
    static_audit_root: Path | None = None,
    inland_bathymetry_root: Path | None = None,
) -> dict[str, Any]:
    config = load_complete_covariate_config(config_path)
    audit_checks, source_map_path = validate_audit_chain(config, audit_root)
    public = validate_public_source_copy(
        config=config,
        public_manifest_path=public_manifest_path,
        public_summary_path=public_summary_path,
        source_map_path=source_map_path,
    )
    bgc = validate_bgc_manifest(config, bgc_manifest_path)
    r11 = validate_r11_model_view(config, r11_model_view_root)
    static_bathymetry = validate_static_bathymetry_authorities(
        config,
        static_audit_root=static_audit_root,
        inland_root=inland_bathymetry_root,
    )
    glorys = validate_glorys_progress(config, glorys_root)
    return {
        "schema_version": 1,
        "preparation_id": config["preparation_id"],
        "status": (
            "ready_for_complete_covariate_materialization"
            if glorys["ready"]
            else "waiting_for_glorys_point_extraction"
        ),
        "config_sha256": sha256_path(config_path),
        "checks": {
            "r11": r11,
            "glorys": glorys,
            "bgc": bgc,
            "public_source_copy": public,
            "audit_chain": audit_checks,
            "static_bathymetry": static_bathymetry,
        },
        "declarations": {
            "target_values_read": False,
            "formal_test_values_read": False,
            "training_started": False,
            "e16_run": False,
            "e23_run": False,
        },
    }


def write_input_report(path: Path, report: Mapping[str, Any]) -> None:
    if path.exists():
        raise CompleteCovariateError("input report is no-overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


__all__ = [
    "read_public_manifest",
    "validate_audit_chain",
    "validate_bgc_manifest",
    "validate_complete_covariate_inputs",
    "validate_glorys_progress",
    "validate_public_source_copy",
    "validate_r11_model_view",
    "validate_static_bathymetry_authorities",
    "write_input_report",
]
