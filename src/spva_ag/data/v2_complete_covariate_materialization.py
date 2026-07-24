"""Validate completed point artifacts before complete-covariate materialization."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import pyarrow.parquet as pq

from spva_ag.data.v2_complete_covariate_alignment import PHYSICAL_FEATURES
from spva_ag.data.v2_complete_covariates import (
    CompleteCovariateError,
    require_sha256,
    sha256_path,
)


_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")

POINT_ARTIFACT_SPECS: dict[str, dict[str, Any]] = {
    "bgc": {
        "manifest": "bgc_extraction_manifest.json",
        "status": "completed_copernicus_bgc_r11_point_covariates",
        "artifact": "copernicus_bgc_r11_sample_covariates.parquet",
        "source_count": 132,
        "required_columns": {
            "sample_id",
            "bgc_time_idx",
            "bgc_lat_idx",
            "bgc_lon_idx",
            "bgc_lower_depth_idx",
            "bgc_upper_depth_idx",
            "bgc_upper_depth_weight",
            "bgc_time_hours_since_1950",
            "bgc_latitude_deg",
            "bgc_longitude_deg",
            "bgc_lower_depth_m",
            "bgc_upper_depth_m",
            *{
                column
                for variable in ("o2", "no3", "po4", "si")
                for column in (
                    f"copernicus_{variable}_mmol_m3",
                    f"{variable}_lookup_status",
                )
            },
        },
        "required_declarations": {
            "values_remain_native_mmol_m3_until_ts_density_alignment": True,
            "deep_extrapolation": False,
            "post_2025_12_access": False,
        },
    },
    "woa23": {
        "manifest": "woa23_extraction_manifest.json",
        "status": "completed_woa23_r11_point_covariates",
        "artifact": "woa23_r11_sample_covariates.parquet",
        "source_count": 31,
        "required_columns": {
            "sample_id",
            *PHYSICAL_FEATURES.values(),
            *{f"{feature}_source" for feature in PHYSICAL_FEATURES},
        },
        "required_declarations": {
            "monthly_values_extrapolated_below_1500m": False,
            "annual_values_extrapolated_below_5500m": False,
        },
    },
}


def validate_code_commit(value: str) -> str:
    """Require a full lowercase Git commit identifier for runtime provenance."""

    if _COMMIT.fullmatch(value) is None:
        raise CompleteCovariateError("code commit must be a full lowercase Git SHA-1")
    return value


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CompleteCovariateError(f"invalid point manifest: {path.name}") from exc
    if not isinstance(payload, dict):
        raise CompleteCovariateError(f"point manifest is not an object: {path.name}")
    return payload


def _safe_artifact_path(root: Path, relative: object, expected: str) -> Path:
    if str(relative) != expected or Path(str(relative)).name != str(relative):
        raise CompleteCovariateError("point artifact path drift")
    return root / expected


def _require_completed_sources(
    manifest: Mapping[str, Any], *, expected_count: int
) -> None:
    sources = manifest.get("sources")
    if not isinstance(sources, list) or len(sources) != expected_count:
        raise CompleteCovariateError("point artifact source coverage drift")
    for record in sources:
        if not isinstance(record, Mapping):
            raise CompleteCovariateError("point artifact source record is invalid")
        digest = str(record.get("sha256", ""))
        if _SHA256.fullmatch(digest) is None:
            raise CompleteCovariateError("point artifact source hash is not complete")


def validate_completed_point_artifact(
    *,
    root: Path,
    kind: str,
    config_sha256: str,
    samples_sha256: str,
    expected_rows: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one no-overwrite point artifact after strict provenance checks."""

    spec = POINT_ARTIFACT_SPECS.get(kind)
    if spec is None:
        raise CompleteCovariateError(f"unsupported point artifact kind: {kind}")
    manifest_path = root / str(spec["manifest"])
    manifest = _load_json(manifest_path)
    if manifest.get("status") != spec["status"]:
        raise CompleteCovariateError(f"{kind} point artifact is not complete")
    if manifest.get("execute") is not True or manifest.get(
        "full_source_hashes_verified"
    ) is not True:
        raise CompleteCovariateError(f"{kind} point artifact is planning-only")
    if manifest.get("config_sha256") != config_sha256:
        raise CompleteCovariateError(f"{kind} point artifact config drift")
    if manifest.get("samples_sha256") != samples_sha256:
        raise CompleteCovariateError(f"{kind} point artifact sample authority drift")

    declarations = manifest.get("declarations")
    if not isinstance(declarations, Mapping):
        raise CompleteCovariateError(f"{kind} point declarations are missing")
    for name in (
        "target_values_read",
        "formal_test_values_read",
        "training_started",
        "e16_run",
        "e23_run",
    ):
        if declarations.get(name) is not False:
            raise CompleteCovariateError(f"forbidden declaration in {kind}: {name}")
    for name, expected in spec["required_declarations"].items():
        if declarations.get(name) is not expected:
            raise CompleteCovariateError(f"{kind} declaration drift: {name}")
    _require_completed_sources(manifest, expected_count=int(spec["source_count"]))

    artifact = manifest.get("artifact")
    if not isinstance(artifact, Mapping):
        raise CompleteCovariateError(f"{kind} point artifact record is missing")
    path = _safe_artifact_path(root, artifact.get("path"), str(spec["artifact"]))
    require_sha256(path, str(artifact.get("sha256", "")), f"{kind} point artifact")
    if path.stat().st_size != int(artifact.get("bytes", -1)):
        raise CompleteCovariateError(f"{kind} point artifact size drift")
    parquet = pq.ParquetFile(path)
    if (
        parquet.metadata.num_rows != expected_rows
        or int(artifact.get("row_count", -1)) != expected_rows
    ):
        raise CompleteCovariateError(f"{kind} point artifact row-count drift")
    columns = parquet.schema_arrow.names
    if artifact.get("columns") != columns:
        raise CompleteCovariateError(f"{kind} point artifact column record drift")
    required = set(spec["required_columns"])
    if not required.issubset(columns):
        raise CompleteCovariateError(f"{kind} point artifact schema drift")
    frame = pd.read_parquet(path)
    return frame, {
        "manifest_sha256": sha256_path(manifest_path),
        "artifact_sha256": str(artifact["sha256"]),
        "artifact_bytes": path.stat().st_size,
        "rows": len(frame),
        "columns": columns,
        "source_files": int(spec["source_count"]),
    }


__all__ = [
    "POINT_ARTIFACT_SPECS",
    "validate_code_commit",
    "validate_completed_point_artifact",
]
