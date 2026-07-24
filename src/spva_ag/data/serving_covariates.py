from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from spva_ag.models.spva_ag_v1 import DEFAULT_GATE_QC_FEATURES, DEFAULT_OPTICAL_FEATURES

RRS_BANDS: tuple[int, ...] = (412, 443, 488, 531, 547, 555, 667)
RAW_OPTICAL_VARIABLES: tuple[str, ...] = (
    "chlorophyll_surface",
    *(f"rrs_{band}_surface" for band in RRS_BANDS),
    "kd490_surface",
    "par_surface",
)
PROCESSED_REQUIRED_VARIABLES: tuple[str, ...] = (
    "woa_temperature_gapfilled",
    "woa_salinity_gapfilled",
    "woa_oxygen_gapfilled",
    "woa_aou_gapfilled",
    "woa_nitrate_gapfilled",
    "woa_phosphate_gapfilled",
    "woa_silicate_gapfilled",
    "bottom_depth",
    "bottom_depth_smooth_5deg",
    "bottom_depth_smooth_10deg",
    "distance_to_coast_km",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _open_dataset(path: Path) -> xr.Dataset:
    errors = []
    for engine in ("h5netcdf", None, "netcdf4", "scipy"):
        try:
            if engine:
                return xr.open_dataset(path, engine=engine, decode_times=False).load()
            return xr.open_dataset(path, decode_times=False).load()
        except Exception as exc:  # noqa: BLE001 - all backend errors are reported together.
            errors.append(f"{engine or 'default'}={type(exc).__name__}: {exc}")
    raise OSError(" | ".join(errors))


def _write_blocker_report(
    *,
    report_dir: Path,
    dataset_name: str,
    command: str,
    processed_covariates: Path,
    raw_covariates: Path,
    qc_covariates: Path | None,
    output_path: Path,
    blockers: list[str],
) -> dict[str, Path]:
    lines = [
        "# Serving Covariates Preparation Blocker Report",
        "",
        f"- dataset_name: {dataset_name}",
        f"- command: `{command}`",
        f"- processed_covariates: `{processed_covariates.as_posix()}`",
        f"- raw_covariates: `{raw_covariates.as_posix()}`",
        f"- qc_covariates: `{qc_covariates.as_posix() if qc_covariates else 'unavailable'}`",
        f"- output_path: `{output_path.as_posix()}`",
    ]
    for blocker in blockers:
        lines.append(f"- blocker: {blocker}")
    lines.extend(["", "Serving covariate preparation cannot proceed until blockers are resolved.", ""])
    return {
        "blocker_report": _write_text(
            report_dir / "serving_covariates_blocker_report.md",
            "\n".join(lines),
        )
    }


def _safe_log(values: xr.DataArray, eps: float) -> xr.DataArray:
    return xr.apply_ufunc(np.log, values.where(values > 0.0) + float(eps)).astype("float32")


def _engineer_optical_features(ds: xr.Dataset, *, eps: float) -> dict[str, xr.DataArray]:
    features: dict[str, xr.DataArray] = {}
    if "chlorophyll_surface" in ds:
        features["log_chlorophyll_surface"] = _safe_log(ds["chlorophyll_surface"], eps)
    for band in RRS_BANDS:
        raw = f"rrs_{band}_surface"
        if raw in ds:
            features[f"log_rrs_{band}_surface"] = _safe_log(ds[raw], eps)
    for a, b in [(412, 443), (443, 488), (488, 555), (412, 555), (443, 555), (667, 555)]:
        left = f"log_rrs_{a}_surface"
        right = f"log_rrs_{b}_surface"
        if left in features and right in features:
            features[f"log_rrs_{a}_{b}"] = (features[left] - features[right]).astype("float32")
    for a, b in [(412, 488), (488, 555), (555, 667)]:
        left = f"log_rrs_{a}_surface"
        right = f"log_rrs_{b}_surface"
        if left in features and right in features:
            features[f"rrs_slope_{a}_{b}"] = (
                -1.0 * (features[right] - features[left]) / float(b - a)
            ).astype("float32")
    blue = [f"rrs_{band}_surface" for band in (412, 443, 488) if f"rrs_{band}_surface" in ds]
    green = [f"rrs_{band}_surface" for band in (531, 547, 555) if f"rrs_{band}_surface" in ds]
    if blue:
        features["blue_rrs_mean"] = xr.concat([ds[name] for name in blue], dim="_optical").mean(
            "_optical"
        ).astype("float32")
    if green:
        features["green_rrs_mean"] = xr.concat([ds[name] for name in green], dim="_optical").mean(
            "_optical"
        ).astype("float32")
    if "rrs_667_surface" in ds:
        features["red_rrs_667"] = ds["rrs_667_surface"].astype("float32")
    if "blue_rrs_mean" in features and "green_rrs_mean" in features:
        features["optical_blue_green_index"] = (
            _safe_log(features["blue_rrs_mean"], eps) - _safe_log(features["green_rrs_mean"], eps)
        ).astype("float32")
    if "red_rrs_667" in features and "green_rrs_mean" in features:
        features["optical_red_green_index"] = (
            _safe_log(features["red_rrs_667"], eps) - _safe_log(features["green_rrs_mean"], eps)
        ).astype("float32")
    if "kd490_surface" in ds:
        features["log_kd490_surface"] = _safe_log(ds["kd490_surface"], eps)
    if "par_surface" in ds:
        features["log1p_par_surface"] = xr.apply_ufunc(
            np.log1p,
            ds["par_surface"].where(ds["par_surface"] >= 0.0),
        ).astype("float32")
    return features


def _satellite_availability(raw: xr.Dataset) -> xr.DataArray:
    checks = [raw[name].notnull() for name in RAW_OPTICAL_VARIABLES if name in raw]
    if not checks:
        raise ValueError("No raw optical variables are available for satellite QC")
    return xr.concat(checks, dim="_raw_optical").all("_raw_optical")


def _qc_or_default(
    qc: xr.Dataset | None,
    name: str,
    fallback: xr.DataArray,
) -> xr.DataArray:
    if qc is None or name not in qc:
        return fallback.astype("float32")
    values = qc[name]
    return values.where(np.isfinite(values), fallback).astype("float32")


def _satellite_qc(raw: xr.Dataset, qc: xr.Dataset | None = None) -> dict[str, xr.DataArray]:
    available = _satellite_availability(raw)
    if qc is not None and "satellite_available" in qc:
        available = qc["satellite_available"].where(np.isfinite(qc["satellite_available"]), available)
        available = available > 0.0
    gapfill_fallback = xr.where(available, 0.0, 5.0).astype("float32")
    high_risk_fallback = xr.where(available, 0.0, 1.0).astype("float32")
    year_fallback = xr.where(available, 10.0, 0.0).astype("float32")
    distance_fallback = xr.where(available, 0.0, 9999.0).astype("float32")
    distance_name = (
        "local_modis_sample_distance_km"
        if qc is not None and "local_modis_sample_distance_km" in qc
        else "satellite_distance_to_valid"
    )
    return {
        "satellite_available": available.astype("float32"),
        "satellite_gapfill_level": _qc_or_default(qc, "satellite_gapfill_level", gapfill_fallback),
        "satellite_high_risk_gapfill_flag": _qc_or_default(
            qc,
            "satellite_high_risk_gapfill_flag",
            high_risk_fallback,
        ),
        "satellite_source_year_count": _qc_or_default(qc, "satellite_source_year_count", year_fallback),
        "local_modis_sample_distance_km": _qc_or_default(qc, distance_name, distance_fallback),
    }


def _missing_variables(ds: xr.Dataset, names: tuple[str, ...], label: str) -> list[str]:
    return [f"{label}_missing_variable_{name}" for name in names if name not in ds]


def _finite_fraction(ds: xr.Dataset, columns: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in columns:
        if name in ds:
            values = np.asarray(ds[name].values)
            out[name] = float(np.isfinite(values).mean()) if values.size else 0.0
    return out


def _write_manifest(
    path: Path,
    *,
    dataset_name: str,
    command: str,
    processed_covariates: Path,
    raw_covariates: Path,
    qc_covariates: Path | None,
    output_path: Path,
    variable_count: int,
    raw_optical_finite_fraction: dict[str, float],
) -> Path:
    payload: dict[str, Any] = {
        "dataset_name": dataset_name,
        "created_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "command": command,
        "processed_covariates": processed_covariates.as_posix(),
        "processed_covariates_sha256": _sha256(processed_covariates),
        "raw_covariates": raw_covariates.as_posix(),
        "raw_covariates_sha256": _sha256(raw_covariates),
        "qc_covariates": qc_covariates.as_posix() if qc_covariates else None,
        "qc_covariates_sha256": _sha256(qc_covariates) if qc_covariates else None,
        "output_path": output_path.as_posix(),
        "output_sha256": _sha256(output_path),
        "variable_count": int(variable_count),
        "required_gate_qc_features": list(DEFAULT_GATE_QC_FEATURES),
        "required_optical_features": list(DEFAULT_OPTICAL_FEATURES),
        "raw_optical_finite_fraction": raw_optical_finite_fraction,
        "storage_rule": "Prepared serving covariates remain under ignored local storage.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def prepare_serving_covariates(
    processed_covariates_path: str | Path,
    raw_covariates_path: str | Path,
    output_path: str | Path,
    report_dir: str | Path,
    *,
    command: str,
    dataset_name: str,
    qc_covariates_path: str | Path | None = None,
    eps: float = 1.0e-8,
) -> dict[str, Path]:
    processed_path = Path(processed_covariates_path)
    raw_path = Path(raw_covariates_path)
    qc_path = Path(qc_covariates_path) if qc_covariates_path else None
    output = Path(output_path)
    reports = Path(report_dir)
    blockers: list[str] = []
    if not processed_path.exists():
        blockers.append("processed_covariates_missing")
    if not raw_path.exists():
        blockers.append("raw_covariates_missing")
    if qc_path is not None and not qc_path.exists():
        blockers.append("qc_covariates_missing")
    if blockers:
        return _write_blocker_report(
            report_dir=reports,
            dataset_name=dataset_name,
            command=command,
            processed_covariates=processed_path,
            raw_covariates=raw_path,
            qc_covariates=qc_path,
            output_path=output,
            blockers=blockers,
        )

    try:
        processed = _open_dataset(processed_path)
        raw = _open_dataset(raw_path)
        qc = _open_dataset(qc_path) if qc_path is not None else None
    except Exception as exc:  # noqa: BLE001 - local report is more useful than traceback here.
        return _write_blocker_report(
            report_dir=reports,
            dataset_name=dataset_name,
            command=command,
            processed_covariates=processed_path,
            raw_covariates=raw_path,
            qc_covariates=qc_path,
            output_path=output,
            blockers=[f"covariates_open_failed: {type(exc).__name__}: {exc}"],
        )

    try:
        blockers = [
            *_missing_variables(processed, PROCESSED_REQUIRED_VARIABLES, "processed_covariates"),
            *_missing_variables(raw, RAW_OPTICAL_VARIABLES, "raw_covariates"),
        ]
        if blockers:
            return _write_blocker_report(
                report_dir=reports,
                dataset_name=dataset_name,
                command=command,
                processed_covariates=processed_path,
                raw_covariates=raw_path,
                qc_covariates=qc_path,
                output_path=output,
                blockers=blockers,
            )
        out = processed.copy()
        for name in RAW_OPTICAL_VARIABLES:
            out[name] = raw[name].astype("float32")
        for name, value in _engineer_optical_features(raw, eps=float(eps)).items():
            out[name] = value.astype("float32")
        for name, value in _satellite_qc(raw, qc).items():
            out[name] = value.astype("float32")
        if "domain_class" in raw:
            out["domain_class"] = raw["domain_class"].astype("float32")
            out["domain_class"].attrs.setdefault(
                "domain_class_status", "unavailable_unvalidated_domain_class"
            )
            out["domain_class"].attrs.setdefault("source_variable", "domain_class")
        elif "region_class" in raw:
            out["domain_class"] = raw["region_class"].astype("float32")
            out["domain_class"].attrs.update(
                {
                    "domain_class_status": "unavailable_unvalidated_region_class_alias",
                    "source_variable": "region_class",
                }
            )
        elif "domain_class" not in out:
            out["domain_class"] = xr.full_like(
                _satellite_availability(raw), np.nan, dtype="float32"
            )
            out["domain_class"].attrs.update(
                {
                    "domain_class_status": "unavailable_missing_source",
                    "source_variable": "none",
                }
            )
        out.attrs.update(
            {
                "dataset_name": dataset_name,
                "model_name": "SPVA-Ag",
                "model_version": "v1.0",
                "storage_rule": "Prepared local serving covariates; do not commit.",
            }
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        out.to_netcdf(output, engine="h5netcdf")
        reports.mkdir(parents=True, exist_ok=True)
        raw_finite = _finite_fraction(raw, RAW_OPTICAL_VARIABLES)
        manifest = _write_manifest(
            reports / "serving_covariates_manifest.json",
            dataset_name=dataset_name,
            command=command,
            processed_covariates=processed_path,
            raw_covariates=raw_path,
            qc_covariates=qc_path,
            output_path=output,
            variable_count=len(out.data_vars),
            raw_optical_finite_fraction=raw_finite,
        )
        report = _write_text(
            reports / "serving_covariates_report.md",
            "\n".join(
                [
                    "# Serving Covariates Preparation Report",
                    "",
                    f"- dataset_name: {dataset_name}",
                    f"- output_path: `{output.as_posix()}`",
                    f"- variable_count: {len(out.data_vars)}",
                    "- status: success",
                    "",
                ]
            ),
        )
    finally:
        processed.close()
        raw.close()
        if qc is not None:
            qc.close()

    return {"serving_covariates": output, "manifest": manifest, "run_report": report}


__all__ = [
    "PROCESSED_REQUIRED_VARIABLES",
    "RAW_OPTICAL_VARIABLES",
    "prepare_serving_covariates",
]
