from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from spva_ag.reports.figure_sources import MANIFEST_COLUMNS


WAVELENGTH_DIM = "wavelength_nm"
MONTH_DIM = "month"
DEPTH_DIM = "depth_m"
LAT_DIM = "lat"
LON_DIM = "lon"
SURFACE_AG_PANELS: tuple[tuple[int, str], ...] = (
    (275, "figure_07_surface_ag275"),
    (350, "figure_07_surface_ag350"),
    (380, "figure_07_surface_ag380"),
    (443, "figure_07_surface_ag443"),
)
SURFACE_SLOPE_PANELS: tuple[tuple[int, int, str], ...] = (
    (275, 295, "figure_07_surface_s275_295"),
    (380, 443, "figure_07_surface_s380_443"),
)
BASELINE_DIFFERENCE_TARGET_NM = 443
BASELINE_DIFFERENCE_PANEL_NAME = "figure_07_surface_ag443_minus_c0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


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
        except Exception as exc:  # noqa: BLE001 - report all backend attempts together.
            errors.append(f"{engine or 'default'}={type(exc).__name__}: {exc}")
    raise OSError(f"Could not open NetCDF {path}: {' | '.join(errors)}")


def _fraction(numerator: np.ndarray, denominator: np.ndarray) -> float:
    denom = int(np.asarray(denominator, dtype=bool).sum())
    if denom == 0:
        return float("nan")
    return float((np.asarray(numerator, dtype=bool) & denominator).sum() / denom)


def _invalid_context_fraction(values: np.ndarray) -> float:
    arr = np.asarray(values)
    if arr.size == 0:
        return float("nan")
    if np.issubdtype(arr.dtype, np.number):
        valid = np.isfinite(arr.astype(float))
    else:
        text = pd.Series(arr.reshape(-1)).astype("string").str.strip().str.lower()
        valid = ~(text.isna() | text.isin(["", "unknown", "unavailable", "nan"]))
    return float(1.0 - np.asarray(valid, dtype=bool).mean())


def _positive_log(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    valid = np.isfinite(arr) & (arr > 0)
    out[valid] = np.log(arr[valid] + 1.0e-8)
    return out


def _slope_values(ag: np.ndarray, wavelengths: np.ndarray, start_nm: int, end_nm: int) -> np.ndarray:
    selected = (wavelengths >= int(start_nm)) & (wavelengths <= int(end_nm))
    if int(selected.sum()) < 2:
        return np.full(ag.shape[:-1], np.nan, dtype=float)
    x = wavelengths[selected].astype(float)
    y = _positive_log(ag[..., selected])
    valid = np.isfinite(y)
    count = valid.sum(axis=-1, keepdims=True)
    enough = count[..., 0] >= 2
    x_view = x.reshape((1,) * (y.ndim - 1) + (len(x),))
    x_sum = np.sum(np.where(valid, x_view, 0.0), axis=-1, keepdims=True)
    y_sum = np.sum(np.where(valid, y, 0.0), axis=-1, keepdims=True)
    x_mean = np.divide(x_sum, count, out=np.zeros_like(x_sum, dtype=float), where=count > 0)
    y_mean = np.divide(y_sum, count, out=np.zeros_like(y_sum, dtype=float), where=count > 0)
    x_center = np.where(valid, x_view - x_mean, 0.0)
    y_center = np.where(valid, y - y_mean, 0.0)
    denom = np.sum(x_center**2, axis=-1)
    beta = np.divide(
        np.sum(x_center * y_center, axis=-1),
        denom,
        out=np.full_like(denom, np.nan, dtype=float),
        where=denom > 1.0e-12,
    )
    slope = -beta
    return np.where(enough & np.isfinite(slope), slope, np.nan)


def _nearest_wavelength_index(wavelengths: np.ndarray, target_nm: int) -> int:
    return int(np.argmin(np.abs(wavelengths.astype(float) - float(target_nm))))


def _flat_spatial_frame(ds: xr.Dataset, depth_value: Any, month_value: Any) -> pd.DataFrame:
    lat = np.asarray(ds[LAT_DIM].values, dtype=float)
    lon = np.asarray(ds[LON_DIM].values, dtype=float)
    rows = []
    for i, lat_value in enumerate(lat):
        for j, lon_value in enumerate(lon):
            rows.append(
                {
                    "month": month_value,
                    "depth_m": depth_value,
                    "lat": float(lat_value),
                    "lon": float(lon_value),
                    "_lat_index": i,
                    "_lon_index": j,
                }
            )
    return pd.DataFrame(rows)


def _spatial_slice(ds: xr.Dataset, variable: str, month: Any, depth: Any) -> np.ndarray:
    return np.asarray(ds[variable].sel({MONTH_DIM: month, DEPTH_DIM: depth}).values)


def _spectrum_slice(ds: xr.Dataset, month: Any, depth: Any) -> np.ndarray:
    return np.asarray(ds["ag_mean"].sel({MONTH_DIM: month, DEPTH_DIM: depth}).values, dtype=float)


def _metric_notes(missing_optional: list[str]) -> str:
    return "; ".join(missing_optional) if missing_optional else "ok"


def _manifest_row(
    *,
    figure_id: str,
    panel_id: str,
    artifact: Path,
    command: str,
    input_metric_schema: str,
    date_created_utc: str,
    version_stamp: str,
) -> dict[str, str]:
    return {
        "figure_id": figure_id,
        "panel_id": panel_id,
        "source_artifact_local_path_rule": artifact.as_posix(),
        "source_artifact_checksum": _sha256(artifact),
        "script_or_notebook_command": command,
        "input_metric_schema": input_metric_schema,
        "date_created_utc": date_created_utc,
        "version_stamp": version_stamp,
        "caption_draft_path": "manuscript/figures/figure_plan.md",
        "privacy_review_status": "aggregate_local_only_reviewed",
    }


def _release_blockers(row: dict[str, Any], missing_optional: list[str]) -> str:
    blockers: list[str] = []
    for name in [
        "negative_ag_fraction",
        "nonmonotonic_pair_fraction",
        "s275_295_negative_fraction",
        "s380_443_negative_fraction",
        "domain_validity_gap_fraction",
        "satellite_context_gap_fraction",
    ]:
        value = row.get(name)
        if pd.notna(value) and float(value) > 0.0:
            blockers.append(name)
    if "domain_class_unavailable" in missing_optional:
        blockers.append("domain_class_definition_and_provenance_unavailable")
    return "|".join(blockers) if blockers else "none"


def _has_validated_domain_class(ds: xr.Dataset) -> bool:
    if "domain_class" not in ds.data_vars:
        return False
    domain = ds["domain_class"]
    return bool(
        domain.attrs.get("domain_class_status") == "available_validated_v4"
        and "flag_values" in domain.attrs
        and str(domain.attrs.get("flag_meanings", "")).strip()
        and (
            str(domain.attrs.get("source_variable", "")).strip()
            or str(domain.attrs.get("provenance", "")).strip()
        )
    )


def _qa_rows(
    ds: xr.Dataset,
    *,
    product_candidate: str,
    adjacent_delta_upper_bound: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    wavelengths = np.asarray(ds[WAVELENGTH_DIM].values, dtype=float)
    rows: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []
    missing_optional: list[str] = []
    has_shape = "shape_correction_abs_log_units" in ds.data_vars
    has_domain = _has_validated_domain_class(ds)
    has_reliability = "modis_reliability" in ds.data_vars
    has_gapfill = "gapfill_level" in ds.data_vars
    if not has_shape:
        missing_optional.append("shape_correction_unavailable")
    if not has_domain:
        missing_optional.append("domain_class_unavailable")
    if not has_reliability:
        missing_optional.append("modis_reliability_unavailable")
    if not has_gapfill:
        missing_optional.append("gapfill_level_unavailable")

    for month in ds[MONTH_DIM].values.tolist():
        for depth in ds[DEPTH_DIM].values.tolist():
            ag = _spectrum_slice(ds, month, depth)
            valid_mask = (
                np.asarray(
                    ds["valid_prediction_mask"].sel({MONTH_DIM: month, DEPTH_DIM: depth}).values,
                    dtype=bool,
                )
                if "valid_prediction_mask" in ds.data_vars
                else np.isfinite(ag).any(axis=-1)
            )
            finite = np.isfinite(ag)
            valid_cell = valid_mask & finite.any(axis=-1)
            full_finite = valid_mask & finite.all(axis=-1)
            finite_pairs = valid_mask[..., None] & np.isfinite(ag[..., :-1]) & np.isfinite(ag[..., 1:])
            nonmonotonic = (ag[..., 1:] - ag[..., :-1]) > 0
            log_ag = _positive_log(ag)
            positive_pairs = (
                valid_mask[..., None]
                & np.isfinite(log_ag[..., :-1])
                & np.isfinite(log_ag[..., 1:])
            )
            excessive_drop = (log_ag[..., :-1] - log_ag[..., 1:]) > float(
                adjacent_delta_upper_bound
            )
            s275 = _slope_values(ag, wavelengths, 275, 295)
            s380 = _slope_values(ag, wavelengths, 380, 443)
            if has_domain:
                domain_gap = _invalid_context_fraction(_spatial_slice(ds, "domain_class", month, depth))
            else:
                domain_gap = float("nan")
            if has_reliability:
                reliability = _spatial_slice(ds, "modis_reliability", month, depth)
                reliability_gap = ~np.isfinite(np.asarray(reliability, dtype=float))
                if has_gapfill:
                    gap = _spatial_slice(ds, "gapfill_level", month, depth)
                    reliability_gap |= ~np.isfinite(np.asarray(gap, dtype=float))
                satellite_gap = float(reliability_gap.mean())
            else:
                satellite_gap = float("nan")
            if has_shape:
                shape = np.asarray(
                    _spatial_slice(ds, "shape_correction_abs_log_units", month, depth),
                    dtype=float,
                )
                shape_max = float(np.nanmax(shape))
                shape_median = float(np.nanmedian(shape))
            else:
                shape_max = float("nan")
                shape_median = float("nan")
            row = {
                "product_candidate": product_candidate,
                "month": month,
                "depth_m": depth,
                "valid_ocean_fraction": float(valid_cell.sum() / valid_cell.size),
                "full_finite_spectrum_fraction": float(full_finite.sum() / valid_mask.size),
                "negative_ag_fraction": _fraction(ag < 0, finite & valid_mask[..., None]),
                "nonmonotonic_pair_fraction": _fraction(nonmonotonic, finite_pairs),
                "adjacent_delta_violation_fraction": _fraction(excessive_drop, positive_pairs),
                "s275_295_negative_fraction": _fraction(s275 < 0, np.isfinite(s275)),
                "s380_443_negative_fraction": _fraction(s380 < 0, np.isfinite(s380)),
                "domain_validity_gap_fraction": domain_gap,
                "satellite_context_gap_fraction": satellite_gap,
                "transformer_imputed_feature_groups": str(
                    ds.attrs.get("transformer_imputed_feature_groups", "unavailable")
                ),
                "shape_correction_max_abs_log_units": shape_max,
                "shape_correction_median_abs_log_units": shape_median,
                "notes": _metric_notes(missing_optional),
            }
            row["release_blockers"] = _release_blockers(row, missing_optional)
            rows.append(row)
            qc_rows.append(
                {
                    "model_name": "SPVA-Ag",
                    "model_version": "v1.0",
                    "product_candidate": product_candidate,
                    "month": month,
                    "depth_m": depth,
                    "valid_ocean_fraction": row["valid_ocean_fraction"],
                    "full_finite_spectrum_fraction": row["full_finite_spectrum_fraction"],
                    "nonmonotonic_pair_fraction": row["nonmonotonic_pair_fraction"],
                    "adjacent_delta_violation_fraction": row["adjacent_delta_violation_fraction"],
                    "negative_ag_fraction": row["negative_ag_fraction"],
                    "s275_295_negative_fraction": row["s275_295_negative_fraction"],
                    "s380_443_negative_fraction": row["s380_443_negative_fraction"],
                    "domain_validity_gap_fraction": row["domain_validity_gap_fraction"],
                    "notes": row["notes"],
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(qc_rows)


def _surface_month_depth(ds: xr.Dataset) -> tuple[Any, Any]:
    return ds[MONTH_DIM].values.tolist()[0], ds[DEPTH_DIM].values.tolist()[0]


def _baseline_difference_frame(
    ds: xr.Dataset,
    baseline: xr.Dataset,
    base: pd.DataFrame,
    *,
    month: Any,
    depth: Any,
) -> pd.DataFrame:
    wavelengths = np.asarray(ds[WAVELENGTH_DIM].values, dtype=float)
    baseline_wavelengths = np.asarray(baseline[WAVELENGTH_DIM].values, dtype=float)
    idx = _nearest_wavelength_index(wavelengths, BASELINE_DIFFERENCE_TARGET_NM)
    baseline_idx = _nearest_wavelength_index(baseline_wavelengths, BASELINE_DIFFERENCE_TARGET_NM)
    product_ag = np.asarray(
        ds["ag_mean"]
        .sel({MONTH_DIM: month, DEPTH_DIM: depth})
        .isel({WAVELENGTH_DIM: idx})
        .transpose(LAT_DIM, LON_DIM)
        .values,
        dtype=float,
    )
    baseline_ag = np.asarray(
        baseline["ag_mean"]
        .sel({MONTH_DIM: month, DEPTH_DIM: depth})
        .isel({WAVELENGTH_DIM: baseline_idx})
        .transpose(LAT_DIM, LON_DIM)
        .values,
        dtype=float,
    )
    lat_i = base["_lat_index"].to_numpy(dtype=int)
    lon_i = base["_lon_index"].to_numpy(dtype=int)
    frame = base[["month", "depth_m", "lat", "lon"]].copy()
    frame["ag443_minus_c0"] = product_ag[lat_i, lon_i] - baseline_ag[lat_i, lon_i]
    return frame


def _panel_sources(ds: xr.Dataset, output: Path, baseline: xr.Dataset | None = None) -> dict[str, Path]:
    month, depth = _surface_month_depth(ds)
    wavelengths = np.asarray(ds[WAVELENGTH_DIM].values, dtype=float)
    ag = _spectrum_slice(ds, month, depth)
    base = _flat_spatial_frame(ds, depth, month)
    lat_i = base["_lat_index"].to_numpy(dtype=int)
    lon_i = base["_lon_index"].to_numpy(dtype=int)
    paths: dict[str, Path] = {}
    for target, name in SURFACE_AG_PANELS:
        idx = _nearest_wavelength_index(wavelengths, target)
        frame = base[["month", "depth_m", "lat", "lon"]].copy()
        frame[f"ag{target}"] = ag[lat_i, lon_i, idx]
        paths[name] = _write_csv(output / f"{name}.csv", frame)
    for start_nm, end_nm, name in SURFACE_SLOPE_PANELS:
        slope = _slope_values(ag, wavelengths, start_nm, end_nm)
        slope_frame = base[["month", "depth_m", "lat", "lon"]].copy()
        slope_frame[f"s{start_nm}_{end_nm}"] = slope[lat_i, lon_i]
        paths[name] = _write_csv(output / f"{name}.csv", slope_frame)
    if baseline is not None and "ag_mean" in baseline.data_vars and WAVELENGTH_DIM in baseline.coords:
        paths[BASELINE_DIFFERENCE_PANEL_NAME] = _write_csv(
            output / f"{BASELINE_DIFFERENCE_PANEL_NAME}.csv",
            _baseline_difference_frame(ds, baseline, base, month=month, depth=depth),
        )
    qc = base[["month", "depth_m", "lat", "lon"]].copy()
    for variable in ["modis_reliability", "gapfill_level", "domain_class", "valid_prediction_mask"]:
        if variable == "domain_class" and not _has_validated_domain_class(ds):
            qc[variable] = np.nan
        elif variable in ds.data_vars:
            values = _spatial_slice(ds, variable, month, depth)
            qc[variable] = values[lat_i, lon_i]
        else:
            qc[variable] = np.nan
    paths["figure_07_qc_context"] = _write_csv(output / "figure_07_qc_context.csv", qc)
    return paths


def _figure_manifest(
    paths: dict[str, Path],
    output: Path,
    *,
    command: str,
    version_stamp: str,
) -> Path:
    created = datetime.now(UTC).replace(microsecond=0).isoformat()
    rows = [
        _manifest_row(
            figure_id="Figure 7",
            panel_id=f"surface_ag{target}",
            artifact=paths[name],
            command=command,
            input_metric_schema="product/specification/product_specification.md",
            date_created_utc=created,
            version_stamp=version_stamp,
        )
        for target, name in SURFACE_AG_PANELS
    ]
    rows.extend(
        [
            _manifest_row(
                figure_id="Figure 7",
                panel_id=f"surface_s{start_nm}_{end_nm}",
                artifact=paths[name],
                command=command,
                input_metric_schema="results/metrics/product_map_qa.schema.csv",
                date_created_utc=created,
                version_stamp=version_stamp,
            )
            for start_nm, end_nm, name in SURFACE_SLOPE_PANELS
        ]
    )
    if BASELINE_DIFFERENCE_PANEL_NAME in paths:
        rows.append(
            _manifest_row(
                figure_id="Figure 7",
                panel_id="surface_ag443_minus_c0",
                artifact=paths[BASELINE_DIFFERENCE_PANEL_NAME],
                command=command,
                input_metric_schema="product/specification/product_specification.md",
                date_created_utc=created,
                version_stamp=version_stamp,
            )
        )
    rows.extend(
        [
        _manifest_row(
            figure_id="Figure 7",
            panel_id="qc_context",
            artifact=paths["figure_07_qc_context"],
            command=command,
            input_metric_schema="product/qc_layers/qc_layer_specification.md",
            date_created_utc=created,
            version_stamp=version_stamp,
        ),
        ]
    )
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    return _write_csv(output / "figure_source_manifest.csv", manifest)


def _release_report(product_candidate: str, qa: pd.DataFrame, *, status: str) -> str:
    blockers = sorted(
        {
            item
            for value in qa.get("release_blockers", pd.Series(dtype=object)).astype(str)
            for item in value.split("|")
            if item and item != "none" and item != "nan"
        }
    )
    lines = [
        "# Product Map QA Release Gate Summary",
        "",
        f"- product_candidate: {product_candidate}",
        f"- status: {status}",
        f"- blocker_count: {len(blockers)}",
        f"- blockers: {', '.join(blockers) if blockers else 'none'}",
        "",
        "This local report is a QA gate summary, not a public-release approval.",
        "",
    ]
    if not qa.empty:
        lines.extend(["## QA Rows", "", "```csv", qa.to_csv(index=False).strip(), "```", ""])
    return "\n".join(lines)


def _missing_product_package(
    product_path: Path,
    output: Path,
    *,
    product_candidate: str,
    command: str,
) -> dict[str, Path]:
    blocker = _write_text(
        output / "product_map_qa_blocker_report.md",
        "\n".join(
            [
                "# Product Map QA Blocker Report",
                "",
                f"- product_candidate: {product_candidate}",
                f"- command: `{command}`",
                f"- product_path: `{product_path.as_posix()}`",
                "- blocker: product_file_missing",
                "",
                "Global product maps and map QA cannot be completed until a product NetCDF is available.",
                "",
            ]
        ),
    )
    summary = _write_text(
        output / "release_gate_summary.md",
        "\n".join(
            [
                "# Product Map QA Release Gate Summary",
                "",
                f"- product_candidate: {product_candidate}",
                "- status: blocked",
                "- blockers: product_file_missing",
                "",
            ]
        ),
    )
    return {"blocker_report": blocker, "release_gate_summary": summary}


def build_product_map_qa_package(
    product_path: str | Path,
    output_dir: str | Path,
    *,
    command: str,
    product_candidate: str,
    version_stamp: str,
    baseline_product_path: str | Path | None = None,
    baseline_candidate: str = "C0",
    adjacent_delta_upper_bound: float = 0.12,
) -> dict[str, Path]:
    product = Path(product_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not product.exists():
        return _missing_product_package(
            product,
            output,
            product_candidate=product_candidate,
            command=command,
        )
    baseline_product = Path(baseline_product_path) if baseline_product_path is not None else None
    if baseline_product is not None and not baseline_product.exists():
        blocker = _write_text(
            output / "product_map_qa_blocker_report.md",
            "\n".join(
                [
                    "# Product Map QA Blocker Report",
                    "",
                    f"- product_candidate: {product_candidate}",
                    f"- baseline_candidate: {baseline_candidate}",
                    f"- baseline_product_path: `{baseline_product.as_posix()}`",
                    "- blocker: baseline_product_file_missing",
                    "",
                ]
            ),
        )
        summary = _write_text(
            output / "release_gate_summary.md",
            _release_report(product_candidate, pd.DataFrame(), status="blocked"),
        )
        return {"blocker_report": blocker, "release_gate_summary": summary}
    ds = _open_dataset(product)
    baseline_ds = _open_dataset(baseline_product) if baseline_product is not None else None
    required = {"ag_mean", "valid_prediction_mask"}
    missing = sorted(required.difference(ds.data_vars))
    missing_dims = sorted({MONTH_DIM, DEPTH_DIM, LAT_DIM, LON_DIM, WAVELENGTH_DIM}.difference(ds.dims))
    if missing or missing_dims:
        blocker = _write_text(
            output / "product_map_qa_blocker_report.md",
            "\n".join(
                [
                    "# Product Map QA Blocker Report",
                    "",
                    f"- product_candidate: {product_candidate}",
                    f"- missing_variables: {missing}",
                    f"- missing_dimensions: {missing_dims}",
                    "- blocker: product_contract_mismatch",
                    "",
                ]
            ),
        )
        summary = _write_text(
            output / "release_gate_summary.md",
            _release_report(product_candidate, pd.DataFrame(), status="blocked"),
        )
        return {"blocker_report": blocker, "release_gate_summary": summary}
    qa, qc = _qa_rows(
        ds,
        product_candidate=product_candidate,
        adjacent_delta_upper_bound=adjacent_delta_upper_bound,
    )
    paths: dict[str, Path] = {}
    paths["product_map_qa"] = _write_csv(output / "product_map_qa.csv", qa)
    paths["map_qc_metrics"] = _write_csv(output / "map_qc_metrics.csv", qc)
    paths.update(_panel_sources(ds, output, baseline_ds))
    paths["figure_source_manifest"] = _figure_manifest(
        paths,
        output,
        command=command,
        version_stamp=version_stamp,
    )
    status = "blocked" if qa["release_blockers"].astype(str).ne("none").any() else "preview_ready"
    paths["release_gate_summary"] = _write_text(
        output / "release_gate_summary.md",
        _release_report(product_candidate, qa, status=status),
    )
    ds.close()
    if baseline_ds is not None:
        baseline_ds.close()
    return paths


__all__ = ["build_product_map_qa_package"]
