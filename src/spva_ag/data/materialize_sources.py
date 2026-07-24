from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spva_ag.data.build_model_view import PROVENANCE_COLUMNS, TARGET_WAVELENGTHS, _read_table, _sha256
from spva_ag.models.spva_ag_v1 import (
    DEFAULT_BASE_DYNAMIC_FEATURES,
    DEFAULT_GATE_QC_FEATURES,
    DEFAULT_OPTICAL_FEATURES,
    DEFAULT_STATIC_FEATURES,
)


@dataclass(frozen=True)
class WideSourceMaterializationConfig:
    source_samples_table: str | Path
    source_values_table: str | Path
    output_dir: str | Path
    source_mask_table: str | Path | None = None
    source_splits_table: str | Path | None = None
    serving_covariates: str | Path | None = None
    sample_id_column: str = "sample_id"


@dataclass(frozen=True)
class WideSourceMaterializationResult:
    sample_table: Path
    target_table: Path
    split_table: Path | None
    manifest_path: Path


def _numeric_column(frame: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in frame:
        return pd.Series(default, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def _month_phase(frame: pd.DataFrame) -> pd.Series:
    if "month" in frame:
        month = pd.to_numeric(frame["month"], errors="coerce").fillna(1.0).clip(1.0, 12.0)
        return 2.0 * np.pi * (month - 1.0) / 12.0
    if "day_of_year" in frame:
        day = pd.to_numeric(frame["day_of_year"], errors="coerce").fillna(1.0).clip(1.0, 366.0)
        return 2.0 * np.pi * (day - 1.0) / 365.25
    return pd.Series(0.0, index=frame.index, dtype="float64")


def _season_harmonic(frame: pd.DataFrame, column: str) -> pd.Series:
    if column in frame:
        return _numeric_column(frame, column)
    phase = _month_phase(frame)
    if column == "season_sin":
        return np.sin(phase)
    if column == "season_cos":
        return np.cos(phase)
    if column == "season2_sin":
        return np.sin(2.0 * phase)
    if column == "season2_cos":
        return np.cos(2.0 * phase)
    if column == "season3_sin":
        return np.sin(3.0 * phase)
    if column == "season3_cos":
        return np.cos(3.0 * phase)
    raise KeyError(column)


def _nearest_index(values: np.ndarray, query: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    query = np.asarray(query, dtype=float)
    if values.size == 0:
        raise ValueError("nearest_index requires a non-empty coordinate")
    if values.size == 1:
        return np.zeros(query.shape, dtype=int)
    order = np.argsort(values)
    sorted_values = values[order]
    idx = np.searchsorted(sorted_values, query, side="left")
    idx = np.clip(idx, 1, len(sorted_values) - 1)
    left = sorted_values[idx - 1]
    right = sorted_values[idx]
    choose_right = np.abs(query - right) < np.abs(query - left)
    return order[np.where(choose_right, idx, idx - 1)]


def _dimension_values(ds: Any, da: Any, dim: str) -> np.ndarray:
    if dim in ds.indexes:
        return np.asarray(ds.indexes[dim].to_numpy(), dtype=float)
    coord = ds.coords.get(dim) if dim in ds.coords else da.coords.get(dim)
    if coord is None:
        return np.arange(int(da.sizes[dim]), dtype=float)
    values = np.asarray(coord.to_numpy(), dtype=float).reshape(-1)
    if values.size != int(da.sizes[dim]):
        return np.arange(int(da.sizes[dim]), dtype=float)
    return values


def _sample_serving_feature(serving: Any, feature: str, samples: pd.DataFrame) -> pd.Series:
    if serving is None or feature not in serving:
        return pd.Series(np.nan, index=samples.index, dtype="float64")
    import xarray as xr

    da = serving[feature]
    if "sample" in da.dims:
        values = da.to_numpy()
        if len(values) == len(samples):
            return pd.Series(np.asarray(values, dtype=float), index=samples.index)
        return pd.Series(np.nan, index=samples.index, dtype="float64")
    indexers: dict[str, Any] = {}
    if "month" in da.dims and "month" in samples:
        months = _dimension_values(serving, da, "month")
        query = pd.to_numeric(samples["month"], errors="coerce").fillna(1).to_numpy()
        indexers["month"] = xr.DataArray(_nearest_index(months, query), dims="row")
    if "depth" in da.dims:
        depths = _dimension_values(serving, da, "depth")
        query = _numeric_column(samples, "depth_m", 0.0).fillna(0.0).clip(lower=0).to_numpy()
        indexers["depth"] = xr.DataArray(_nearest_index(depths, query), dims="row")
    if "lat" in da.dims and "latitude" in samples:
        lat = _dimension_values(serving, da, "lat")
        query = _numeric_column(samples, "latitude").to_numpy()
        indexers["lat"] = xr.DataArray(_nearest_index(lat, query), dims="row")
    if "lon" in da.dims and "longitude" in samples:
        lon = _dimension_values(serving, da, "lon")
        query = _numeric_column(samples, "longitude").to_numpy()
        if np.nanmin(lon) < 0:
            query = ((query + 180.0) % 360.0) - 180.0
        else:
            query = query % 360.0
        indexers["lon"] = xr.DataArray(_nearest_index(lon, query), dims="row")
    if indexers:
        return pd.Series(np.asarray(da.isel(indexers).to_numpy(), dtype=float), index=samples.index)
    values = np.asarray(da.to_numpy()).reshape(-1)
    fill = float(values[0]) if values.size else np.nan
    return pd.Series(fill, index=samples.index, dtype="float64")


def _load_serving_covariates(path: str | Path | None) -> Any:
    if path is None:
        return None
    import xarray as xr

    errors = []
    for engine in ["h5netcdf", None, "netcdf4", "scipy"]:
        try:
            ds = (
                xr.open_dataset(path, engine=engine, decode_times=False)
                if engine
                else xr.open_dataset(path, decode_times=False)
            )
            return ds.load()
        except Exception as exc:  # noqa: BLE001 - report all engine attempts together.
            errors.append(f"{engine or 'default'}={type(exc).__name__}: {exc}")
    raise OSError(f"Could not open serving covariates {path}: {' | '.join(errors)}")


def _gapfilled_feature(frame: pd.DataFrame, serving: Any, feature: str) -> pd.Series:
    if feature in frame:
        return _numeric_column(frame, feature)
    raw = feature[: -len("_gapfilled")]
    raw_values = _numeric_column(frame, raw) if raw in frame else pd.Series(np.nan, index=frame.index)
    fallback = _sample_serving_feature(serving, feature, frame)
    return raw_values.where(raw_values.notna(), fallback)


def _derived_feature(frame: pd.DataFrame, serving: Any, feature: str) -> pd.Series:
    if feature in {
        "season_sin",
        "season_cos",
        "season2_sin",
        "season2_cos",
        "season3_sin",
        "season3_cos",
    }:
        return pd.Series(_season_harmonic(frame, feature), index=frame.index)
    if feature.endswith("_gapfilled"):
        return _gapfilled_feature(frame, serving, feature)
    if feature == "depth_m":
        return _numeric_column(frame, "depth_m").mask(lambda value: value < 0.0)
    if feature == "log1p_depth":
        depth = _derived_feature(frame, serving, "depth_m")
        return np.log1p(depth.clip(lower=0.0))
    if feature == "log_kd490_surface":
        values = _numeric_column(frame, "kd490_surface").clip(lower=1.0e-8)
        return np.log(values)
    if feature == "log1p_par_surface":
        return np.log1p(_numeric_column(frame, "par_surface").clip(lower=0.0))
    if feature == "satellite_high_risk_gapfill_flag":
        level = _numeric_column(frame, "satellite_gapfill_level", 9.0).fillna(9.0)
        return (level >= 2.0).astype(float)
    if feature == "log1p_bottom_depth":
        bottom = _numeric_column(frame, "bottom_depth").clip(lower=0.0)
        return np.log1p(bottom)
    if feature in {"bottom_depth_smooth_5deg", "bottom_depth_smooth_10deg"}:
        if feature in frame:
            return _numeric_column(frame, feature)
        serving_values = _sample_serving_feature(serving, feature, frame)
        fallback = _numeric_column(frame, "bottom_depth").clip(lower=0.0)
        return serving_values.where(serving_values.notna(), fallback)
    if feature == "log1p_distance_to_coast_clipped":
        distance = _numeric_column(frame, "distance_to_coast_km").clip(lower=0.0, upper=3000.0)
        return np.log1p(distance)
    if feature.startswith("coastalness_"):
        scale = float(feature.split("_")[1].replace("km", ""))
        distance = _numeric_column(frame, "distance_to_coast_km").clip(lower=0.0)
        return np.exp(-distance / scale)
    if feature == "shelfness_continuous":
        bottom = _numeric_column(frame, "bottom_depth").clip(lower=0.0)
        return 1.0 / (1.0 + np.exp((np.log1p(bottom) - np.log(500.0)) / 0.55))
    return _numeric_column(frame, feature)


def materialize_source_samples(samples: pd.DataFrame, serving: Any = None) -> pd.DataFrame:
    out = pd.DataFrame({"sample_id": samples["sample_id"].astype(str).to_numpy()})
    for column in PROVENANCE_COLUMNS:
        if column in samples and column != "sample_id":
            out[column] = samples[column].to_numpy()
    for feature in [
        *DEFAULT_BASE_DYNAMIC_FEATURES,
        *DEFAULT_OPTICAL_FEATURES,
        *DEFAULT_STATIC_FEATURES,
        *DEFAULT_GATE_QC_FEATURES,
    ]:
        out[feature] = _derived_feature(samples, serving, feature).to_numpy(dtype=float)
    return out


def materialize_source_targets(
    values: pd.DataFrame,
    mask: pd.DataFrame | None,
    *,
    sample_id_column: str = "sample_id",
) -> pd.DataFrame:
    frames = []
    sample_ids = values[sample_id_column].astype(str)
    for wavelength in TARGET_WAVELENGTHS:
        value_column = f"ag_{wavelength}"
        if value_column not in values:
            continue
        ag = pd.to_numeric(values[value_column], errors="coerce")
        observed = ag.notna() & (ag > 0.0)
        if mask is not None:
            mask_column = f"mask_{wavelength}"
            if mask_column in mask:
                observed &= pd.to_numeric(mask[mask_column], errors="coerce").fillna(0) > 0
        if not observed.any():
            continue
        frames.append(
            pd.DataFrame(
                {
                    "sample_id": sample_ids.loc[observed].to_numpy(),
                    "wavelength_nm": int(wavelength),
                    "ag": ag.loc[observed].to_numpy(dtype=float),
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=["sample_id", "wavelength_nm", "ag"])
    return pd.concat(frames, ignore_index=True)


def materialize_wide_source_tables(
    config: WideSourceMaterializationConfig,
) -> WideSourceMaterializationResult:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_samples_path = Path(config.source_samples_table)
    source_values_path = Path(config.source_values_table)
    source_mask_path = Path(config.source_mask_table) if config.source_mask_table else None
    source_splits_path = Path(config.source_splits_table) if config.source_splits_table else None

    samples = _read_table(source_samples_path)
    values = _read_table(source_values_path)
    mask = _read_table(source_mask_path) if source_mask_path else None
    splits = _read_table(source_splits_path) if source_splits_path else None
    serving = _load_serving_covariates(config.serving_covariates)
    try:
        source_samples = materialize_source_samples(samples, serving)
    finally:
        if serving is not None:
            serving.close()
    source_targets = materialize_source_targets(
        values,
        mask,
        sample_id_column=config.sample_id_column,
    )

    sample_table = output_dir / "source_samples.parquet"
    target_table = output_dir / "source_targets_long.parquet"
    split_table = output_dir / "source_splits.parquet" if splits is not None else None
    manifest_path = output_dir / "source_materialization_manifest.json"
    source_samples.to_parquet(sample_table, index=False)
    source_targets.to_parquet(target_table, index=False)
    if splits is not None and split_table is not None:
        split_out = splits.copy()
        if config.sample_id_column in split_out:
            split_out[config.sample_id_column] = split_out[config.sample_id_column].astype(str)
        split_out.to_parquet(split_table, index=False)
    config_payload = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(config).items()
    }
    manifest = {
        "source_samples_table": str(source_samples_path),
        "source_values_table": str(source_values_path),
        "source_mask_table": str(source_mask_path) if source_mask_path else None,
        "source_splits_table": str(source_splits_path) if source_splits_path else None,
        "serving_covariates": str(config.serving_covariates) if config.serving_covariates else None,
        "source_samples_sha256": _sha256(source_samples_path),
        "source_values_sha256": _sha256(source_values_path),
        "source_mask_sha256": _sha256(source_mask_path) if source_mask_path else None,
        "source_splits_sha256": _sha256(source_splits_path) if source_splits_path else None,
        "n_samples": int(len(source_samples)),
        "n_target_rows": int(len(source_targets)),
        "n_split_rows": int(len(splits)) if splits is not None else None,
        "target_wavelength_min_nm": int(min(TARGET_WAVELENGTHS)),
        "target_wavelength_max_nm": int(max(TARGET_WAVELENGTHS)),
        "config": config_payload,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return WideSourceMaterializationResult(
        sample_table=sample_table,
        target_table=target_table,
        split_table=split_table,
        manifest_path=manifest_path,
    )


__all__ = [
    "WideSourceMaterializationConfig",
    "WideSourceMaterializationResult",
    "materialize_source_samples",
    "materialize_source_targets",
    "materialize_wide_source_tables",
]
