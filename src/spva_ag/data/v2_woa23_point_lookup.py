"""WOA23 observation-point lookup for the r11 complete-covariate view."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd

from spva_ag.data.v2_complete_covariates import (
    CompleteCovariateError,
    blend_woa_monthly_annual,
    nearest_regular_grid_indices,
    vertical_brackets,
)


ANNUAL_FIELDS = {
    "temperature": ("temperature/woa23_decav_t00_01.nc", "t_an"),
    "salinity": ("salinity/woa23_decav_s00_01.nc", "s_an"),
    "oxygen": ("oxygen/woa23_all_o00_01.nc", "o_an"),
    "aou": ("aou/woa23_all_A00_01.nc", "A_an"),
    "nitrate": ("nitrate/woa23_all_n00_01.nc", "n_an"),
    "phosphate": ("phosphate/woa23_all_p00_01.nc", "p_an"),
    "silicate": ("silicate/woa23_all_i00_01.nc", "i_an"),
}
MONTHLY_FIELDS = {
    "temperature": ("temperature/woa23_decav_t{month:02d}_01.nc", "t_an"),
    "salinity": ("salinity/woa23_decav_s{month:02d}_01.nc", "s_an"),
}
MODEL_COLUMNS = {
    "temperature": "woa_temperature_gapfilled",
    "salinity": "woa_salinity_gapfilled",
    "oxygen": "woa_oxygen_gapfilled",
    "aou": "woa_aou_gapfilled",
    "nitrate": "woa_nitrate_gapfilled",
    "phosphate": "woa_phosphate_gapfilled",
    "silicate": "woa_silicate_gapfilled",
}


def _scalar_attribute(dataset: h5py.Dataset, name: str) -> float | None:
    if name not in dataset.attrs:
        return None
    values = np.asarray(dataset.attrs[name]).reshape(-1)
    return float(values[0]) if len(values) else None


def _regular_coordinate(values: np.ndarray, label: str) -> tuple[float, float, int]:
    coordinate = np.asarray(values, dtype=np.float64)
    if coordinate.ndim != 1 or len(coordinate) < 2:
        raise CompleteCovariateError(f"WOA {label} coordinate is invalid")
    difference = np.diff(coordinate)
    step = float(np.median(difference))
    if step <= 0.0 or not np.allclose(difference, step, atol=1.0e-7, rtol=0.0):
        raise CompleteCovariateError(f"WOA {label} coordinate is not regular")
    return float(coordinate[0]), step, len(coordinate)


def _read_field(path: Path, variable: str) -> dict[str, Any]:
    if not path.is_file():
        raise CompleteCovariateError(f"missing WOA field: {path.name}")
    with h5py.File(path, "r") as handle:
        for name in ("depth", "lat", "lon", variable):
            if name not in handle:
                raise CompleteCovariateError(f"WOA field lacks {name}: {path.name}")
        depth = np.asarray(handle["depth"][:], dtype=np.float64)
        latitude = np.asarray(handle["lat"][:], dtype=np.float64)
        longitude = np.asarray(handle["lon"][:], dtype=np.float64)
        dataset = handle[variable]
        if dataset.shape != (1, len(depth), len(latitude), len(longitude)):
            raise CompleteCovariateError(f"WOA field shape drift: {path.name}")
        values = np.asarray(dataset[0, :, :, :], dtype=np.float64)
        fill = _scalar_attribute(dataset, "_FillValue")
        scale = _scalar_attribute(dataset, "scale_factor") or 1.0
        offset = _scalar_attribute(dataset, "add_offset") or 0.0
        valid = np.isfinite(values)
        if fill is not None:
            valid &= values != fill
        values = np.where(valid, values * scale + offset, np.nan)
        return {
            "depth": depth,
            "latitude": latitude,
            "longitude": longitude,
            "values": values,
            "units": str(dataset.attrs.get("units", "")),
        }


def sample_woa_field(
    field: Mapping[str, Any],
    *,
    latitude: Sequence[float] | np.ndarray,
    longitude: Sequence[float] | np.ndarray,
    depth_m: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one decoded WOA field at nearest horizontal native cells."""

    query_lat = np.asarray(latitude, dtype=np.float64)
    query_lon = np.asarray(longitude, dtype=np.float64)
    query_depth = np.asarray(depth_m, dtype=np.float64)
    if query_lat.shape != query_lon.shape or query_lat.shape != query_depth.shape:
        raise CompleteCovariateError("WOA point queries are misaligned")
    first_lat, lat_step, lat_count = _regular_coordinate(
        np.asarray(field["latitude"]), "latitude"
    )
    first_lon, lon_step, lon_count = _regular_coordinate(
        np.asarray(field["longitude"]), "longitude"
    )
    lat_index = nearest_regular_grid_indices(
        query_lat, first=first_lat, step=lat_step, count=lat_count
    )
    lon_index = nearest_regular_grid_indices(
        query_lon,
        first=first_lon,
        step=lon_step,
        count=lon_count,
        cyclic=True,
    )
    vertical = vertical_brackets(np.asarray(field["depth"]), query_depth)
    out = np.full(query_depth.shape, np.nan, dtype=np.float64)
    status = np.asarray(vertical.status, dtype=object).copy()
    usable = (
        (lat_index >= 0)
        & (lon_index >= 0)
        & (vertical.lower_index >= 0)
        & (vertical.upper_index >= 0)
    )
    status[(lat_index < 0) | (lon_index < 0)] = "invalid_horizontal_coordinate"
    if not usable.any():
        return out, status
    positions = np.flatnonzero(usable)
    values = np.asarray(field["values"], dtype=np.float64)
    lower = values[
        vertical.lower_index[positions], lat_index[positions], lon_index[positions]
    ]
    upper = values[
        vertical.upper_index[positions], lat_index[positions], lon_index[positions]
    ]
    same = vertical.lower_index[positions] == vertical.upper_index[positions]
    finite = np.isfinite(lower) & (same | np.isfinite(upper))
    valid_positions = positions[finite]
    valid_same = same[finite]
    valid_lower = lower[finite]
    valid_upper = upper[finite]
    weight = vertical.upper_weight[valid_positions]
    out[valid_positions] = np.where(
        valid_same,
        valid_lower,
        (1.0 - weight) * valid_lower + weight * valid_upper,
    )
    status[positions[~finite]] = "woa_native_missing"
    return out, status


def extract_woa23_samples(samples: pd.DataFrame, woa_root: Path) -> pd.DataFrame:
    required = {"sample_id", "datetime_utc", "latitude", "longitude", "depth_m"}
    if not required.issubset(samples.columns):
        raise CompleteCovariateError("r11 samples lack WOA lookup columns")
    if samples["sample_id"].astype(str).duplicated().any():
        raise CompleteCovariateError("r11 sample IDs are not unique")
    latitude = pd.to_numeric(samples["latitude"], errors="coerce").to_numpy(float)
    longitude = pd.to_numeric(samples["longitude"], errors="coerce").to_numpy(float)
    depth = pd.to_numeric(samples["depth_m"], errors="coerce").to_numpy(float)
    datetime = pd.to_datetime(samples["datetime_utc"], utc=True, errors="coerce")
    months = datetime.dt.month.to_numpy(dtype=float)
    out = pd.DataFrame({"sample_id": samples["sample_id"].astype(str).to_numpy()})

    annual_values: dict[str, np.ndarray] = {}
    annual_status: dict[str, np.ndarray] = {}
    for name, (relative, variable) in ANNUAL_FIELDS.items():
        field = _read_field(woa_root / relative, variable)
        annual_values[name], annual_status[name] = sample_woa_field(
            field, latitude=latitude, longitude=longitude, depth_m=depth
        )

    for name, (template, variable) in MONTHLY_FIELDS.items():
        monthly = np.full(len(samples), np.nan, dtype=np.float64)
        monthly_status = np.full(len(samples), "missing_datetime", dtype=object)
        for month in range(1, 13):
            positions = np.flatnonzero(months == month)
            if not len(positions):
                continue
            field = _read_field(woa_root / template.format(month=month), variable)
            values, status = sample_woa_field(
                field,
                latitude=latitude[positions],
                longitude=longitude[positions],
                depth_m=depth[positions],
            )
            monthly[positions] = values
            monthly_status[positions] = status
        blended, source = blend_woa_monthly_annual(
            monthly, annual_values[name], depth
        )
        out[MODEL_COLUMNS[name]] = blended.astype("float32")
        out[f"{name}_source"] = source
        out[f"{name}_monthly_lookup_status"] = monthly_status
        out[f"{name}_annual_lookup_status"] = annual_status[name]

    for name in ("oxygen", "aou", "nitrate", "phosphate", "silicate"):
        out[MODEL_COLUMNS[name]] = annual_values[name].astype("float32")
        source = np.where(
            np.isfinite(annual_values[name]), "woa_annual", "missing"
        ).astype(object)
        out[f"{name}_source"] = source
        out[f"{name}_annual_lookup_status"] = annual_status[name]
    return out


__all__ = [
    "ANNUAL_FIELDS",
    "MODEL_COLUMNS",
    "MONTHLY_FIELDS",
    "extract_woa23_samples",
    "sample_woa_field",
]
