"""Native-grid Copernicus BGC point lookup for frozen r11 samples."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd

from spva_ag.data.v2_complete_covariates import (
    CompleteCovariateError,
    nearest_regular_grid_indices,
    vertical_brackets,
)


BGC_VARIABLES = ("o2", "no3", "po4", "si")


def _attribute_text(value: Any) -> str:
    scalar = np.asarray(value).reshape(-1)[0]
    if isinstance(scalar, bytes):
        return scalar.decode("utf-8")
    return str(scalar)


def _validate_time_coordinate(
    dataset: h5py.Dataset, *, expected_year: int | None
) -> np.ndarray:
    values = np.asarray(dataset[:], dtype=np.float64)
    if values.shape != (12,) or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
        raise CompleteCovariateError("BGC time coordinate is invalid")
    units = _attribute_text(dataset.attrs.get("units", "")).strip().lower()
    calendar = _attribute_text(dataset.attrs.get("calendar", "gregorian")).strip().lower()
    if units != "hours since 1950-01-01" or calendar not in {"gregorian", "standard"}:
        raise CompleteCovariateError("BGC time encoding drift")
    decoded = pd.Timestamp("1950-01-01") + pd.to_timedelta(values, unit="h")
    if decoded.month.tolist() != list(range(1, 13)):
        raise CompleteCovariateError("BGC file must contain one ordered value per month")
    if expected_year is not None and decoded.year.tolist() != [expected_year] * 12:
        raise CompleteCovariateError("BGC time coordinate uses the wrong year")
    return values


def _regular_coordinate(values: np.ndarray, label: str) -> tuple[float, float, int]:
    coordinate = np.asarray(values, dtype=np.float64)
    if coordinate.ndim != 1 or len(coordinate) < 2:
        raise CompleteCovariateError(f"BGC {label} coordinate is invalid")
    difference = np.diff(coordinate)
    step = float(np.median(difference))
    if step <= 0.0 or not np.allclose(difference, step, atol=5.0e-6, rtol=0.0):
        raise CompleteCovariateError(f"BGC {label} coordinate is not regular")
    return float(coordinate[0]), step, len(coordinate)


def _decode_values(dataset: h5py.Dataset, values: np.ndarray) -> np.ndarray:
    decoded = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(decoded)
    if "_FillValue" in dataset.attrs:
        fill = float(np.asarray(dataset.attrs["_FillValue"]).reshape(-1)[0])
        valid &= decoded != fill
    scale = (
        float(np.asarray(dataset.attrs["scale_factor"]).reshape(-1)[0])
        if "scale_factor" in dataset.attrs
        else 1.0
    )
    offset = (
        float(np.asarray(dataset.attrs["add_offset"]).reshape(-1)[0])
        if "add_offset" in dataset.attrs
        else 0.0
    )
    return np.where(valid, decoded * scale + offset, np.nan)


def _read_chunk_requests(
    dataset: h5py.Dataset,
    *,
    time_index: np.ndarray,
    depth_index: np.ndarray,
    latitude_index: np.ndarray,
    longitude_index: np.ndarray,
) -> np.ndarray:
    if dataset.ndim != 4 or dataset.chunks is None:
        raise CompleteCovariateError("BGC scientific dataset must be chunked 4D")
    shape = dataset.shape
    arrays = [time_index, depth_index, latitude_index, longitude_index]
    if len({array.shape for array in arrays}) != 1:
        raise CompleteCovariateError("BGC chunk requests are misaligned")
    if any(
        np.any((array < 0) | (array >= limit))
        for array, limit in zip(arrays, shape, strict=True)
    ):
        raise CompleteCovariateError("BGC chunk request is out of bounds")

    chunks = tuple(map(int, dataset.chunks))
    groups: dict[tuple[int, int, int, int], list[int]] = {}
    for position, indices in enumerate(zip(*arrays, strict=True)):
        key = tuple(int(index) // size for index, size in zip(indices, chunks, strict=True))
        groups.setdefault(key, []).append(position)
    out = np.full(time_index.shape, np.nan, dtype=np.float64)
    for key in sorted(groups):
        positions = np.asarray(groups[key], dtype=np.int64)
        starts = tuple(index * size for index, size in zip(key, chunks, strict=True))
        stops = tuple(
            min(start + size, limit)
            for start, size, limit in zip(starts, chunks, shape, strict=True)
        )
        block = np.asarray(
            dataset[tuple(slice(start, stop) for start, stop in zip(starts, stops, strict=True))]
        )
        local = tuple(array[positions] - start for array, start in zip(arrays, starts, strict=True))
        out[positions] = _decode_values(dataset, block[local])
    return out


def sample_bgc_file(
    path: Path,
    variable: str,
    *,
    month: Sequence[int] | np.ndarray,
    latitude: Sequence[float] | np.ndarray,
    longitude: Sequence[float] | np.ndarray,
    depth_m: Sequence[float] | np.ndarray,
    expected_year: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Sample one variable-year file without materializing its global array."""

    query_month = np.asarray(month, dtype=np.int64)
    query_lat = np.asarray(latitude, dtype=np.float64)
    query_lon = np.asarray(longitude, dtype=np.float64)
    query_depth = np.asarray(depth_m, dtype=np.float64)
    if len({array.shape for array in (query_month, query_lat, query_lon, query_depth)}) != 1:
        raise CompleteCovariateError("BGC point queries are misaligned")
    with h5py.File(path, "r") as handle:
        required = {"time", "depth", "latitude", "longitude", variable}
        if not required.issubset(handle.keys()):
            raise CompleteCovariateError(f"BGC file lacks required variables: {path.name}")
        depth = np.asarray(handle["depth"][:], dtype=np.float64)
        lat = np.asarray(handle["latitude"][:], dtype=np.float64)
        lon = np.asarray(handle["longitude"][:], dtype=np.float64)
        time = _validate_time_coordinate(handle["time"], expected_year=expected_year)
        dataset = handle[variable]
        if dataset.shape != (12, len(depth), len(lat), len(lon)):
            raise CompleteCovariateError(f"BGC file shape drift: {path.name}")
        if _attribute_text(dataset.attrs.get("units", "")).strip() != "mmol m-3":
            raise CompleteCovariateError(f"BGC variable unit drift: {path.name}")
        first_lat, lat_step, lat_count = _regular_coordinate(lat, "latitude")
        first_lon, lon_step, lon_count = _regular_coordinate(lon, "longitude")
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
        time_index = query_month - 1
        vertical = vertical_brackets(depth, query_depth)
        out = np.full(query_depth.shape, np.nan, dtype=np.float64)
        status = np.asarray(vertical.status, dtype=object).copy()
        invalid_month = (time_index < 0) | (time_index >= 12)
        invalid_horizontal = (lat_index < 0) | (lon_index < 0)
        status[invalid_month] = "invalid_calendar_month"
        status[invalid_horizontal] = "invalid_horizontal_coordinate"
        usable = (
            ~invalid_month
            & ~invalid_horizontal
            & (vertical.lower_index >= 0)
            & (vertical.upper_index >= 0)
        )
        positions = np.flatnonzero(usable)
        if len(positions):
            lower = _read_chunk_requests(
                dataset,
                time_index=time_index[positions],
                depth_index=vertical.lower_index[positions],
                latitude_index=lat_index[positions],
                longitude_index=lon_index[positions],
            )
            same = (
                vertical.lower_index[positions] == vertical.upper_index[positions]
            )
            upper = lower.copy()
            upper_positions = np.flatnonzero(~same)
            if len(upper_positions):
                selected = positions[upper_positions]
                upper[upper_positions] = _read_chunk_requests(
                    dataset,
                    time_index=time_index[selected],
                    depth_index=vertical.upper_index[selected],
                    latitude_index=lat_index[selected],
                    longitude_index=lon_index[selected],
                )
            finite = np.isfinite(lower) & np.isfinite(upper)
            valid_positions = positions[finite]
            weight = vertical.upper_weight[valid_positions]
            out[valid_positions] = (
                (1.0 - weight) * lower[finite] + weight * upper[finite]
            )
            status[positions[~finite]] = "bgc_native_missing"
        metadata = {
            "time_idx": time_index,
            "lat_idx": lat_index,
            "lon_idx": lon_index,
            "lower_depth_idx": vertical.lower_index,
            "upper_depth_idx": vertical.upper_index,
            "upper_depth_weight": vertical.upper_weight,
            "time_hours_since_1950": np.where(
                ~invalid_month, time[np.clip(time_index, 0, 11)], np.nan
            ),
            "latitude_deg": np.where(
                lat_index >= 0, lat[np.clip(lat_index, 0, len(lat) - 1)], np.nan
            ),
            "longitude_deg": np.where(
                lon_index >= 0, lon[np.clip(lon_index, 0, len(lon) - 1)], np.nan
            ),
            "lower_depth_m": np.where(
                vertical.lower_index >= 0,
                depth[np.clip(vertical.lower_index, 0, len(depth) - 1)],
                np.nan,
            ),
            "upper_depth_m": np.where(
                vertical.upper_index >= 0,
                depth[np.clip(vertical.upper_index, 0, len(depth) - 1)],
                np.nan,
            ),
        }
        return out, status, metadata


def classify_bgc_samples(samples: pd.DataFrame) -> tuple[pd.Series, pd.Series, np.ndarray]:
    datetime = pd.to_datetime(samples["datetime_utc"], utc=True, errors="coerce")
    latitude = pd.to_numeric(samples["latitude"], errors="coerce").to_numpy(float)
    longitude = pd.to_numeric(samples["longitude"], errors="coerce").to_numpy(float)
    depth = pd.to_numeric(samples["depth_m"], errors="coerce").to_numpy(float)
    status = np.full(len(samples), "eligible_bgc", dtype=object)
    status[datetime.isna().to_numpy()] = "fallback_woa23_missing_datetime"
    year = datetime.dt.year
    status[(status == "eligible_bgc") & (year < 1993).fillna(False).to_numpy()] = (
        "fallback_woa23_before_1993"
    )
    status[(status == "eligible_bgc") & (year > 2025).fillna(False).to_numpy()] = (
        "fallback_frozen_after_2025_12"
    )
    invalid_horizontal = (
        ~np.isfinite(latitude)
        | ~np.isfinite(longitude)
        | (latitude < -90.0)
        | (latitude > 90.0)
    )
    status[(status == "eligible_bgc") & invalid_horizontal] = (
        "unavailable_invalid_horizontal_coordinate"
    )
    status[(status == "eligible_bgc") & np.isfinite(latitude) & (latitude < -60.0)] = (
        "fallback_woa23_south_of_60s"
    )
    invalid_depth = ~np.isfinite(depth) | (depth < 0.0)
    status[(status == "eligible_bgc") & invalid_depth] = "unavailable_invalid_depth"
    return datetime, year, status


def extract_bgc_samples(
    samples: pd.DataFrame,
    *,
    bgc_root: Path,
    manifest: Mapping[str, Any],
) -> pd.DataFrame:
    required = {"sample_id", "datetime_utc", "latitude", "longitude", "depth_m"}
    if not required.issubset(samples.columns):
        raise CompleteCovariateError("r11 samples lack BGC lookup columns")
    datetime, years, base_status = classify_bgc_samples(samples)
    month = datetime.dt.month
    latitude = pd.to_numeric(samples["latitude"], errors="coerce").to_numpy(float)
    longitude = pd.to_numeric(samples["longitude"], errors="coerce").to_numpy(float)
    depth = pd.to_numeric(samples["depth_m"], errors="coerce").to_numpy(float)
    records = manifest.get("records") or {}
    out = pd.DataFrame({"sample_id": samples["sample_id"].astype(str).to_numpy()})
    common_metadata: dict[str, np.ndarray] = {}
    for variable in BGC_VARIABLES:
        values = np.full(len(samples), np.nan, dtype=np.float64)
        status = base_status.copy()
        for year in range(1993, 2026):
            positions = np.flatnonzero(
                (base_status == "eligible_bgc")
                & (years.fillna(-1).to_numpy(dtype=int) == year)
            )
            if not len(positions):
                continue
            record = records.get(f"{variable}_{year}") or {}
            if record.get("status") != "downloaded_valid":
                raise CompleteCovariateError(f"BGC batch is not valid: {variable}_{year}")
            path = bgc_root / variable / str(record.get("filename", ""))
            sampled, lookup_status, metadata = sample_bgc_file(
                path,
                variable,
                month=month.iloc[positions].to_numpy(dtype=int),
                latitude=latitude[positions],
                longitude=longitude[positions],
                depth_m=depth[positions],
                expected_year=year,
            )
            values[positions] = sampled
            status[positions] = lookup_status
            for name, array in metadata.items():
                integer = np.issubdtype(array.dtype, np.integer)
                target = common_metadata.setdefault(
                    name,
                    np.full(
                        len(samples),
                        -1 if integer else np.nan,
                        dtype=np.int64 if integer else float,
                    ),
                )
                current = target[positions]
                comparable = current >= 0 if integer else np.isfinite(current)
                if comparable.any() and not np.allclose(
                    current[comparable], array[comparable], equal_nan=True
                ):
                    raise CompleteCovariateError("BGC coordinate metadata drift across variables")
                target[positions] = array
        out[f"copernicus_{variable}_mmol_m3"] = values.astype("float32")
        out[f"{variable}_lookup_status"] = status
    for name, values in common_metadata.items():
        out[f"bgc_{name}"] = values
    return out


__all__ = [
    "BGC_VARIABLES",
    "classify_bgc_samples",
    "extract_bgc_samples",
    "sample_bgc_file",
]
