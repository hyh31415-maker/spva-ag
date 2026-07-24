"""Target-free source readers for small global-serving parity tiles."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd
import xarray as xr

from spva_ag.data.v2_complete_covariate_alignment import PHYSICAL_FEATURES
from spva_ag.data.v2_complete_static_covariates import (
    STATIC_MODEL_FEATURES,
    StaticGridAuthority,
    distance_to_coast_at_samples,
    smooth_bottom_depth_at_samples,
)
from spva_ag.models.spva_ag_v1 import DEFAULT_OPTICAL_FEATURES
from spva_ag.serving.v2_global_static_authority import (
    GlobalStaticAuthorityError,
    load_static_serving_authority as _load_static_serving_authority,
)
from spva_ag.serving.v2_global_tile_contract import (
    GRID_DIMS,
    OPTICAL_QC,
    PAR_QC,
    GlobalServingContract,
)


GLORYS_DIMS: tuple[str, ...] = ("time", "depth", "latitude", "longitude")
GLORYS_UNITS: Mapping[str, str] = {"thetao": "degrees_C", "so": "1e-3"}
GLORYS_VALID_STATUSES: frozenset[str] = frozenset(
    ("downloaded_valid", "skipped_existing_valid")
)
GLORYS_LATITUDE_POLICIES: frozenset[str] = frozenset(
    ("frozen_serving", "dual_source_transition_audit")
)


class GlobalSourceTileError(RuntimeError):
    """Raised when a source file or target-free tile drifts."""


@dataclass(frozen=True)
class StaticServingResult:
    """Static model features plus explicit bathymetry/product masks."""

    frame: pd.DataFrame
    coordinate_valid: np.ndarray
    ocean_cell: np.ndarray
    depth_valid: np.ndarray
    below_bottom: np.ndarray
    static_available: np.ndarray


def sha256_path(path: Path, *, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def coordinate_sha256(name: str, values: np.ndarray) -> str:
    array = np.asarray(values)
    digest = hashlib.sha256()
    digest.update(str(name).encode("utf-8"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    if np.issubdtype(array.dtype, np.datetime64):
        canonical = array.astype("datetime64[ns]").astype("int64")
    else:
        canonical = np.asarray(array, dtype="<f8")
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def build_target_free_tile_samples(
    *,
    tile_id: str,
    times: Sequence[object],
    depths_m: Sequence[float],
    latitudes: Sequence[float],
    longitudes: Sequence[float],
) -> pd.DataFrame:
    """Create the exact time-depth-latitude-longitude C-order sample table."""

    resolved_tile_id = str(tile_id).strip()
    if not resolved_tile_id or any(value in resolved_tile_id for value in "|\r\n"):
        raise GlobalSourceTileError("tile ID is empty or contains a reserved character")
    time = pd.to_datetime(list(times), utc=True, errors="coerce")
    depth = np.asarray(depths_m, dtype=np.float64)
    latitude = np.asarray(latitudes, dtype=np.float64)
    longitude = np.asarray(longitudes, dtype=np.float64)
    if (
        time.isna().any()
        or not time.is_monotonic_increasing
        or time.has_duplicates
        or any(
            value.day != 1
            or value.hour != 0
            or value.minute != 0
            or value.second != 0
            for value in time
        )
    ):
        raise GlobalSourceTileError("tile times must be unique increasing month starts")
    for name, values in (
        ("depth", depth),
        ("latitude", latitude),
        ("longitude", longitude),
    ):
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise GlobalSourceTileError(f"tile {name} coordinate is invalid")
        if np.any(np.diff(values) <= 0.0):
            raise GlobalSourceTileError(f"tile {name} coordinate is not increasing")
    if (
        np.any(depth < 0.0)
        or np.any((latitude < -90.0) | (latitude > 90.0))
        or np.any((longitude < -180.0) | (longitude >= 180.0))
    ):
        raise GlobalSourceTileError("tile coordinate is outside the serving domain")
    shape = (len(time), len(depth), len(latitude), len(longitude))
    rows = int(np.prod(shape))
    time_index = np.repeat(np.arange(shape[0]), int(np.prod(shape[1:])))
    depth_index = np.tile(
        np.repeat(np.arange(shape[1]), shape[2] * shape[3]), shape[0]
    )
    latitude_index = np.tile(
        np.repeat(np.arange(shape[2]), shape[3]), shape[0] * shape[1]
    )
    longitude_index = np.tile(
        np.arange(shape[3]), shape[0] * shape[1] * shape[2]
    )
    return pd.DataFrame(
        {
            "sample_index": np.arange(rows, dtype=np.int64),
            "sample_id": [
                f"{resolved_tile_id}|{t}|{z}|{y}|{x}"
                for t, z, y, x in zip(
                    time_index,
                    depth_index,
                    latitude_index,
                    longitude_index,
                    strict=True,
                )
            ],
            "datetime_utc": [time[index].isoformat() for index in time_index],
            "latitude": latitude[latitude_index],
            "longitude": longitude[longitude_index],
            "depth_m": depth[depth_index],
        }
    )


def _initial_glorys_status(
    samples: pd.DataFrame,
    *,
    latitude_policy: str,
) -> tuple[pd.Series, np.ndarray]:
    if latitude_policy not in GLORYS_LATITUDE_POLICIES:
        raise GlobalSourceTileError("GLORYS latitude policy is not recognized")
    datetime = pd.to_datetime(samples["datetime_utc"], utc=True, errors="coerce")
    latitude = pd.to_numeric(samples["latitude"], errors="coerce").to_numpy(float)
    longitude = pd.to_numeric(samples["longitude"], errors="coerce").to_numpy(float)
    depth = pd.to_numeric(samples["depth_m"], errors="coerce").to_numpy(float)
    status = np.full(len(samples), "eligible_glorys", dtype=object)
    missing_datetime = datetime.isna().to_numpy()
    status[missing_datetime] = "fallback_woa23_missing_datetime"
    before = (datetime < pd.Timestamp("1993-01-01", tz="UTC")).fillna(False).to_numpy()
    after = (datetime > pd.Timestamp("2025-12-31 23:59:59.999999999", tz="UTC")).fillna(
        False
    ).to_numpy()
    status[before] = "fallback_woa23_before_1993"
    status[after] = "fallback_woa23_after_2025_12"
    invalid_horizontal = (
        ~np.isfinite(latitude)
        | ~np.isfinite(longitude)
        | (latitude < -90.0)
        | (latitude > 90.0)
        | (longitude < -180.0)
        | (longitude >= 180.0)
    )
    status[invalid_horizontal] = "unavailable_invalid_horizontal_coordinate"
    invalid_depth = ~np.isfinite(depth) | (depth < 0.0)
    status[invalid_depth] = "unavailable_invalid_depth"
    if latitude_policy == "frozen_serving":
        status[(status == "eligible_glorys") & (latitude < -60.0)] = (
            "fallback_woa23_south_of_60s"
        )
    return datetime, status


def _validated_glorys_record(
    *,
    root: Path,
    manifest: Mapping[str, Any],
    request_id: str,
    variable: str,
    month: str,
) -> tuple[Path, Mapping[str, Any]]:
    record = (manifest.get("records") or {}).get(request_id)
    if not isinstance(record, dict) or record.get("variable") != variable:
        raise GlobalSourceTileError(f"GLORYS manifest record is absent: {request_id}")
    download = record.get("download") or {}
    if download.get("status") not in GLORYS_VALID_STATUSES:
        raise GlobalSourceTileError(f"GLORYS record is not valid: {request_id}")
    if record.get("calendar_month") != month:
        raise GlobalSourceTileError(f"GLORYS record month drifted: {request_id}")
    path = root / str(record.get("relative_path", ""))
    if (
        not path.is_file()
        or path.stat().st_size != int(download.get("bytes", -1))
        or sha256_path(path) != str(download.get("sha256", ""))
    ):
        raise GlobalSourceTileError(f"GLORYS file hash/size drifted: {request_id}")
    return path, download


def _sample_glorys_variable(
    path: Path,
    *,
    variable: str,
    month: str,
    lower_depth_index: np.ndarray,
    upper_depth_index: np.ndarray,
    latitude_index: np.ndarray,
    longitude_index: np.ndarray,
    expected_sizes: Mapping[str, int],
    expected_coordinate_sha256: Mapping[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with xr.open_dataset(path, decode_times=True) as dataset:
        sizes = {str(name): int(value) for name, value in dataset.sizes.items()}
        if sizes != {name: int(expected_sizes[name]) for name in GLORYS_DIMS}:
            raise GlobalSourceTileError(f"GLORYS native dimensions drifted: {sizes}")
        if variable not in dataset or tuple(dataset[variable].dims) != GLORYS_DIMS:
            raise GlobalSourceTileError(f"GLORYS variable contract drifted: {variable}")
        if str(dataset[variable].attrs.get("units", "")) != GLORYS_UNITS[variable]:
            raise GlobalSourceTileError(f"GLORYS variable units drifted: {variable}")
        observed_time = pd.to_datetime(
            dataset.coords["time"].values, utc=True, errors="coerce"
        )
        if len(observed_time) != 1 or observed_time[0].strftime("%Y-%m") != month:
            raise GlobalSourceTileError(f"GLORYS file month drifted: {variable} {month}")
        for name in ("depth", "latitude", "longitude"):
            values = np.asarray(dataset.coords[name].values)
            if coordinate_sha256(name, values) != str(expected_coordinate_sha256[name]):
                raise GlobalSourceTileError(f"GLORYS {name} coordinate hash drifted")
        depth = np.asarray(dataset.coords["depth"].values, dtype=np.float64)
        latitude = np.asarray(dataset.coords["latitude"].values, dtype=np.float64)
        longitude = np.asarray(dataset.coords["longitude"].values, dtype=np.float64)
        point = "source_point"
        selection = {
            "latitude": xr.DataArray(latitude_index, dims=point),
            "longitude": xr.DataArray(longitude_index, dims=point),
        }
        lower = np.asarray(
            dataset[variable]
            .isel(
                time=0,
                depth=xr.DataArray(lower_depth_index, dims=point),
                **selection,
            )
            .load()
            .values,
            dtype=np.float64,
        )
        upper = np.asarray(
            dataset[variable]
            .isel(
                time=0,
                depth=xr.DataArray(upper_depth_index, dims=point),
                **selection,
            )
            .load()
            .values,
            dtype=np.float64,
        )
    return lower, upper, depth, latitude, longitude


def sample_glorys_global_archive(
    samples: pd.DataFrame,
    *,
    archive_root: Path,
    manifest: Mapping[str, Any],
    expected_coordinate_sha256: Mapping[str, str],
    expected_sizes: Mapping[str, int] | None = None,
    latitude_policy: str = "frozen_serving",
) -> pd.DataFrame:
    """Sample hash-bound monthly GLORYS at target-free rows.

    ``dual_source_transition_audit`` reads the native archive south of 60 S
    solely to compare both source families.  It is never a serving fallback
    policy and is recorded on every output row.
    """

    required = {"sample_id", "datetime_utc", "latitude", "longitude", "depth_m"}
    if not required.issubset(samples) or samples["sample_id"].astype(str).duplicated().any():
        raise GlobalSourceTileError("tile samples are missing fields or duplicate IDs")
    if manifest.get("status") != "full_archive_downloaded_valid":
        raise GlobalSourceTileError("GLORYS archive manifest is not complete")
    if set(expected_coordinate_sha256) != {"depth", "latitude", "longitude"}:
        raise GlobalSourceTileError("GLORYS coordinate hash authority is incomplete")
    samples = samples.reset_index(drop=True)
    sizes = expected_sizes or {
        "time": 1,
        "depth": 50,
        "latitude": 2041,
        "longitude": 4320,
    }
    datetime, status = _initial_glorys_status(
        samples,
        latitude_policy=latitude_policy,
    )
    eligible = status == "eligible_glorys"
    latitude = pd.to_numeric(samples["latitude"], errors="coerce").to_numpy(float)
    longitude = pd.to_numeric(samples["longitude"], errors="coerce").to_numpy(float)
    depth_target = pd.to_numeric(samples["depth_m"], errors="coerce").to_numpy(float)
    out = pd.DataFrame({"sample_id": samples["sample_id"].astype(str).to_numpy()})
    out["status"] = status
    out["glorys_latitude_policy"] = latitude_policy
    out["audit_south_of_60_override"] = (
        latitude_policy == "dual_source_transition_audit"
    ) & (latitude < -60.0)
    for name in ("copernicus_thetao", "copernicus_so"):
        out[name] = np.nan
    for name in (
        "time_idx",
        "lat_idx",
        "lon_idx",
        "target_depth_m",
        "lower_depth_idx",
        "upper_depth_idx",
        "upper_depth_weight",
    ):
        out[name] = np.nan
    out["shallow_clamped"] = False

    month_values = datetime.dt.strftime("%Y-%m")
    for month in sorted(set(month_values[eligible])):
        positions = np.flatnonzero(eligible & (month_values.to_numpy() == month))
        if not len(positions):
            continue
        year, month_number = (int(value) for value in month.split("-"))
        absolute_time_index = (year - 1993) * 12 + month_number - 1
        sampled: dict[
            str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        paths: dict[str, Path] = {}
        depth_coordinate: np.ndarray | None = None
        for variable in ("thetao", "so"):
            request_id = f"{year:04d}_{month_number:02d}_{variable}"
            path, _ = _validated_glorys_record(
                root=archive_root,
                manifest=manifest,
                request_id=request_id,
                variable=variable,
                month=month,
            )
            paths[variable] = path
            with xr.open_dataset(path, decode_times=False) as coordinate_dataset:
                current_depth = np.asarray(
                    coordinate_dataset.coords["depth"].values, dtype=np.float64
                )
            if depth_coordinate is None:
                depth_coordinate = current_depth
            elif not np.array_equal(depth_coordinate, current_depth):
                raise GlobalSourceTileError("GLORYS depth differs across variables")
        if depth_coordinate is None:
            raise GlobalSourceTileError("GLORYS month has no depth coordinate")
        if np.any(depth_target[positions] > depth_coordinate[-1]):
            too_deep = positions[depth_target[positions] > depth_coordinate[-1]]
            eligible[too_deep] = False
            out.loc[too_deep, "status"] = "unavailable_depth_below_glorys_support"
            positions = positions[depth_target[positions] <= depth_coordinate[-1]]
        if not len(positions):
            continue
        lat_index = np.rint((latitude[positions] + 80.0) * 12.0).astype(int)
        lat_index = np.clip(lat_index, 0, int(sizes["latitude"]) - 1)
        normalized_lon = ((longitude[positions] + 180.0) % 360.0) - 180.0
        lon_index = np.rint((normalized_lon + 180.0) * 12.0).astype(int) % int(
            sizes["longitude"]
        )
        upper_index = np.searchsorted(
            depth_coordinate, depth_target[positions], side="left"
        )
        upper_index = np.clip(upper_index, 0, len(depth_coordinate) - 1)
        lower_index = np.maximum(upper_index - 1, 0)
        lower_depth = depth_coordinate[lower_index]
        upper_depth = depth_coordinate[upper_index]
        denominator = upper_depth - lower_depth
        weight = np.divide(
            depth_target[positions] - lower_depth,
            denominator,
            out=np.zeros_like(lower_depth),
            where=denominator > 0.0,
        )
        weight = np.clip(weight, 0.0, 1.0)
        for variable in ("thetao", "so"):
            sampled[variable] = _sample_glorys_variable(
                paths[variable],
                variable=variable,
                month=month,
                lower_depth_index=lower_index,
                upper_depth_index=upper_index,
                latitude_index=lat_index,
                longitude_index=lon_index,
                expected_sizes=sizes,
                expected_coordinate_sha256=expected_coordinate_sha256,
            )
            lower_values, upper_values, _, source_latitude, source_longitude = sampled[
                variable
            ]
            if not np.allclose(
                source_latitude[lat_index],
                -80.0 + lat_index / 12.0,
                rtol=0.0,
                atol=2.0e-5,
            ) or not np.allclose(
                source_longitude[lon_index],
                -180.0 + lon_index / 12.0,
                rtol=0.0,
                atol=2.0e-5,
            ):
                raise GlobalSourceTileError("GLORYS native horizontal alignment drifted")
            values = (1.0 - weight) * lower_values + weight * upper_values
            out.loc[positions, f"copernicus_{variable}"] = values
        finite = np.isfinite(out.loc[positions, "copernicus_thetao"]) & np.isfinite(
            out.loc[positions, "copernicus_so"]
        )
        out.loc[positions[finite.to_numpy()], "status"] = "glorys_native_point_valid"
        out.loc[positions[~finite.to_numpy()], "status"] = "glorys_native_missing"
        out.loc[positions, "time_idx"] = absolute_time_index
        out.loc[positions, "lat_idx"] = lat_index
        out.loc[positions, "lon_idx"] = lon_index
        out.loc[positions, "target_depth_m"] = depth_target[positions]
        out.loc[positions, "lower_depth_idx"] = lower_index
        out.loc[positions, "upper_depth_idx"] = upper_index
        out.loc[positions, "upper_depth_weight"] = weight
        out.loc[positions, "shallow_clamped"] = (
            depth_target[positions] < depth_coordinate[0]
        )
    return out


def load_static_serving_authority(path: Path) -> StaticGridAuthority:
    """Load the compact exact authority derived from the frozen GEBCO stream."""

    try:
        return _load_static_serving_authority(path)
    except GlobalStaticAuthorityError as exc:
        raise GlobalSourceTileError(str(exc)) from exc


def _nearest_coordinate_indices(coordinate: np.ndarray, query: np.ndarray) -> np.ndarray:
    right = np.searchsorted(coordinate, query, side="left")
    right = np.clip(right, 0, len(coordinate) - 1)
    left = np.maximum(right - 1, 0)
    choose_left = np.abs(query - coordinate[left]) <= np.abs(coordinate[right] - query)
    return np.where(choose_left, left, right).astype(np.int64)


def _read_elevation_points(
    elevation: h5py.Dataset,
    rows: np.ndarray,
    columns: np.ndarray,
) -> np.ndarray:
    """Read indexed elevations without repeatedly decompressing HDF5 chunks.

    The target-free pilot can contain many repeated horizontal locations across
    time and depth.  Scalar HDF5 indexing causes a large compressed chunk to be
    decompressed once per point when the working set exceeds the default HDF5
    chunk cache.  Grouping by native chunk preserves the exact nearest-cell
    values while reading every required chunk at most once.  Contiguous sources
    are grouped by row and read as bounded row spans for the same reason.
    """

    native_rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    native_columns = np.asarray(columns, dtype=np.int64).reshape(-1)
    if native_rows.shape != native_columns.shape:
        raise GlobalSourceTileError("bathymetry row/column indices are misaligned")
    if not len(native_rows):
        return np.empty(0, dtype=np.float64)
    if (
        np.any(native_rows < 0)
        or np.any(native_rows >= elevation.shape[0])
        or np.any(native_columns < 0)
        or np.any(native_columns >= elevation.shape[1])
    ):
        raise GlobalSourceTileError("bathymetry native index is out of range")

    values = np.empty(len(native_rows), dtype=np.float64)
    if elevation.chunks is not None:
        if len(elevation.chunks) != 2:
            raise GlobalSourceTileError("bathymetry HDF5 chunk rank drifted")
        chunk_rows, chunk_columns = map(int, elevation.chunks)
        column_chunk_count = int(
            np.ceil(elevation.shape[1] / float(chunk_columns))
        )
        chunk_keys = (
            (native_rows // chunk_rows) * column_chunk_count
            + native_columns // chunk_columns
        )
        for key in np.unique(chunk_keys):
            positions = np.flatnonzero(chunk_keys == key)
            row_start = int(native_rows[positions[0]] // chunk_rows * chunk_rows)
            column_start = int(
                native_columns[positions[0]] // chunk_columns * chunk_columns
            )
            row_stop = min(row_start + chunk_rows, elevation.shape[0])
            column_stop = min(column_start + chunk_columns, elevation.shape[1])
            block = np.asarray(
                elevation[row_start:row_stop, column_start:column_stop]
            )
            values[positions] = block[
                native_rows[positions] - row_start,
                native_columns[positions] - column_start,
            ]
        return values

    for row in np.unique(native_rows):
        positions = np.flatnonzero(native_rows == row)
        column_start = int(np.min(native_columns[positions]))
        column_stop = int(np.max(native_columns[positions])) + 1
        row_values = np.asarray(elevation[int(row), column_start:column_stop])
        values[positions] = row_values[native_columns[positions] - column_start]
    return values


def _sample_elevation(
    path: Path,
    *,
    elevation_name: str,
    latitude_name: str,
    longitude_name: str,
    expected_shape: tuple[int, int],
    latitude: np.ndarray,
    longitude: np.ndarray,
    coordinate_valid: np.ndarray,
) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        source_latitude = np.asarray(handle[latitude_name][:], dtype=np.float64)
        source_longitude = np.asarray(handle[longitude_name][:], dtype=np.float64)
        elevation = handle[elevation_name]
        if elevation.shape != expected_shape or elevation.shape != (
            len(source_latitude),
            len(source_longitude),
        ):
            raise GlobalSourceTileError("bathymetry authority shape drifted")
        if not (
            np.all(np.diff(source_latitude) > 0.0)
            and np.all(np.diff(source_longitude) > 0.0)
        ):
            raise GlobalSourceTileError("bathymetry coordinate order drifted")
        output = np.full(latitude.shape, np.nan, dtype=np.float64)
        selected = np.flatnonzero(coordinate_valid)
        if len(selected):
            normalized = np.where(longitude[selected] == 180.0, -180.0, longitude[selected])
            rows = _nearest_coordinate_indices(source_latitude, latitude[selected])
            columns = _nearest_coordinate_indices(source_longitude, normalized)
            output[selected] = _read_elevation_points(elevation, rows, columns)
    return output


def sample_static_serving_features(
    samples: pd.DataFrame,
    *,
    gebco_path: Path,
    etopo_path: Path,
    authority: StaticGridAuthority,
    below_bottom_tolerance_m: float = 1.0,
    gebco_spec: Mapping[str, Any] | None = None,
    etopo_spec: Mapping[str, Any] | None = None,
) -> StaticServingResult:
    """Materialize exact training-parity static features for a small ocean tile."""

    required = {"sample_id", "latitude", "longitude", "depth_m"}
    if not required.issubset(samples) or samples["sample_id"].astype(str).duplicated().any():
        raise GlobalSourceTileError("tile samples are missing static fields or duplicate IDs")
    samples = samples.reset_index(drop=True)
    latitude = pd.to_numeric(samples["latitude"], errors="coerce").to_numpy(float)
    longitude = pd.to_numeric(samples["longitude"], errors="coerce").to_numpy(float)
    depth = pd.to_numeric(samples["depth_m"], errors="coerce").to_numpy(float)
    coordinate_valid = (
        np.isfinite(latitude)
        & np.isfinite(longitude)
        & (latitude >= -90.0)
        & (latitude <= 90.0)
        & (longitude >= -180.0)
        & (longitude < 180.0)
    )
    resolved_gebco = gebco_spec or {
        "elevation_name": "elevation",
        "latitude_name": "lat",
        "longitude_name": "lon",
        "expected_shape": (43_200, 86_400),
    }
    resolved_etopo = etopo_spec or {
        "elevation_name": "z",
        "latitude_name": "lat",
        "longitude_name": "lon",
        "expected_shape": (10_800, 21_600),
    }
    gebco = _sample_elevation(
        gebco_path,
        elevation_name=str(resolved_gebco["elevation_name"]),
        latitude_name=str(resolved_gebco["latitude_name"]),
        longitude_name=str(resolved_gebco["longitude_name"]),
        expected_shape=tuple(int(value) for value in resolved_gebco["expected_shape"]),
        latitude=latitude,
        longitude=longitude,
        coordinate_valid=coordinate_valid,
    )
    etopo = _sample_elevation(
        etopo_path,
        elevation_name=str(resolved_etopo["elevation_name"]),
        latitude_name=str(resolved_etopo["latitude_name"]),
        longitude_name=str(resolved_etopo["longitude_name"]),
        expected_shape=tuple(int(value) for value in resolved_etopo["expected_shape"]),
        latitude=latitude,
        longitude=longitude,
        coordinate_valid=coordinate_valid,
    )
    ocean = coordinate_valid & np.isfinite(gebco) & (gebco < 0.0)
    bottom = np.where(ocean, -gebco, np.nan)
    smooth_5 = smooth_bottom_depth_at_samples(latitude, longitude, authority, 5.0)
    smooth_10 = smooth_bottom_depth_at_samples(latitude, longitude, authority, 10.0)
    distance = distance_to_coast_at_samples(
        latitude, longitude, authority.coast_flat_indices
    )
    clipped_distance = np.minimum(distance, 3000.0)
    frame = pd.DataFrame(
        {
            "sample_id": samples["sample_id"].astype(str).to_numpy(),
            "gebco_elevation_m": gebco.astype(np.float32),
            "etopo_elevation_m": etopo.astype(np.float32),
            "bottom_depth_m": bottom.astype(np.float32),
            "log1p_bottom_depth": np.log1p(bottom).astype(np.float32),
            "bottom_depth_smooth_5deg": smooth_5.astype(np.float32),
            "bottom_depth_smooth_10deg": smooth_10.astype(np.float32),
            "log1p_distance_to_coast_clipped": np.log1p(clipped_distance).astype(
                np.float32
            ),
            "coastalness_25km": np.exp(-distance / 25.0).astype(np.float32),
            "coastalness_100km": np.exp(-distance / 100.0).astype(np.float32),
            "coastalness_300km": np.exp(-distance / 300.0).astype(np.float32),
            "shelfness_continuous": (
                1.0
                / (1.0 + np.exp((np.log1p(bottom) - np.log(500.0)) / 0.55))
            ).astype(np.float32),
        }
    )
    depth_valid = np.isfinite(depth) & (depth >= 0.0)
    below_bottom = ocean & depth_valid & (depth > bottom + below_bottom_tolerance_m)
    static_available = ocean & np.isfinite(
        frame[list(STATIC_MODEL_FEATURES)].to_numpy(dtype=np.float64)
    ).all(axis=1)
    return StaticServingResult(
        frame=frame,
        coordinate_valid=coordinate_valid,
        ocean_cell=ocean,
        depth_valid=depth_valid,
        below_bottom=below_bottom,
        static_available=static_available,
    )


def build_feature_ready_dataset(
    *,
    samples: pd.DataFrame,
    physical: pd.DataFrame,
    satellite: pd.DataFrame,
    static: StaticServingResult,
    contract: GlobalServingContract,
    times: Sequence[object],
    depths_m: Sequence[float],
    latitudes: Sequence[float],
    longitudes: Sequence[float],
) -> xr.Dataset:
    """Reshape point-source evidence into the frozen feature-ready tile contract."""

    expected_ids = samples["sample_id"].astype(str).to_numpy()
    for label, frame in (
        ("physical", physical),
        ("satellite", satellite),
        ("static", static.frame),
    ):
        if "sample_id" not in frame or not np.array_equal(
            frame["sample_id"].astype(str).to_numpy(), expected_ids
        ):
            raise GlobalSourceTileError(f"{label} point order drifted")
    shape = (len(times), len(depths_m), len(latitudes), len(longitudes))
    if int(np.prod(shape)) != len(samples):
        raise GlobalSourceTileError("feature-ready tile shape/row count drifted")
    coords = {
        "time": pd.to_datetime(list(times), utc=True).tz_localize(None).to_numpy(),
        "depth": np.asarray(depths_m, dtype=np.float32),
        "latitude": np.asarray(latitudes, dtype=np.float32),
        "longitude": np.asarray(longitudes, dtype=np.float32),
    }
    variables: dict[str, tuple[tuple[str, ...], np.ndarray, dict[str, str]]] = {}
    for name in PHYSICAL_FEATURES.values():
        variables[name] = (
            GRID_DIMS,
            pd.to_numeric(physical[name], errors="coerce")
            .to_numpy(dtype=np.float32)
            .reshape(shape),
            {"spva_ag_units": contract.required_units[name]},
        )
    for name in (*DEFAULT_OPTICAL_FEATURES, *OPTICAL_QC, *PAR_QC):
        variables[name] = (
            GRID_DIMS,
            pd.to_numeric(satellite[name], errors="coerce")
            .to_numpy(dtype=np.float32)
            .reshape(shape),
            {"spva_ag_units": contract.required_units[name]},
        )
    for name in STATIC_MODEL_FEATURES:
        variables[name] = (
            GRID_DIMS,
            pd.to_numeric(static.frame[name], errors="coerce")
            .to_numpy(dtype=np.float32)
            .reshape(shape),
            {"spva_ag_units": contract.required_units[name]},
        )
    hydrography = np.isfinite(
        physical[
            [
                PHYSICAL_FEATURES["temperature"],
                PHYSICAL_FEATURES["salinity"],
            ]
        ].to_numpy(dtype=np.float64)
    ).all(axis=1)
    biogeochemistry = np.isfinite(
        physical[
            [
                PHYSICAL_FEATURES[name]
                for name in ("oxygen", "aou", "nitrate", "phosphate", "silicate")
            ]
        ].to_numpy(dtype=np.float64)
    ).all(axis=1)
    fallback_columns = [
        f"{name}_complete_source" for name in PHYSICAL_FEATURES
    ]
    woa_fallback = np.zeros(len(samples), dtype=bool)
    for name in fallback_columns:
        woa_fallback |= physical[name].astype(str).str.startswith("woa").to_numpy()
    satellite_level = pd.to_numeric(
        satellite["satellite_gapfill_level"], errors="coerce"
    ).to_numpy(float)
    par_level = pd.to_numeric(satellite["par_gapfill_level"], errors="coerce").to_numpy(
        float
    )
    mask_values = {
        "coordinate_valid": static.coordinate_valid,
        "ocean_cell": static.ocean_cell,
        "depth_valid": static.depth_valid,
        "below_bottom": static.below_bottom,
        "static_available": static.static_available,
        "hydrography_available": hydrography,
        "biogeochemistry_available": biogeochemistry,
        "satellite_available": satellite["satellite_available"].astype(bool).to_numpy(),
        "par_available": satellite["par_available"].astype(bool).to_numpy(),
        "woa_fallback_used": woa_fallback,
        "satellite_climatology_used": np.isin(satellite_level, (3.0, 4.0))
        | np.isin(par_level, (3.0, 4.0)),
    }
    if set(mask_values) != set(contract.required_masks):
        raise GlobalSourceTileError("feature-ready required mask set drifted")
    for name, values in mask_values.items():
        mask = np.asarray(values, dtype=np.uint8).reshape(shape)
        if name in variables:
            existing = np.asarray(variables[name][1])
            if not np.array_equal(existing.astype(bool), mask.astype(bool)):
                raise GlobalSourceTileError(f"feature/mask values disagree for {name}")
            variables[name] = (
                GRID_DIMS,
                mask,
                {"spva_ag_units": contract.required_units[name]},
            )
            continue
        variables[name] = (
            GRID_DIMS,
            mask,
            {},
        )
    return xr.Dataset(data_vars=variables, coords=coords)


__all__ = [
    "GLORYS_DIMS",
    "GLORYS_LATITUDE_POLICIES",
    "GlobalSourceTileError",
    "StaticServingResult",
    "build_feature_ready_dataset",
    "build_target_free_tile_samples",
    "coordinate_sha256",
    "load_static_serving_authority",
    "sample_glorys_global_archive",
    "sample_static_serving_features",
    "sha256_path",
]
