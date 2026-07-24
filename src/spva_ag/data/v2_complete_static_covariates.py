"""Target-free static covariates for the frozen complete r11 model view."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from spva_ag.data.v2_complete_covariates import CompleteCovariateError


EARTH_RADIUS_KM = 6371.0088
MAXIMUM_PLAUSIBLE_OCEAN_DEPTH_M = 12_000.0
MAXIMUM_NATIVE_OCEAN_WEIGHT_PER_BASE_CELL = 240.0 * 240.0
STATIC_MODEL_FEATURES = (
    "log1p_bottom_depth",
    "bottom_depth_smooth_5deg",
    "bottom_depth_smooth_10deg",
    "log1p_distance_to_coast_clipped",
    "coastalness_25km",
    "coastalness_100km",
    "coastalness_300km",
    "shelfness_continuous",
)


@dataclass(frozen=True)
class StaticGridAuthority:
    base_depth_weighted_sum: np.ndarray
    base_ocean_weight: np.ndarray
    coast_flat_indices: np.ndarray
    native_rows_read: int
    native_cells_read: int


def validate_static_grid_authority(
    authority: StaticGridAuthority,
    *,
    maximum_ocean_depth_m: float = MAXIMUM_PLAUSIBLE_OCEAN_DEPTH_M,
) -> dict[str, float | int]:
    """Fail closed on numerically or physically impossible GEBCO reductions."""

    base_sum = np.asarray(authority.base_depth_weighted_sum, dtype=np.float64)
    base_weight = np.asarray(authority.base_ocean_weight, dtype=np.float64)
    coast = np.asarray(authority.coast_flat_indices, dtype=np.int64)
    if base_sum.shape != (180, 360) or base_weight.shape != (180, 360):
        raise CompleteCovariateError("one-degree static authority shape drift")
    if not (np.isfinite(base_sum).all() and np.isfinite(base_weight).all()):
        raise CompleteCovariateError("static authority contains non-finite accumulators")
    if np.any(base_sum < 0.0) or np.any(base_weight < 0.0):
        raise CompleteCovariateError("static authority contains negative accumulators")
    if np.any(base_weight > MAXIMUM_NATIVE_OCEAN_WEIGHT_PER_BASE_CELL + 1.0e-8):
        raise CompleteCovariateError("static authority ocean weight exceeds native support")
    supported = base_weight > 0.0
    if not supported.any() or np.any((base_sum > 0.0) != supported):
        raise CompleteCovariateError("static authority sum/weight support is inconsistent")
    cell_mean = base_sum[supported] / base_weight[supported]
    if not np.isfinite(cell_mean).all() or np.any(cell_mean <= 0.0):
        raise CompleteCovariateError("static authority cell mean is invalid")
    maximum = float(maximum_ocean_depth_m)
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise CompleteCovariateError("maximum plausible ocean depth is invalid")
    if np.any(cell_mean > maximum):
        raise CompleteCovariateError(
            "static authority cell mean exceeds maximum plausible ocean depth"
        )
    if (
        coast.ndim != 1
        or coast.size == 0
        or coast[0] < 0
        or coast[-1] >= 10_800 * 21_600
        or np.any(np.diff(coast) <= 0)
    ):
        raise CompleteCovariateError("static authority coast index drift")
    if authority.native_rows_read != 43_200:
        raise CompleteCovariateError("static authority native row count drift")
    if authority.native_cells_read != 43_200 * 86_400:
        raise CompleteCovariateError("static authority native cell count drift")
    return {
        "base_ocean_supported_cells": int(supported.sum()),
        "coast_cell_count": int(coast.size),
        "cell_mean_depth_min_m": float(cell_mean.min()),
        "cell_mean_depth_median_m": float(np.median(cell_mean)),
        "cell_mean_depth_max_m": float(cell_mean.max()),
        "base_ocean_weight_max": float(base_weight.max()),
        "maximum_plausible_ocean_depth_m": maximum,
    }


def _numeric(frame: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)


def derive_model_bottom_depth(support: pd.DataFrame) -> pd.DataFrame:
    """Resolve only the two frozen accepted bottom authorities."""

    required = {
        "sample_id",
        "gebco_bottom_depth_m",
        "gebco_depth_support",
        "inland_bottom_depth_m",
        "inland_depth_support",
        "inland_source_candidate",
        "diagnostic_resolution",
    }
    missing = sorted(required - set(support.columns))
    if missing:
        raise CompleteCovariateError(f"static support lacks columns: {missing}")
    resolution = support["diagnostic_resolution"].astype(str).to_numpy()
    allowed = {
        "baseline_gebco_ok",
        "resolved_by_observational_inland_candidate",
        "inland_candidate_depth_insufficient",
        "unresolved",
    }
    unexpected = sorted(set(resolution) - allowed)
    if unexpected:
        raise CompleteCovariateError(f"unexpected static resolution codes: {unexpected}")
    gebco = _numeric(support, "gebco_bottom_depth_m")
    inland = _numeric(support, "inland_bottom_depth_m")
    bottom = np.full(len(support), np.nan, dtype=np.float64)
    source = np.full(len(support), "unavailable", dtype=object)
    baseline = resolution == "baseline_gebco_ok"
    resolved_inland = resolution == "resolved_by_observational_inland_candidate"
    bottom[baseline] = gebco[baseline]
    source[baseline] = "gebco_2024"
    bottom[resolved_inland] = inland[resolved_inland]
    source[resolved_inland] = support.loc[
        resolved_inland, "inland_source_candidate"
    ].astype(str)
    available = np.isfinite(bottom) & (bottom >= 0.0)
    if not available[baseline | resolved_inland].all():
        raise CompleteCovariateError("accepted static bottom authority is not numeric")
    if available[~(baseline | resolved_inland)].any():
        raise CompleteCovariateError("unresolved static bottom became numeric")
    if not (
        support.loc[resolved_inland, "inland_depth_support"].astype(str)
        == "supported"
    ).all():
        raise CompleteCovariateError("accepted inland bottom lacks depth support")
    gebco_support = support.loc[baseline, "gebco_depth_support"].astype(str)
    if not gebco_support.isin({"supported", "bottom_available_depth_invalid"}).all():
        raise CompleteCovariateError("accepted GEBCO bottom lacks frozen support")
    return pd.DataFrame(
        {
            "sample_id": support["sample_id"].astype(str).to_numpy(),
            "bottom_depth": bottom.astype(np.float32),
            "bottom_depth_available": available,
            "bottom_depth_source": source,
            "bottom_depth_reason": resolution,
        }
    )


def reduce_native_gebco_block(
    elevation: np.ndarray,
    latitudes_deg: np.ndarray,
    *,
    base_longitude_cells: int,
    native_per_base_latitude: int,
    native_per_base_longitude: int,
    native_per_coast_latitude: int,
    native_per_coast_longitude: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reduce one latitude block to 1-degree weights and 60-second classes."""

    array = np.asarray(elevation)
    latitudes = np.asarray(latitudes_deg, dtype=np.float64)
    expected_shape = (
        native_per_base_latitude,
        base_longitude_cells * native_per_base_longitude,
    )
    if array.shape != expected_shape or latitudes.shape != (expected_shape[0],):
        raise CompleteCovariateError("GEBCO native block shape drift")
    if not np.isfinite(latitudes).all():
        raise CompleteCovariateError("GEBCO native latitude contains missing values")
    ocean = array < 0
    row_weights = np.cos(np.deg2rad(latitudes))
    depth = np.where(ocean, -array.astype(np.int32), 0).reshape(
        native_per_base_latitude,
        base_longitude_cells,
        native_per_base_longitude,
    )
    ocean_3d = ocean.reshape(
        native_per_base_latitude,
        base_longitude_cells,
        native_per_base_longitude,
    )
    weighted_sum = np.einsum(
        "ijk,i->j", depth, row_weights, dtype=np.float64, optimize=True
    )
    # NumPy 2.4 may retain boolean accumulation semantics for a bool operand
    # even when ``dtype=float64`` is supplied to einsum.  Cast explicitly so
    # the denominator remains the full cosine-weighted native-ocean count.
    ocean_weight = np.einsum(
        "ijk,i->j",
        ocean_3d.astype(np.float64, copy=False),
        row_weights,
        dtype=np.float64,
        optimize=True,
    )
    if native_per_base_latitude % native_per_coast_latitude != 0:
        raise CompleteCovariateError("coast/native latitude ratio is not integral")
    native_lon = expected_shape[1]
    if native_lon % native_per_coast_longitude != 0:
        raise CompleteCovariateError("coast/native longitude ratio is not integral")
    coast_rows = native_per_base_latitude // native_per_coast_latitude
    coast_columns = native_lon // native_per_coast_longitude
    coast_ocean = ocean.reshape(
        coast_rows,
        native_per_coast_latitude,
        coast_columns,
        native_per_coast_longitude,
    ).any(axis=(1, 3))
    coast_land = (~ocean).reshape(
        coast_rows,
        native_per_coast_latitude,
        coast_columns,
        native_per_coast_longitude,
    ).any(axis=(1, 3))
    mixed = coast_ocean & coast_land
    pure_land = coast_land & ~coast_ocean
    pure_ocean = coast_ocean & ~coast_land
    if not (mixed | pure_land | pure_ocean).all():
        raise CompleteCovariateError("derived coast cells are not exhaustively classified")
    return weighted_sum, ocean_weight, pure_land, pure_ocean, mixed


def coast_row_mask(
    previous: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    current: tuple[np.ndarray, np.ndarray, np.ndarray],
    following: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Return mixed and opposite-pure 8-neighbour coast cells for one row."""

    pure_land, pure_ocean, mixed = (
        np.asarray(value, dtype=bool) for value in current
    )
    if not (pure_land.shape == pure_ocean.shape == mixed.shape):
        raise CompleteCovariateError("coast row class shape drift")

    def neighbour_any(index: int) -> np.ndarray:
        opposite = (pure_land, pure_ocean)[index]
        result = np.roll(opposite, 1) | np.roll(opposite, -1)
        for row in (previous, following):
            if row is None:
                continue
            values = np.asarray(row[index], dtype=bool)
            if values.shape != result.shape:
                raise CompleteCovariateError("adjacent coast row shape drift")
            result |= values | np.roll(values, 1) | np.roll(values, -1)
        return result

    land_neighbours = neighbour_any(0)
    ocean_neighbours = neighbour_any(1)
    return mixed | (pure_land & ocean_neighbours) | (pure_ocean & land_neighbours)


def _unit_vectors(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    lat = np.deg2rad(np.asarray(latitude, dtype=np.float64))
    lon = np.deg2rad(np.asarray(longitude, dtype=np.float64))
    cos_lat = np.cos(lat)
    return np.column_stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)))


def _valid_coordinates(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(latitude)
        & np.isfinite(longitude)
        & (latitude >= -90.0)
        & (latitude <= 90.0)
    )


def stream_gebco_static_grids(
    path: Path,
    *,
    progress: Callable[[Mapping[str, Any]], None] | None = None,
) -> StaticGridAuthority:
    """Stream the complete 15-second GEBCO authority once without downsampling it."""

    try:
        import netCDF4
    except ImportError as exc:  # pragma: no cover - runtime environment gate
        raise CompleteCovariateError("netCDF4 is required for GEBCO streaming") from exc

    native_rows = 43200
    native_columns = 86400
    rows_per_block = 240
    base_sum = np.zeros((180, 360), dtype=np.float64)
    base_weight = np.zeros((180, 360), dtype=np.float64)
    coast_indices: list[np.ndarray] = []
    previous: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    current: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    current_row = -1
    coast_columns = 21600

    with netCDF4.Dataset(path, mode="r") as dataset:
        if "elevation" not in dataset.variables:
            raise CompleteCovariateError("GEBCO elevation variable is missing")
        elevation = dataset.variables["elevation"]
        latitude = np.asarray(dataset.variables["lat"][:], dtype=np.float64)
        longitude = np.asarray(dataset.variables["lon"][:], dtype=np.float64)
        if elevation.shape != (native_rows, native_columns):
            raise CompleteCovariateError("GEBCO native shape drift")
        if np.dtype(elevation.dtype) != np.dtype("int16"):
            raise CompleteCovariateError("GEBCO elevation dtype drift")
        if latitude.shape != (native_rows,) or longitude.shape != (native_columns,):
            raise CompleteCovariateError("GEBCO coordinate shape drift")
        if not (np.all(np.diff(latitude) > 0.0) and np.all(np.diff(longitude) > 0.0)):
            raise CompleteCovariateError("GEBCO coordinate order drift")
        expected_coordinate = (
            np.isclose(latitude[0], -89.99791666666667, rtol=0.0, atol=1.0e-12)
            and np.isclose(latitude[-1], 89.99791666666667, rtol=0.0, atol=1.0e-12)
            and np.isclose(longitude[0], -179.99791666666667, rtol=0.0, atol=1.0e-12)
            and np.isclose(longitude[-1], 179.99791666666667, rtol=0.0, atol=1.0e-12)
            and np.allclose(np.diff(latitude), 1.0 / 240.0, rtol=0.0, atol=1.0e-12)
            and np.allclose(np.diff(longitude), 1.0 / 240.0, rtol=0.0, atol=1.0e-12)
        )
        if not expected_coordinate:
            raise CompleteCovariateError("GEBCO coordinate signature drift")
        elevation.set_auto_mask(False)
        for block_index, start in enumerate(range(0, native_rows, rows_per_block)):
            stop = start + rows_per_block
            block = np.asarray(elevation[start:stop, :])
            reduced = reduce_native_gebco_block(
                block,
                latitude[start:stop],
                base_longitude_cells=360,
                native_per_base_latitude=240,
                native_per_base_longitude=240,
                native_per_coast_latitude=4,
                native_per_coast_longitude=4,
            )
            base_sum[block_index], base_weight[block_index] = reduced[:2]
            pure_land_rows, pure_ocean_rows, mixed_rows = reduced[2:]
            for local_row in range(pure_land_rows.shape[0]):
                following = (
                    pure_land_rows[local_row],
                    pure_ocean_rows[local_row],
                    mixed_rows[local_row],
                )
                if current is not None:
                    coast = coast_row_mask(previous, current, following)
                    columns = np.flatnonzero(coast).astype(np.int64)
                    if columns.size:
                        coast_indices.append(current_row * coast_columns + columns)
                previous, current = current, following
                current_row += 1
            if progress is not None:
                progress(
                    {
                        "stage": "gebco_stream",
                        "completed_blocks": block_index + 1,
                        "planned_blocks": 180,
                        "native_rows_read": stop,
                        "coast_rows_classified": current_row,
                    }
                )
        if current is not None:
            coast = coast_row_mask(previous, current, None)
            columns = np.flatnonzero(coast).astype(np.int64)
            if columns.size:
                coast_indices.append(current_row * coast_columns + columns)
    flat = (
        np.concatenate(coast_indices).astype(np.int64, copy=False)
        if coast_indices
        else np.empty(0, dtype=np.int64)
    )
    if flat.size == 0 or np.any(np.diff(flat) <= 0):
        raise CompleteCovariateError("derived coast authority is empty or unordered")
    authority = StaticGridAuthority(
        base_depth_weighted_sum=base_sum,
        base_ocean_weight=base_weight,
        coast_flat_indices=flat,
        native_rows_read=native_rows,
        native_cells_read=native_rows * native_columns,
    )
    validate_static_grid_authority(authority)
    return authority


def smooth_bottom_depth_at_samples(
    latitude: np.ndarray,
    longitude: np.ndarray,
    authority: StaticGridAuthority,
    radius_degrees: float,
    *,
    query_chunk_rows: int = 4096,
) -> np.ndarray:
    """Combine retained native-ocean sums inside a sample-centred sphere."""

    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    if lat.shape != lon.shape:
        raise CompleteCovariateError("static sample coordinate shape drift")
    validate_static_grid_authority(authority)
    base_sum = np.asarray(authority.base_depth_weighted_sum, dtype=np.float64)
    base_weight = np.asarray(authority.base_ocean_weight, dtype=np.float64)
    supported = base_weight.ravel() > 0.0
    rows, columns = np.indices((180, 360))
    base_lat = -89.5 + rows.ravel()[supported]
    base_lon = -179.5 + columns.ravel()[supported]
    vectors = _unit_vectors(base_lat, base_lon)
    tree = cKDTree(vectors, compact_nodes=True, balanced_tree=True)
    chord = np.nextafter(2.0 * np.sin(np.deg2rad(radius_degrees) / 2.0), np.inf)
    valid = _valid_coordinates(lat, lon)
    result = np.full(lat.shape, np.nan, dtype=np.float64)
    valid_positions = np.flatnonzero(valid)
    flat_sum = base_sum.ravel()[supported]
    flat_weight = base_weight.ravel()[supported]
    for start in range(0, len(valid_positions), query_chunk_rows):
        positions = valid_positions[start : start + query_chunk_rows]
        normalized_lon = ((lon[positions] + 180.0) % 360.0) - 180.0
        query = _unit_vectors(lat[positions], normalized_lon)
        neighbours = tree.query_ball_point(query, chord, workers=1)
        for position, indices in zip(positions, neighbours, strict=True):
            if not indices:
                continue
            index = np.asarray(indices, dtype=np.int64)
            weight = flat_weight[index].sum(dtype=np.float64)
            if weight > 0.0:
                result[position] = flat_sum[index].sum(dtype=np.float64) / weight
    return result


def distance_to_coast_at_samples(
    latitude: np.ndarray,
    longitude: np.ndarray,
    coast_flat_indices: np.ndarray,
    *,
    earth_radius_km: float = EARTH_RADIUS_KM,
    query_chunk_rows: int = 4096,
) -> np.ndarray:
    """Query 60-second coast-cell centres with deterministic exact-arc ties."""

    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    flat = np.asarray(coast_flat_indices, dtype=np.int64)
    if lat.shape != lon.shape or flat.ndim != 1 or flat.size == 0:
        raise CompleteCovariateError("coast-distance input shape drift")
    if np.any(np.diff(flat) <= 0) or flat[0] < 0 or flat[-1] >= 10800 * 21600:
        raise CompleteCovariateError("coast-cell authority index drift")
    coast_row = flat // 21600
    coast_column = flat % 21600
    coast_lat = -90.0 + (coast_row + 0.5) / 60.0
    coast_lon = -180.0 + (coast_column + 0.5) / 60.0
    coast_vectors = _unit_vectors(coast_lat, coast_lon)
    tree = cKDTree(coast_vectors, compact_nodes=True, balanced_tree=True)
    valid = _valid_coordinates(lat, lon)
    result = np.full(lat.shape, np.nan, dtype=np.float64)
    valid_positions = np.flatnonzero(valid)
    for start in range(0, len(valid_positions), query_chunk_rows):
        positions = valid_positions[start : start + query_chunk_rows]
        normalized_lon = ((lon[positions] + 180.0) % 360.0) - 180.0
        query = _unit_vectors(lat[positions], normalized_lon)
        chord, nearest = tree.query(query, k=1, workers=1)
        radii = np.nextafter(np.asarray(chord, dtype=np.float64), np.inf) + 1.0e-14
        candidates = tree.query_ball_point(query, radii, workers=1)
        for local, (position, indices) in enumerate(
            zip(positions, candidates, strict=True)
        ):
            candidate = np.asarray(indices, dtype=np.int64)
            if candidate.size == 0:
                candidate = np.asarray([nearest[local]], dtype=np.int64)
            dot = coast_vectors[candidate] @ query[local]
            best = np.max(dot)
            tied = candidate[np.isclose(dot, best, rtol=0.0, atol=2.0e-15)]
            chosen = int(np.min(tied))
            exact_dot = float(np.clip(coast_vectors[chosen] @ query[local], -1.0, 1.0))
            result[position] = np.arccos(exact_dot) * earth_radius_km
    return result


def materialize_static_sample_features(
    samples: pd.DataFrame,
    support: pd.DataFrame,
    authority: StaticGridAuthority,
    *,
    query_chunk_rows: int = 4096,
) -> pd.DataFrame:
    """Materialize raw evidence, explicit masks, and all eight static features."""

    required = {"sample_id", "latitude", "longitude"}
    missing = sorted(required - set(samples.columns))
    if missing:
        raise CompleteCovariateError(f"r11 samples lack static columns: {missing}")
    sample_id = samples["sample_id"].astype(str).to_numpy()
    support_id = support["sample_id"].astype(str).to_numpy()
    if not np.array_equal(sample_id, support_id):
        raise CompleteCovariateError("static support sample identity/order drift")
    bottom = derive_model_bottom_depth(support)
    latitude = _numeric(samples, "latitude")
    longitude = _numeric(samples, "longitude")
    smooth_5 = smooth_bottom_depth_at_samples(
        latitude,
        longitude,
        authority,
        5.0,
        query_chunk_rows=query_chunk_rows,
    )
    smooth_10 = smooth_bottom_depth_at_samples(
        latitude,
        longitude,
        authority,
        10.0,
        query_chunk_rows=query_chunk_rows,
    )
    distance = distance_to_coast_at_samples(
        latitude,
        longitude,
        authority.coast_flat_indices,
        query_chunk_rows=query_chunk_rows,
    )
    raw_bottom = _numeric(bottom, "bottom_depth")
    clipped_distance = np.minimum(distance, 3000.0)
    out = bottom.copy()
    out["bottom_depth_smooth_5deg"] = smooth_5.astype(np.float32)
    out["bottom_depth_smooth_10deg"] = smooth_10.astype(np.float32)
    out["distance_to_coast_km"] = distance.astype(np.float32)
    out["log1p_bottom_depth"] = np.log1p(raw_bottom).astype(np.float32)
    out["log1p_distance_to_coast_clipped"] = np.log1p(clipped_distance).astype(
        np.float32
    )
    for scale in (25.0, 100.0, 300.0):
        out[f"coastalness_{int(scale)}km"] = np.exp(-distance / scale).astype(
            np.float32
        )
    shelfness = 1.0 / (
        1.0 + np.exp((np.log1p(raw_bottom) - np.log(500.0)) / 0.55)
    )
    out["shelfness_continuous"] = shelfness.astype(np.float32)
    return out


def summarize_static_sample_features(frame: pd.DataFrame) -> dict[str, Any]:
    """Return deterministic coverage for one static sample artifact."""

    columns = list(
        dict.fromkeys(
            [
        "bottom_depth",
        "bottom_depth_smooth_5deg",
        "bottom_depth_smooth_10deg",
        "distance_to_coast_km",
        *STATIC_MODEL_FEATURES,
            ]
        )
    )
    numeric_summary: dict[str, dict[str, float | int | None]] = {}
    for name in columns:
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)
        finite = values[np.isfinite(values)]
        numeric_summary[name] = {
            "finite": int(finite.size),
            "minimum": float(finite.min()) if finite.size else None,
            "median": float(np.median(finite)) if finite.size else None,
            "maximum": float(finite.max()) if finite.size else None,
        }
    for name in ("bottom_depth", "bottom_depth_smooth_5deg", "bottom_depth_smooth_10deg"):
        summary = numeric_summary[name]
        if summary["minimum"] is not None and float(summary["minimum"]) < 0.0:
            raise CompleteCovariateError(f"{name} contains negative depth")
        if (
            summary["maximum"] is not None
            and float(summary["maximum"]) > MAXIMUM_PLAUSIBLE_OCEAN_DEPTH_M
        ):
            raise CompleteCovariateError(
                f"{name} exceeds maximum plausible ocean depth"
            )
    distance = numeric_summary["distance_to_coast_km"]
    if distance["minimum"] is not None and float(distance["minimum"]) < 0.0:
        raise CompleteCovariateError("distance to coast contains negative values")
    for name in (
        "coastalness_25km",
        "coastalness_100km",
        "coastalness_300km",
        "shelfness_continuous",
    ):
        summary = numeric_summary[name]
        if summary["minimum"] is not None and not (
            0.0 <= float(summary["minimum"]) <= float(summary["maximum"]) <= 1.0
        ):
            raise CompleteCovariateError(f"{name} is outside [0, 1]")
    return {
        "rows": len(frame),
        "bottom_depth_available": int(frame["bottom_depth_available"].sum()),
        "bottom_depth_unavailable": int((~frame["bottom_depth_available"]).sum()),
        "bottom_depth_reason_counts": {
            str(key): int(value)
            for key, value in frame["bottom_depth_reason"].value_counts().items()
        },
        "finite_counts": {
            name: int(pd.to_numeric(frame[name], errors="coerce").notna().sum())
            for name in columns
        },
        "numeric_summary": numeric_summary,
    }


__all__ = [
    "EARTH_RADIUS_KM",
    "MAXIMUM_PLAUSIBLE_OCEAN_DEPTH_M",
    "STATIC_MODEL_FEATURES",
    "StaticGridAuthority",
    "coast_row_mask",
    "derive_model_bottom_depth",
    "distance_to_coast_at_samples",
    "materialize_static_sample_features",
    "reduce_native_gebco_block",
    "smooth_bottom_depth_at_samples",
    "stream_gebco_static_grids",
    "summarize_static_sample_features",
    "validate_static_grid_authority",
]
