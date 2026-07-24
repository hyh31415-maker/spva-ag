"""Align GLORYS, Copernicus BGC, and WOA23 r11 point covariates."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from spva_ag.data.v2_complete_covariates import (
    CompleteCovariateError,
    derive_copernicus_thermodynamics,
    nearest_regular_grid_indices,
)


PHYSICAL_FEATURES = {
    "temperature": "woa_temperature_gapfilled",
    "salinity": "woa_salinity_gapfilled",
    "oxygen": "woa_oxygen_gapfilled",
    "aou": "woa_aou_gapfilled",
    "nitrate": "woa_nitrate_gapfilled",
    "phosphate": "woa_phosphate_gapfilled",
    "silicate": "woa_silicate_gapfilled",
}
BGC_FEATURES = {
    "oxygen": "o2",
    "nitrate": "no3",
    "phosphate": "po4",
    "silicate": "si",
}
BGC_VALID_STATUSES = frozenset(
    {"shallow_clamped", "native_level_exact", "vertical_linear"}
)


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise CompleteCovariateError(f"{label} lacks columns: {missing}")


def _assert_same_sample_order(
    samples: pd.DataFrame, frame: pd.DataFrame, label: str
) -> None:
    _require_columns(frame, {"sample_id"}, label)
    expected = samples["sample_id"].astype(str).to_numpy()
    observed = frame["sample_id"].astype(str).to_numpy()
    if len(observed) != len(expected) or not np.array_equal(observed, expected):
        raise CompleteCovariateError(f"{label} sample identity/order drift")


def _numeric(frame: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)


def _parse_datetimes(values: pd.Series) -> pd.Series:
    """Parse the same mixed ISO-8601 authority accepted by point extraction."""

    try:
        return pd.to_datetime(values, utc=True, errors="coerce", format="mixed")
    except TypeError:  # pragma: no cover - compatibility with older pandas
        return pd.to_datetime(values, utc=True, errors="coerce")


def _validate_glorys_alignment(samples: pd.DataFrame, glorys: pd.DataFrame) -> None:
    required = {
        "sample_id",
        "status",
        "copernicus_thetao",
        "copernicus_so",
        "time_idx",
        "lat_idx",
        "lon_idx",
        "target_depth_m",
    }
    _require_columns(glorys, required, "GLORYS point artifact")
    _assert_same_sample_order(samples, glorys, "GLORYS point artifact")
    datetimes = _parse_datetimes(samples["datetime_utc"])
    latitude = _numeric(samples, "latitude")
    longitude = _numeric(samples, "longitude")
    depth = _numeric(samples, "depth_m")
    time_idx = _numeric(glorys, "time_idx")
    lat_idx = _numeric(glorys, "lat_idx")
    lon_idx = _numeric(glorys, "lon_idx")
    indexed = np.isfinite(time_idx) | np.isfinite(lat_idx) | np.isfinite(lon_idx)
    if not np.array_equal(
        np.isfinite(time_idx), np.isfinite(lat_idx)
    ) or not np.array_equal(np.isfinite(time_idx), np.isfinite(lon_idx)):
        raise CompleteCovariateError("GLORYS coordinate indices are partially missing")
    if indexed.any():
        expected_time = (
            (datetimes.dt.year.to_numpy(dtype=float) - 1993.0) * 12.0
            + datetimes.dt.month.to_numpy(dtype=float)
            - 1.0
        )
        expected_lat = np.rint((latitude + 80.0) * 12.0)
        expected_lat = np.clip(expected_lat, 0.0, 2040.0)
        normalized_lon = ((longitude + 180.0) % 360.0) - 180.0
        expected_lon = np.rint((normalized_lon + 180.0) * 12.0) % 4320.0
        for observed, expected, label in (
            (time_idx, expected_time, "time"),
            (lat_idx, expected_lat, "latitude"),
            (lon_idx, expected_lon, "longitude"),
        ):
            if not np.allclose(observed[indexed], expected[indexed], rtol=0.0, atol=0.0):
                raise CompleteCovariateError(f"GLORYS {label} alignment drift")
        target_depth = _numeric(glorys, "target_depth_m")
        if not np.allclose(
            target_depth[indexed], depth[indexed], rtol=0.0, atol=1.0e-6
        ):
            raise CompleteCovariateError("GLORYS target-depth alignment drift")


def _validate_bgc_alignment(samples: pd.DataFrame, bgc: pd.DataFrame) -> None:
    required = {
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
    }
    for variable in ("o2", "no3", "po4", "si"):
        required.update(
            {f"copernicus_{variable}_mmol_m3", f"{variable}_lookup_status"}
        )
    _require_columns(bgc, required, "Copernicus BGC point artifact")
    _assert_same_sample_order(samples, bgc, "Copernicus BGC point artifact")
    datetimes = _parse_datetimes(samples["datetime_utc"])
    latitude = _numeric(samples, "latitude")
    longitude = _numeric(samples, "longitude")
    depth = _numeric(samples, "depth_m")
    time_idx = _numeric(bgc, "bgc_time_idx")
    lat_idx = _numeric(bgc, "bgc_lat_idx")
    lon_idx = _numeric(bgc, "bgc_lon_idx")
    indexed = (time_idx >= 0.0) | (lat_idx >= 0.0) | (lon_idx >= 0.0)
    if not np.array_equal(time_idx >= 0.0, lat_idx >= 0.0) or not np.array_equal(
        time_idx >= 0.0, lon_idx >= 0.0
    ):
        raise CompleteCovariateError("BGC coordinate indices are partially missing")
    if not indexed.any():
        return
    expected_time = datetimes.dt.month.to_numpy(dtype=float) - 1.0
    expected_lat = nearest_regular_grid_indices(
        latitude, first=-80.0, step=0.25, count=681
    ).astype(float)
    expected_lon = nearest_regular_grid_indices(
        longitude, first=-180.0, step=0.25, count=1440, cyclic=True
    ).astype(float)
    for observed, expected, label in (
        (time_idx, expected_time, "time"),
        (lat_idx, expected_lat, "latitude"),
        (lon_idx, expected_lon, "longitude"),
    ):
        if not np.allclose(observed[indexed], expected[indexed], rtol=0.0, atol=0.0):
            raise CompleteCovariateError(f"BGC {label} alignment drift")
    actual_lat = _numeric(bgc, "bgc_latitude_deg")
    actual_lon = _numeric(bgc, "bgc_longitude_deg")
    if not np.allclose(
        actual_lat[indexed], -80.0 + 0.25 * lat_idx[indexed], atol=1.0e-6, rtol=0.0
    ) or not np.allclose(
        actual_lon[indexed], -180.0 + 0.25 * lon_idx[indexed], atol=1.0e-6, rtol=0.0
    ):
        raise CompleteCovariateError("BGC native horizontal coordinate drift")
    encoded_time = _numeric(bgc, "bgc_time_hours_since_1950")
    decoded = pd.Timestamp("1950-01-01") + pd.to_timedelta(encoded_time, unit="h")
    if not np.array_equal(decoded[indexed].year, datetimes[indexed].dt.year) or not np.array_equal(
        decoded[indexed].month, datetimes[indexed].dt.month
    ):
        raise CompleteCovariateError("BGC encoded calendar alignment drift")
    lower = _numeric(bgc, "bgc_lower_depth_m")
    upper = _numeric(bgc, "bgc_upper_depth_m")
    weight = _numeric(bgc, "bgc_upper_depth_weight")
    effective = (1.0 - weight) * lower + weight * upper
    shallow = (weight == 0.0) & (lower == upper) & (depth <= lower)
    aligned = np.isclose(effective, depth, atol=1.0e-5, rtol=0.0) | shallow
    if not aligned[indexed].all():
        raise CompleteCovariateError("BGC target-depth alignment drift")


def align_complete_physical_covariates(
    samples: pd.DataFrame,
    glorys: pd.DataFrame,
    bgc: pd.DataFrame,
    woa: pd.DataFrame,
) -> pd.DataFrame:
    """Materialize aligned physical features with per-variable WOA fallback."""

    sample_required = {"sample_id", "datetime_utc", "latitude", "longitude", "depth_m"}
    _require_columns(samples, sample_required, "r11 samples")
    if samples["sample_id"].astype(str).duplicated().any():
        raise CompleteCovariateError("r11 sample IDs are not unique")
    _assert_same_sample_order(samples, woa, "WOA23 point artifact")
    _require_columns(woa, set(PHYSICAL_FEATURES.values()), "WOA23 point artifact")
    _validate_glorys_alignment(samples, glorys)
    _validate_bgc_alignment(samples, bgc)

    latitude = _numeric(samples, "latitude")
    longitude = _numeric(samples, "longitude")
    depth = _numeric(samples, "depth_m")
    thetao = _numeric(glorys, "copernicus_thetao")
    salinity = _numeric(glorys, "copernicus_so")
    ts_valid = (
        glorys["status"].astype(str).to_numpy() == "glorys_native_point_valid"
    ) & np.isfinite(thetao) & np.isfinite(salinity)
    thetao_input = np.where(ts_valid, thetao, np.nan)
    salinity_input = np.where(ts_valid, salinity, np.nan)
    thermodynamics = derive_copernicus_thermodynamics(
        practical_salinity=salinity_input,
        potential_temperature_c=thetao_input,
        depth_m=depth,
        latitude=latitude,
        longitude=longitude,
    )
    density = thermodynamics["density_kg_m3"]
    saturation = thermodynamics["oxygen_solubility_umol_kg"]

    primary: dict[str, np.ndarray] = {
        "temperature": thetao_input,
        "salinity": salinity_input,
    }
    for feature, variable in BGC_FEATURES.items():
        native = _numeric(bgc, f"copernicus_{variable}_mmol_m3")
        status = bgc[f"{variable}_lookup_status"].astype(str).to_numpy()
        valid = (
            ts_valid
            & np.isfinite(density)
            & np.isfinite(native)
            & np.isin(status, list(BGC_VALID_STATUSES))
        )
        converted = np.full(len(samples), np.nan, dtype=np.float64)
        converted[valid] = native[valid] * 1000.0 / density[valid]
        primary[feature] = converted
    aou = np.full(len(samples), np.nan, dtype=np.float64)
    aou_valid = np.isfinite(primary["oxygen"]) & np.isfinite(saturation)
    aou[aou_valid] = saturation[aou_valid] - primary["oxygen"][aou_valid]
    primary["aou"] = aou

    out = pd.DataFrame({"sample_id": samples["sample_id"].astype(str).to_numpy()})
    source_labels: dict[str, str] = {
        "temperature": "copernicus_glorys_thetao",
        "salinity": "copernicus_glorys_so",
        "oxygen": "copernicus_bgc_o2_glorys_ts_density",
        "aou": "copernicus_teos10_glorys_ts_bgc_o2",
        "nitrate": "copernicus_bgc_no3_glorys_ts_density",
        "phosphate": "copernicus_bgc_po4_glorys_ts_density",
        "silicate": "copernicus_bgc_si_glorys_ts_density",
    }
    for feature, column in PHYSICAL_FEATURES.items():
        fallback = _numeric(woa, column)
        use_primary = np.isfinite(primary[feature])
        values = np.where(use_primary, primary[feature], fallback)
        out[column] = values.astype("float32")
        fallback_source_column = f"{feature}_source"
        fallback_source = (
            woa[fallback_source_column].astype(str).to_numpy()
            if fallback_source_column in woa
            else np.full(len(samples), "woa23", dtype=object)
        )
        out[f"{feature}_complete_source"] = np.where(
            use_primary, source_labels[feature], fallback_source
        )
    out["copernicus_ts_aligned_valid"] = ts_valid
    out["copernicus_aou_aligned_valid"] = aou_valid
    out["copernicus_density_kg_m3"] = density.astype("float32")
    all_primary = np.logical_and.reduce(
        [np.isfinite(primary[name]) for name in PHYSICAL_FEATURES]
    )
    any_bgc_primary = np.logical_or.reduce(
        [np.isfinite(primary[name]) for name in BGC_FEATURES]
    )
    status = np.full(
        len(samples), "woa23_fallback_no_aligned_copernicus_ts", dtype=object
    )
    status[ts_valid] = "copernicus_ts_with_variable_fallback"
    status[ts_valid & any_bgc_primary] = "copernicus_ts_partial_bgc"
    status[all_primary] = "copernicus_complete_physical"
    unresolved = np.logical_or.reduce(
        [~np.isfinite(_numeric(out, column)) for column in PHYSICAL_FEATURES.values()]
    )
    status[unresolved] = "unresolved_missing_physical_covariate"
    out["complete_physical_status"] = status
    return out


def summarize_complete_physical_covariates(frame: pd.DataFrame) -> dict[str, Any]:
    """Return a deterministic coverage summary for an aligned point artifact."""

    return {
        "rows": len(frame),
        "status_counts": dict(Counter(map(str, frame["complete_physical_status"]))),
        "finite_feature_counts": {
            column: int(pd.to_numeric(frame[column], errors="coerce").notna().sum())
            for column in PHYSICAL_FEATURES.values()
        },
        "source_counts": {
            feature: dict(Counter(map(str, frame[f"{feature}_complete_source"])))
            for feature in PHYSICAL_FEATURES
        },
    }


__all__ = [
    "BGC_FEATURES",
    "BGC_VALID_STATUSES",
    "PHYSICAL_FEATURES",
    "align_complete_physical_covariates",
    "summarize_complete_physical_covariates",
]
