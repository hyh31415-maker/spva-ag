"""Frozen utilities for the r11 complete-covariate successor."""

from __future__ import annotations

import copy
import hashlib
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml


class CompleteCovariateError(ValueError):
    """Raised when a complete-covariate authority or transform is invalid."""


@dataclass(frozen=True)
class VerticalLookup:
    """Native-level brackets for pointwise vertical interpolation."""

    lower_index: np.ndarray
    upper_index: np.ndarray
    upper_weight: np.ndarray
    status: np.ndarray


def sha256_path(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise CompleteCovariateError(f"missing {label}: {path.name}")
    if sha256_path(path) != expected:
        raise CompleteCovariateError(f"{label} SHA-256 mismatch")


def _deep_merge_config(
    parent: Mapping[str, Any], overlay: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge a hash-bound policy overlay without mutating its parent."""

    merged = copy.deepcopy(dict(parent))
    for key, value in overlay.items():
        if key in {"extends", "parent_config_sha256"}:
            continue
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge_config(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_config_payload(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise CompleteCovariateError("complete-covariate config must be an object")
    extends = raw.get("extends")
    if extends is None:
        return raw
    if not isinstance(extends, str) or Path(extends).name != extends:
        raise CompleteCovariateError("complete-covariate parent path must be a filename")
    expected = str(raw.get("parent_config_sha256", ""))
    if len(expected) != 64 or any(
        character not in "0123456789abcdef" for character in expected
    ):
        raise CompleteCovariateError("complete-covariate parent hash is invalid")
    parent_path = path.parent / extends
    require_sha256(parent_path, expected, "complete-covariate parent config")
    parent = yaml.safe_load(parent_path.read_text(encoding="utf-8")) or {}
    if not isinstance(parent, dict) or parent.get("extends") is not None:
        raise CompleteCovariateError(
            "complete-covariate config inheritance must be one level"
        )
    return _deep_merge_config(parent, raw)


def load_complete_covariate_config(path: Path) -> dict[str, Any]:
    payload = _load_config_payload(path)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise CompleteCovariateError("unsupported complete-covariate schema")
    preparation_id = payload.get("preparation_id")
    if preparation_id not in {
        "v2_complete_covariate_r11_20260716_r1",
        "v2_complete_covariate_r11_20260716_r2",
        "v2_complete_covariate_r11_20260716_r3",
        "v2_complete_covariate_r11_20260716_r4",
        "v2_complete_covariate_r11_20260716_r5",
        "v2_complete_covariate_r11_20260720_r6",
    }:
        raise CompleteCovariateError("unexpected complete-covariate preparation ID")

    execution = payload.get("execution") or {}
    required_false = (
        "target_values_may_be_read",
        "formal_test_values_may_be_read",
        "e16_allowed",
        "e23_allowed",
        "training_allowed",
    )
    if any(execution.get(name) is not False for name in required_false):
        raise CompleteCovariateError("forbidden read, evaluation, or training switch")
    if execution.get("no_overwrite") is not True:
        raise CompleteCovariateError("complete-covariate output must be no-overwrite")
    if int(execution.get("concurrency", -1)) != 1:
        raise CompleteCovariateError("frozen complete-covariate concurrency must be one")

    time_policy = payload.get("time_policy") or {}
    satellite = payload.get("satellite") or {}
    if time_policy.get("last_permitted_calendar_month") != "2025-12":
        raise CompleteCovariateError("Copernicus cutoff must remain 2025-12")
    if satellite.get("last_permitted_calendar_month") != "2025-12":
        raise CompleteCovariateError("satellite cutoff must remain 2025-12")

    lookup = payload.get("lookup") or {}
    if lookup.get("horizontal") != "nearest_native_cell":
        raise CompleteCovariateError("horizontal lookup must remain nearest-native")
    if lookup.get("vertical") != "linear_between_native_levels":
        raise CompleteCovariateError("vertical lookup must remain linear")
    if lookup.get("deep_rule") != "no_extrapolation":
        raise CompleteCovariateError("deep extrapolation is forbidden")

    transition = (payload.get("woa23") or {}).get(
        "monthly_annual_transition", {}
    )
    if transition.get("method") != "cubic_smoothstep":
        raise CompleteCovariateError("WOA transition must remain cubic smoothstep")
    start = float(transition.get("start_depth_m", np.nan))
    end = float(transition.get("end_depth_m", np.nan))
    if (start, end) != (1200.0, 1500.0):
        raise CompleteCovariateError("WOA transition depths must remain 1200-1500 m")

    aou = (payload.get("copernicus") or {}).get(
        "apparent_oxygen_utilization", {}
    )
    if aou.get("seawater_library") != "gsw_teos10":
        raise CompleteCovariateError("AOU must use the frozen TEOS-10 implementation")
    if aou.get("never_mix_copernicus_oxygen_with_woa_temperature_salinity") is not True:
        raise CompleteCovariateError("mixed-source AOU is forbidden")

    forbidden = set(map(str, satellite.get("forbidden_sources", [])))
    required_forbidden = {
        "modis_aqua_l3m_iop_adg443_uvae_2022",
        "modis_aqua_l3m_daily_rrs443_uvae_subset_2022",
        "modis_aqua_l3m_daily_rrs555_uvae_subset_2022",
    }
    if forbidden != required_forbidden:
        raise CompleteCovariateError("satellite forbidden-source boundary changed")
    if satellite.get("target_independent_selection") is not True:
        raise CompleteCovariateError("satellite selection must be target-independent")

    if preparation_id in {
        "v2_complete_covariate_r11_20260716_r2",
        "v2_complete_covariate_r11_20260716_r3",
        "v2_complete_covariate_r11_20260716_r4",
        "v2_complete_covariate_r11_20260716_r5",
        "v2_complete_covariate_r11_20260720_r6",
    }:
        expected_viirs = {
            "viirs_noaa20": [411, 445, 489, 556, 667],
            "viirs_noaa21": [411, 445, 489, 556, 667],
            "viirs_snpp": [410, 443, 486, 551, 671],
        }
        sensor_wavelengths = satellite.get("sensor_rrs_wavelengths_nm") or {}
        if any(sensor_wavelengths.get(name) != values for name, values in expected_viirs.items()):
            raise CompleteCovariateError("VIIRS wavelengths differ from audited source files")
        required_bundle = satellite.get("required_raw_bundle") or []
        if "par_surface" in required_bundle:
            raise CompleteCovariateError("PAR must not gate the r2 multisensor optical bundle")
        if satellite.get("independent_raw_scalars") != ["par_surface"]:
            raise CompleteCovariateError("r2 PAR must be an independent raw scalar")
        if satellite.get("complete_optical_bundle_excludes_independent_par_scalar") is not True:
            raise CompleteCovariateError("r2 optical/PAR selection boundary is not explicit")
        par = satellite.get("par") or {}
        if par.get("selection_independent_from_optical_bundle") is not True:
            raise CompleteCovariateError("PAR selection must be independent from optics")
        if par.get("exact_month_source_order") != ["modis_aqua", "seawifs"]:
            raise CompleteCovariateError("unexpected r2 PAR source order")
        if par.get("optical_sensor_selection_may_be_rejected_due_to_missing_par") is not False:
            raise CompleteCovariateError("missing PAR must not reject a valid optical sensor")

    bottom_policy = (payload.get("bathymetry") or {}).get(
        "below_bottom_policy", {}
    )
    if bottom_policy.get("silent_clip") != "forbidden":
        raise CompleteCovariateError("silent below-bottom clipping is forbidden")
    if int(bottom_policy.get("unresolved_accepted_records_allowed", -1)) != 0:
        raise CompleteCovariateError("accepted below-bottom contradictions must be zero")
    if preparation_id in {
        "v2_complete_covariate_r11_20260716_r2",
        "v2_complete_covariate_r11_20260716_r3",
        "v2_complete_covariate_r11_20260716_r4",
        "v2_complete_covariate_r11_20260716_r5",
        "v2_complete_covariate_r11_20260720_r6",
    }:
        bathymetry = payload.get("bathymetry") or {}
        resolution = bathymetry.get("model_bottom_depth") or {}
        if bathymetry.get("independent_cross_check_role") != (
            "diagnostic_only_never_automatic_fallback"
        ):
            raise CompleteCovariateError("ETOPO must remain a diagnostic-only cross-check")
        if resolution.get("etopo_fallback_allowed") is not False:
            raise CompleteCovariateError("ETOPO may not silently become an r2 fallback")
        if resolution.get("unresolved_numeric_value") != "explicit_nan":
            raise CompleteCovariateError("unresolved r2 bottom depth must remain NaN")
        if resolution.get("availability_mask_required") is not True:
            raise CompleteCovariateError("r2 bottom-depth availability mask is required")
        if resolution.get("sample_depth_lower_bound_clipping_allowed") is not False:
            raise CompleteCovariateError("sample-depth lower-bound clipping is forbidden")
        if int(resolution.get("expected_available_rows", -1)) != 333_008:
            raise CompleteCovariateError("r2 resolved bottom-depth count drift")
        if int(resolution.get("expected_explicit_missing_rows", -1)) != 13_307:
            raise CompleteCovariateError("r2 explicit-missing bottom-depth count drift")
        if bottom_policy.get("explicit_missing_with_reason_and_availability_mask") != "required":
            raise CompleteCovariateError("r2 explicit bottom-depth missingness is not frozen")
        if int(bottom_policy.get("contradictory_numeric_bottom_values_allowed", -1)) != 0:
            raise CompleteCovariateError("contradictory numeric bottom values are forbidden")
    if preparation_id in {
        "v2_complete_covariate_r11_20260716_r3",
        "v2_complete_covariate_r11_20260716_r4",
        "v2_complete_covariate_r11_20260716_r5",
        "v2_complete_covariate_r11_20260720_r6",
    }:
        harmonization = satellite.get("cross_sensor_harmonization") or {}
        expected_primitives = {
            "log_chlorophyll_surface",
            "log_rrs_412_surface",
            "log_rrs_443_surface",
            "log_rrs_488_surface",
            "log_rrs_531_surface",
            "log_rrs_547_surface",
            "log_rrs_555_surface",
            "log_rrs_667_surface",
            "log_kd490_surface",
        }
        if set(map(str, harmonization.get("calibration_primitives", []))) != (
            expected_primitives
        ):
            raise CompleteCovariateError("satellite calibration primitive set drift")
        if harmonization.get("coefficient_scope") != (
            "one_affine_map_per_sensor_and_primitive_across_all_overlap_months"
        ):
            raise CompleteCovariateError(
                "satellite calibration coefficient scope drift"
            )
        if harmonization.get("dependent_feature_policy") != (
            "rederive_from_aligned_primitives_never_align_independently"
        ):
            raise CompleteCovariateError(
                "dependent optical features must be rederived"
            )
        par = satellite.get("par") or {}
        if par.get("alignment_space") != "log1p_then_inverse_for_raw_par":
            raise CompleteCovariateError("PAR alignment space drift")
        smooth = (payload.get("bathymetry") or {}).get(
            "smooth_bottom_depth"
        ) or {}
        if smooth.get("window_semantics") != "great_circle_radius_degrees":
            raise CompleteCovariateError("static smooth-window geometry drift")
        if list(map(float, smooth.get("windows_degrees", []))) != [5.0, 10.0]:
            raise CompleteCovariateError("static smooth radii drift")
        coast = (payload.get("bathymetry") or {}).get("distance_to_coast") or {}
        if coast.get("distance_metric") != "great_circle_cell_centre":
            raise CompleteCovariateError("coast-distance metric drift")
        if float(coast.get("earth_radius_km", -1.0)) != 6371.0088:
            raise CompleteCovariateError("coast-distance Earth radius drift")
    if preparation_id in {
        "v2_complete_covariate_r11_20260716_r4",
        "v2_complete_covariate_r11_20260716_r5",
        "v2_complete_covariate_r11_20260720_r6",
    }:
        bathymetry = payload.get("bathymetry") or {}
        source_grid = bathymetry.get("source_grid") or {}
        if source_grid.get("elevation_ocean_rule") != "elevation_m_lt_0":
            raise CompleteCovariateError("GEBCO ocean-cell rule drift")
        if list(map(int, source_grid.get("expected_native_shape", []))) != [
            43200,
            86400,
        ]:
            raise CompleteCovariateError("GEBCO native shape drift")
        streaming = bathymetry.get("streaming") or {}
        if (
            int(streaming.get("native_latitude_rows_per_block", -1)) != 240
            or int(streaming.get("sample_query_chunk_rows", -1)) != 4096
            or int(streaming.get("concurrency", -1)) != 1
            or streaming.get("accumulation_dtype") != "float64"
            or streaming.get("artifact_numeric_dtype") != "float32"
        ):
            raise CompleteCovariateError("static streaming/precision contract drift")
        bottom = bathymetry.get("model_bottom_depth") or {}
        if bottom.get("resolution_mapping") != {
            "baseline_gebco_ok": "gebco_bottom_depth_m",
            "resolved_by_observational_inland_candidate": "inland_bottom_depth_m",
            "inland_candidate_depth_insufficient": "explicit_nan",
            "unresolved": "explicit_nan",
        }:
            raise CompleteCovariateError("model-bottom resolution mapping drift")
        smooth = bathymetry.get("smooth_bottom_depth") or {}
        if (
            smooth.get("sample_window_centre") != "exact_sample_coordinate"
            or smooth.get("window_reduction")
            != "combine_native_ocean_weighted_sums_and_weights"
            or smooth.get("inclusion_rule")
            != "base_cell_centre_great_circle_distance_lte_radius"
            or list(map(int, smooth.get("base_grid_shape", []))) != [180, 360]
        ):
            raise CompleteCovariateError("static smooth execution semantics drift")
        if preparation_id == "v2_complete_covariate_r11_20260720_r6":
            numerical = smooth.get("numerical_reduction") or {}
            plausibility = smooth.get("physical_plausibility") or {}
            if numerical != {
                "depth_operand_dtype": "int32",
                "ocean_support_operand_dtype": "float64_explicit_before_einsum",
                "accumulation_dtype": "float64",
            }:
                raise CompleteCovariateError("r6 static numerical reduction drift")
            if plausibility != {
                "maximum_ocean_depth_m": 12000.0,
                "maximum_native_ocean_weight_per_base_cell": 57600.0,
                "sum_weight_support_identity_required": True,
                "runtime_versions_recorded": True,
            }:
                raise CompleteCovariateError("r6 static physical gate drift")
        coast_mask = bathymetry.get("derived_coast_mask") or {}
        if (
            list(map(int, coast_mask.get("output_grid_shape", [])))
            != [10800, 21600]
            or coast_mask.get("pure_cell_boundary_rule")
            != "eight_connected_neighbor_of_opposite_pure_surface_class"
            or coast_mask.get("latitude_boundary") != "no_polar_wrap"
        ):
            raise CompleteCovariateError("derived coast-mask semantics drift")
        coast = bathymetry.get("distance_to_coast") or {}
        if (
            coast.get("sample_query_coordinate") != "exact_sample_coordinate"
            or coast.get("invalid_coordinate_value") != "explicit_nan"
            or float(coast.get("model_clip_km", -1.0)) != 3000.0
        ):
            raise CompleteCovariateError("coast-distance query semantics drift")
        features = bathymetry.get("model_features") or {}
        if set(features) != {
            "log1p_bottom_depth",
            "bottom_depth_smooth_5deg",
            "bottom_depth_smooth_10deg",
            "log1p_distance_to_coast_clipped",
            "coastalness_25km",
            "coastalness_100km",
            "coastalness_300km",
            "shelfness_continuous",
        }:
            raise CompleteCovariateError("static model-feature set drift")
    if preparation_id == "v2_complete_covariate_r11_20260716_r5":
        network = payload.get("network") or {}
        expected_network = {
            "policy": "direct_first_proxy_fallback_recorded",
            "internet_required_for_current_materialization": False,
            "direct_attempt_clears_all_proxy_environment_variables": True,
            "proxy_fallback_requires_recorded_direct_failure": True,
            "proxy_fallback_requires_runtime_url": True,
            "proxy_endpoint_must_not_be_persisted": True,
            "proxy_credentials_forbidden": True,
            "selected_route_must_be_recorded_without_endpoint": True,
        }
        if network != expected_network:
            raise CompleteCovariateError("r5 network route-audit policy drift")
        expected_source_ids = {
            "modis_aqua_l3m_chl_2022",
            "modis_aqua_l3m_kd_2022",
            "modis_aqua_l3m_par_2022",
            "modis_aqua_l3m_rrs_2022",
            "pace_oci_l3m_chl_3_1",
            "pace_oci_l3m_kd_3_1",
            "pace_oci_l3m_rrs_3_1",
            "seawifs_l3m_chl_2022",
            "seawifs_l3m_kd_2022",
            "seawifs_l3m_par_2022",
            "seawifs_l3m_rrs_2022",
            "viirs_noaa20_l3m_chl_2022",
            "viirs_noaa20_l3m_kd_2022",
            "viirs_noaa20_l3m_rrs_2022",
            "viirs_noaa21_l3m_chl_2025_0",
            "viirs_noaa21_l3m_kd_2025_0",
            "viirs_noaa21_l3m_rrs_2025_0",
            "viirs_snpp_l3m_chl_2022",
            "viirs_snpp_l3m_kd_2022",
            "viirs_snpp_l3m_rrs_2022",
        }
        if set(map(str, satellite.get("authorized_source_ids", []))) != (
            expected_source_ids
        ):
            raise CompleteCovariateError("r5 authorized satellite source set drift")
        parent_contract = satellite.get("eligible_parent_contract") or {}
        if (
            int(parent_contract.get("expected_source_records", -1)) != 20
            or int(parent_contract.get("expected_files_through_cutoff", -1))
            != 7_225
            or int(parent_contract.get("expected_bytes_through_cutoff", -1))
            != 228_377_334_253
            or parent_contract.get("rehash_each_parent_before_use") is not True
            or parent_contract.get("exclude_files_after_2025_12") is not True
        ):
            raise CompleteCovariateError(
                "r5 eligible satellite parent contract drift"
            )
        per_source = parent_contract.get("per_source") or {}
        if set(map(str, per_source)) != expected_source_ids:
            raise CompleteCovariateError("r5 per-source satellite accounting drift")
        if sum(int(item.get("files", -1)) for item in per_source.values()) != 7_225:
            raise CompleteCovariateError("r5 per-source satellite file total drift")
        if (
            sum(int(item.get("bytes", -1)) for item in per_source.values())
            != 228_377_334_253
        ):
            raise CompleteCovariateError("r5 per-source satellite byte total drift")
        provider_decode = satellite.get("provider_decode") or {}
        if (
            provider_decode.get("preserve_native_grids_and_cells") is not True
            or provider_decode.get(
                "mask_encoded_fill_and_declared_range_before_decode"
            )
            is not True
            or provider_decode.get("spectral_extrapolation") != "forbidden"
            or provider_decode.get("positive_log_input_rule")
            != "decoded_value_gt_0"
            or float(provider_decode.get("positive_log_epsilon", -1.0)) != 1.0e-8
        ):
            raise CompleteCovariateError(
                "r5 provider decode/precision contract drift"
            )
        harmonization = satellite.get("cross_sensor_harmonization") or {}
        if harmonization.get("numpy_percentile_method") != "linear" or (
            harmonization.get("overlap_month_counts")
            != {
                "seawifs": 99,
                "viirs_snpp": 167,
                "viirs_noaa20": 96,
                "viirs_noaa21": 33,
                "pace_oci": 21,
            }
        ):
            raise CompleteCovariateError(
                "r5 satellite overlap/percentile contract drift"
            )
        sample_contract = satellite.get("r11_sample_contract") or {}
        if (
            int(sample_contract.get("expected_rows", -1)) != 346_315
            or int(sample_contract.get("expected_valid_coordinates", -1))
            != 346_208
            or int(sample_contract.get("expected_invalid_coordinates", -1)) != 107
            or int(sample_contract.get("expected_samples_after_source_cutoff", -1))
            != 6
            or sample_contract.get("source_months_after_cutoff_may_be_read")
            is not False
        ):
            raise CompleteCovariateError("r5 r11 satellite sample contract drift")
        satellite_execution = satellite.get("execution") or {}
        if (
            int(satellite_execution.get("concurrency", -1)) != 1
            or satellite_execution.get("artifact_science_dtype") != "float32"
            or satellite_execution.get("calibration_accumulation_dtype")
            != "float64"
            or satellite_execution.get("partial_output_must_not_be_promoted")
            is not True
            or satellite_execution.get("no_overwrite") is not True
        ):
            raise CompleteCovariateError("r5 satellite execution contract drift")
    return payload


def nearest_regular_grid_indices(
    values: Sequence[float] | np.ndarray,
    *,
    first: float,
    step: float,
    count: int,
    cyclic: bool = False,
) -> np.ndarray:
    """Return nearest native-cell indices, with -1 for unsupported values."""

    if not np.isfinite(first) or not np.isfinite(step) or step <= 0 or count <= 0:
        raise CompleteCovariateError("invalid regular-grid definition")
    query = np.asarray(values, dtype=np.float64)
    out = np.full(query.shape, -1, dtype=np.int64)
    finite = np.isfinite(query)
    if cyclic:
        period = step * count
        normalized = ((query[finite] - first) % period) + first
        indices = np.floor((normalized - first) / step + 0.5).astype(np.int64)
        out[finite] = indices % count
        return out

    last = first + step * (count - 1)
    supported = finite & (query >= first - step / 2.0) & (query <= last + step / 2.0)
    indices = np.floor((query[supported] - first) / step + 0.5).astype(np.int64)
    out[supported] = np.clip(indices, 0, count - 1)
    return out


def vertical_brackets(
    native_depths_m: Sequence[float] | np.ndarray,
    query_depths_m: Sequence[float] | np.ndarray,
) -> VerticalLookup:
    """Bracket depths with shallow clamp and fail-closed deep support."""

    native = np.asarray(native_depths_m, dtype=np.float64)
    if native.ndim != 1 or len(native) == 0:
        raise CompleteCovariateError("native depth coordinate must be nonempty 1D")
    if not np.isfinite(native).all() or np.any(np.diff(native) <= 0):
        raise CompleteCovariateError("native depths must be finite and increasing")

    query = np.asarray(query_depths_m, dtype=np.float64)
    lower = np.full(query.shape, -1, dtype=np.int64)
    upper = np.full(query.shape, -1, dtype=np.int64)
    weight = np.full(query.shape, np.nan, dtype=np.float64)
    status = np.full(query.shape, "invalid_depth", dtype=object)

    valid = np.isfinite(query) & (query >= 0.0)
    shallow = valid & (query <= native[0])
    lower[shallow] = 0
    upper[shallow] = 0
    weight[shallow] = 0.0
    status[shallow] = np.where(
        query[shallow] < native[0], "shallow_clamped", "native_level_exact"
    )

    deepest = valid & (query == native[-1])
    lower[deepest] = len(native) - 1
    upper[deepest] = len(native) - 1
    weight[deepest] = 0.0
    status[deepest] = "native_level_exact"

    interior = valid & (query > native[0]) & (query < native[-1])
    upper_i = np.searchsorted(native, query[interior], side="right")
    lower_i = upper_i - 1
    denominator = native[upper_i] - native[lower_i]
    upper_weight = (query[interior] - native[lower_i]) / denominator
    exact = upper_weight == 0.0
    upper_i[exact] = lower_i[exact]
    lower[interior] = lower_i
    upper[interior] = upper_i
    weight[interior] = upper_weight
    status[interior] = np.where(
        exact, "native_level_exact", "vertical_linear"
    )
    status[valid & (query > native[-1])] = "unavailable_below_native_support"
    return VerticalLookup(lower, upper, weight, status)


def cubic_smoothstep_weight(
    depth_m: Sequence[float] | np.ndarray,
    *,
    start_depth_m: float,
    end_depth_m: float,
) -> np.ndarray:
    if not 0.0 <= start_depth_m < end_depth_m:
        raise CompleteCovariateError("invalid smoothstep depth interval")
    depth = np.asarray(depth_m, dtype=np.float64)
    out = np.full(depth.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(depth) & (depth >= 0.0)
    fraction = np.clip(
        (depth[finite] - start_depth_m) / (end_depth_m - start_depth_m),
        0.0,
        1.0,
    )
    out[finite] = fraction * fraction * (3.0 - 2.0 * fraction)
    return out


def blend_woa_monthly_annual(
    monthly: Sequence[float] | np.ndarray,
    annual: Sequence[float] | np.ndarray,
    depth_m: Sequence[float] | np.ndarray,
    *,
    start_depth_m: float = 1200.0,
    end_depth_m: float = 1500.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend monthly T/S to annual fields without extending monthly support."""

    monthly_values = np.asarray(monthly, dtype=np.float64)
    annual_values = np.asarray(annual, dtype=np.float64)
    depth = np.asarray(depth_m, dtype=np.float64)
    if monthly_values.shape != annual_values.shape or depth.shape != monthly_values.shape:
        raise CompleteCovariateError("WOA blend inputs are misaligned")
    weight = cubic_smoothstep_weight(
        depth,
        start_depth_m=start_depth_m,
        end_depth_m=end_depth_m,
    )
    out = np.full(depth.shape, np.nan, dtype=np.float64)
    source = np.full(depth.shape, "missing", dtype=object)
    monthly_ok = np.isfinite(monthly_values)
    annual_ok = np.isfinite(annual_values)

    monthly_zone = np.isfinite(weight) & (weight == 0.0)
    use_monthly = monthly_zone & monthly_ok
    out[use_monthly] = monthly_values[use_monthly]
    source[use_monthly] = "woa_monthly"
    monthly_fallback = monthly_zone & ~monthly_ok & annual_ok
    out[monthly_fallback] = annual_values[monthly_fallback]
    source[monthly_fallback] = "woa_annual_missing_monthly_fallback"

    transition = np.isfinite(weight) & (weight > 0.0) & (weight < 1.0)
    blendable = transition & monthly_ok & annual_ok
    out[blendable] = (
        (1.0 - weight[blendable]) * monthly_values[blendable]
        + weight[blendable] * annual_values[blendable]
    )
    source[blendable] = "woa_monthly_annual_smoothstep"
    transition_fallback = transition & ~monthly_ok & annual_ok
    out[transition_fallback] = annual_values[transition_fallback]
    source[transition_fallback] = "woa_annual_missing_monthly_fallback"

    annual_zone = np.isfinite(weight) & (weight == 1.0) & annual_ok
    out[annual_zone] = annual_values[annual_zone]
    source[annual_zone] = "woa_annual"
    return out, source


def interpolate_spectrum_within_hull(
    source_wavelengths_nm: Sequence[float] | np.ndarray,
    source_values: np.ndarray,
    target_wavelengths_nm: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Linearly harmonize bands without extrapolating or filling missing brackets."""

    source_wavelengths = np.asarray(source_wavelengths_nm, dtype=np.float64)
    target_wavelengths = np.asarray(target_wavelengths_nm, dtype=np.float64)
    values = np.asarray(source_values, dtype=np.float64)
    if source_wavelengths.ndim != 1 or target_wavelengths.ndim != 1:
        raise CompleteCovariateError("spectral coordinates must be one-dimensional")
    if values.shape[-1] != len(source_wavelengths):
        raise CompleteCovariateError("spectral value axis disagrees with wavelengths")
    if np.any(np.diff(source_wavelengths) <= 0):
        raise CompleteCovariateError("source wavelengths must be unique and increasing")
    if np.any(target_wavelengths < source_wavelengths[0]) or np.any(
        target_wavelengths > source_wavelengths[-1]
    ):
        raise CompleteCovariateError("spectral extrapolation is forbidden")

    flat = values.reshape(-1, values.shape[-1])
    result = np.full((len(flat), len(target_wavelengths)), np.nan, dtype=np.float64)
    for column, wavelength in enumerate(target_wavelengths):
        right = int(np.searchsorted(source_wavelengths, wavelength, side="left"))
        if right < len(source_wavelengths) and source_wavelengths[right] == wavelength:
            result[:, column] = flat[:, right]
            continue
        left = right - 1
        valid = np.isfinite(flat[:, left]) & np.isfinite(flat[:, right])
        fraction = (wavelength - source_wavelengths[left]) / (
            source_wavelengths[right] - source_wavelengths[left]
        )
        result[valid, column] = (
            (1.0 - fraction) * flat[valid, left] + fraction * flat[valid, right]
        )
    return result.reshape(*values.shape[:-1], len(target_wavelengths))


def engineer_optical_features(
    raw: Mapping[str, Sequence[float] | np.ndarray],
    *,
    epsilon: float = 1.0e-8,
) -> dict[str, np.ndarray]:
    """Apply the frozen train/serve optical feature transform to point arrays."""

    if epsilon <= 0.0:
        raise CompleteCovariateError("optical log epsilon must be positive")
    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in raw.items()}
    shapes = {values.shape for values in arrays.values()}
    if len(shapes) != 1:
        raise CompleteCovariateError("raw optical arrays are misaligned")

    def safe_log(values: np.ndarray) -> np.ndarray:
        out = np.full(values.shape, np.nan, dtype=np.float64)
        valid = np.isfinite(values) & (values > 0.0)
        out[valid] = np.log(values[valid] + epsilon)
        return out

    features: dict[str, np.ndarray] = {}
    if "chlorophyll_surface" in arrays:
        features["log_chlorophyll_surface"] = safe_log(
            arrays["chlorophyll_surface"]
        )
    for band in (412, 443, 488, 531, 547, 555, 667):
        name = f"rrs_{band}_surface"
        if name in arrays:
            features[f"log_rrs_{band}_surface"] = safe_log(arrays[name])
    for left_band, right_band in (
        (412, 443),
        (443, 488),
        (488, 555),
        (412, 555),
        (443, 555),
        (667, 555),
    ):
        left = f"log_rrs_{left_band}_surface"
        right = f"log_rrs_{right_band}_surface"
        if left in features and right in features:
            features[f"log_rrs_{left_band}_{right_band}"] = (
                features[left] - features[right]
            )
    for left_band, right_band in ((412, 488), (488, 555), (555, 667)):
        left = f"log_rrs_{left_band}_surface"
        right = f"log_rrs_{right_band}_surface"
        if left in features and right in features:
            features[f"rrs_slope_{left_band}_{right_band}"] = -(
                features[right] - features[left]
            ) / float(right_band - left_band)

    blue_names = [f"rrs_{band}_surface" for band in (412, 443, 488)]
    green_names = [f"rrs_{band}_surface" for band in (531, 547, 555)]
    if all(name in arrays for name in blue_names):
        features["blue_rrs_mean"] = np.mean(
            np.stack([arrays[name] for name in blue_names]), axis=0
        )
    if all(name in arrays for name in green_names):
        features["green_rrs_mean"] = np.mean(
            np.stack([arrays[name] for name in green_names]), axis=0
        )
    if "rrs_667_surface" in arrays:
        features["red_rrs_667"] = arrays["rrs_667_surface"]
    if "blue_rrs_mean" in features and "green_rrs_mean" in features:
        features["optical_blue_green_index"] = safe_log(
            features["blue_rrs_mean"]
        ) - safe_log(features["green_rrs_mean"])
    if "red_rrs_667" in features and "green_rrs_mean" in features:
        features["optical_red_green_index"] = safe_log(
            features["red_rrs_667"]
        ) - safe_log(features["green_rrs_mean"])
    if "kd490_surface" in arrays:
        features["log_kd490_surface"] = safe_log(arrays["kd490_surface"])
    if "par_surface" in arrays:
        par = arrays["par_surface"]
        logged = np.full(par.shape, np.nan, dtype=np.float64)
        valid = np.isfinite(par) & (par >= 0.0)
        logged[valid] = np.log1p(par[valid])
        features["log1p_par_surface"] = logged
    return features


def resolve_static_bottom_depth(
    *,
    sample_depth_m: Sequence[float] | np.ndarray,
    gebco_bottom_depth_m: Sequence[float] | np.ndarray,
    gebco_depth_support: Sequence[str] | np.ndarray,
    inland_bottom_depth_m: Sequence[float] | np.ndarray,
    inland_depth_support: Sequence[str] | np.ndarray,
    diagnostic_resolution: Sequence[str] | np.ndarray,
    tolerance_m: float = 1.0,
) -> dict[str, np.ndarray]:
    """Resolve r2 model bottom depth without clipping or ETOPO substitution."""

    if not np.isfinite(tolerance_m) or tolerance_m < 0.0:
        raise CompleteCovariateError("bottom-depth tolerance must be finite and nonnegative")
    depth = np.asarray(sample_depth_m, dtype=np.float64)
    gebco = np.asarray(gebco_bottom_depth_m, dtype=np.float64)
    inland = np.asarray(inland_bottom_depth_m, dtype=np.float64)
    gebco_support = np.asarray(gebco_depth_support, dtype=object)
    inland_support = np.asarray(inland_depth_support, dtype=object)
    resolution = np.asarray(diagnostic_resolution, dtype=object)
    if len({array.shape for array in (depth, gebco, inland, gebco_support, inland_support, resolution)}) != 1:
        raise CompleteCovariateError("static bottom-depth inputs are misaligned")

    accepted_support = np.array(["supported", "bottom_available_depth_invalid"], dtype=object)
    gebco_ok = np.isfinite(gebco) & np.isin(gebco_support, accepted_support)
    inland_ok = ~gebco_ok & np.isfinite(inland) & np.isin(inland_support, accepted_support)

    bottom = np.full(depth.shape, np.nan, dtype=np.float64)
    available = np.zeros(depth.shape, dtype=bool)
    source = np.full(depth.shape, "explicit_missing", dtype=object)
    reason = np.char.add("explicit_missing_", resolution.astype(str)).astype(object)

    bottom[gebco_ok] = gebco[gebco_ok]
    available[gebco_ok] = True
    source[gebco_ok] = "gebco_2024"
    reason[gebco_ok] = np.where(
        gebco_support[gebco_ok] == "supported",
        "gebco_depth_supported",
        "gebco_bottom_available_sample_depth_invalid",
    )

    bottom[inland_ok] = inland[inland_ok]
    available[inland_ok] = True
    source[inland_ok] = "observational_inland_bathymetry"
    reason[inland_ok] = np.where(
        inland_support[inland_ok] == "supported",
        "observational_inland_depth_supported",
        "observational_inland_bottom_available_sample_depth_invalid",
    )

    valid_depth = np.isfinite(depth) & (depth >= 0.0)
    contradiction = available & valid_depth & (depth > bottom + tolerance_m)
    if contradiction.any():
        raise CompleteCovariateError("resolved bottom depth contradicts sample depth")
    if np.isfinite(bottom[~available]).any():
        raise CompleteCovariateError("unavailable bottom depth must remain NaN")
    return {
        "bottom_depth_m": bottom,
        "bottom_depth_available": available,
        "bottom_depth_source": source,
        "bottom_depth_reason": reason,
    }


def derive_copernicus_thermodynamics(
    *,
    practical_salinity: Sequence[float] | np.ndarray,
    potential_temperature_c: Sequence[float] | np.ndarray,
    depth_m: Sequence[float] | np.ndarray,
    latitude: Sequence[float] | np.ndarray,
    longitude: Sequence[float] | np.ndarray,
) -> dict[str, np.ndarray]:
    """Derive density and oxygen solubility from aligned GLORYS T/S."""

    inputs = {
        "practical_salinity": np.asarray(practical_salinity, dtype=np.float64),
        "potential_temperature_c": np.asarray(
            potential_temperature_c, dtype=np.float64
        ),
        "depth_m": np.asarray(depth_m, dtype=np.float64),
        "latitude": np.asarray(latitude, dtype=np.float64),
        "longitude": np.asarray(longitude, dtype=np.float64),
    }
    if len({values.shape for values in inputs.values()}) != 1:
        raise CompleteCovariateError("Copernicus thermodynamic inputs are misaligned")
    try:
        gsw = importlib.import_module("gsw")
    except ModuleNotFoundError as exc:
        raise CompleteCovariateError("gsw is required for frozen TEOS-10 AOU") from exc

    shape = inputs["depth_m"].shape
    density = np.full(shape, np.nan, dtype=np.float64)
    saturation = np.full(shape, np.nan, dtype=np.float64)
    valid = np.logical_and.reduce(
        [np.isfinite(values) for values in inputs.values()]
    ) & (inputs["depth_m"] >= 0.0)
    if not valid.any():
        return {
            "density_kg_m3": density,
            "oxygen_solubility_umol_kg": saturation,
        }

    depth = inputs["depth_m"][valid]
    lat = inputs["latitude"][valid]
    lon = inputs["longitude"][valid]
    pressure = gsw.p_from_z(-depth, lat)
    absolute_salinity = gsw.SA_from_SP(
        inputs["practical_salinity"][valid], pressure, lon, lat
    )
    conservative_temperature = gsw.CT_from_pt(
        absolute_salinity, inputs["potential_temperature_c"][valid]
    )
    rho = gsw.rho(absolute_salinity, conservative_temperature, pressure)
    saturation = gsw.O2sol(
        absolute_salinity, conservative_temperature, pressure, lon, lat
    )
    density[valid] = rho
    saturation_out = np.full(shape, np.nan, dtype=np.float64)
    saturation_out[valid] = saturation
    return {
        "density_kg_m3": density,
        "oxygen_solubility_umol_kg": saturation_out,
    }


def derive_copernicus_aou(
    *,
    practical_salinity: Sequence[float] | np.ndarray,
    potential_temperature_c: Sequence[float] | np.ndarray,
    oxygen_mmol_m3: Sequence[float] | np.ndarray,
    depth_m: Sequence[float] | np.ndarray,
    latitude: Sequence[float] | np.ndarray,
    longitude: Sequence[float] | np.ndarray,
) -> dict[str, np.ndarray]:
    """Derive AOU only from aligned Copernicus T/S/O2 with TEOS-10."""

    oxygen_input = np.asarray(oxygen_mmol_m3, dtype=np.float64)
    thermodynamics = derive_copernicus_thermodynamics(
        practical_salinity=practical_salinity,
        potential_temperature_c=potential_temperature_c,
        depth_m=depth_m,
        latitude=latitude,
        longitude=longitude,
    )
    density = thermodynamics["density_kg_m3"]
    saturation = thermodynamics["oxygen_solubility_umol_kg"]
    if oxygen_input.shape != density.shape:
        raise CompleteCovariateError("Copernicus AOU inputs are misaligned")
    oxygen_umol_kg = np.full(density.shape, np.nan, dtype=np.float64)
    aou = np.full(density.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(oxygen_input) & np.isfinite(density) & np.isfinite(saturation)
    oxygen_umol_kg[valid] = oxygen_input[valid] * 1000.0 / density[valid]
    aou[valid] = saturation[valid] - oxygen_umol_kg[valid]
    return {
        "aou_umol_kg": aou,
        "oxygen_umol_kg": oxygen_umol_kg,
        "density_kg_m3": density,
    }


__all__ = [
    "CompleteCovariateError",
    "VerticalLookup",
    "blend_woa_monthly_annual",
    "cubic_smoothstep_weight",
    "derive_copernicus_aou",
    "derive_copernicus_thermodynamics",
    "engineer_optical_features",
    "interpolate_spectrum_within_hull",
    "load_complete_covariate_config",
    "nearest_regular_grid_indices",
    "require_sha256",
    "resolve_static_bottom_depth",
    "sha256_path",
    "vertical_brackets",
]
