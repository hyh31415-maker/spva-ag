"""Target-free tile contract for the promoted SPVA-Ag v2 ensemble."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch
import xarray as xr
import yaml

from spva_ag.data.build_model_view import TARGET_WAVELENGTHS
from spva_ag.models.spva_ag_v1 import (
    DEFAULT_DYNAMIC_FEATURES,
    DEFAULT_OPTICAL_FEATURES,
    DEFAULT_STATIC_FEATURES,
    apply_modis_reliability_gate,
)
from spva_ag.training.dataset import SPVAAgServingView


GRID_DIMS: tuple[str, ...] = ("time", "depth", "latitude", "longitude")
PHYSICAL_FEATURES: tuple[str, ...] = (
    "woa_temperature_gapfilled",
    "woa_salinity_gapfilled",
    "woa_oxygen_gapfilled",
    "woa_aou_gapfilled",
    "woa_nitrate_gapfilled",
    "woa_phosphate_gapfilled",
    "woa_silicate_gapfilled",
)
OPTICAL_QC: tuple[str, ...] = (
    "satellite_available",
    "satellite_gapfill_level",
    "satellite_high_risk_gapfill_flag",
    "satellite_source_year_count",
)
PAR_QC: tuple[str, ...] = (
    "par_available",
    "par_gapfill_level",
    "par_high_risk_gapfill_flag",
    "par_source_year_count",
)
PAR_FEATURES: frozenset[str] = frozenset(("log1p_par_surface", "par_surface"))
SEASON_FEATURES: tuple[str, ...] = (
    "season_sin",
    "season_cos",
    "season2_sin",
    "season2_cos",
    "season3_sin",
    "season3_cos",
)
FORBIDDEN_EXACT_VARIABLES: frozenset[str] = frozenset(
    {
        "values",
        "observed_mask",
        "training_mask",
        "interpolated_mask",
        "target",
        "targets",
    }
)


class GlobalServingContractError(RuntimeError):
    """Raised when a target-free tile or its frozen contract drifts."""


@dataclass(frozen=True)
class GlobalServingContract:
    contract_id: str
    dynamic_features: tuple[str, ...]
    derived_features: tuple[str, ...]
    static_features: tuple[str, ...]
    required_units: Mapping[str, str]
    required_masks: tuple[str, ...]
    wavelengths: np.ndarray


@dataclass(frozen=True)
class GlobalServingTile:
    """Flattened, target-free serving view plus explicit product masks."""

    tile_id: str
    grid_shape: tuple[int, int, int, int]
    view: SPVAAgServingView
    masks: Mapping[str, np.ndarray]


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapping(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise GlobalServingContractError(f"{path.name} is not a mapping")
    return payload


def load_global_serving_contract(
    config_path: str | Path,
    registry_path: str | Path,
) -> GlobalServingContract:
    config_file = Path(config_path)
    registry_file = Path(registry_path)
    config = _mapping(config_file)
    registry = _mapping(registry_file)
    if config.get("schema_version") != 1 or config.get("status") != "frozen_target_free_stage2_contract":
        raise GlobalServingContractError("unsupported global-serving contract identity")
    authority = config.get("authority")
    features = config.get("features")
    coordinates = config.get("coordinates")
    source_alignment = config.get("source_alignment")
    fallback = config.get("fallback")
    masks = config.get("masks")
    safety = config.get("safety")
    if not all(
        isinstance(item, dict)
        for item in (
            authority,
            features,
            coordinates,
            source_alignment,
            fallback,
            masks,
            safety,
        )
    ):
        raise GlobalServingContractError("global-serving contract sections are missing")
    if registry_file.name != str(authority.get("promoted_registry_file")):
        raise GlobalServingContractError("promoted registry filename drifted")
    if sha256_path(registry_file) != str(authority.get("promoted_registry_sha256", "")):
        raise GlobalServingContractError("promoted registry SHA-256 drifted")
    model_view_config = config_file.parent / str(
        authority.get("complete_covariate_model_view_config", "")
    )
    if not model_view_config.is_file():
        raise GlobalServingContractError("complete-covariate model-view config is missing")
    if sha256_path(model_view_config) != str(
        authority.get("complete_covariate_model_view_config_sha256", "")
    ):
        raise GlobalServingContractError("complete-covariate model-view config SHA-256 drifted")
    registry_inputs = registry.get("inputs")
    registry_outputs = registry.get("outputs")
    if not isinstance(registry_inputs, dict) or not isinstance(registry_outputs, dict):
        raise GlobalServingContractError("promoted registry input/output contract is missing")

    dynamic = tuple(str(value) for value in features.get("dynamic_order", ()))
    derived = tuple(str(value) for value in features.get("derived_predictor_order", ()))
    static = tuple(str(value) for value in features.get("static_order", ()))
    if dynamic != tuple(DEFAULT_DYNAMIC_FEATURES):
        raise GlobalServingContractError("base dynamic feature order drifted")
    if static != tuple(DEFAULT_STATIC_FEATURES):
        raise GlobalServingContractError("static feature order drifted")
    registry_dynamic = tuple(str(value) for value in registry_inputs.get("dynamic_features", ()))
    registry_derived = tuple(
        str(value) for value in registry_inputs.get("derived_predictor_features", ())
    )
    registry_static = tuple(str(value) for value in registry_inputs.get("static_features", ()))
    if registry_dynamic != (*dynamic, *derived) or registry_derived != derived:
        raise GlobalServingContractError("derived promoted feature order drifted")
    if registry_static != static:
        raise GlobalServingContractError("registry static feature order drifted")

    wavelengths = np.arange(
        int(features.get("wavelength_start_nm", -1)),
        int(features.get("wavelength_end_nm", -1)) + 1,
        int(features.get("wavelength_step_nm", 0)),
        dtype=np.int16,
    )
    if (
        len(wavelengths) != int(features.get("wavelength_count", -1))
        or not np.array_equal(wavelengths, np.asarray(TARGET_WAVELENGTHS, dtype=np.int16))
        or int(registry_outputs.get("wavelength_count", -1)) != len(wavelengths)
        or int(registry_outputs.get("wavelength_start_nm", -1)) != 275
        or int(registry_outputs.get("wavelength_end_nm", -1)) != 500
        or int(registry_outputs.get("wavelength_step_nm", -1)) != 1
    ):
        raise GlobalServingContractError("wavelength contract drifted")
    if features.get("par_gate_is_independent") is not True:
        raise GlobalServingContractError("PAR gate independence is not frozen")
    if coordinates.get("dimension_order") != list(GRID_DIMS):
        raise GlobalServingContractError("tile dimension order drifted")
    tile = coordinates.get("tile", {})
    if tile.get("halo_cells") != 0 or tile.get("overlapping_core_cells") != "forbidden":
        raise GlobalServingContractError("tile core/halo policy drifted")
    time_contract = coordinates.get("time", {})
    if (
        time_contract.get("calendar") != "proleptic_gregorian"
        or time_contract.get("timestamp") != "calendar_month_start_00_00_utc"
        or time_contract.get("first_permitted_month") != "1993-01"
        or time_contract.get("last_permitted_month") != "2025-12"
    ):
        raise GlobalServingContractError("tile time policy drifted")

    aou = source_alignment.get("aou", {})
    woa_transition = fallback.get("woa23_monthly_annual_transition", {})
    satellite = fallback.get("satellite", {})
    if (
        aou.get("require_same_time_position_depth_semantics_for_t_s_o2") is not True
        or aou.get("never_mix_copernicus_o2_with_woa_t_s") is not True
        or aou.get("density_and_solubility") != "gsw_teos10"
    ):
        raise GlobalServingContractError("AOU alignment contract drifted")
    if (
        fallback.get("before_1993") != "woa23_climatology"
        or fallback.get("after_2025_12")
        != "frozen_woa23_or_explicit_missing_no_source_read"
        or float(fallback.get("south_of_latitude_degrees", 0.0)) != -60.0
        or woa_transition.get("method") != "cubic_smoothstep"
        or float(woa_transition.get("start_depth_m", -1.0)) != 1200.0
        or float(woa_transition.get("end_depth_m", -1.0)) != 1500.0
    ):
        raise GlobalServingContractError("WOA23 fallback contract drifted")
    if (
        satellite.get("exact_month_first") is not True
        or satellite.get("climatology_only_after_exact_month_routes_fail") is not True
        or satellite.get("source_months_after_2025_12_may_be_read") is not False
        or satellite.get("missing_datetime") != "unavailable"
    ):
        raise GlobalServingContractError("satellite fallback contract drifted")

    required_units = features.get("required_dataset_feature_units")
    expected_unit_names = {
        *PHYSICAL_FEATURES,
        *DEFAULT_OPTICAL_FEATURES,
        *OPTICAL_QC,
        *PAR_QC,
        *DEFAULT_STATIC_FEATURES,
    }
    if not isinstance(required_units, dict) or set(required_units) != expected_unit_names:
        raise GlobalServingContractError("required feature-unit map drifted")
    required_masks = tuple(str(value) for value in masks.get("required_input_masks", ()))
    if len(required_masks) != len(set(required_masks)) or not required_masks:
        raise GlobalServingContractError("required mask contract is invalid")
    if (
        masks.get("serving_valid_expression")
        != "coordinate_valid_and_ocean_cell_and_depth_valid_and_not_below_bottom_and_static_available"
        or masks.get("science_primary_expression")
        != "serving_valid_and_hydrography_available_and_biogeochemistry_available"
    ):
        raise GlobalServingContractError("serving mask expression drifted")
    required_true = (
        "target_free_required",
        "no_overwrite",
        "small_tile_must_not_be_called_global_product",
    )
    required_false = (
        "training_allowed",
        "formal_test_reuse_allowed",
        "e16_allowed",
        "e23_allowed",
    )
    if any(safety.get(name) is not True for name in required_true) or any(
        safety.get(name) is not False for name in required_false
    ):
        raise GlobalServingContractError("serving safety contract drifted")
    return GlobalServingContract(
        contract_id=str(config["contract_id"]),
        dynamic_features=dynamic,
        derived_features=derived,
        static_features=static,
        required_units={str(key): str(value) for key, value in required_units.items()},
        required_masks=required_masks,
        wavelengths=wavelengths,
    )


def _validate_no_targets(dataset: xr.Dataset) -> None:
    forbidden: list[str] = []
    for name in dataset.variables:
        lowered = str(name).lower()
        if (
            lowered in FORBIDDEN_EXACT_VARIABLES
            or lowered.startswith("ag_")
            or lowered.startswith("target_")
        ):
            forbidden.append(str(name))
    if forbidden:
        raise GlobalServingContractError(f"target-bearing variable(s) are forbidden: {sorted(forbidden)}")


def _validate_coordinates(dataset: xr.Dataset) -> pd.DatetimeIndex:
    absent = [name for name in GRID_DIMS if name not in dataset.dims or name not in dataset.coords]
    if absent:
        raise GlobalServingContractError(f"tile coordinate(s) missing: {absent}")
    time = pd.to_datetime(dataset.coords["time"].values, utc=True, errors="coerce")
    if time.isna().any() or not time.is_monotonic_increasing or time.has_duplicates:
        raise GlobalServingContractError("time coordinates must be unique, valid, and increasing")
    if any(value.day != 1 or value.hour != 0 or value.minute != 0 or value.second != 0 for value in time):
        raise GlobalServingContractError("time coordinates must be calendar-month starts at 00:00 UTC")
    for name in ("depth", "latitude", "longitude"):
        values = np.asarray(dataset.coords[name].values, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all() or np.any(np.diff(values) <= 0.0):
            raise GlobalServingContractError(f"{name} coordinates must be finite and strictly increasing")
    depth = np.asarray(dataset.coords["depth"].values, dtype=np.float64)
    latitude = np.asarray(dataset.coords["latitude"].values, dtype=np.float64)
    longitude = np.asarray(dataset.coords["longitude"].values, dtype=np.float64)
    if np.any(depth < 0.0):
        raise GlobalServingContractError("negative depth coordinates are forbidden")
    if np.any((latitude < -90.0) | (latitude > 90.0)):
        raise GlobalServingContractError("latitude coordinate is outside [-90, 90]")
    if np.any((longitude < -180.0) | (longitude >= 180.0)):
        raise GlobalServingContractError("longitude coordinate is outside [-180, 180)")
    return time


def _grid_values(dataset: xr.Dataset, name: str) -> np.ndarray:
    if name not in dataset:
        raise GlobalServingContractError(f"required tile variable is absent: {name}")
    values = dataset[name]
    unknown = [dim for dim in values.dims if dim not in GRID_DIMS]
    if unknown:
        raise GlobalServingContractError(f"{name} has unsupported dimension(s): {unknown}")
    for dim in GRID_DIMS:
        if dim not in values.dims:
            values = values.expand_dims({dim: dataset.coords[dim]})
    values = values.transpose(*GRID_DIMS)
    array = np.asarray(values.values, dtype=np.float32)
    if np.isinf(array).any():
        raise GlobalServingContractError(f"{name} contains infinity")
    return array


def _validate_units(dataset: xr.Dataset, contract: GlobalServingContract) -> None:
    for name, expected in contract.required_units.items():
        if name not in dataset:
            raise GlobalServingContractError(f"required tile variable is absent: {name}")
        observed = str(dataset[name].attrs.get("spva_ag_units", ""))
        if observed != expected:
            raise GlobalServingContractError(
                f"canonical unit drift for {name}: expected {expected!r}, got {observed!r}"
            )


def _season_matrix(time: pd.DatetimeIndex, grid_shape: tuple[int, int, int, int]) -> dict[str, np.ndarray]:
    days = time.dayofyear.to_numpy(dtype=np.float64)
    phase = 2.0 * np.pi * (days - 1.0) / 365.2425
    repeat = int(np.prod(grid_shape[1:]))
    output: dict[str, np.ndarray] = {}
    for harmonic in (1, 2, 3):
        suffix = "" if harmonic == 1 else str(harmonic)
        output[f"season{suffix}_sin"] = np.repeat(np.sin(harmonic * phase), repeat).astype(np.float32)
        output[f"season{suffix}_cos"] = np.repeat(np.cos(harmonic * phase), repeat).astype(np.float32)
    return output


def _mask_values(dataset: xr.Dataset, name: str) -> np.ndarray:
    values = _grid_values(dataset, name).reshape(-1)
    if not np.isfinite(values).all() or not np.isin(values, (0.0, 1.0)).all():
        raise GlobalServingContractError(f"mask {name} must contain only finite zero/one values")
    return values.astype(bool)


def assemble_target_free_global_tile(
    dataset: xr.Dataset,
    *,
    config_path: str | Path,
    registry_path: str | Path,
    tile_id: str,
) -> GlobalServingTile:
    """Flatten a feature-ready tile into the exact promoted serving boundary."""

    resolved_tile_id = str(tile_id).strip()
    if not resolved_tile_id or any(character in resolved_tile_id for character in "|\r\n"):
        raise GlobalServingContractError("tile_id is empty or contains a reserved character")
    contract = load_global_serving_contract(config_path, registry_path)
    _validate_no_targets(dataset)
    time = _validate_coordinates(dataset)
    _validate_units(dataset, contract)
    shape = tuple(int(dataset.sizes[name]) for name in GRID_DIMS)
    rows = int(np.prod(shape))
    season = _season_matrix(time, shape)
    depth = np.asarray(dataset.coords["depth"].values, dtype=np.float32)
    depth_grid = np.tile(np.repeat(depth, shape[2] * shape[3]), shape[0])
    depth_grid = depth_grid.astype(np.float32)

    optical_qc = np.column_stack(
        [_grid_values(dataset, name).reshape(-1) for name in OPTICAL_QC]
    ).astype(np.float32)
    par_qc = np.column_stack(
        [_grid_values(dataset, name).reshape(-1) for name in PAR_QC]
    ).astype(np.float32)
    optical_gate = apply_modis_reliability_gate(
        torch.from_numpy(depth_grid), torch.from_numpy(optical_qc)
    ).numpy()
    par_gate = apply_modis_reliability_gate(
        torch.from_numpy(depth_grid), torch.from_numpy(par_qc)
    ).numpy()

    dynamic_columns: dict[str, np.ndarray] = {
        **season,
        "depth_m": depth_grid,
        "log1p_depth": np.log1p(depth_grid).astype(np.float32),
    }
    for name in PHYSICAL_FEATURES:
        dynamic_columns[name] = _grid_values(dataset, name).reshape(-1)
    for name in DEFAULT_OPTICAL_FEATURES:
        raw = _grid_values(dataset, name).reshape(-1)
        gate = par_gate if name in PAR_FEATURES else optical_gate
        dynamic_columns[f"gated_{name}"] = (raw * gate).astype(np.float32)
    dynamic = np.column_stack([dynamic_columns[name] for name in contract.dynamic_features]).astype(
        np.float32
    )
    static = np.column_stack(
        [_grid_values(dataset, name).reshape(-1) for name in contract.static_features]
    ).astype(np.float32)
    if dynamic.shape != (rows, len(contract.dynamic_features)) or static.shape != (
        rows,
        len(contract.static_features),
    ):
        raise GlobalServingContractError("flattened feature matrix shape drifted")

    longitude_count = shape[3]
    latitude_count = shape[2]
    depth_count = shape[1]
    time_index = np.repeat(np.arange(shape[0]), depth_count * latitude_count * longitude_count)
    depth_index = np.tile(
        np.repeat(np.arange(depth_count), latitude_count * longitude_count), shape[0]
    )
    latitude_index = np.tile(
        np.repeat(np.arange(latitude_count), longitude_count), shape[0] * depth_count
    )
    longitude_index = np.tile(np.arange(longitude_count), shape[0] * depth_count * latitude_count)
    latitude_values = np.asarray(dataset.coords["latitude"].values, dtype=np.float64)[latitude_index]
    longitude_values = np.asarray(dataset.coords["longitude"].values, dtype=np.float64)[longitude_index]
    datetime_values = [time[index].isoformat() for index in time_index]
    samples = pd.DataFrame(
        {
            "sample_id": [
                f"{resolved_tile_id}|{t}|{z}|{y}|{x}"
                for t, z, y, x in zip(
                    time_index, depth_index, latitude_index, longitude_index, strict=True
                )
            ],
            "datetime_utc": datetime_values,
            "latitude": latitude_values,
            "longitude": longitude_values,
            "depth_m": depth_grid.astype(np.float64),
        }
    )

    masks = {name: _mask_values(dataset, name) for name in contract.required_masks}
    masks["serving_valid"] = (
        masks["coordinate_valid"]
        & masks["ocean_cell"]
        & masks["depth_valid"]
        & ~masks["below_bottom"]
        & masks["static_available"]
    )
    masks["science_primary_valid"] = (
        masks["serving_valid"]
        & masks["hydrography_available"]
        & masks["biogeochemistry_available"]
    )
    masks["covariate_complete"] = np.isfinite(dynamic).all(axis=1) & np.isfinite(static).all(axis=1)
    view = SPVAAgServingView(
        samples=samples,
        dynamic=dynamic,
        static=static,
        wavelengths=contract.wavelengths.copy(),
        dynamic_features=list(contract.dynamic_features),
        static_features=list(contract.static_features),
        model_view_dir=Path("target_free_global_tile"),
    )
    return GlobalServingTile(
        tile_id=resolved_tile_id,
        grid_shape=shape,
        view=view,
        masks=masks,
    )


__all__ = [
    "GlobalServingContract",
    "GlobalServingContractError",
    "GlobalServingTile",
    "assemble_target_free_global_tile",
    "load_global_serving_contract",
]
