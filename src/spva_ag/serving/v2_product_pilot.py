"""Target-free diagnostic products for the SPVA-Ag v2 global pilot.

This module deliberately writes only a compact diagnostic subset of the
275--500 nm prediction.  It never reads targets and it does not define product
release thresholds: hard gates cover execution integrity, while spectral-shape
and ensemble-disagreement fields remain scientific diagnostics for map review.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import numpy as np
import pandas as pd
import torch
import xarray as xr

from spva_ag.data.v2_complete_covariate_alignment import PHYSICAL_FEATURES
from spva_ag.models.spva_ag_v1 import DEFAULT_OPTICAL_FEATURES
from spva_ag.serving.v2_global_preflight import array_sha256
from spva_ag.serving.v2_global_tile_contract import GRID_DIMS, GlobalServingTile
from spva_ag.serving.v2_spectral_shape_attribution import (
    attribute_pointwise_median_spectral_shape,
)
from spva_ag.training.dataset import SPVAAgServingView
from spva_ag.training.transforms import inverse_log_predictions


PILOT_STATUS = "target_free_product_pilot_diagnostics_valid"
KEY_WAVELENGTHS: tuple[int, ...] = (275, 350, 380, 443, 500)
CONTEXT_FEATURES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *tuple(PHYSICAL_FEATURES.values()),
            *DEFAULT_OPTICAL_FEATURES,
            "satellite_available",
            "satellite_gapfill_level",
            "satellite_high_risk_gapfill_flag",
            "satellite_source_year_count",
            "par_available",
            "par_gapfill_level",
            "par_high_risk_gapfill_flag",
            "par_source_year_count",
            "log1p_bottom_depth",
            "bottom_depth_smooth_5deg",
            "bottom_depth_smooth_10deg",
            "log1p_distance_to_coast_clipped",
            "shelfness_continuous",
        )
    )
)


class ProductPilotError(RuntimeError):
    """Raised when a target-free product-pilot integrity gate fails."""


@dataclass(frozen=True)
class ProductPilotResult:
    """Compact diagnostic cube plus path-independent numerical evidence."""

    dataset: xr.Dataset
    evidence: dict[str, Any]
    serving_positions: np.ndarray


def _subset_view(view: SPVAAgServingView, positions: np.ndarray) -> SPVAAgServingView:
    index = np.asarray(positions, dtype=np.int64)
    if index.ndim != 1 or not len(index) or np.any(np.diff(index) <= 0):
        raise ProductPilotError("serving positions are empty or unordered")
    return SPVAAgServingView(
        samples=view.samples.iloc[index].reset_index(drop=True),
        dynamic=np.asarray(view.dynamic[index], dtype=np.float32),
        static=np.asarray(view.static[index], dtype=np.float32),
        wavelengths=np.asarray(view.wavelengths).copy(),
        dynamic_features=list(view.dynamic_features),
        static_features=list(view.static_features),
        model_view_dir=view.model_view_dir,
    )


def fixed_window_slope(
    ag: np.ndarray,
    wavelengths: np.ndarray,
    start_nm: int,
    end_nm: int,
) -> np.ndarray:
    """Fit ``log(ag) = alpha - S*lambda`` for one fixed window."""

    spectrum = np.asarray(ag, dtype=np.float64)
    wave = np.asarray(wavelengths, dtype=np.float64)
    if spectrum.ndim != 2 or wave.ndim != 1 or spectrum.shape[1] != len(wave):
        raise ProductPilotError("spectrum/wavelength shape drifted")
    selected = (wave >= float(start_nm)) & (wave <= float(end_nm))
    if int(selected.sum()) < 2:
        raise ProductPilotError("fixed-window slope has fewer than two wavelengths")
    values = spectrum[:, selected]
    if not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ProductPilotError("fixed-window slope received invalid ag")
    x = wave[selected]
    centered = x - float(np.mean(x))
    denominator = float(np.sum(centered**2))
    beta = np.sum(centered[None, :] * np.log(values + 1.0e-8), axis=1) / denominator
    return (-beta).astype(np.float32)


def _prediction_layers(
    member_log: np.ndarray,
    wavelengths: np.ndarray,
    *,
    member_labels: tuple[str, ...] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if member_log.ndim != 3 or member_log.shape[0] < 2:
        raise ProductPilotError("member prediction shape drifted")
    if member_log.shape[2] != len(wavelengths):
        raise ProductPilotError("member wavelength count drifted")
    if not np.isfinite(member_log).all():
        raise ProductPilotError("member prediction contains nonfinite values")
    median_log = np.median(member_log, axis=0).astype(np.float32)
    ag = inverse_log_predictions(median_log).astype(np.float32)
    if not np.isfinite(ag).all() or np.any(ag <= 0.0):
        raise ProductPilotError("inverse prediction is nonfinite or nonpositive")
    member_median = np.median(member_log, axis=0, keepdims=True)
    log_mad = np.median(np.abs(member_log - member_median), axis=0)
    log_range = np.max(member_log, axis=0) - np.min(member_log, axis=0)
    adjacent = np.diff(median_log, axis=1)
    layers: dict[str, np.ndarray] = {}
    for wavelength in KEY_WAVELENGTHS:
        matches = np.flatnonzero(np.asarray(wavelengths) == wavelength)
        if len(matches) != 1:
            raise ProductPilotError(f"required wavelength {wavelength} nm is absent")
        layers[f"ag{wavelength}"] = ag[:, int(matches[0])]
    layers.update(
        {
            "s275_295": fixed_window_slope(ag, wavelengths, 275, 295),
            "s380_443": fixed_window_slope(ag, wavelengths, 380, 443),
            "max_abs_adjacent_log_delta": np.max(np.abs(adjacent), axis=1).astype(
                np.float32
            ),
            "nondecreasing_pair_fraction": np.mean(
                adjacent >= 0.0, axis=1, dtype=np.float64
            ).astype(np.float32),
            "ensemble_log_mad_median": np.median(log_mad, axis=1).astype(
                np.float32
            ),
            "ensemble_log_range_max": np.max(log_range, axis=1).astype(np.float32),
        }
    )
    evidence = {
        "prediction_min": float(np.min(ag)),
        "prediction_median": float(np.median(ag)),
        "prediction_max": float(np.max(ag)),
        "negative_prediction_cells": int(np.sum(ag < 0.0)),
        "nonfinite_prediction_cells": int(np.sum(~np.isfinite(ag))),
        "s275_295_negative_fraction": float(np.mean(layers["s275_295"] < 0.0)),
        "s380_443_negative_fraction": float(np.mean(layers["s380_443"] < 0.0)),
        "nonmonotonic_pair_fraction": float(np.mean(adjacent >= 0.0)),
        "adjacent_log_delta_gt_0_12_fraction": float(
            np.mean(np.abs(adjacent) > 0.12)
        ),
        "ensemble_log_mad_p50": float(
            np.quantile(layers["ensemble_log_mad_median"], 0.50)
        ),
        "ensemble_log_mad_p95": float(
            np.quantile(layers["ensemble_log_mad_median"], 0.95)
        ),
        "ensemble_log_range_max_p95": float(
            np.quantile(layers["ensemble_log_range_max"], 0.95)
        ),
        "spectral_shape_attribution": attribute_pointwise_median_spectral_shape(
            member_log,
            wavelengths,
            member_labels=member_labels,
        ),
    }
    return layers, evidence


def _validate_feature_grid(feature_dataset: xr.Dataset, tile: GlobalServingTile) -> None:
    absent = [name for name in GRID_DIMS if name not in feature_dataset.coords]
    shape = tuple(int(feature_dataset.sizes.get(name, -1)) for name in GRID_DIMS)
    if absent or shape != tuple(tile.grid_shape):
        raise ProductPilotError("feature-ready grid and serving tile disagree")
    if int(np.prod(shape)) != len(tile.view.samples):
        raise ProductPilotError("feature-ready row count drifted")


def _aligned_frame(frame: pd.DataFrame, tile: GlobalServingTile, label: str) -> None:
    if len(frame) != len(tile.view.samples) or "sample_id" not in frame:
        raise ProductPilotError(f"{label} source frame shape drifted")
    if not np.array_equal(
        frame["sample_id"].astype(str).to_numpy(),
        tile.view.samples["sample_id"].astype(str).to_numpy(),
    ):
        raise ProductPilotError(f"{label} source frame order drifted")


def _categorical_codes(values: pd.Series) -> tuple[np.ndarray, dict[int, str]]:
    text = values.astype("string").fillna("missing").str.strip().replace("", "missing")
    labels = sorted(set(text.astype(str)))
    codebook = {index + 1: label for index, label in enumerate(labels)}
    inverse = {label: code for code, label in codebook.items()}
    return text.astype(str).map(inverse).to_numpy(dtype=np.int16), codebook


def _base_diagnostic_dataset(
    feature_dataset: xr.Dataset,
    tile: GlobalServingTile,
    *,
    physical: pd.DataFrame | None,
    satellite: pd.DataFrame | None,
    static: pd.DataFrame | None,
) -> xr.Dataset:
    coords = {name: feature_dataset.coords[name].copy(deep=True) for name in GRID_DIMS}
    output = xr.Dataset(coords=coords)
    for name in CONTEXT_FEATURES:
        if name in feature_dataset:
            output[name] = feature_dataset[name].astype(np.float32)
            output[name].attrs = dict(feature_dataset[name].attrs)
    for name, values in sorted(tile.masks.items()):
        output[name] = (GRID_DIMS, np.asarray(values, dtype=np.uint8).reshape(tile.grid_shape))
        output[name].attrs["flag_values"] = "0 1"
        output[name].attrs["flag_meanings"] = "false true"
    if physical is not None:
        _aligned_frame(physical, tile, "physical")
        for short_name in PHYSICAL_FEATURES:
            source_name = f"{short_name}_complete_source"
            if source_name not in physical:
                raise ProductPilotError(f"physical source route is absent: {source_name}")
            codes, codebook = _categorical_codes(physical[source_name])
            variable = f"{short_name}_source_code"
            output[variable] = (GRID_DIMS, codes.reshape(tile.grid_shape))
            output[variable].attrs["codebook_json"] = json.dumps(
                codebook, ensure_ascii=True, sort_keys=True
            )
    if satellite is not None:
        _aligned_frame(satellite, tile, "satellite")
        for name in (
            "satellite_gapfill_level",
            "par_gapfill_level",
            "satellite_source_year_count",
            "par_source_year_count",
        ):
            if name in satellite:
                values = pd.to_numeric(satellite[name], errors="coerce").to_numpy(
                    dtype=np.float32
                )
                output[name] = (GRID_DIMS, values.reshape(tile.grid_shape))
    if static is not None:
        _aligned_frame(static, tile, "static")
        required = ("gebco_elevation_m", "etopo_elevation_m", "bottom_depth_m")
        if any(name not in static for name in required):
            raise ProductPilotError("static source diagnostics are incomplete")
        for name in required:
            values = pd.to_numeric(static[name], errors="coerce").to_numpy(
                dtype=np.float32
            )
            output[name] = (GRID_DIMS, values.reshape(tile.grid_shape))
        difference = (
            pd.to_numeric(static["gebco_elevation_m"], errors="coerce").to_numpy(float)
            - pd.to_numeric(static["etopo_elevation_m"], errors="coerce").to_numpy(float)
        )
        output["gebco_minus_etopo_m"] = (
            GRID_DIMS,
            difference.astype(np.float32).reshape(tile.grid_shape),
        )
    return output


def run_target_free_product_pilot(
    tile: GlobalServingTile,
    feature_dataset: xr.Dataset,
    ensemble: Any,
    *,
    batch_size: int,
    require_cuda: bool = True,
    physical: pd.DataFrame | None = None,
    satellite: pd.DataFrame | None = None,
    static: pd.DataFrame | None = None,
) -> ProductPilotResult:
    """Run deterministic member forwards and build compact map diagnostics."""

    if batch_size <= 0:
        raise ProductPilotError("pilot batch size must be positive")
    _validate_feature_grid(feature_dataset, tile)
    serving = np.asarray(tile.masks.get("serving_valid"), dtype=bool)
    if serving.shape != (len(tile.view.samples),):
        raise ProductPilotError("serving-valid mask shape drifted")
    positions = np.flatnonzero(serving).astype(np.int64)
    subset = _subset_view(tile.view, positions)
    device = torch.device(getattr(ensemble, "device", "cpu"))
    if require_cuda and device.type != "cuda":
        raise ProductPilotError("real product pilot requires CUDA")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    first = np.asarray(
        ensemble.predict_member_log(subset, batch_size=int(batch_size)),
        dtype=np.float32,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    second = np.asarray(
        ensemble.predict_member_log(subset, batch_size=int(batch_size)),
        dtype=np.float32,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    expected_shape = (
        len(getattr(ensemble, "members", ())),
        len(positions),
        len(subset.wavelengths),
    )
    if first.shape != expected_shape or second.shape != expected_shape:
        raise ProductPilotError("member prediction shape drifted")
    first_sha = array_sha256("member_prediction_log", first)
    second_sha = array_sha256("member_prediction_log", second)
    if first_sha != second_sha or not np.array_equal(first, second):
        raise ProductPilotError("repeat member prediction is not byte deterministic")
    del second
    member_labels = tuple(
        f"seed_{int(getattr(member, 'seed'))}"
        for member in getattr(ensemble, "members", ())
    )
    layers, scientific = _prediction_layers(
        first,
        subset.wavelengths,
        member_labels=member_labels,
    )
    output = _base_diagnostic_dataset(
        feature_dataset,
        tile,
        physical=physical,
        satellite=satellite,
        static=static,
    )
    total_rows = len(tile.view.samples)
    for name, values in layers.items():
        full = np.full(total_rows, np.nan, dtype=np.float32)
        full[positions] = np.asarray(values, dtype=np.float32)
        output[name] = (GRID_DIMS, full.reshape(tile.grid_shape))
    output["prediction_valid"] = (
        GRID_DIMS,
        serving.astype(np.uint8).reshape(tile.grid_shape),
    )
    for name in KEY_WAVELENGTHS:
        output[f"ag{name}"].attrs.update(
            {"long_name": f"predicted ag at {name} nm", "units": "m-1"}
        )
    output["s275_295"].attrs.update(
        {"long_name": "fixed-window spectral slope S275-295", "units": "nm-1"}
    )
    output["s380_443"].attrs.update(
        {"long_name": "fixed-window spectral slope S380-443", "units": "nm-1"}
    )
    output["ensemble_log_mad_median"].attrs.update(
        {
            "long_name": "median wavelength-wise ensemble MAD in log ag",
            "units": "natural_log_units",
            "interpretation": "model disagreement diagnostic, not calibrated uncertainty",
        }
    )
    output["ensemble_log_range_max"].attrs.update(
        {
            "long_name": "maximum wavelength-wise ensemble range in log ag",
            "units": "natural_log_units",
            "interpretation": "model disagreement diagnostic, not calibrated uncertainty",
        }
    )
    output.attrs.update(
        {
            "status": PILOT_STATUS,
            "tile_id": str(tile.tile_id),
            "target_values_read": "false",
            "formal_test_values_read": "false",
            "training_performed": "false",
            "e16_performed": "false",
            "e23_performed": "false",
            "prediction_arrays_are_validation_skill_evidence": "false",
        }
    )
    evidence = {
        "status": PILOT_STATUS,
        "tile_id": str(tile.tile_id),
        "grid_shape": list(tile.grid_shape),
        "total_rows": total_rows,
        "serving_valid_rows": len(positions),
        "prediction_rows": int(first.shape[1]),
        "ensemble_members": int(first.shape[0]),
        "wavelength_count": int(first.shape[2]),
        "wavelength_start_nm": int(subset.wavelengths[0]),
        "wavelength_end_nm": int(subset.wavelengths[-1]),
        "member_prediction_sha256": first_sha,
        "repeat_member_prediction_sha256": second_sha,
        "repeat_byte_identical": True,
        "device_type": device.type,
        "device_name": (
            str(torch.cuda.get_device_name(device))
            if device.type == "cuda"
            else "cpu-test-only"
        ),
        "cuda_peak_memory_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        ),
        "diagnostic_variables": sorted(output.data_vars),
        "target_values_read": False,
        "formal_test_values_read": False,
        "training_performed": False,
        "e16_performed": False,
        "e23_performed": False,
        "scientific_diagnostics_are_release_gates": False,
        **scientific,
    }
    return ProductPilotResult(
        dataset=output, evidence=evidence, serving_positions=positions
    )


__all__ = [
    "CONTEXT_FEATURES",
    "KEY_WAVELENGTHS",
    "PILOT_STATUS",
    "ProductPilotError",
    "ProductPilotResult",
    "fixed_window_slope",
    "run_target_free_product_pilot",
]
