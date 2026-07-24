"""Pure numerical targets and reconstructions for E11 spectral baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.utils.extmath import randomized_svd

from spva_ag.evaluation.metric_audit import window_slopes
from spva_ag.experiments.e11_contract import (
    B1_ANCHOR_WAVELENGTH_NM,
    B2_ANCHOR_WAVELENGTH_NM,
    B2_RECONSTRUCTION_SLOPE_FLOOR,
    B2_SLOPE_MIN_OBSERVED,
    B2_SLOPE_WINDOWS_NM,
    B3_CANDIDATE_RANKS,
    B3_MAX_ITERATIONS,
    B3_MAX_RANK,
    B3_MIN_OBSERVED_WAVELENGTHS,
    B3_SVD_SEED,
    B3_TOLERANCE,
    E11_LOG_CLIP,
)
from spva_ag.training.transforms import make_log_targets


@dataclass(frozen=True)
class SpectralTargetBundle:
    baseline_id: str
    parameters: np.ndarray
    parameter_mask: np.ndarray
    parameter_names: tuple[str, ...]
    fixed_payload: dict[str, np.ndarray | float | int | tuple[int, ...]]


@dataclass(frozen=True)
class MissingAwarePCABasis:
    mean_log: np.ndarray
    components: np.ndarray
    train_scores: np.ndarray
    eligible_train_positions: np.ndarray
    iterations_run: int
    relative_missing_change: float
    max_rank: int
    min_observed: int
    seed: int


def _spectral_inputs(
    values: Any,
    mask: Any,
    wavelengths: Any,
    *,
    anchor_wavelength_nm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    value_array = np.asarray(values, dtype=float)
    mask_array = np.asarray(mask, dtype=bool)
    wavelength_array = np.asarray(wavelengths, dtype=float)
    if value_array.ndim != 2 or mask_array.shape != value_array.shape:
        raise ValueError("values and mask must be matching two-dimensional arrays")
    if wavelength_array.ndim != 1 or wavelength_array.size != value_array.shape[1]:
        raise ValueError(
            "wavelengths must be one-dimensional and match spectral columns"
        )
    if np.count_nonzero(wavelength_array == float(anchor_wavelength_nm)) != 1:
        raise ValueError(
            f"wavelengths must contain exactly one {anchor_wavelength_nm:g} nm anchor"
        )
    return value_array, mask_array, wavelength_array


def _train_positions(train_positions: Any, n_rows: int) -> np.ndarray:
    positions = np.asarray(train_positions, dtype=np.int64)
    if positions.ndim != 1 or positions.size == 0:
        raise ValueError("train_positions must be a non-empty one-dimensional array")
    if np.unique(positions).size != positions.size:
        raise ValueError("train_positions must not contain duplicates")
    if np.any(positions < 0) or np.any(positions >= n_rows):
        raise ValueError("train_positions contain an out-of-range position")
    return positions


def _parameter_array(parameters: Any, n_parameters: int) -> np.ndarray:
    parameter_array = np.asarray(parameters, dtype=float)
    if parameter_array.ndim != 2 or parameter_array.shape[1] != n_parameters:
        raise ValueError(f"parameters must have shape (n_rows, {n_parameters})")
    return parameter_array


def _clip_bounds(clip: tuple[float, float]) -> tuple[float, float]:
    lower, upper = (float(clip[0]), float(clip[1]))
    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError("clip must contain finite lower and upper bounds")
    return lower, upper


def build_scaled_shape_targets(
    values: Any,
    mask: Any,
    wavelengths: Any,
    train_positions: Any,
) -> SpectralTargetBundle:
    value_array, mask_array, wavelength_array = _spectral_inputs(
        values,
        mask,
        wavelengths,
        anchor_wavelength_nm=B1_ANCHOR_WAVELENGTH_NM,
    )
    positions = _train_positions(train_positions, value_array.shape[0])
    log_values, log_mask = make_log_targets(value_array, mask_array)
    train_log = log_values[positions]
    train_mask = log_mask[positions]
    counts = train_mask.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError(
            "scaled-shape training fold has a wavelength with zero support"
        )
    mean_log = np.sum(np.where(train_mask, train_log, 0.0), axis=0) / counts
    anchor_index = int(np.flatnonzero(wavelength_array == B1_ANCHOR_WAVELENGTH_NM)[0])
    shape_log = mean_log - mean_log[anchor_index]
    parameters = np.full((value_array.shape[0], 1), np.nan, dtype=float)
    parameter_mask = log_mask[:, anchor_index : anchor_index + 1]
    parameters[:, 0] = np.where(
        parameter_mask[:, 0], log_values[:, anchor_index], np.nan
    )
    return SpectralTargetBundle(
        baseline_id="scaled_train_fold_shape",
        parameters=parameters,
        parameter_mask=parameter_mask,
        parameter_names=("log_ag443",),
        fixed_payload={
            "anchor_wavelength_nm": B1_ANCHOR_WAVELENGTH_NM,
            "mean_log": mean_log.astype(float),
            "shape_log": shape_log.astype(float),
        },
    )


def reconstruct_scaled_shape_log(
    parameters: Any,
    shape_log: Any,
    *,
    clip: tuple[float, float] = E11_LOG_CLIP,
) -> np.ndarray:
    parameter_array = _parameter_array(parameters, 1)
    shape_array = np.asarray(shape_log, dtype=float)
    if shape_array.ndim != 1:
        raise ValueError("shape_log must be one-dimensional")
    lower, upper = _clip_bounds(clip)
    return np.clip(parameter_array[:, 0:1] + shape_array.reshape(1, -1), lower, upper)


def build_piecewise_targets(
    values: Any,
    mask: Any,
    wavelengths: Any,
    train_positions: Any,
) -> SpectralTargetBundle:
    value_array, mask_array, wavelength_array = _spectral_inputs(
        values,
        mask,
        wavelengths,
        anchor_wavelength_nm=B2_ANCHOR_WAVELENGTH_NM,
    )
    _train_positions(train_positions, value_array.shape[0])
    log_values, log_mask = make_log_targets(value_array, mask_array)
    anchor_index = int(np.flatnonzero(wavelength_array == B2_ANCHOR_WAVELENGTH_NM)[0])
    (uv_start, uv_end), (visible_start, visible_end) = B2_SLOPE_WINDOWS_NM
    slope_uv = window_slopes(
        value_array,
        mask_array,
        wavelength_array,
        uv_start,
        uv_end,
        min_observed=B2_SLOPE_MIN_OBSERVED,
    )
    slope_vis = window_slopes(
        value_array,
        mask_array,
        wavelength_array,
        visible_start,
        visible_end,
        min_observed=B2_SLOPE_MIN_OBSERVED,
    )
    parameters = np.full((value_array.shape[0], 3), np.nan, dtype=float)
    parameter_mask = np.column_stack(
        [
            log_mask[:, anchor_index],
            np.isfinite(slope_uv),
            np.isfinite(slope_vis),
        ]
    )
    parameters[:, 0] = np.where(
        parameter_mask[:, 0], log_values[:, anchor_index], np.nan
    )
    parameters[:, 1] = np.where(parameter_mask[:, 1], slope_uv, np.nan)
    parameters[:, 2] = np.where(parameter_mask[:, 2], slope_vis, np.nan)
    return SpectralTargetBundle(
        baseline_id="two_slope_piecewise_exponential",
        parameters=parameters,
        parameter_mask=parameter_mask,
        parameter_names=("log_ag443", "S275-295", "S380-443"),
        fixed_payload={
            "anchor_wavelength_nm": B2_ANCHOR_WAVELENGTH_NM,
            "slope_windows_nm": tuple(
                wavelength for window in B2_SLOPE_WINDOWS_NM for wavelength in window
            ),
            "slope_min_observed": B2_SLOPE_MIN_OBSERVED,
        },
    )


def reconstruct_piecewise_log(
    parameters: Any,
    wavelengths: Any,
    *,
    clip: tuple[float, float] = E11_LOG_CLIP,
) -> np.ndarray:
    parameter_array = _parameter_array(parameters, 3)
    wavelength_array = np.asarray(wavelengths, dtype=float)
    if wavelength_array.ndim != 1:
        raise ValueError("wavelengths must be one-dimensional")
    lower_clip, upper_clip = _clip_bounds(clip)
    anchor = parameter_array[:, 0:1]
    if B2_RECONSTRUCTION_SLOPE_FLOOR != "zero_at_reconstruction_only":
        raise RuntimeError("Unsupported E11 B2 reconstruction slope policy")
    slope_uv = np.maximum(parameter_array[:, 1:2], 0.0)
    slope_vis = np.maximum(parameter_array[:, 2:3], 0.0)
    wavelength_grid = wavelength_array.reshape(1, -1)
    join_wavelength = float(B2_SLOPE_WINDOWS_NM[0][1])
    upper = anchor - slope_vis * (wavelength_grid - B2_ANCHOR_WAVELENGTH_NM)
    at_join = anchor - slope_vis * (join_wavelength - B2_ANCHOR_WAVELENGTH_NM)
    lower = at_join - slope_uv * (wavelength_grid - join_wavelength)
    return np.clip(
        np.where(wavelength_grid < join_wavelength, lower, upper),
        lower_clip,
        upper_clip,
    )


def _pca_inputs(log_y: Any, mask: Any) -> tuple[np.ndarray, np.ndarray]:
    log_array = np.asarray(log_y, dtype=np.float32)
    mask_array = np.asarray(mask, dtype=bool)
    if log_array.ndim != 2 or mask_array.shape != log_array.shape:
        raise ValueError("log_y and mask must be matching two-dimensional arrays")
    return log_array, mask_array


def fit_missing_aware_pca(
    log_y: Any,
    mask: Any,
    train_positions: Any,
    *,
    max_rank: int = B3_MAX_RANK,
    min_observed: int = B3_MIN_OBSERVED_WAVELENGTHS,
    max_iterations: int = B3_MAX_ITERATIONS,
    tolerance: float = B3_TOLERANCE,
    seed: int = B3_SVD_SEED,
) -> MissingAwarePCABasis:
    log_array, mask_array = _pca_inputs(log_y, mask)
    positions = _train_positions(train_positions, log_array.shape[0])
    rank = int(max_rank)
    minimum = int(min_observed)
    iterations = int(max_iterations)
    if rank < 1:
        raise ValueError("max_rank must be at least one")
    if minimum < 1:
        raise ValueError("min_observed must be at least one")
    if iterations < 1:
        raise ValueError("max_iterations must be at least one")
    if not np.isfinite(tolerance) or float(tolerance) < 0.0:
        raise ValueError("tolerance must be finite and non-negative")

    train_log = log_array[positions]
    train_mask = mask_array[positions] & np.isfinite(train_log)
    eligible = train_mask.sum(axis=1) >= minimum
    if not bool(eligible.any()):
        raise ValueError("PCA training fold has no rows meeting min_observed")
    fit_log = train_log[eligible]
    fit_mask = train_mask[eligible]
    counts = fit_mask.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError("PCA training fold has a wavelength with zero support")
    if rank > min(fit_log.shape):
        raise ValueError("max_rank exceeds eligible training matrix dimensions")

    mean_log = np.sum(np.where(fit_mask, fit_log, 0.0), axis=0) / counts
    completed = np.where(fit_mask, fit_log, mean_log).astype(np.float32)
    relative_change = float("inf")
    components: np.ndarray
    for iteration in range(1, iterations + 1):
        centered = completed - mean_log
        left, singular, components = randomized_svd(
            centered,
            n_components=rank,
            random_state=int(seed),
        )
        reconstructed = (left * singular) @ components + mean_log
        if not np.isfinite(reconstructed).all():
            raise ValueError("PCA fit produced a non-finite reconstructed matrix")
        old_missing = completed[~fit_mask].copy()
        completed[~fit_mask] = reconstructed[~fit_mask]
        denominator = max(float(np.linalg.norm(old_missing)), 1.0e-12)
        relative_change = float(
            np.linalg.norm(completed[~fit_mask] - old_missing) / denominator
        )
        if relative_change <= float(tolerance):
            break

    train_scores = (completed - mean_log) @ components.T
    if not np.isfinite(completed).all() or not np.isfinite(train_scores).all():
        raise ValueError("PCA fit produced non-finite completed values or scores")
    return MissingAwarePCABasis(
        mean_log=mean_log.astype(float),
        components=np.asarray(components, dtype=float),
        train_scores=np.asarray(train_scores, dtype=float),
        eligible_train_positions=positions[eligible],
        iterations_run=iteration,
        relative_missing_change=relative_change,
        max_rank=rank,
        min_observed=minimum,
        seed=int(seed),
    )


def reconstruct_pca_log(
    predicted_scores: Any,
    basis: MissingAwarePCABasis,
    *,
    rank: int,
    clip: tuple[float, float] = E11_LOG_CLIP,
) -> np.ndarray:
    score_array = np.asarray(predicted_scores, dtype=float)
    if score_array.ndim != 2:
        raise ValueError("predicted_scores must be two-dimensional")
    selected_rank = int(rank)
    if selected_rank < 1 or selected_rank > basis.components.shape[0]:
        raise ValueError("rank must be between one and the fitted PCA rank")
    if score_array.shape[1] < selected_rank:
        raise ValueError("predicted_scores do not contain the selected rank")
    if basis.mean_log.ndim != 1 or basis.components.ndim != 2:
        raise ValueError("PCA basis arrays have invalid dimensions")
    if basis.components.shape[1] != basis.mean_log.size:
        raise ValueError("PCA basis component and mean dimensions do not match")
    reconstructed = (
        basis.mean_log.reshape(1, -1)
        + score_array[:, :selected_rank] @ basis.components[:selected_rank]
    )
    if not np.isfinite(reconstructed).all():
        raise ValueError("PCA reconstruction contains non-finite values")
    lower, upper = _clip_bounds(clip)
    return np.clip(reconstructed, lower, upper)


def select_pca_rank(
    predicted_scores: Any,
    basis: MissingAwarePCABasis,
    validation_values: Any,
    validation_mask: Any,
    *,
    candidate_ranks: tuple[int, ...] = B3_CANDIDATE_RANKS,
) -> tuple[int, list[dict[str, int | float]]]:
    values = np.asarray(validation_values, dtype=float)
    mask = np.asarray(validation_mask, dtype=bool)
    scores = np.asarray(predicted_scores, dtype=float)
    if values.ndim != 2 or mask.shape != values.shape:
        raise ValueError(
            "validation_values and validation_mask must be matching two-dimensional arrays"
        )
    if scores.ndim != 2 or scores.shape[0] != values.shape[0]:
        raise ValueError("predicted_scores must have one row per validation row")
    ranks = tuple(sorted({int(value) for value in candidate_ranks}))
    if not ranks:
        raise ValueError("candidate_ranks must not be empty")

    rows: list[dict[str, int | float]] = []
    for candidate_rank in ranks:
        reconstructed_log = reconstruct_pca_log(scores, basis, rank=candidate_rank)
        reconstructed_values = np.maximum(np.exp(reconstructed_log) - 1.0e-8, 0.0)
        valid = mask & np.isfinite(values) & np.isfinite(reconstructed_values)
        n_observed = int(valid.sum())
        rmse = float("nan")
        if n_observed:
            rmse = float(
                np.sqrt(np.mean((reconstructed_values[valid] - values[valid]) ** 2))
            )
        rows.append(
            {
                "rank": candidate_rank,
                "validation_rmse": rmse,
                "n_observed_cells": n_observed,
            }
        )

    eligible_rows = [row for row in rows if np.isfinite(row["validation_rmse"])]
    if not eligible_rows:
        raise ValueError("PCA rank selection has no observed validation cells")
    selected = min(
        eligible_rows, key=lambda row: (float(row["validation_rmse"]), int(row["rank"]))
    )
    return int(selected["rank"]), rows


__all__ = [
    "MissingAwarePCABasis",
    "SpectralTargetBundle",
    "build_piecewise_targets",
    "build_scaled_shape_targets",
    "fit_missing_aware_pca",
    "reconstruct_pca_log",
    "reconstruct_piecewise_log",
    "reconstruct_scaled_shape_log",
    "select_pca_rank",
]
