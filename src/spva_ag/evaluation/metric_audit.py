from __future__ import annotations

from typing import Any

import numpy as np

_VARIANCE_TOLERANCE = 1.0e-12
_DEFAULT_SLOPE_MIN_OBSERVED = 6


def _broadcast_baseline(baseline: Any, shape: tuple[int, ...]) -> np.ndarray:
    base = np.asarray(baseline, dtype=float)
    if base.shape == shape:
        return base
    if base.ndim == 0:
        return np.full(shape, float(base), dtype=float)
    if len(shape) == 2 and base.ndim == 1 and base.shape[0] == shape[1]:
        return np.broadcast_to(base.reshape(1, -1), shape).astype(float, copy=False)
    if len(shape) == 2 and base.ndim == 1 and base.shape[0] == shape[0]:
        return np.broadcast_to(base.reshape(-1, 1), shape).astype(float, copy=False)
    return np.broadcast_to(base, shape).astype(float, copy=False)


def _empty_metric_payload() -> dict[str, object]:
    return {
        "n_observed_cells": 0,
        "rmse": float("nan"),
        "mae": float("nan"),
        "bias": float("nan"),
        "r2": float("nan"),
        "r2_status": "unavailable",
        "skill_vs_train_mean": float("nan"),
        "skill_status": "unavailable",
    }


def independent_masked_metrics(
    y_true: Any,
    y_pred: Any,
    mask: Any,
    baseline: Any | None = None,
) -> dict[str, object]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    observed = np.asarray(mask, dtype=bool)
    valid = observed & np.isfinite(true) & np.isfinite(pred)
    n_observed = int(valid.sum())
    if n_observed == 0:
        return _empty_metric_payload()

    residual = pred[valid] - true[valid]
    squared_error = residual**2
    mse = float(np.mean(squared_error))
    mae = float(np.mean(np.abs(residual)))
    bias = float(np.mean(residual))

    target = true[valid]
    target_centered = target - float(np.mean(target))
    sse = float(np.sum(squared_error))
    sst = float(np.sum(target_centered**2))
    if n_observed < 2:
        r2 = float("nan")
        r2_status = "unavailable"
    elif sst <= _VARIANCE_TOLERANCE:
        r2 = float("nan")
        r2_status = "low_variance_unavailable"
    else:
        r2 = 1.0 - (sse / sst)
        r2_status = "ok"

    skill = float("nan")
    skill_status = "unavailable"
    if baseline is not None:
        base = _broadcast_baseline(baseline, true.shape)
        baseline_valid = valid & np.isfinite(base)
        if bool(baseline_valid.any()):
            model_mse = float(np.mean((pred[baseline_valid] - true[baseline_valid]) ** 2))
            baseline_mse = float(np.mean((base[baseline_valid] - true[baseline_valid]) ** 2))
            if baseline_mse <= _VARIANCE_TOLERANCE:
                skill_status = "low_variance_unavailable"
            else:
                skill = 1.0 - (model_mse / baseline_mse)
                skill_status = "ok"

    return {
        "n_observed_cells": n_observed,
        "rmse": float(np.sqrt(mse)),
        "mae": mae,
        "bias": bias,
        "r2": float(r2),
        "r2_status": r2_status,
        "skill_vs_train_mean": float(skill),
        "skill_status": skill_status,
    }


def window_slopes(
    values: Any,
    mask: Any,
    wavelengths: Any,
    start_nm: int,
    end_nm: int,
    min_observed: int = _DEFAULT_SLOPE_MIN_OBSERVED,
    min_span_fraction: float = 0.0,
) -> np.ndarray:
    if not 0.0 <= float(min_span_fraction) <= 1.0:
        raise ValueError("min_span_fraction must be between zero and one")
    value_array = np.asarray(values, dtype=float)
    if value_array.ndim == 1:
        value_array = value_array.reshape(1, -1)
    observed = np.asarray(mask, dtype=bool)
    if observed.ndim == 1:
        observed = observed.reshape(1, -1)
    wavelength_array = np.asarray(wavelengths, dtype=float)

    window = (wavelength_array >= float(start_nm)) & (wavelength_array <= float(end_nm))
    x_window = wavelength_array[window]
    y_window = value_array[:, window]
    mask_window = observed[:, window]
    out = np.full(value_array.shape[0], np.nan, dtype=float)
    if x_window.size == 0:
        return out

    for row_index in range(y_window.shape[0]):
        valid = mask_window[row_index] & np.isfinite(y_window[row_index]) & (y_window[row_index] > 0.0)
        if int(valid.sum()) < int(min_observed):
            continue
        x_valid = x_window[valid]
        required_span = float(min_span_fraction) * float(end_nm - start_nm)
        if float(np.max(x_valid) - np.min(x_valid)) < required_span:
            continue
        y_valid = np.log(y_window[row_index, valid])
        x_mean = float(np.mean(x_valid))
        y_mean = float(np.mean(y_valid))
        numerator = float(np.sum((x_valid - x_mean) * (y_valid - y_mean)))
        denominator = float(np.sum((x_valid - x_mean) ** 2))
        if denominator <= 0.0:
            continue
        out[row_index] = -(numerator / denominator)
    return out


def _slope_baseline(
    baseline: Any,
    mask: Any,
    wavelengths: Any,
    start_nm: int,
    end_nm: int,
    min_observed: int,
    min_span_fraction: float,
) -> np.ndarray:
    base = np.asarray(baseline, dtype=float)
    wavelength_array = np.asarray(wavelengths, dtype=float)
    if base.ndim == 0:
        return np.asarray([[float(base)]], dtype=float)
    if base.shape == wavelength_array.shape:
        observed = np.asarray(mask, dtype=bool)
        if observed.ndim == 1:
            observed = observed.reshape(1, -1)
        repeated = np.broadcast_to(base.reshape(1, -1), observed.shape)
        return window_slopes(
            repeated,
            observed,
            wavelength_array,
            start_nm,
            end_nm,
            min_observed=min_observed,
            min_span_fraction=min_span_fraction,
        ).reshape(-1, 1)
    if base.ndim >= 1 and base.shape[-1] == wavelength_array.shape[0]:
        slope_values = window_slopes(
            base,
            mask,
            wavelength_array,
            start_nm,
            end_nm,
            min_observed=min_observed,
            min_span_fraction=min_span_fraction,
        )
        return slope_values.reshape(-1, 1)
    return base.reshape(-1, 1) if base.ndim == 1 else base


def independent_slope_metrics(
    y_true: Any,
    y_pred: Any,
    mask: Any,
    wavelengths: Any,
    start_nm: int,
    end_nm: int,
    *,
    baseline: Any | None = None,
    min_observed: int = _DEFAULT_SLOPE_MIN_OBSERVED,
    min_span_fraction: float = 0.0,
) -> dict[str, object]:
    true_slopes = window_slopes(
        y_true,
        mask,
        wavelengths,
        start_nm,
        end_nm,
        min_observed=min_observed,
        min_span_fraction=min_span_fraction,
    )
    pred_slopes = window_slopes(
        y_pred,
        mask,
        wavelengths,
        start_nm,
        end_nm,
        min_observed=min_observed,
        min_span_fraction=min_span_fraction,
    )
    slope_mask = np.isfinite(true_slopes) & np.isfinite(pred_slopes)
    baseline_slopes = None
    if baseline is not None:
        baseline_slopes = _slope_baseline(
            baseline,
            mask,
            wavelengths,
            start_nm,
            end_nm,
            min_observed,
            min_span_fraction,
        )
    return independent_masked_metrics(
        true_slopes.reshape(-1, 1),
        pred_slopes.reshape(-1, 1),
        slope_mask.reshape(-1, 1),
        baseline=baseline_slopes,
    )


def metric_formula_contract() -> dict[str, object]:
    return {
        "support_rule": "observed_mask_and_finite_prediction_and_observation_only",
        "bias": "mean(prediction - observation)",
        "r2": {
            "formula": "1 - sum((pred-obs)^2) / sum((obs-mean(obs))^2)",
            "status_when_n_lt_2": "unavailable",
            "status_when_low_variance": "low_variance_unavailable",
        },
        "skill_vs_train_mean": {
            "formula": "1 - model_mse / baseline_mse",
            "same_cell_requirement": "model and baseline MSE use the same supported cells",
            "status_when_baseline_missing": "unavailable",
            "status_when_low_variance": "low_variance_unavailable",
        },
        "slope": {
            "formula": "negative ordinary least-squares coefficient of ln(ag) vs wavelength_nm",
            "min_observed_default": _DEFAULT_SLOPE_MIN_OBSERVED,
        },
    }


__all__ = [
    "independent_masked_metrics",
    "independent_slope_metrics",
    "metric_formula_contract",
    "window_slopes",
]
