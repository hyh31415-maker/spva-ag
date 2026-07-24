from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

SENTINEL_VALUES: tuple[float, ...] = (-9999.0, -999.0, -99999.0, 99999.0)


def replace_sentinels_with_nan(values: Any, sentinels: tuple[float, ...] = SENTINEL_VALUES) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    for sentinel in sentinels:
        out[np.isclose(out, sentinel, rtol=0.0, atol=0.0)] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out


@dataclass(frozen=True)
class TrainFoldStandardizer:
    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray

    @classmethod
    def fit(cls, values: Any, train_positions: Any) -> "TrainFoldStandardizer":
        arr = replace_sentinels_with_nan(values)
        positions = np.asarray(train_positions, dtype=int)
        train = arr[positions]
        medians = np.nanmedian(train, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        filled = np.where(np.isfinite(train), train, medians.reshape(1, -1))
        means = np.nanmean(filled, axis=0)
        scales = np.nanstd(filled, axis=0)
        scales = np.where(np.isfinite(scales) & (scales > 1.0e-6), scales, 1.0)
        means = np.where(np.isfinite(means), means, 0.0)
        return cls(medians=medians.astype(float), means=means.astype(float), scales=scales.astype(float))

    def transform(self, values: Any) -> np.ndarray:
        arr = replace_sentinels_with_nan(values)
        filled = np.where(np.isfinite(arr), arr, self.medians.reshape(1, -1))
        out = (filled - self.means.reshape(1, -1)) / self.scales.reshape(1, -1)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def make_log_targets(values: Any, observed_mask: Any, *, epsilon: float = 1.0e-8) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(values, dtype=np.float32)
    observed = np.asarray(observed_mask, dtype=bool)
    mask = observed & np.isfinite(y) & (y > 0)
    safe = np.where(mask, y, 1.0).astype(np.float32)
    log_y = np.log(safe + np.float32(epsilon)).astype(np.float32)
    return log_y, mask


def inverse_log_predictions(prediction_log: Any, *, epsilon: float = 1.0e-8) -> np.ndarray:
    pred = np.asarray(prediction_log, dtype=float)
    return np.clip(np.exp(pred) - float(epsilon), 0.0, None)


def masked_regression_metrics(
    y_true: Any,
    y_pred: Any,
    observed_mask: Any,
    *,
    baseline: Any | None = None,
) -> dict[str, float | int | str]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mask = np.asarray(observed_mask, dtype=bool) & np.isfinite(true) & np.isfinite(pred)
    n = int(mask.sum())
    if n == 0:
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
    residual = pred[mask] - true[mask]
    mse = float(np.mean(residual**2))
    mae = float(np.mean(np.abs(residual)))
    bias = float(np.mean(residual))
    target = true[mask]
    variance = float(np.var(target))
    if n < 2:
        r2 = float("nan")
        r2_status = "unavailable"
    elif variance <= 1.0e-12:
        r2 = float("nan")
        r2_status = "low_variance_unavailable"
    else:
        r2 = 1.0 - mse / variance
        r2_status = "ok"
    skill = float("nan")
    skill_status = "unavailable"
    if baseline is not None:
        base = np.asarray(baseline, dtype=float)
        if base.shape != true.shape:
            base = np.broadcast_to(base.reshape(1, -1), true.shape)
        base_mask = mask & np.isfinite(base)
        if bool(base_mask.any()):
            base_mse = float(np.mean((base[base_mask] - true[base_mask]) ** 2))
            if base_mse > 1.0e-12:
                skill = 1.0 - mse / base_mse
                skill_status = "ok"
            else:
                skill_status = "low_variance_unavailable"
    return {
        "n_observed_cells": n,
        "rmse": float(np.sqrt(mse)),
        "mae": mae,
        "bias": bias,
        "r2": float(r2),
        "r2_status": r2_status,
        "skill_vs_train_mean": float(skill),
        "skill_status": skill_status,
    }


__all__ = [
    "SENTINEL_VALUES",
    "TrainFoldStandardizer",
    "inverse_log_predictions",
    "make_log_targets",
    "masked_regression_metrics",
    "replace_sentinels_with_nan",
]
