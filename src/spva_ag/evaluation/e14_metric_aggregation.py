"""Independent, preregistered aggregation primitives for E14.

This module is deliberately prediction-source agnostic.  It accepts arrays in
memory, emits aggregate-only dictionaries, and never writes observations,
predictions, or group labels.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import yaml

from spva_ag.evaluation.e11_metrics import (
    load_reference_metric_tables,
    split_positions_from_reference,
)
from spva_ag.evaluation.e13_audit import (
    _authority_from_e01,
    _load_checkpoint_for_split,
    cruise_labels,
    profile_labels,
)
from spva_ag.evaluation.frozen_checkpoint import predict_frozen_checkpoint
from spva_ag.evaluation.metric_audit import independent_slope_metrics, window_slopes
from spva_ag.experiments.e11_domain_baselines import sha256_file
from spva_ag.training.dataset import load_model_view


OK = "ok"
UNAVAILABLE = "unavailable"
LOW_VARIANCE_UNAVAILABLE = "low_variance_unavailable"
ALLOWED_GROUP_KINDS = frozenset({"profile", "cruise_experiment", "source_group"})
FORBIDDEN_OUTPUT_TOKENS = frozenset(
    {
        "sample_id",
        "profile_id",
        "cruise_id",
        "experiment_id",
        "source_id",
        "doi",
        "group_id",
        "sample_label",
        "profile_label",
        "cruise_label",
        "experiment_label",
        "source_label",
        "group_label",
        "observation",
        "prediction",
        "target",
        "y_true",
        "y_pred",
    }
)
METRIC_NAMES = ("rmse", "mae", "bias", "r2", "skill_vs_train_mean")
E14_EXPERIMENT_ID = "E14_metric_aggregation_sensitivity"
E14_VERSION = "v2"
E14_SPLITS = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
E14_MODELS = ("full_spva_v1", "c0", "plain_mlp", "random_forest", "xgboost")
AUTHORIZED_MODELS = ("full_spva_v1", "c0")
OUTPUT_FILENAMES = (
    "e14_metrics.csv",
    "e14_group_macros.csv",
    "e14_wavelength_equalized.csv",
    "e14_claim_stability.csv",
    "e14_support_status.csv",
    "e14_reference_reconciliation.csv",
    "e14_decision_report.md",
    "e14_run_manifest.json",
)
METRIC_COLUMNS = (
    "formal_split",
    "model_id",
    "scale",
    "diagnostic_kind",
    "diagnostic_name",
    "aggregation",
    "summary_statistic",
    "n_units",
    "n_observed_cells",
    *METRIC_NAMES,
    "r2_status",
    "skill_status",
)
GROUP_COLUMNS = (
    "formal_split",
    "model_id",
    "scale",
    "diagnostic_kind",
    "diagnostic_name",
    "group_kind",
    "status",
    "reason",
    "n_groups",
    "n_groups_empty",
    "n_groups_low_variance",
    *METRIC_NAMES,
)
WAVELENGTH_COLUMNS = (
    "formal_split",
    "model_id",
    "scale",
    "aggregation",
    "n_wavelengths_total",
    "n_wavelengths_observed",
    *METRIC_NAMES,
    "r2_status",
    "skill_status",
    "wavelength_centered_r2",
    "wavelength_centered_r2_status",
)
CLAIM_COLUMNS = ("claim_id", "status", "reason", "required_views", "observed_signs")
SUPPORT_COLUMNS = (
    "formal_split",
    "model_id",
    "scale",
    "aggregation",
    "status",
    "count",
)
RECONCILIATION_COLUMNS = (
    "formal_split",
    "model_id",
    "metric",
    "actual",
    "reference",
    "abs_difference",
    "status",
)
KEY_BANDS = (275, 350, 380, 443)
SLOPE_WINDOWS = (("S275-295", 275, 295), ("S380-443", 380, 443))


class E14EvaluationError(ValueError):
    """Raised when an immutable E14 execution contract is violated."""


@dataclass(frozen=True)
class E14Config:
    project_root: Path
    source_config_path: Path
    source_config_sha256: str
    e01_manifest: Path
    output_root: Path
    variance_epsilon: float
    min_r2_observed_cells: int
    min_spectrum_r2_wavelengths: int


@dataclass(frozen=True)
class E14Result:
    status: str
    output_root: Path
    manifest_path: Path
    report_path: Path


def _arrays(y_true: Any, y_pred: Any, mask: Any) -> tuple[np.ndarray, ...]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    observed = np.asarray(mask, dtype=bool)
    if true.ndim != 2 or true.shape != pred.shape or true.shape != observed.shape:
        raise ValueError("y_true, y_pred, and mask must be same-shaped 2-D arrays")
    return true, pred, observed


def _baseline_array(baseline: Any | None, shape: tuple[int, int]) -> np.ndarray | None:
    if baseline is None:
        return None
    value = np.asarray(baseline, dtype=float)
    if value.ndim == 0:
        return np.full(shape, float(value))
    if value.shape == (shape[1],):
        return np.broadcast_to(value[None, :], shape)
    if value.shape == shape:
        return value
    raise ValueError("baseline must be scalar, per-wavelength, or match target shape")


def masked_metrics(
    y_true: Any,
    y_pred: Any,
    mask: Any,
    *,
    baseline: Any | None = None,
    variance_epsilon: float = 1.0e-12,
    min_r2_observed: int = 2,
) -> dict[str, object]:
    """Compute the E01-compatible core metrics on observed finite cells only."""

    true, pred, observed = _arrays(y_true, y_pred, mask)
    valid = observed & np.isfinite(true) & np.isfinite(pred)
    n = int(valid.sum())
    empty = {
        "n_observed_cells": n,
        "rmse": float("nan"),
        "mae": float("nan"),
        "bias": float("nan"),
        "r2": float("nan"),
        "r2_status": UNAVAILABLE,
        "skill_vs_train_mean": float("nan"),
        "skill_status": UNAVAILABLE,
    }
    if n == 0:
        return empty

    residual = pred[valid] - true[valid]
    squared = residual**2
    target = true[valid]
    sst = float(np.sum((target - np.mean(target)) ** 2))
    result = dict(empty)
    result.update(
        rmse=float(np.sqrt(np.mean(squared))),
        mae=float(np.mean(np.abs(residual))),
        bias=float(np.mean(residual)),
    )
    if n < min_r2_observed:
        pass
    elif sst <= variance_epsilon:
        result["r2_status"] = LOW_VARIANCE_UNAVAILABLE
    else:
        result["r2"] = float(1.0 - np.sum(squared) / sst)
        result["r2_status"] = OK

    base = _baseline_array(baseline, true.shape)
    if base is not None:
        skill_valid = valid & np.isfinite(base)
        if bool(skill_valid.any()):
            model_mse = float(np.mean((pred[skill_valid] - true[skill_valid]) ** 2))
            base_mse = float(np.mean((base[skill_valid] - true[skill_valid]) ** 2))
            if base_mse <= variance_epsilon:
                result["skill_status"] = LOW_VARIANCE_UNAVAILABLE
            else:
                result["skill_vs_train_mean"] = float(1.0 - model_mse / base_mse)
                result["skill_status"] = OK
    return result


def metrics_on_scale(
    y_true_ag: Any,
    y_pred_ag: Any,
    mask: Any,
    *,
    scale: str,
    baseline_ag: Any | None = None,
    variance_epsilon: float = 1.0e-12,
    min_r2_observed: int = 2,
) -> dict[str, object]:
    """Compute metrics on original ``ag`` or natural-log ``ln_ag`` scale."""

    true, pred, observed = _arrays(y_true_ag, y_pred_ag, mask)
    base = _baseline_array(baseline_ag, true.shape)
    if scale == "original_ag":
        transformed_true, transformed_pred, transformed_base = true, pred, base
    elif scale == "natural_log_ag":
        invalid = observed & ((true <= 0.0) | (pred <= 0.0))
        if bool(invalid.any()):
            raise ValueError(
                "observed ag values and predictions must be positive for ln scale"
            )
        transformed_true = np.where(observed, np.log(true), np.nan)
        transformed_pred = np.where(observed, np.log(pred), np.nan)
        transformed_base = (
            None if base is None else np.where(base > 0.0, np.log(base), np.nan)
        )
    else:
        raise ValueError("scale must be 'original_ag' or 'natural_log_ag'")
    result = masked_metrics(
        transformed_true,
        transformed_pred,
        observed,
        baseline=transformed_base,
        variance_epsilon=variance_epsilon,
        min_r2_observed=min_r2_observed,
    )
    result["scale"] = scale
    return result


def equal_wavelength_macro(
    y_true: Any,
    y_pred: Any,
    mask: Any,
    *,
    baseline: Any | None = None,
    variance_epsilon: float = 1.0e-12,
    min_r2_observed: int = 2,
) -> dict[str, object]:
    """Average wavelength-wise metrics, giving each available wavelength once."""

    true, pred, observed = _arrays(y_true, y_pred, mask)
    base = _baseline_array(baseline, true.shape)
    rows = []
    for column in range(true.shape[1]):
        rows.append(
            masked_metrics(
                true[:, column : column + 1],
                pred[:, column : column + 1],
                observed[:, column : column + 1],
                baseline=None if base is None else base[:, column : column + 1],
                variance_epsilon=variance_epsilon,
                min_r2_observed=min_r2_observed,
            )
        )
    out: dict[str, object] = {
        "aggregation": "equal_wavelength_macro",
        "n_wavelengths_total": true.shape[1],
        "n_wavelengths_observed": sum(int(row["n_observed_cells"]) > 0 for row in rows),
    }
    for metric in METRIC_NAMES:
        values = [float(row[metric]) for row in rows if np.isfinite(float(row[metric]))]
        out[metric] = float(np.mean(values)) if values else float("nan")
        out[f"{metric}_available_count"] = len(values)
        out[f"{metric}_status"] = OK if values else UNAVAILABLE
    return out


def per_spectrum_summary(
    y_true: Any,
    y_pred: Any,
    mask: Any,
    *,
    variance_epsilon: float = 1.0e-12,
    min_r2_observed: int = 6,
) -> list[dict[str, object]]:
    """Return aggregate distribution summaries; never return spectrum rows."""

    true, pred, observed = _arrays(y_true, y_pred, mask)
    rows = [
        masked_metrics(
            true[i : i + 1],
            pred[i : i + 1],
            observed[i : i + 1],
            variance_epsilon=variance_epsilon,
            min_r2_observed=min_r2_observed,
        )
        for i in range(true.shape[0])
    ]
    output: list[dict[str, object]] = []
    for metric in ("rmse", "mae", "bias", "r2"):
        values = np.asarray([row[metric] for row in rows], dtype=float)
        available = values[np.isfinite(values)]
        summary = {
            "metric": metric,
            "n_total": len(rows),
            "n_available": int(available.size),
        }
        for name, q in (("q25", 0.25), ("median", 0.5), ("q75", 0.75), ("q90", 0.9)):
            summary[name] = (
                float(np.quantile(available, q)) if available.size else float("nan")
            )
        summary["mean"] = float(np.mean(available)) if available.size else float("nan")
        summary["status"] = OK if available.size else UNAVAILABLE
        output.append(summary)
    return output


def group_macro(
    y_true: Any,
    y_pred: Any,
    mask: Any,
    group_labels: Sequence[object],
    *,
    group_kind: str,
    baseline: Any | None = None,
    variance_epsilon: float = 1.0e-12,
    min_r2_observed: int = 2,
    source_family_mapping_frozen: bool = False,
) -> dict[str, object]:
    """Average each group metric once without exposing group labels."""

    true, pred, observed = _arrays(y_true, y_pred, mask)
    base = _baseline_array(baseline, true.shape)
    labels = np.asarray(group_labels, dtype=object)
    if labels.shape != (true.shape[0],):
        raise ValueError("group_labels must contain one label per spectrum")
    if group_kind == "source_family" and not source_family_mapping_frozen:
        return {
            "aggregation": "source_family_macro",
            "status": UNAVAILABLE,
            "reason": "frozen_non_target_source_family_mapping_absent",
            "n_groups": 0,
        }
    if group_kind not in ALLOWED_GROUP_KINDS and group_kind != "source_family":
        raise ValueError("group kind is not preregistered or may be target-derived")
    if any(
        label is None or (isinstance(label, float) and np.isnan(label))
        for label in labels
    ):
        raise ValueError("group labels must be complete")

    # Equality partitions, not label values, define the result. Build them in
    # one pass so high-cardinality profile hashes do not create O(n * groups)
    # formal-evaluation work.
    partition_map: dict[object, list[int]] = {}
    for index, label in enumerate(labels):
        try:
            partition_map.setdefault(label, []).append(index)
        except TypeError as exc:
            raise ValueError("group labels must be hashable scalar values") from exc
    partitions = list(partition_map.values())
    rows = [
        masked_metrics(
            true[idx],
            pred[idx],
            observed[idx],
            baseline=None if base is None else base[idx],
            variance_epsilon=variance_epsilon,
            min_r2_observed=min_r2_observed,
        )
        for idx in (np.asarray(partition, dtype=int) for partition in partitions)
    ]
    out: dict[str, object] = {
        "aggregation": f"{group_kind}_macro",
        "status": OK if rows else UNAVAILABLE,
        "n_groups": len(rows),
        "n_groups_empty": sum(int(row["n_observed_cells"]) == 0 for row in rows),
        "n_groups_low_variance": sum(
            row["r2_status"] == LOW_VARIANCE_UNAVAILABLE for row in rows
        ),
    }
    for metric in METRIC_NAMES:
        values = [float(row[metric]) for row in rows if np.isfinite(float(row[metric]))]
        out[metric] = float(np.mean(values)) if values else float("nan")
        out[f"{metric}_available_count"] = len(values)
    return out


def wavelength_centered_r2(
    y_true: Any,
    y_pred: Any,
    mask: Any,
    train_wavelength_mean: Any,
    *,
    variance_epsilon: float = 1.0e-12,
) -> dict[str, object]:
    """R2 using train-fold wavelength means as the fixed denominator center."""

    true, pred, observed = _arrays(y_true, y_pred, mask)
    center = _baseline_array(train_wavelength_mean, true.shape)
    assert center is not None
    valid = observed & np.isfinite(true) & np.isfinite(pred) & np.isfinite(center)
    n = int(valid.sum())
    if n < 2:
        return {"n_observed_cells": n, "r2": float("nan"), "r2_status": UNAVAILABLE}
    denominator = float(np.sum((true[valid] - center[valid]) ** 2))
    if denominator <= variance_epsilon:
        return {
            "n_observed_cells": n,
            "r2": float("nan"),
            "r2_status": LOW_VARIANCE_UNAVAILABLE,
        }
    numerator = float(np.sum((pred[valid] - true[valid]) ** 2))
    return {"n_observed_cells": n, "r2": 1.0 - numerator / denominator, "r2_status": OK}


def validate_aggregate_output(rows: Sequence[Mapping[str, object]]) -> None:
    """Reject identifier-bearing aggregate schemas before serialization."""

    for row in rows:
        lowered = {str(key).lower() for key in row}
        forbidden = (lowered & FORBIDDEN_OUTPUT_TOKENS) | {
            key
            for key in lowered
            if (key.endswith("_id") and key not in {"model_id", "claim_id"})
            or key.endswith("_identifier")
        }
        if forbidden:
            raise ValueError(
                f"raw identifier columns are forbidden: {sorted(forbidden)}"
            )


def output_schema_contract() -> dict[str, tuple[str, ...]]:
    """Tracked, aggregate-only schemas frozen before replay."""

    return {
        "metric_rows": (
            "split",
            "model",
            "scale",
            "aggregation",
            *METRIC_NAMES,
            "r2_status",
            "skill_status",
        ),
        "macro_summaries": (
            "split",
            "model",
            "scale",
            "aggregation",
            "n_groups",
            *METRIC_NAMES,
        ),
        "rank_sign_comparisons": (
            "split",
            "comparison",
            "aggregation",
            "metric",
            "sign",
            "status",
        ),
        "support_status_counts": ("split", "model", "aggregation", "status", "count"),
    }


def load_e14_config(
    path: str | Path,
    *,
    project_root: str | Path | None = None,
) -> E14Config:
    source = Path(path)
    root = (
        Path(project_root).resolve()
        if project_root is not None
        else source.resolve().parents[2]
    )
    source = source if source.is_absolute() else root / source
    if not source.is_file():
        raise E14EvaluationError("E14 config is missing")
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise E14EvaluationError("E14 config must contain a mapping")
    if any(Path(value).is_absolute() for value in _string_values(payload)):
        raise E14EvaluationError("E14 config cannot contain absolute paths")
    if (
        payload.get("experiment_id") != E14_EXPERIMENT_ID
        or payload.get("version") != E14_VERSION
    ):
        raise E14EvaluationError("E14 experiment identity mismatch")
    execution = _mapping(payload, "execution")
    models = _mapping(payload, "models")
    metrics = _mapping(payload, "metrics")
    outputs = _mapping(payload, "outputs")
    reference = _mapping(payload, "reference")
    if execution.get("formal_test_replay_authorized") is not True:
        raise E14EvaluationError("E14 formal replay must be explicitly authorized")
    if execution.get("inference_batch_policy") != "checkpoint_native":
        raise E14EvaluationError("E14 inference batch policy must be checkpoint_native")
    if execution.get("prediction_cache") != "forbidden":
        raise E14EvaluationError("E14 prediction caches must remain forbidden")
    if tuple(execution.get("formal_split_order", ())) != E14_SPLITS:
        raise E14EvaluationError("E14 formal split order mismatch")
    for model in AUTHORIZED_MODELS:
        if (
            not isinstance(models.get(model), Mapping)
            or models[model].get("status") != "replay_authorized"
        ):
            raise E14EvaluationError(
                f"E14 authorized model declaration mismatch: {model}"
            )
    for model in ("plain_mlp", "random_forest", "xgboost"):
        if (
            not isinstance(models.get(model), Mapping)
            or models[model].get("status") != UNAVAILABLE
        ):
            raise E14EvaluationError(
                f"E14 unavailable model declaration mismatch: {model}"
            )
    output_root = Path(str(outputs.get("root", "")))
    expected_root = Path(
        f"outputs/supplementary_experiments/{E14_EXPERIMENT_ID}/{E14_VERSION}"
    )
    if (
        output_root != expected_root
        or tuple(outputs.get("exact_filenames", ())) != OUTPUT_FILENAMES
    ):
        raise E14EvaluationError("E14 output contract mismatch")
    return E14Config(
        project_root=root,
        source_config_path=Path(source.resolve().relative_to(root).as_posix()),
        source_config_sha256=sha256_file(source),
        e01_manifest=Path(str(reference.get("e01_manifest", ""))),
        output_root=output_root,
        variance_epsilon=float(metrics.get("variance_epsilon")),
        min_r2_observed_cells=int(metrics.get("min_r2_observed_cells")),
        min_spectrum_r2_wavelengths=int(metrics.get("min_spectrum_r2_wavelengths")),
    )


def _mapping(payload: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise E14EvaluationError(f"E14 config requires mapping section: {key}")
    return value


def _string_values(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [item for child in value.values() for item in _string_values(child)]
    if isinstance(value, (list, tuple)):
        return [item for child in value for item in _string_values(child)]
    return []


def validate_e01_authority(config: E14Config) -> dict[str, object]:
    """Validate every E01-recorded artifact hash and return a stable fingerprint."""

    manifest = config.project_root / config.e01_manifest
    if not manifest.is_file():
        raise E14EvaluationError("E01 authority manifest is missing")
    authority = _authority_from_e01(
        project_root=config.project_root,
        e01_manifest=config.e01_manifest,
    )
    return {
        **authority,
        "e01_manifest_sha256": sha256_file(manifest),
        "e14_config_sha256": config.source_config_sha256,
        "fingerprint": hashlib.sha256(
            json.dumps(
                {
                    "authority": authority["fingerprint"],
                    "manifest": sha256_file(manifest),
                    "config": config.source_config_sha256,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
    }


def _train_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    masked = np.where(mask, values, np.nan)
    with np.errstate(invalid="ignore"):
        baseline = np.nanmean(masked, axis=0)
    baseline[~np.isfinite(masked).any(axis=0)] = np.nan
    return baseline


def _scale_arrays(
    true: np.ndarray,
    pred: np.ndarray,
    baseline: np.ndarray,
    mask: np.ndarray,
    scale: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if scale == "original_ag":
        return true, pred, baseline
    if bool((mask & ((true <= 0) | (pred <= 0))).any()):
        raise E14EvaluationError("E14 log scale received nonpositive observed support")
    return np.log(true), np.log(pred), np.log(baseline)


def _pooled_row(
    *,
    split: str,
    model: str,
    scale: str,
    true: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    baseline: np.ndarray,
    config: E14Config,
    diagnostic_kind: str = "full_spectrum",
    diagnostic_name: str = "275-500",
) -> dict[str, object]:
    metric = metrics_on_scale(
        true,
        pred,
        mask,
        scale=scale,
        baseline_ag=baseline,
        variance_epsilon=config.variance_epsilon,
        min_r2_observed=config.min_r2_observed_cells,
    )
    return {
        "formal_split": split,
        "model_id": model,
        "scale": scale,
        "diagnostic_kind": diagnostic_kind,
        "diagnostic_name": diagnostic_name,
        "aggregation": "pooled_observed_cell",
        "summary_statistic": "direct",
        "n_units": int(true.shape[0]),
        **{
            column: metric[column]
            for column in (
                "n_observed_cells",
                *METRIC_NAMES,
                "r2_status",
                "skill_status",
            )
        },
    }


def _per_spectrum_rows(
    *,
    split: str,
    model: str,
    scale: str,
    true: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    baseline: np.ndarray,
    config: E14Config,
) -> list[dict[str, object]]:
    scaled_true, scaled_pred, _ = _scale_arrays(true, pred, baseline, mask, scale)
    summaries = per_spectrum_summary(
        scaled_true,
        scaled_pred,
        mask,
        variance_epsilon=config.variance_epsilon,
        min_r2_observed=config.min_spectrum_r2_wavelengths,
    )
    by_metric = {str(row["metric"]): row for row in summaries}
    rows = []
    for statistic in ("mean", "median", "q25", "q75", "q90"):
        rows.append(
            {
                "formal_split": split,
                "model_id": model,
                "scale": scale,
                "diagnostic_kind": "full_spectrum",
                "diagnostic_name": "275-500",
                "aggregation": "per_spectrum",
                "summary_statistic": statistic,
                "n_units": int(true.shape[0]),
                "n_observed_cells": int(mask.sum()),
                "rmse": by_metric["rmse"][statistic],
                "mae": by_metric["mae"][statistic],
                "bias": by_metric["bias"][statistic],
                "r2": by_metric["r2"][statistic],
                "skill_vs_train_mean": np.nan,
                "r2_status": by_metric["r2"]["status"],
                "skill_status": UNAVAILABLE,
            }
        )
    return rows


def _group_rows_for_arrays(
    *,
    split: str,
    model: str,
    scale: str,
    diagnostic_kind: str,
    diagnostic_name: str,
    true: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    baseline: np.ndarray | float,
    labels: Mapping[str, np.ndarray],
    config: E14Config,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for kind, group_label in labels.items():
        result = group_macro(
            true,
            pred,
            mask,
            group_label,
            group_kind=kind,
            baseline=baseline,
            variance_epsilon=config.variance_epsilon,
            min_r2_observed=config.min_r2_observed_cells,
        )
        rows.append(
            {
                "formal_split": split,
                "model_id": model,
                "scale": scale,
                "diagnostic_kind": diagnostic_kind,
                "diagnostic_name": diagnostic_name,
                "group_kind": kind,
                "status": result["status"],
                "reason": "",
                "n_groups": result["n_groups"],
                "n_groups_empty": result["n_groups_empty"],
                "n_groups_low_variance": result["n_groups_low_variance"],
                **{metric: result[metric] for metric in METRIC_NAMES},
            }
        )
    rows.append(
        {
            "formal_split": split,
            "model_id": model,
            "scale": scale,
            "diagnostic_kind": diagnostic_kind,
            "diagnostic_name": diagnostic_name,
            "group_kind": "source_family",
            "status": UNAVAILABLE,
            "reason": "frozen_non_target_source_family_mapping_absent",
            "n_groups": 0,
            "n_groups_empty": 0,
            "n_groups_low_variance": 0,
            **{metric: np.nan for metric in METRIC_NAMES},
        }
    )
    return rows


def slope_window_metrics(
    y_true_ag: Any,
    y_pred_ag: Any,
    mask: Any,
    wavelengths: Any,
    start_nm: int,
    end_nm: int,
    *,
    baseline_slope: float | None = None,
    min_observed_wavelengths: int = 6,
) -> dict[str, object]:
    """Compute one registered slope-window analogue with explicit support states."""

    return independent_slope_metrics(
        y_true_ag,
        y_pred_ag,
        mask,
        wavelengths,
        start_nm,
        end_nm,
        baseline=baseline_slope,
        min_observed=min_observed_wavelengths,
    )


def _unavailable_metric_rows() -> list[dict[str, object]]:
    rows = []
    for split in E14_SPLITS:
        for model in ("plain_mlp", "random_forest", "xgboost"):
            for scale in ("original_ag", "natural_log_ag"):
                for diagnostic_kind, diagnostic_name in (
                    ("full_spectrum", "275-500"),
                    *(("key_band", f"ag{band}") for band in KEY_BANDS),
                ):
                    rows.append(
                        {
                            "formal_split": split,
                            "model_id": model,
                            "scale": scale,
                            "diagnostic_kind": diagnostic_kind,
                            "diagnostic_name": diagnostic_name,
                            "aggregation": "pooled_observed_cell",
                            "summary_statistic": "direct",
                            "n_units": 0,
                            "n_observed_cells": 0,
                            **{metric: np.nan for metric in METRIC_NAMES},
                            "r2_status": UNAVAILABLE,
                            "skill_status": UNAVAILABLE,
                        }
                    )
            for slope_name, _, _ in SLOPE_WINDOWS:
                rows.append(
                    {
                        "formal_split": split,
                        "model_id": model,
                        "scale": "derived_slope",
                        "diagnostic_kind": "slope_window",
                        "diagnostic_name": slope_name,
                        "aggregation": "pooled_spectrum_slope",
                        "summary_statistic": "direct",
                        "n_units": 0,
                        "n_observed_cells": 0,
                        **{metric: np.nan for metric in METRIC_NAMES},
                        "r2_status": UNAVAILABLE,
                        "skill_status": UNAVAILABLE,
                    }
                )
    return rows


def _append_six_split_macros(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    source = metrics.loc[
        (metrics["aggregation"] == "pooled_observed_cell")
        & (metrics["diagnostic_kind"] == "full_spectrum")
        & (metrics["summary_statistic"] == "direct")
        & metrics["formal_split"].isin(E14_SPLITS)
    ]
    for (model, scale), frame in source.groupby(["model_id", "scale"], sort=True):
        if len(frame) != len(E14_SPLITS) or not frame["rmse"].notna().all():
            continue
        weights = frame["n_observed_cells"].to_numpy(float)
        for aggregation, weight in (
            ("six_split_unweighted_macro", np.ones(len(frame))),
            ("six_split_support_weighted_macro", weights),
        ):
            row: dict[str, object] = {
                "formal_split": "six_split_macro",
                "model_id": model,
                "scale": scale,
                "diagnostic_kind": "full_spectrum",
                "diagnostic_name": "275-500",
                "aggregation": aggregation,
                "summary_statistic": "mean",
                "n_units": len(frame),
                "n_observed_cells": int(weights.sum()),
            }
            for metric in METRIC_NAMES:
                values = frame[metric].to_numpy(float)
                valid = np.isfinite(values) & (weight > 0)
                row[metric] = (
                    float(np.average(values[valid], weights=weight[valid]))
                    if valid.any()
                    else np.nan
                )
            row["r2_status"] = OK if np.isfinite(row["r2"]) else UNAVAILABLE
            row["skill_status"] = (
                OK if np.isfinite(row["skill_vs_train_mean"]) else UNAVAILABLE
            )
            rows.append(row)
    return pd.concat(
        [metrics, pd.DataFrame(rows, columns=METRIC_COLUMNS)], ignore_index=True
    )


def assemble_e14_tables(
    *,
    config: E14Config,
    authority: Mapping[str, object],
    device: str = "auto",
) -> dict[str, pd.DataFrame]:
    root = config.project_root
    view = load_model_view(root / str(authority["model_view_dir"]))
    positions = split_positions_from_reference(
        view=view,
        split_config_paths=authority["v2_split_config_paths"],
        project_root=root,
        splits_table=root / str(authority["splits_table"]),
    )
    references = load_reference_metric_tables(root, config.e01_manifest)
    metric_rows: list[dict[str, object]] = []
    group_rows: list[dict[str, object]] = []
    wavelength_rows: list[dict[str, object]] = []
    support_rows: list[dict[str, object]] = []
    reconciliation_rows: list[dict[str, object]] = []

    for split in E14_SPLITS:
        train_pos = np.asarray(positions[split]["train"], dtype=int)
        test_pos = np.asarray(positions[split]["test"], dtype=int)
        if train_pos.size == 0 or test_pos.size == 0:
            raise E14EvaluationError(
                f"E14 requires nonempty train/test positions: {split}"
            )
        train_mean = _train_mean(view.values[train_pos], view.observed_mask[train_pos])
        true = np.asarray(view.values[test_pos], dtype=float)
        mask = np.asarray(view.observed_mask[test_pos], dtype=bool)
        samples = view.samples.iloc[test_pos].reset_index(drop=True)
        checkpoint = _load_checkpoint_for_split(
            project_root=root, authority=authority, formal_split=split, device=device
        )
        predictions = {
            "full_spva_v1": predict_frozen_checkpoint(
                checkpoint,
                view,
                test_pos,
                batch_size=int(checkpoint.batch_size),
            ),
            "c0": np.broadcast_to(train_mean, true.shape).copy(),
        }
        labels = {
            "profile": profile_labels(samples),
            "cruise_experiment": cruise_labels(samples),
            "source_group": samples["source_group"]
            .fillna("NA")
            .astype(str)
            .to_numpy(object),
        }
        for model, pred in predictions.items():
            for scale in ("original_ag", "natural_log_ag"):
                pooled = _pooled_row(
                    split=split,
                    model=model,
                    scale=scale,
                    true=true,
                    pred=pred,
                    mask=mask,
                    baseline=train_mean,
                    config=config,
                )
                metric_rows.append(pooled)
                metric_rows.extend(
                    _per_spectrum_rows(
                        split=split,
                        model=model,
                        scale=scale,
                        true=true,
                        pred=pred,
                        mask=mask,
                        baseline=train_mean,
                        config=config,
                    )
                )
                scaled_true, scaled_pred, scaled_base = _scale_arrays(
                    true, pred, train_mean, mask, scale
                )
                for band in KEY_BANDS:
                    matches = np.flatnonzero(np.asarray(view.wavelengths) == band)
                    if matches.size != 1:
                        raise E14EvaluationError(f"E14 key band is missing: {band}")
                    column = int(matches[0])
                    metric_rows.append(
                        _pooled_row(
                            split=split,
                            model=model,
                            scale=scale,
                            true=true[:, column : column + 1],
                            pred=pred[:, column : column + 1],
                            mask=mask[:, column : column + 1],
                            baseline=train_mean[column : column + 1],
                            config=config,
                            diagnostic_kind="key_band",
                            diagnostic_name=f"ag{band}",
                        )
                    )
                    group_rows.extend(
                        _group_rows_for_arrays(
                            split=split,
                            model=model,
                            scale=scale,
                            diagnostic_kind="key_band",
                            diagnostic_name=f"ag{band}",
                            true=scaled_true[:, column : column + 1],
                            pred=scaled_pred[:, column : column + 1],
                            mask=mask[:, column : column + 1],
                            baseline=scaled_base[column : column + 1],
                            labels=labels,
                            config=config,
                        )
                    )
                equal = equal_wavelength_macro(
                    scaled_true,
                    scaled_pred,
                    mask,
                    baseline=scaled_base,
                    variance_epsilon=config.variance_epsilon,
                    min_r2_observed=config.min_r2_observed_cells,
                )
                centered = wavelength_centered_r2(
                    scaled_true,
                    scaled_pred,
                    mask,
                    scaled_base,
                    variance_epsilon=config.variance_epsilon,
                )
                wavelength_rows.append(
                    {
                        "formal_split": split,
                        "model_id": model,
                        "scale": scale,
                        "aggregation": "equal_wavelength_macro",
                        "n_wavelengths_total": equal["n_wavelengths_total"],
                        "n_wavelengths_observed": equal["n_wavelengths_observed"],
                        **{metric: equal[metric] for metric in METRIC_NAMES},
                        "r2_status": equal["r2_status"],
                        "skill_status": equal["skill_vs_train_mean_status"],
                        "wavelength_centered_r2": centered["r2"],
                        "wavelength_centered_r2_status": centered["r2_status"],
                    }
                )
                group_rows.extend(
                    _group_rows_for_arrays(
                        split=split,
                        model=model,
                        scale=scale,
                        diagnostic_kind="full_spectrum",
                        diagnostic_name="275-500",
                        true=scaled_true,
                        pred=scaled_pred,
                        mask=mask,
                        baseline=scaled_base,
                        labels=labels,
                        config=config,
                    )
                )
                for status_name in (OK, UNAVAILABLE, LOW_VARIANCE_UNAVAILABLE):
                    support_rows.append(
                        {
                            "formal_split": split,
                            "model_id": model,
                            "scale": scale,
                            "aggregation": "pooled_observed_cell",
                            "status": status_name,
                            "count": int(pooled["r2_status"] == status_name),
                        }
                    )
            for slope_name, start_nm, end_nm in SLOPE_WINDOWS:
                train_slopes = window_slopes(
                    view.values[train_pos],
                    view.observed_mask[train_pos],
                    view.wavelengths,
                    start_nm,
                    end_nm,
                    min_observed=6,
                )
                finite_train = train_slopes[np.isfinite(train_slopes)]
                baseline_slope = (
                    float(finite_train.mean()) if finite_train.size else np.nan
                )
                true_slopes = window_slopes(
                    true, mask, view.wavelengths, start_nm, end_nm, min_observed=6
                )
                pred_slopes = window_slopes(
                    pred, mask, view.wavelengths, start_nm, end_nm, min_observed=6
                )
                slope_mask = np.isfinite(true_slopes) & np.isfinite(pred_slopes)
                slope_metric = slope_window_metrics(
                    true,
                    pred,
                    mask,
                    view.wavelengths,
                    start_nm,
                    end_nm,
                    baseline_slope=baseline_slope,
                    min_observed_wavelengths=6,
                )
                metric_rows.append(
                    {
                        "formal_split": split,
                        "model_id": model,
                        "scale": "derived_slope",
                        "diagnostic_kind": "slope_window",
                        "diagnostic_name": slope_name,
                        "aggregation": "pooled_spectrum_slope",
                        "summary_statistic": "direct",
                        "n_units": int(true.shape[0]),
                        **{
                            column: slope_metric[column]
                            for column in (
                                "n_observed_cells",
                                *METRIC_NAMES,
                                "r2_status",
                                "skill_status",
                            )
                        },
                    }
                )
                group_rows.extend(
                    _group_rows_for_arrays(
                        split=split,
                        model=model,
                        scale="derived_slope",
                        diagnostic_kind="slope_window",
                        diagnostic_name=slope_name,
                        true=true_slopes.reshape(-1, 1),
                        pred=pred_slopes.reshape(-1, 1),
                        mask=slope_mask.reshape(-1, 1),
                        baseline=baseline_slope,
                        labels=labels,
                        config=config,
                    )
                )
        reference = references["split_level_metrics"]
        ref = reference.loc[reference["split_name"] == f"{split}/test"]
        if len(ref) != 1:
            raise E14EvaluationError(
                f"E14 E01 parity row missing or duplicated: {split}"
            )
        actual = next(
            row
            for row in metric_rows
            if row["formal_split"] == split
            and row["model_id"] == "full_spva_v1"
            and row["scale"] == "original_ag"
            and row["aggregation"] == "pooled_observed_cell"
        )
        for metric in METRIC_NAMES:
            expected = float(ref.iloc[0][metric])
            observed_value = float(actual[metric])
            difference = (
                abs(observed_value - expected)
                if np.isfinite(expected) and np.isfinite(observed_value)
                else np.nan
            )
            status = (
                OK
                if (np.isnan(expected) and np.isnan(observed_value))
                or (np.isfinite(difference) and difference <= 1e-12)
                else "mismatch"
            )
            reconciliation_rows.append(
                {
                    "formal_split": split,
                    "model_id": "full_spva_v1",
                    "metric": metric,
                    "actual": observed_value,
                    "reference": expected,
                    "abs_difference": difference,
                    "status": status,
                }
            )
    metric_rows.extend(_unavailable_metric_rows())
    metrics_frame = _append_six_split_macros(
        pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    )
    claims = build_claim_stability(
        metrics_frame,
        pd.DataFrame(group_rows, columns=GROUP_COLUMNS),
        pd.DataFrame(wavelength_rows, columns=WAVELENGTH_COLUMNS),
    )
    tables = {
        "e14_metrics.csv": metrics_frame,
        "e14_group_macros.csv": pd.DataFrame(group_rows, columns=GROUP_COLUMNS),
        "e14_wavelength_equalized.csv": pd.DataFrame(
            wavelength_rows, columns=WAVELENGTH_COLUMNS
        ),
        "e14_claim_stability.csv": claims,
        "e14_support_status.csv": pd.DataFrame(support_rows, columns=SUPPORT_COLUMNS),
        "e14_reference_reconciliation.csv": pd.DataFrame(
            reconciliation_rows, columns=RECONCILIATION_COLUMNS
        ),
    }
    validate_e14_tables(tables)
    if (tables["e14_reference_reconciliation.csv"]["status"] != OK).any():
        raise E14EvaluationError("E14 pooled original-scale parity with E01 failed")
    return tables


def build_claim_stability(
    metrics: pd.DataFrame,
    groups: pd.DataFrame,
    wavelength: pd.DataFrame,
) -> pd.DataFrame:
    signs: dict[str, bool] = {}
    pooled = metrics.loc[
        (metrics["aggregation"] == "pooled_observed_cell")
        & (metrics["diagnostic_kind"] == "full_spectrum")
        & (metrics["scale"] == "original_ag")
        & metrics["model_id"].isin(AUTHORIZED_MODELS)
    ]
    for view, frame in {
        "pooled_observed_cell": pooled,
        "per_spectrum_median": metrics.loc[
            (metrics["aggregation"] == "per_spectrum")
            & (metrics["diagnostic_kind"] == "full_spectrum")
            & (metrics["summary_statistic"] == "median")
            & (metrics["scale"] == "original_ag")
        ],
        "equal_wavelength_macro": wavelength.loc[wavelength["scale"] == "original_ag"],
        "source_group_macro": groups.loc[
            (groups["scale"] == "original_ag")
            & (groups["diagnostic_kind"] == "full_spectrum")
            & (groups["group_kind"] == "source_group")
        ],
        "cruise_experiment_macro": groups.loc[
            (groups["scale"] == "original_ag")
            & (groups["diagnostic_kind"] == "full_spectrum")
            & (groups["group_kind"] == "cruise_experiment")
        ],
    }.items():
        means = frame.groupby("model_id")["rmse"].mean()
        signs[view] = bool(
            "full_spva_v1" in means
            and "c0" in means
            and means["full_spva_v1"] < means["c0"]
        )
    required = tuple(signs)
    comparison_status = (
        "aggregation_robust" if all(signs.values()) else "aggregation_sensitive"
    )
    rows = [
        {
            "claim_id": "spva_outperforms_c0",
            "status": comparison_status,
            "reason": "registered_rmse_sign_across_primary_views",
            "required_views": "|".join(required),
            "observed_signs": "|".join(
                f"{key}={str(value).lower()}" for key, value in signs.items()
            ),
        }
    ]
    magnitude_shape_signs: dict[str, bool] = {}
    magnitude_pooled = metrics.loc[
        (metrics["model_id"] == "full_spva_v1")
        & (metrics["scale"] == "original_ag")
        & (metrics["diagnostic_kind"] == "full_spectrum")
        & (metrics["aggregation"] == "pooled_observed_cell")
    ]["skill_vs_train_mean"]
    shape_pooled = metrics.loc[
        (metrics["model_id"] == "full_spva_v1")
        & (metrics["diagnostic_kind"] == "slope_window")
        & (metrics["aggregation"] == "pooled_spectrum_slope")
    ]["skill_vs_train_mean"]
    magnitude_shape_signs["pooled_observed_cell"] = bool(
        magnitude_pooled.notna().any()
        and shape_pooled.notna().any()
        and magnitude_pooled.mean() > shape_pooled.mean()
    )
    for kind in ("source_group", "cruise_experiment"):
        magnitude = groups.loc[
            (groups["model_id"] == "full_spva_v1")
            & (groups["scale"] == "original_ag")
            & (groups["diagnostic_kind"] == "full_spectrum")
            & (groups["group_kind"] == kind)
        ]["skill_vs_train_mean"]
        shape = groups.loc[
            (groups["model_id"] == "full_spva_v1")
            & (groups["diagnostic_kind"] == "slope_window")
            & (groups["group_kind"] == kind)
        ]["skill_vs_train_mean"]
        magnitude_shape_signs[f"{kind}_macro"] = bool(
            magnitude.notna().any()
            and shape.notna().any()
            and magnitude.mean() > shape.mean()
        )
    rows.append(
        {
            "claim_id": "magnitude_skill_exceeds_shape_skill",
            "status": (
                "aggregation_robust"
                if all(magnitude_shape_signs.values())
                else "aggregation_sensitive"
            ),
            "reason": "registered_skill_sign_where_slope_analogue_is_defined",
            "required_views": "|".join(magnitude_shape_signs),
            "observed_signs": "|".join(
                f"{key}={str(value).lower()}"
                for key, value in magnitude_shape_signs.items()
            ),
        }
    )
    unavailable = {
        "spva_strongest_six_split_package": "plain_mlp_rf_xgboost_replay_authority_absent",
        "spva_stronger_in_transfer_views": "full_registered_comparator_set_unavailable",
        "rf_stronger_in_internal_views": "random_forest_replay_authority_absent",
        "cruise_experiment_remains_weak": "weakness_threshold_not_registered_for_reclassification",
    }
    rows.extend(
        {
            "claim_id": claim,
            "status": UNAVAILABLE,
            "reason": reason,
            "required_views": "|".join(required),
            "observed_signs": "",
        }
        for claim, reason in unavailable.items()
    )
    return pd.DataFrame(rows, columns=CLAIM_COLUMNS)


def validate_e14_tables(tables: Mapping[str, pd.DataFrame]) -> None:
    expected = {
        "e14_metrics.csv": METRIC_COLUMNS,
        "e14_group_macros.csv": GROUP_COLUMNS,
        "e14_wavelength_equalized.csv": WAVELENGTH_COLUMNS,
        "e14_claim_stability.csv": CLAIM_COLUMNS,
        "e14_support_status.csv": SUPPORT_COLUMNS,
        "e14_reference_reconciliation.csv": RECONCILIATION_COLUMNS,
    }
    if set(tables) != set(expected):
        raise E14EvaluationError("E14 table filename set mismatch")
    for name, columns in expected.items():
        if tuple(tables[name].columns) != tuple(columns):
            raise E14EvaluationError(f"E14 schema mismatch: {name}")
        validate_aggregate_output(tables[name].to_dict(orient="records"))


def _write_report(
    path: Path, claims: pd.DataFrame, reconciliation: pd.DataFrame
) -> None:
    lines = [
        "# E14 Metric Aggregation Sensitivity Decision Report",
        "",
        "- status: `evaluation_complete`",
        "- prediction_cache_written: `false`",
        "- authorized_models: `full_spva_v1`, `c0`",
        "- unavailable_models: `plain_mlp`, `random_forest`, `xgboost`",
        "",
        "## Claim stability",
        "",
    ]
    lines.extend(
        f"- {row.claim_id}: `{row.status}` ({row.reason})"
        for row in claims.itertuples(index=False)
    )
    lines.extend(
        [
            "",
            "## Reference reconciliation",
            "",
            f"- rows: `{len(reconciliation)}`",
            f"- all_rows_exact_within_1e-12: `{bool((reconciliation['status'] == OK).all())}`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_e14_package(
    *,
    config: E14Config,
    tables: Mapping[str, pd.DataFrame],
    authority_before: Mapping[str, object],
    authority_after: Mapping[str, object],
) -> dict[str, Path]:
    validate_e14_tables(tables)
    if authority_before.get("fingerprint") != authority_after.get("fingerprint"):
        raise E14EvaluationError("E01 authority changed during E14 evaluation")
    root = config.project_root
    final = (root / config.output_root).resolve()
    expected_parent = (
        root / "outputs/supplementary_experiments" / E14_EXPERIMENT_ID
    ).resolve()
    if final.parent != expected_parent or final.name != E14_VERSION:
        raise E14EvaluationError(
            "E14 output root escaped its exact registered namespace"
        )
    expected_parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise E14EvaluationError(
            "E14 final v1 output already exists; retry is forbidden"
        )
    for sibling in expected_parent.glob(f".{E14_VERSION}.staging-*"):
        if sibling.is_dir() and not sibling.is_symlink():
            shutil.rmtree(sibling)
    staging = expected_parent / f".{E14_VERSION}.staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=False, exist_ok=False)
    try:
        for filename, table in tables.items():
            table.to_csv(staging / filename, index=False)
        _write_report(
            staging / "e14_decision_report.md",
            tables["e14_claim_stability.csv"],
            tables["e14_reference_reconciliation.csv"],
        )
        generated = [
            name for name in OUTPUT_FILENAMES if name != "e14_run_manifest.json"
        ]
        manifest = {
            "experiment_id": E14_EXPERIMENT_ID,
            "version": E14_VERSION,
            "status": "evaluation_complete",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_config": {
                "path": config.source_config_path.as_posix(),
                "sha256": config.source_config_sha256,
            },
            "formal_split_order": list(E14_SPLITS),
            "authorized_models": list(AUTHORIZED_MODELS),
            "unavailable_models": ["plain_mlp", "random_forest", "xgboost"],
            "prediction_cache": "forbidden",
            "raw_identifiers": "forbidden",
            "authority_fingerprint": authority_before["fingerprint"],
            "outputs": {
                name: {
                    "sha256": sha256_file(staging / name),
                    "bytes": (staging / name).stat().st_size,
                }
                for name in generated
            },
        }
        (staging / "e14_run_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if {path.name for path in staging.iterdir()} != set(OUTPUT_FILENAMES):
            raise E14EvaluationError("E14 staging package has unexpected filenames")
        staging.replace(final)
        return {name: final / name for name in OUTPUT_FILENAMES}
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def run_e14_evaluation(*, config: E14Config, device: str = "auto") -> E14Result:
    before = validate_e01_authority(config)
    tables = assemble_e14_tables(config=config, authority=before, device=device)
    after = validate_e01_authority(config)
    generated = write_e14_package(
        config=config, tables=tables, authority_before=before, authority_after=after
    )
    return E14Result(
        status="evaluation_complete",
        output_root=config.project_root / config.output_root,
        manifest_path=generated["e14_run_manifest.json"],
        report_path=generated["e14_decision_report.md"],
    )


__all__ = [
    "ALLOWED_GROUP_KINDS",
    "LOW_VARIANCE_UNAVAILABLE",
    "OK",
    "UNAVAILABLE",
    "equal_wavelength_macro",
    "group_macro",
    "masked_metrics",
    "metrics_on_scale",
    "output_schema_contract",
    "per_spectrum_summary",
    "validate_aggregate_output",
    "wavelength_centered_r2",
    "E14Config",
    "E14EvaluationError",
    "E14Result",
    "OUTPUT_FILENAMES",
    "assemble_e14_tables",
    "build_claim_stability",
    "load_e14_config",
    "run_e14_evaluation",
    "validate_e01_authority",
    "validate_e14_tables",
    "write_e14_package",
]
