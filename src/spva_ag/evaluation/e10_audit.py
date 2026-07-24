from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from spva_ag.evaluation.frozen_checkpoint import (
    FrozenCheckpoint,
    _postprocess_prediction_log,
    load_frozen_checkpoint,
    predict_frozen_checkpoint,
)
from spva_ag.evaluation.metric_audit import (
    independent_masked_metrics,
    independent_slope_metrics,
    window_slopes,
)
from spva_ag.evaluation.support_audit import DEPTH_SCHEMES
from spva_ag.experiments.e10_modis_incremental import (
    ESTIMANDS,
    EXPERIMENT_ID,
    FORMAL_SPLITS,
    RETRAINED_VARIANTS,
    VARIANT_REGISTRY as TRAINING_VARIANT_REGISTRY,
    _sanitize_message,
    sha256_file,
    validate_e10_prerequisites,
)
from spva_ag.models.spva_ag_v1 import apply_modis_reliability_gate
from spva_ag.training.dataset import SPVAAgModelView, load_model_view
from spva_ag.training.config import config_from_yaml
from spva_ag.training.feature_ablation import MODIS26_DYNAMIC_FEATURES, TRAINING_CONSTANT_BEFORE_FIT
from spva_ag.training.runner import _split_positions
from spva_ag.training.transforms import inverse_log_predictions


KEYBAND_WAVELENGTHS: tuple[int, ...] = (275, 350, 380, 443)
SLOPE_WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("S275-295", 275, 295),
    ("S380-443", 380, 443),
)
SLOPE_MIN_OBSERVED = 6
EVALUATION_SPLITS: tuple[str, ...] = ("train", "validation", "test")
METRIC_NAMES: tuple[str, ...] = ("rmse", "mae", "bias", "r2", "skill_vs_train_mean")
QC_COLUMNS: tuple[str, ...] = (
    "satellite_available",
    "satellite_gapfill_level",
    "satellite_high_risk_gapfill_flag",
    "satellite_source_year_count",
)
DISTANCE_COLUMN = "local_modis_sample_distance_km"

OUTPUT_TABLE_FILENAMES: dict[str, str] = {
    "split_metrics": "modis_incremental_value_split_metrics.csv",
    "keyband_metrics": "modis_incremental_value_keybands.csv",
    "wavelength_metrics": "modis_incremental_value_wavelengths.csv",
    "slope_metrics": "modis_incremental_value_slopes.csv",
    "depth_metrics": "modis_incremental_value_depth.csv",
    "reliability_gapfill_metrics": "modis_incremental_value_reliability_gapfill.csv",
    "deltas": "modis_incremental_value_deltas.csv",
}
REQUIRED_OUTPUT_FILENAMES: tuple[str, ...] = (
    *OUTPUT_TABLE_FILENAMES.values(),
    "e10_run_registry.csv",
    "e10_run_manifest.json",
    "e10_decision_report.md",
)


class E10AuditError(ValueError):
    """Raised when the independent E10 evaluation contract fails closed."""


@dataclass(frozen=True)
class E10ModelView:
    canonical_name: str
    aliases: tuple[str, ...]
    retrained: bool
    product_eligible: bool
    evidence_role: str
    macro_weight: int = 1


MODEL_VIEW_REGISTRY: dict[str, E10ModelView] = {
    "full_spva_v1": E10ModelView(
        canonical_name="full_spva_v1",
        aliases=(),
        retrained=False,
        product_eligible=True,
        evidence_role="frozen_reference",
    ),
    "season_depth_woa_static_no_modis_spva": E10ModelView(
        canonical_name="season_depth_woa_static_no_modis_spva",
        aliases=("no_modis_spva", "woa_static_only_spva"),
        retrained=True,
        product_eligible=False,
        evidence_role="retrained_information_ablation",
    ),
    "season_depth_static_modis_no_woa_spva": E10ModelView(
        canonical_name="season_depth_static_modis_no_woa_spva",
        aliases=(),
        retrained=True,
        product_eligible=False,
        evidence_role="retrained_information_ablation",
    ),
    "full_spva_modis_occluded": E10ModelView(
        canonical_name="full_spva_modis_occluded",
        aliases=(),
        retrained=False,
        product_eligible=False,
        evidence_role="diagnostic_non_retrained",
    ),
}


@dataclass(frozen=True)
class StratumAssignment:
    labels: np.ndarray
    levels: tuple[str, ...]
    values: np.ndarray | None = None


def _validated_positions(positions: Any, *, n_samples: int, label: str) -> np.ndarray:
    raw = np.asarray(positions)
    if raw.ndim != 1 or np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{label} must be a one-dimensional integer array")
    out = raw.astype(np.int64, copy=False)
    if out.size and (int(out.min()) < 0 or int(out.max()) >= int(n_samples)):
        raise ValueError(f"{label} must stay within the model-view row range")
    if np.unique(out).size != out.size:
        raise ValueError(f"{label} must contain unique positions")
    return out


def _validate_checkpoint_view(checkpoint: Any, view: SPVAAgModelView) -> None:
    if list(checkpoint.dynamic_features) != list(view.dynamic_features):
        raise ValueError("E10 checkpoint requires exact saved dynamic feature order")
    if list(checkpoint.static_features) != list(view.static_features):
        raise ValueError("E10 checkpoint requires exact saved static feature order")
    if tuple(np.asarray(checkpoint.wavelengths, dtype=int)) != tuple(np.asarray(view.wavelengths, dtype=int)):
        raise ValueError("E10 checkpoint requires exact saved wavelength order")


def _validate_checkpoint_role(
    checkpoint: Any,
    *,
    canonical_variant: str,
    split_name: str,
) -> None:
    if str(checkpoint.split_column) != split_name:
        raise E10AuditError("E10 checkpoint split identity mismatch")
    if canonical_variant in {"full_spva_v1", "full_spva_modis_occluded"}:
        if (
            checkpoint.ablation_policy is not None
            or tuple(checkpoint.disabled_dynamic_features)
            or dict(checkpoint.disabled_dynamic_fill_values)
        ):
            raise E10AuditError("Frozen full checkpoint has unexpected ablation metadata")
        return
    if canonical_variant not in TRAINING_VARIANT_REGISTRY:
        raise E10AuditError(f"Unknown E10 checkpoint role: {canonical_variant}")
    expected = TRAINING_VARIANT_REGISTRY[canonical_variant]
    disabled = tuple(checkpoint.disabled_dynamic_features)
    fills = dict(checkpoint.disabled_dynamic_fill_values)
    expected_disabled = tuple(expected.disabled_dynamic_features)
    metadata_matches = (
        checkpoint.ablation_policy == TRAINING_CONSTANT_BEFORE_FIT
        and disabled == expected_disabled
        and set(fills) == set(expected_disabled)
        and all(np.isfinite(float(fills[name])) and float(fills[name]) == 0.0 for name in expected_disabled)
    )
    if not metadata_matches:
        raise E10AuditError(f"E10 checkpoint ablation metadata mismatch for {canonical_variant}")


def checkpoint_mean_occlusion(
    checkpoint: FrozenCheckpoint,
    view: SPVAAgModelView,
    positions: Any,
    batch_size: int | None = None,
) -> np.ndarray:
    """Predict with exact MODIS26 raw columns replaced by saved train-fold means."""

    _validate_checkpoint_view(checkpoint, view)
    if checkpoint.ablation_policy is not None or checkpoint.disabled_dynamic_features:
        raise ValueError("checkpoint_mean_occlusion requires a full unablated checkpoint")
    split_positions = _validated_positions(positions, n_samples=len(view.samples), label="positions")
    if split_positions.size == 0:
        return np.empty((0, len(checkpoint.wavelengths)), dtype=float)
    resolved_batch_size = int(checkpoint.batch_size if batch_size is None else batch_size)
    if resolved_batch_size <= 0:
        raise ValueError("batch_size must be positive")
    means = np.asarray(checkpoint.dynamic_standardizer.means, dtype=float)
    if means.ndim != 1 or means.size != len(view.dynamic_features) or not np.isfinite(means).all():
        raise ValueError("checkpoint_mean_occlusion requires finite saved train-fold means for every feature")
    feature_index = {name: index for index, name in enumerate(view.dynamic_features)}
    if set(MODIS26_DYNAMIC_FEATURES) - set(feature_index):
        raise ValueError("checkpoint_mean_occlusion requires the exact registered MODIS26 features")

    raw_dynamic = np.asarray(view.dynamic[split_positions], dtype=float).copy()
    for feature_name in MODIS26_DYNAMIC_FEATURES:
        index = feature_index[feature_name]
        raw_dynamic[:, index] = means[index]
    dynamic = checkpoint.dynamic_standardizer.transform(raw_dynamic)
    static = checkpoint.static_standardizer.transform(view.static[split_positions])
    prediction_log = np.empty((len(split_positions), len(checkpoint.wavelengths)), dtype=np.float32)
    checkpoint.model.eval()
    with torch.no_grad():
        for start in range(0, len(split_positions), resolved_batch_size):
            stop = min(start + resolved_batch_size, len(split_positions))
            batch_dynamic = torch.from_numpy(dynamic[start:stop]).to(checkpoint.device)
            batch_static = torch.from_numpy(static[start:stop]).to(checkpoint.device)
            raw_prediction = checkpoint.model(batch_dynamic, batch_static).detach().cpu().numpy()
            prediction_log[start:stop] = _postprocess_prediction_log(checkpoint, raw_prediction)
    return inverse_log_predictions(prediction_log)


def _numeric_column(samples: pd.DataFrame, column: str) -> np.ndarray:
    if column not in samples:
        return np.full(len(samples), np.nan, dtype=float)
    return pd.to_numeric(samples[column], errors="coerce").to_numpy(dtype=float)


def _valid_integer(values: np.ndarray, *, minimum: int = 0) -> np.ndarray:
    return np.isfinite(values) & (values >= float(minimum)) & np.isclose(values, np.round(values))


def _valid_binary(values: np.ndarray) -> np.ndarray:
    return _valid_integer(values) & np.isin(values, [0.0, 1.0])


def _label_numeric_bins(
    values: np.ndarray,
    *,
    valid: np.ndarray,
    intervals: Sequence[tuple[str, float, float, bool]],
) -> np.ndarray:
    labels = np.full(values.shape, "missing_or_invalid", dtype=object)
    for name, lower, upper, include_upper in intervals:
        selected = valid & (values >= lower) & ((values <= upper) if include_upper else (values < upper))
        labels[selected] = name
    return labels


def build_serving_time_strata(samples: pd.DataFrame) -> dict[str, StratumAssignment]:
    """Build fixed E10 strata from serving-time predictors and QC fields only."""

    depth = _numeric_column(samples, "depth_m")
    available = _numeric_column(samples, "satellite_available")
    gapfill = _numeric_column(samples, "satellite_gapfill_level")
    high_risk = _numeric_column(samples, "satellite_high_risk_gapfill_flag")
    years = _numeric_column(samples, "satellite_source_year_count")
    distance = _numeric_column(samples, DISTANCE_COLUMN)

    valid_depth = np.isfinite(depth) & (depth >= 0.0)
    valid_available = _valid_binary(available)
    valid_gapfill = _valid_integer(gapfill)
    valid_high_risk = _valid_binary(high_risk)
    valid_years = _valid_integer(years)
    reliability_valid = valid_depth & valid_available & valid_gapfill & valid_high_risk & valid_years
    qc = np.column_stack([available, gapfill, high_risk, years])
    reliability = (
        apply_modis_reliability_gate(
            torch.as_tensor(np.where(valid_depth, depth, 0.0), dtype=torch.float32),
            torch.as_tensor(qc, dtype=torch.float32),
        )
        .detach()
        .cpu()
        .numpy()
        .astype(float)
    )
    reliability[~reliability_valid] = np.nan
    reliability_levels = (
        "[0,0.25)",
        "[0.25,0.5)",
        "[0.5,0.75)",
        "[0.75,1.0]",
        "missing_or_invalid",
    )
    reliability_labels = _label_numeric_bins(
        reliability,
        valid=np.isfinite(reliability) & (reliability >= 0.0) & (reliability <= 1.0),
        intervals=(
            (reliability_levels[0], 0.0, 0.25, False),
            (reliability_levels[1], 0.25, 0.5, False),
            (reliability_levels[2], 0.5, 0.75, False),
            (reliability_levels[3], 0.75, 1.0, True),
        ),
    )

    def binary_assignment(values: np.ndarray, valid: np.ndarray) -> StratumAssignment:
        labels = np.full(values.shape, "missing_or_invalid", dtype=object)
        labels[valid & (values == 0.0)] = "0"
        labels[valid & (values == 1.0)] = "1"
        return StratumAssignment(labels=labels, levels=("0", "1", "missing_or_invalid"), values=values)

    gapfill_values = tuple(str(int(value)) for value in sorted(np.unique(gapfill[valid_gapfill]).tolist()))
    gapfill_labels = np.full(gapfill.shape, "missing_or_invalid", dtype=object)
    for label in gapfill_values:
        gapfill_labels[valid_gapfill & (gapfill == float(label))] = label

    year_labels = np.full(years.shape, "missing_or_invalid", dtype=object)
    year_labels[valid_years & (years == 0.0)] = "0"
    year_labels[valid_years & (years >= 1.0) & (years <= 3.0)] = "1-3"
    year_labels[valid_years & (years >= 4.0) & (years <= 7.0)] = "4-7"
    year_labels[valid_years & (years >= 8.0)] = "8+"

    valid_distance = np.isfinite(distance) & (distance >= 0.0)
    distance_levels = ("[0,5)", "[5,25)", "[25,100)", "100+", "missing_or_invalid")
    distance_labels = _label_numeric_bins(
        distance,
        valid=valid_distance,
        intervals=(
            (distance_levels[0], 0.0, 5.0, False),
            (distance_levels[1], 5.0, 25.0, False),
            (distance_levels[2], 25.0, 100.0, False),
            (distance_levels[3], 100.0, float("inf"), True),
        ),
    )
    return {
        "modis_reliability": StratumAssignment(
            labels=reliability_labels,
            levels=reliability_levels,
            values=reliability,
        ),
        "satellite_available": binary_assignment(available, valid_available),
        "satellite_gapfill_level": StratumAssignment(
            labels=gapfill_labels,
            levels=(*gapfill_values, "missing_or_invalid"),
            values=gapfill,
        ),
        "satellite_high_risk_gapfill_flag": binary_assignment(high_risk, valid_high_risk),
        "satellite_source_year_count": StratumAssignment(
            labels=year_labels,
            levels=("0", "1-3", "4-7", "8+", "missing_or_invalid"),
            values=years,
        ),
        DISTANCE_COLUMN: StratumAssignment(
            labels=distance_labels,
            levels=distance_levels,
            values=distance,
        ),
    }


def _train_mean_spectrum(view: SPVAAgModelView, positions: np.ndarray) -> np.ndarray:
    masked = np.where(view.observed_mask[positions], view.values[positions], np.nan)
    counts = np.sum(np.isfinite(masked), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        baseline = np.nanmean(masked, axis=0)
    baseline[counts == 0] = np.nan
    return baseline


def _train_slope_means(view: SPVAAgModelView, positions: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, start_nm, end_nm in SLOPE_WINDOWS:
        slopes = window_slopes(
            view.values[positions],
            view.observed_mask[positions],
            view.wavelengths,
            start_nm,
            end_nm,
            min_observed=SLOPE_MIN_OBSERVED,
        )
        finite = slopes[np.isfinite(slopes)]
        out[name] = float(finite.mean()) if finite.size else float("nan")
    return out


def _target_variance(values: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
    return float(np.var(np.asarray(values, dtype=float)[valid])) if bool(valid.any()) else float("nan")


def _support_status(n_samples: int, metrics: Mapping[str, object]) -> str:
    n_observed = int(metrics.get("n_observed_cells", 0))
    if n_samples == 0:
        return "empty"
    if n_observed == 0:
        return "unavailable"
    if n_observed < 2:
        return "low_support"
    if metrics.get("r2_status") == "low_variance_unavailable":
        return "low_variance"
    return "ok"


def _depth_labels(depth: np.ndarray, scheme_name: str) -> tuple[np.ndarray, tuple[str, ...]]:
    levels = tuple(label for label, *_ in DEPTH_SCHEMES[scheme_name]) + ("unknown",)
    labels = np.full(depth.shape, "unknown", dtype=object)
    valid = np.isfinite(depth) & (depth >= 0.0)
    for name, lower, upper in DEPTH_SCHEMES[scheme_name]:
        labels[valid & (depth > lower) & (depth <= upper)] = name
    return labels, levels


def _metric_row(
    *,
    evaluation_split: str,
    n_samples: int,
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    baseline: np.ndarray | float,
) -> dict[str, object]:
    metrics = independent_masked_metrics(true, prediction, mask, baseline=baseline)
    return {
        "evaluation_split": evaluation_split,
        "evidence_role": "formal_test" if evaluation_split == "test" else "qa_only",
        "n_samples": int(n_samples),
        "support_status": _support_status(int(n_samples), metrics),
        **metrics,
    }


def evaluate_e10_checkpoint(
    checkpoint: FrozenCheckpoint,
    view: SPVAAgModelView,
    split_positions: Mapping[str, Any],
    *,
    predictor: Callable[[Any, SPVAAgModelView, np.ndarray, int], np.ndarray] = predict_frozen_checkpoint,
) -> dict[str, pd.DataFrame]:
    """Evaluate one checkpoint without writing predictions or using training reports."""

    _validate_checkpoint_view(checkpoint, view)
    if tuple(split_positions) != EVALUATION_SPLITS:
        raise E10AuditError("E10 evaluation requires exact train, validation, and test split keys")
    validated = {
        name: _validated_positions(split_positions[name], n_samples=len(view.samples), label=f"{name} positions")
        for name in EVALUATION_SPLITS
    }
    if validated["train"].size == 0:
        raise E10AuditError("E10 train-fold baseline requires nonempty train positions")
    occupied = np.asarray([], dtype=np.int64)
    for name in EVALUATION_SPLITS:
        if np.intersect1d(occupied, validated[name]).size:
            raise E10AuditError("E10 evaluation split positions must not overlap")
        occupied = np.concatenate([occupied, validated[name]])
    wavelengths = np.asarray(view.wavelengths, dtype=int)
    missing_keybands = [band for band in KEYBAND_WAVELENGTHS if band not in wavelengths]
    if missing_keybands:
        raise E10AuditError(f"E10 model view is missing key bands: {missing_keybands}")

    train_mean = _train_mean_spectrum(view, validated["train"])
    train_slope_means = _train_slope_means(view, validated["train"])
    strata = build_serving_time_strata(view.samples.reset_index(drop=True))
    depth = _numeric_column(view.samples.reset_index(drop=True), "depth_m")
    split_rows: list[dict[str, object]] = []
    keyband_rows: list[dict[str, object]] = []
    wavelength_rows: list[dict[str, object]] = []
    slope_rows: list[dict[str, object]] = []
    depth_rows: list[dict[str, object]] = []
    strata_rows: list[dict[str, object]] = []

    for split_name in EVALUATION_SPLITS:
        positions = validated[split_name]
        prediction = np.asarray(
            predictor(checkpoint, view, positions, int(checkpoint.batch_size)),
            dtype=float,
        )
        expected_shape = (len(positions), len(wavelengths))
        if prediction.shape != expected_shape:
            raise E10AuditError(
                f"E10 predictor returned shape {prediction.shape}, expected {expected_shape}"
            )
        true = np.asarray(view.values[positions], dtype=np.float32)
        mask = np.asarray(view.observed_mask[positions], dtype=bool)
        split_rows.append(
            _metric_row(
                evaluation_split=split_name,
                n_samples=len(positions),
                true=true,
                prediction=prediction,
                mask=mask,
                baseline=train_mean,
            )
        )
        for index, wavelength in enumerate(wavelengths):
            row = _metric_row(
                evaluation_split=split_name,
                n_samples=len(positions),
                true=true[:, index : index + 1],
                prediction=prediction[:, index : index + 1],
                mask=mask[:, index : index + 1],
                baseline=train_mean[index : index + 1],
            )
            row["wavelength_nm"] = int(wavelength)
            wavelength_rows.append(row)
            if int(wavelength) in KEYBAND_WAVELENGTHS:
                keyband_rows.append({"band_nm": int(wavelength), **row})

        for slope_name, start_nm, end_nm in SLOPE_WINDOWS:
            metrics = independent_slope_metrics(
                true,
                prediction,
                mask,
                wavelengths,
                start_nm,
                end_nm,
                baseline=np.asarray([train_slope_means[slope_name]], dtype=float),
                min_observed=SLOPE_MIN_OBSERVED,
            )
            slope_rows.append(
                {
                    "evaluation_split": split_name,
                    "evidence_role": "formal_test" if split_name == "test" else "qa_only",
                    "slope_name": slope_name,
                    "start_nm": start_nm,
                    "end_nm": end_nm,
                    "n_samples": int(len(positions)),
                    "support_status": _support_status(int(len(positions)), metrics),
                    **metrics,
                }
            )

        for scheme_name in ("v1_reporting", "mechanism_e12"):
            labels, levels = _depth_labels(depth[positions], scheme_name)
            for level in levels:
                selected = labels == level
                metrics = independent_masked_metrics(
                    true[selected],
                    prediction[selected],
                    mask[selected],
                    baseline=train_mean,
                )
                depth_rows.append(
                    {
                        "evaluation_split": split_name,
                        "evidence_role": "formal_test" if split_name == "test" else "qa_only",
                        "depth_scheme": scheme_name,
                        "depth_bin": level,
                        "n_samples": int(selected.sum()),
                        "n_observed_cells": int(metrics["n_observed_cells"]),
                        "target_variance": _target_variance(true[selected], mask[selected]),
                        "support_status": _support_status(int(selected.sum()), metrics),
                        **{key: value for key, value in metrics.items() if key != "n_observed_cells"},
                    }
                )

        for stratum_name, assignment in strata.items():
            partition_labels = assignment.labels[positions]
            for level in assignment.levels:
                selected = partition_labels == level
                metrics = independent_masked_metrics(
                    true[selected],
                    prediction[selected],
                    mask[selected],
                    baseline=train_mean,
                )
                strata_rows.append(
                    {
                        "evaluation_split": split_name,
                        "evidence_role": "formal_test" if split_name == "test" else "qa_only",
                        "stratum": stratum_name,
                        "stratum_bin": level,
                        "stratum_definition_source": "serving_time_predictors_only",
                        "n_samples": int(selected.sum()),
                        "support_status": _support_status(int(selected.sum()), metrics),
                        **metrics,
                    }
                )

    return {
        "split_metrics": pd.DataFrame(split_rows),
        "keyband_metrics": pd.DataFrame(keyband_rows),
        "wavelength_metrics": pd.DataFrame(wavelength_rows),
        "slope_metrics": pd.DataFrame(slope_rows),
        "depth_metrics": pd.DataFrame(depth_rows),
        "reliability_gapfill_metrics": pd.DataFrame(strata_rows),
    }


_TABLE_KEYS: dict[str, tuple[str, ...]] = {
    "split_metrics": (),
    "keyband_metrics": ("band_nm",),
    "wavelength_metrics": ("wavelength_nm",),
    "slope_metrics": ("slope_name",),
    "depth_metrics": ("depth_scheme", "depth_bin"),
    "reliability_gapfill_metrics": ("stratum", "stratum_bin"),
}


def _metric_direction(metric_name: str) -> str:
    if metric_name in {"rmse", "mae"}:
        return "lower_is_better"
    if metric_name in {"r2", "skill_vs_train_mean"}:
        return "higher_is_better"
    if metric_name == "bias":
        return "closer_to_zero_is_better"
    raise ValueError(f"Unknown E10 metric direction: {metric_name}")


def _favorable_delta(metric_name: str, reference: float, comparator: float) -> float:
    if metric_name in {"rmse", "mae"}:
        return comparator - reference
    if metric_name in {"r2", "skill_vs_train_mean"}:
        return reference - comparator
    if metric_name == "bias":
        return abs(comparator) - abs(reference)
    raise ValueError(f"Unknown E10 metric direction: {metric_name}")


def _row_status(row: pd.Series, metric_name: str) -> str:
    if metric_name == "r2":
        return str(row.get("r2_status", "unavailable"))
    if metric_name == "skill_vs_train_mean":
        return str(row.get("skill_status", "unavailable"))
    return "ok" if np.isfinite(pd.to_numeric(pd.Series([row.get(metric_name)]), errors="coerce").iloc[0]) else "unavailable"


def _key_text(row: pd.Series, key_columns: Sequence[str]) -> str:
    return ";".join(f"{column}={row[column]}" for column in key_columns) if key_columns else "overall"


def build_e10_deltas(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Build the exact preregistered test-only estimands and six-split summaries."""

    detail_rows: list[dict[str, object]] = []
    for estimand_name, reference_variant, comparator_variant in ESTIMANDS:
        reference_metadata = MODEL_VIEW_REGISTRY[reference_variant]
        comparator_metadata = MODEL_VIEW_REGISTRY[comparator_variant]
        comparator_aliases = ";".join(MODEL_VIEW_REGISTRY[comparator_variant].aliases)
        for table_name, frame in tables.items():
            if table_name not in _TABLE_KEYS:
                continue
            required = {
                "canonical_variant",
                "formal_split",
                "evaluation_split",
                "n_observed_cells",
                *_TABLE_KEYS[table_name],
                *METRIC_NAMES,
            }
            missing_columns = sorted(required - set(frame.columns))
            if missing_columns:
                raise E10AuditError(f"{table_name} is missing delta columns: {missing_columns}")
            test = frame.loc[frame["evaluation_split"] == "test"].copy()
            key_columns = ("formal_split", *_TABLE_KEYS[table_name])
            for variant in (reference_variant, comparator_variant):
                variant_rows = test.loc[test["canonical_variant"] == variant]
                if variant_rows.duplicated(list(key_columns), keep=False).any():
                    raise E10AuditError(f"{table_name} contains duplicate formal test keys for {variant}")
            reference = test.loc[test["canonical_variant"] == reference_variant]
            comparator = test.loc[test["canonical_variant"] == comparator_variant]
            merged = reference.merge(
                comparator,
                on=list(key_columns),
                how="outer",
                suffixes=("_reference", "_comparator"),
                indicator=True,
            )
            if not bool((merged["_merge"] == "both").all()):
                raise E10AuditError(
                    f"{table_name} requires matched rows across all six formal test splits "
                    f"for estimand {estimand_name}"
                )
            if set(merged["formal_split"].astype(str)) != set(FORMAL_SPLITS):
                raise E10AuditError(
                    f"{table_name} requires all six formal test splits for estimand {estimand_name}"
                )
            for _, merged_row in merged.iterrows():
                reference_row = pd.Series(
                    {column.removesuffix("_reference"): value for column, value in merged_row.items() if column.endswith("_reference")}
                )
                comparator_row = pd.Series(
                    {column.removesuffix("_comparator"): value for column, value in merged_row.items() if column.endswith("_comparator")}
                )
                key_source = pd.Series({column: merged_row[column] for column in key_columns})
                paired_support = min(
                    int(reference_row["n_observed_cells"]),
                    int(comparator_row["n_observed_cells"]),
                )
                for metric_name in METRIC_NAMES:
                    reference_value = float(reference_row[metric_name])
                    comparator_value = float(comparator_row[metric_name])
                    reference_status = _row_status(reference_row, metric_name)
                    comparator_status = _row_status(comparator_row, metric_name)
                    valid = (
                        reference_status == "ok"
                        and comparator_status == "ok"
                        and np.isfinite(reference_value)
                        and np.isfinite(comparator_value)
                    )
                    detail_rows.append(
                        {
                            "row_type": "formal_split",
                            "estimand": estimand_name,
                            "canonical_variant": reference_variant,
                            "reference_variant": reference_variant,
                            "reference_retrained": reference_metadata.retrained,
                            "reference_product_eligible": reference_metadata.product_eligible,
                            "reference_evidence_role": reference_metadata.evidence_role,
                            "comparator_variant": comparator_variant,
                            "comparator_aliases": comparator_aliases,
                            "comparator_retrained": comparator_metadata.retrained,
                            "comparator_product_eligible": comparator_metadata.product_eligible,
                            "comparator_evidence_role": comparator_metadata.evidence_role,
                            "table_name": table_name,
                            "metric_name": metric_name,
                            "key": _key_text(key_source, _TABLE_KEYS[table_name]),
                            "formal_split": str(merged_row["formal_split"]),
                            "evaluation_split": "test",
                            "favorable_direction": _metric_direction(metric_name),
                            "reference_value": reference_value,
                            "comparator_value": comparator_value,
                            "raw_delta_reference_minus_comparator": (
                                reference_value - comparator_value if valid else float("nan")
                            ),
                            "favorable_delta": (
                                _favorable_delta(metric_name, reference_value, comparator_value)
                                if valid
                                else float("nan")
                            ),
                            "paired_support": paired_support,
                            "delta_status": "ok" if valid else "unavailable",
                            "unweighted_favorable_delta": float("nan"),
                            "support_weighted_favorable_delta": float("nan"),
                            "unweighted_raw_delta": float("nan"),
                            "support_weighted_raw_delta": float("nan"),
                        }
                    )

    detail = pd.DataFrame(detail_rows)
    summary_rows: list[dict[str, object]] = []
    summary_keys = [
        "estimand",
        "reference_variant",
        "reference_retrained",
        "reference_product_eligible",
        "reference_evidence_role",
        "comparator_variant",
        "comparator_aliases",
        "comparator_retrained",
        "comparator_product_eligible",
        "comparator_evidence_role",
        "table_name",
        "metric_name",
        "key",
        "favorable_direction",
    ]
    for keys, group in detail.groupby(summary_keys, sort=False, dropna=False):
        if tuple(group["formal_split"].tolist()) != FORMAL_SPLITS:
            order = {name: index for index, name in enumerate(FORMAL_SPLITS)}
            group = group.assign(_order=group["formal_split"].map(order)).sort_values("_order")
        if set(group["formal_split"]) != set(FORMAL_SPLITS) or len(group) != len(FORMAL_SPLITS):
            raise E10AuditError("E10 macro summaries require all six formal test splits exactly once")
        valid = bool((group["delta_status"] == "ok").all())
        weights = group["paired_support"].to_numpy(dtype=float)
        favorable = group["favorable_delta"].to_numpy(dtype=float)
        raw = group["raw_delta_reference_minus_comparator"].to_numpy(dtype=float)
        valid = valid and bool(np.isfinite(favorable).all()) and bool(np.isfinite(raw).all()) and float(weights.sum()) > 0
        unpacked = dict(zip(summary_keys, keys, strict=True))
        summary_rows.append(
            {
                "row_type": "six_split_summary",
                "canonical_variant": unpacked["reference_variant"],
                **unpacked,
                "formal_split": "all_six",
                "evaluation_split": "test",
                "reference_value": float("nan"),
                "comparator_value": float("nan"),
                "raw_delta_reference_minus_comparator": float("nan"),
                "favorable_delta": float("nan"),
                "paired_support": int(weights.sum()),
                "delta_status": "ok" if valid else "unavailable_in_one_or_more_splits",
                "unweighted_favorable_delta": float(np.mean(favorable)) if valid else float("nan"),
                "support_weighted_favorable_delta": (
                    float(np.average(favorable, weights=weights)) if valid else float("nan")
                ),
                "unweighted_raw_delta": float(np.mean(raw)) if valid else float("nan"),
                "support_weighted_raw_delta": float(np.average(raw, weights=weights)) if valid else float("nan"),
            }
        )
    return pd.concat([detail, pd.DataFrame(summary_rows)], ignore_index=True)


def _atomic_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    return path


def _atomic_csv(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)
    return path


def _project_relative(project_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as exc:
        raise E10AuditError("E10 audit outputs must stay inside the project root") from exc


def _output_record(project_root: Path, path: Path) -> dict[str, str]:
    return {"display_path": _project_relative(project_root, path), "sha256": sha256_file(path)}


def _decision_report(tables: Mapping[str, pd.DataFrame], deltas: pd.DataFrame) -> str:
    lines = [
        "# E10 MODIS Incremental-Value Decision Report",
        "",
        "## Decision Boundary",
        "",
        "E10 is descriptive supplementary evidence. Formal-test results cannot promote, replace, or retune the frozen SPVA-Ag v1.0 product model.",
        "",
        "`full_spva_modis_occluded` is non-retrained and not product eligible. It is a checkpoint-mean occlusion diagnostic only.",
        "",
        "Train and validation rows are QA-only. All estimands below use formal test rows, and no failed stress split is removed from interpretation.",
        "",
        "## Registered Views",
        "",
    ]
    for model_view in MODEL_VIEW_REGISTRY.values():
        aliases = ", ".join(model_view.aliases) if model_view.aliases else "none"
        lines.append(
            f"- `{model_view.canonical_name}`: aliases={aliases}; retrained={str(model_view.retrained).lower()}; product_eligible={str(model_view.product_eligible).lower()}; macro_weight={model_view.macro_weight}"
        )
    lines.extend(["", "## Formal Test Split Evidence", ""])
    split = tables["split_metrics"]
    formal_test = split.loc[split["evaluation_split"] == "test"]
    for split_name in FORMAL_SPLITS:
        split_rows = formal_test.loc[formal_test["formal_split"] == split_name]
        lines.append(f"### {split_name}")
        lines.append("")
        for variant_name in MODEL_VIEW_REGISTRY:
            variant_rows = split_rows.loc[split_rows["canonical_variant"] == variant_name]
            if len(variant_rows) != 1:
                raise E10AuditError(
                    f"Decision report requires one formal test row for {variant_name}/{split_name}"
                )
            row = variant_rows.iloc[0]
            lines.append(
                f"- `{row['canonical_variant']}`: n={int(row['n_observed_cells'])}; RMSE={row['rmse']}; MAE={row['mae']}; bias={row['bias']}; R2={row['r2']} ({row['r2_status']}); skill={row['skill_vs_train_mean']} ({row['skill_status']})"
            )
        lines.append("")
    lines.extend(["## Formal-Split Transfer Failures", ""])
    detail = deltas.loc[deltas["row_type"] == "formal_split"].copy()
    favorable = pd.to_numeric(detail["favorable_delta"], errors="coerce")
    failures = detail.loc[(detail["delta_status"] != "ok") | (favorable < 0.0)].copy()
    failures = failures.sort_values(
        ["estimand", "formal_split", "table_name", "key", "metric_name"],
        kind="mergesort",
    )
    if failures.empty:
        lines.extend(["No negative or unavailable formal-split deltas.", ""])
    else:
        for _, row in failures.iterrows():
            lines.append(
                "- "
                f"estimand={row['estimand']}; split={row['formal_split']}; "
                f"table={row['table_name']}; key={row['key']}; metric={row['metric_name']}; "
                f"direction={row['favorable_direction']}; favorable_delta={row['favorable_delta']}; "
                f"paired_support={int(row['paired_support'])}; status={row['delta_status']}"
            )
        lines.append("")
    lines.extend(["## Six-Split Summaries", ""])
    summaries = deltas.loc[deltas["row_type"] == "six_split_summary"]
    for _, row in summaries.iterrows():
        lines.append(
            f"- {row['estimand']} / {row['table_name']} / {row['key']} / {row['metric_name']}: unweighted={row['unweighted_favorable_delta']}; support_weighted={row['support_weighted_favorable_delta']}; status={row['delta_status']}"
        )
    lines.extend(
        [
            "",
            "## Interpretation Rules",
            "",
            "Negative favorable deltas and unavailable stress-split metrics remain visible; they are not filtered from the report.",
            "",
            "No prediction cache was written. All tables are aggregate observed-mask metrics on the original ag scale.",
            "",
        ]
    )
    return "\n".join(lines)


def _expected_table_key_values(
    table_name: str,
    frame: pd.DataFrame,
) -> set[tuple[object, ...]]:
    if table_name == "split_metrics":
        return {()}
    if table_name == "keyband_metrics":
        return {(band,) for band in KEYBAND_WAVELENGTHS}
    if table_name == "wavelength_metrics":
        return {(wavelength,) for wavelength in range(275, 501)}
    if table_name == "slope_metrics":
        return {(name,) for name, _, _ in SLOPE_WINDOWS}
    if table_name == "depth_metrics":
        return {
            (scheme_name, depth_bin)
            for scheme_name in ("v1_reporting", "mechanism_e12")
            for depth_bin in (
                ("0-20", "20-200", "200+", "unknown")
                if scheme_name == "v1_reporting"
                else ("0-20", "20-100", "100-500", "500+", "unknown")
            )
        }
    if table_name == "reliability_gapfill_metrics":
        fixed = {
            "modis_reliability": ("[0,0.25)", "[0.25,0.5)", "[0.5,0.75)", "[0.75,1.0]", "missing_or_invalid"),
            "satellite_available": ("0", "1", "missing_or_invalid"),
            "satellite_high_risk_gapfill_flag": ("0", "1", "missing_or_invalid"),
            "satellite_source_year_count": ("0", "1-3", "4-7", "8+", "missing_or_invalid"),
            DISTANCE_COLUMN: ("[0,5)", "[5,25)", "[25,100)", "100+", "missing_or_invalid"),
        }
        out = {(stratum, level) for stratum, levels in fixed.items() for level in levels}
        gapfill = frame.loc[
            frame["stratum"] == "satellite_gapfill_level",
            "stratum_bin",
        ].astype(str)
        gapfill_levels = set(gapfill)
        if "missing_or_invalid" not in gapfill_levels:
            raise E10AuditError("E10 gapfill evidence must include missing_or_invalid")
        observed_levels = gapfill_levels - {"missing_or_invalid"}
        if not observed_levels or any(not level.isdigit() or int(level) < 0 for level in observed_levels):
            raise E10AuditError("E10 gapfill evidence contains invalid observed levels")
        out.update(("satellite_gapfill_level", level) for level in gapfill_levels)
        return out
    raise E10AuditError(f"Unknown E10 audit table: {table_name}")


def _validate_audit_package_completeness(
    tables: Mapping[str, pd.DataFrame],
    deltas: pd.DataFrame,
) -> None:
    expected_table_names = set(OUTPUT_TABLE_FILENAMES) - {"deltas"}
    if set(tables) != expected_table_names:
        raise E10AuditError("E10 audit package requires the exact aggregate table set")
    metadata_columns = {
        "canonical_variant",
        "aliases",
        "retrained",
        "product_eligible",
        "model_evidence_role",
        "macro_weight",
        "formal_split",
        "evaluation_split",
        "evidence_role",
    }
    for table_name in expected_table_names:
        frame = tables[table_name]
        required = metadata_columns | set(_TABLE_KEYS[table_name])
        missing = sorted(required - set(frame.columns))
        if missing:
            raise E10AuditError(f"{table_name} is missing package columns: {missing}")
        if set(frame["canonical_variant"].astype(str)) != set(MODEL_VIEW_REGISTRY):
            raise E10AuditError(f"{table_name} must contain exactly the four registered model views")
        if set(frame["formal_split"].astype(str)) != set(FORMAL_SPLITS):
            raise E10AuditError(f"{table_name} must contain exactly the six formal splits")
        if set(frame["evaluation_split"].astype(str)) != set(EVALUATION_SPLITS):
            raise E10AuditError(f"{table_name} must contain exactly train, validation, and test rows")
        if frame.duplicated(
            ["canonical_variant", "formal_split", "evaluation_split", *_TABLE_KEYS[table_name]],
            keep=False,
        ).any():
            raise E10AuditError(f"{table_name} contains duplicate package keys")
        expected_keys = _expected_table_key_values(table_name, frame)
        for variant_name, model_view in MODEL_VIEW_REGISTRY.items():
            variant_rows = frame.loc[frame["canonical_variant"] == variant_name]
            if variant_rows.empty:
                raise E10AuditError(f"{table_name} is missing model view {variant_name}")
            expected_aliases = ";".join(model_view.aliases)
            if (
                set(variant_rows["aliases"].fillna("").astype(str)) != {expected_aliases}
                or set(variant_rows["retrained"].astype(bool)) != {model_view.retrained}
                or set(variant_rows["product_eligible"].astype(bool)) != {model_view.product_eligible}
                or set(variant_rows["model_evidence_role"].astype(str)) != {model_view.evidence_role}
                or set(pd.to_numeric(variant_rows["macro_weight"], errors="coerce")) != {model_view.macro_weight}
            ):
                raise E10AuditError(f"{table_name} has inconsistent model-view metadata for {variant_name}")
            for formal_split in FORMAL_SPLITS:
                for evaluation_split in EVALUATION_SPLITS:
                    selected = variant_rows.loc[
                        (variant_rows["formal_split"] == formal_split)
                        & (variant_rows["evaluation_split"] == evaluation_split)
                    ]
                    actual_keys = {
                        tuple(row)
                        for row in selected.loc[:, list(_TABLE_KEYS[table_name])].itertuples(
                            index=False,
                            name=None,
                        )
                    } if _TABLE_KEYS[table_name] else ({()} if len(selected) == 1 else set())
                    if actual_keys != expected_keys:
                        raise E10AuditError(
                            f"{table_name} is incomplete for {variant_name}/{formal_split}/{evaluation_split}"
                        )
                    expected_evidence_role = "formal_test" if evaluation_split == "test" else "qa_only"
                    if set(selected["evidence_role"].astype(str)) != {expected_evidence_role}:
                        raise E10AuditError(f"{table_name} has an invalid evidence role")
    try:
        expected_deltas = build_e10_deltas(tables).reset_index(drop=True)
        pd.testing.assert_frame_equal(
            deltas.reset_index(drop=True),
            expected_deltas,
            check_dtype=False,
            check_exact=True,
        )
    except (AssertionError, E10AuditError) as exc:
        raise E10AuditError("E10 audit package delta table is incomplete or inconsistent") from exc


def write_e10_audit_package(
    *,
    project_root: Path | str,
    output_root: Path | str,
    tables: Mapping[str, pd.DataFrame],
    deltas: pd.DataFrame,
    input_fingerprint: str,
    input_snapshot_after_evaluation: Mapping[str, object],
) -> dict[str, Path]:
    """Write only the preregistered aggregate E10 package and update its manifest."""

    root = Path(project_root).resolve()
    destination = Path(output_root).resolve()
    _project_relative(root, destination)
    missing_tables = sorted(set(OUTPUT_TABLE_FILENAMES) - {"deltas"} - set(tables))
    if missing_tables:
        raise E10AuditError(f"E10 audit package is missing tables: {missing_tables}")
    registry_path = destination / "e10_run_registry.csv"
    manifest_path = destination / "e10_run_manifest.json"
    if not registry_path.is_file() or not manifest_path.is_file():
        raise E10AuditError("E10 audit package requires the training registry and run manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "training_complete_evaluation_pending":
        raise E10AuditError("E10 evaluation requires training_complete_evaluation_pending status")
    if str(input_snapshot_after_evaluation.get("fingerprint", "")) != str(input_fingerprint):
        raise E10AuditError("E10 after-evaluation snapshot must match the immutable input fingerprint")
    _validate_audit_package_completeness(tables, deltas)

    formal_output_names = {*OUTPUT_TABLE_FILENAMES.values(), "e10_decision_report.md"}
    existing = sorted(name for name in formal_output_names if (destination / name).exists())
    if existing:
        raise E10AuditError(f"E10 formal evaluation outputs are immutable once created: {existing}")

    staging = destination / f".evaluation-staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=False, exist_ok=False)
    promoted: list[Path] = []
    original_manifest = manifest_path.read_bytes()
    try:
        for table_name, filename in OUTPUT_TABLE_FILENAMES.items():
            frame = deltas if table_name == "deltas" else tables[table_name]
            _atomic_csv(staging / filename, frame)
        _atomic_text(staging / "e10_decision_report.md", _decision_report(tables, deltas))

        for filename in sorted(formal_output_names):
            final_path = destination / filename
            (staging / filename).replace(final_path)
            promoted.append(final_path)

        generated: dict[str, Path] = {
            filename: destination / filename for filename in formal_output_names
        }
        generated[registry_path.name] = registry_path
        output_records = {
            filename: _output_record(root, path)
            for filename, path in generated.items()
        }
        output_records[manifest_path.name] = {
            "display_path": _project_relative(root, manifest_path),
            "sha256": "excluded_self_reference",
        }
        manifest.update(
            {
                "status": "evaluation_complete",
                "evaluation_input_fingerprint": str(input_fingerprint),
                "input_snapshot_after_evaluation": dict(input_snapshot_after_evaluation),
                "evaluation_contract": {
                    "metric_source": "independent_E01_formulas",
                    "scale": "original_ag",
                    "support": "observed_mask_cells_only",
                    "bias": "prediction_minus_observation",
                    "baseline": "split_specific_train_fold_mean",
                    "formal_estimands": [list(item) for item in ESTIMANDS],
                    "test_split_macro_gate": list(FORMAL_SPLITS),
                    "prediction_cache_written": False,
                },
                "decision_boundary": {
                    "formal_test_can_promote_or_retune_v1": False,
                    "train_validation_role": "qa_only",
                    "stress_failures_retained": True,
                },
                "model_views": {
                    name: {
                        "aliases": list(value.aliases),
                        "retrained": value.retrained,
                        "product_eligible": value.product_eligible,
                        "evidence_role": value.evidence_role,
                        "macro_weight": value.macro_weight,
                    }
                    for name, value in MODEL_VIEW_REGISTRY.items()
                },
                "evaluation_outputs": output_records,
            }
        )
        _atomic_text(
            manifest_path,
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        )
        generated[manifest_path.name] = manifest_path
        return generated
    except Exception:
        for path in promoted:
            path.unlink(missing_ok=True)
        restore_path = manifest_path.with_name(f"{manifest_path.name}.restore-{uuid.uuid4().hex}")
        restore_path.write_bytes(original_manifest)
        os.replace(restore_path, manifest_path)
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise E10AuditError("E10 split config must be a YAML mapping")
    return payload


def _split_config(payload: Mapping[str, Any], *, split_name: str, splits_table: Path) -> SimpleNamespace:
    inputs = payload.get("inputs", {}) if isinstance(payload.get("inputs"), Mapping) else {}
    split = payload.get("split", {}) if isinstance(payload.get("split"), Mapping) else {}
    training = payload.get("training", {}) if isinstance(payload.get("training"), Mapping) else {}
    return SimpleNamespace(
        splits_table=str(splits_table),
        split_column=split_name,
        train_label=str(split.get("train_label", "train")),
        validation_label=str(split.get("validation_label", "validation")),
        test_label=str(split.get("test_label", "test")),
        validation_policy=str(split.get("validation_policy", training.get("validation_policy", "use_split_labels"))),
        validation_fraction=float(split.get("validation_fraction", training.get("validation_fraction", 0.15))),
        validation_seed=int(split.get("validation_seed", training.get("validation_seed", 0))),
        seed=int(training.get("seed", 0)),
        model_view_dir=inputs.get("model_view_dir"),
    )


def _annotate_tables(
    tables: Mapping[str, pd.DataFrame],
    *,
    formal_split: str,
    model_view: E10ModelView,
) -> dict[str, pd.DataFrame]:
    prefix = {
        "experiment_id": EXPERIMENT_ID,
        "canonical_variant": model_view.canonical_name,
        "aliases": ";".join(model_view.aliases),
        "retrained": model_view.retrained,
        "product_eligible": model_view.product_eligible,
        "model_evidence_role": model_view.evidence_role,
        "macro_weight": model_view.macro_weight,
        "formal_split": formal_split,
    }
    out: dict[str, pd.DataFrame] = {}
    for table_name, frame in tables.items():
        annotated = frame.copy()
        for column, value in reversed(list(prefix.items())):
            annotated.insert(0, column, value)
        out[table_name] = annotated
    return out


def _record_path(project_root: Path, record: Mapping[str, object]) -> Path:
    raw = str(record.get("display_path", ""))
    if not raw or Path(raw).is_absolute():
        raise E10AuditError("E10 input records require project-relative display_path values")
    path = (project_root / raw).resolve()
    _project_relative(project_root, path)
    if not path.is_file() or sha256_file(path) != str(record.get("sha256", "")):
        raise E10AuditError("E10 input record hash verification failed")
    return path


def _validate_training_boundary(output_root: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    manifest_path = output_root / "e10_run_manifest.json"
    registry_path = output_root / "e10_run_registry.csv"
    if not manifest_path.is_file() or not registry_path.is_file():
        raise E10AuditError("E10 evaluation requires completed training manifest and registry")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "training_complete_evaluation_pending":
        raise E10AuditError("E10 evaluation cannot weaken the training-completion gate")
    registry = pd.read_csv(registry_path, dtype=str).fillna("")
    expected = [(variant, split) for variant in RETRAINED_VARIANTS for split in FORMAL_SPLITS]
    actual = list(zip(registry.get("canonical_variant", []), registry.get("split", []), strict=False))
    if actual != expected or len(registry) != 12 or not bool((registry["status"] == "success").all()):
        raise E10AuditError("E10 evaluation requires exactly twelve successful canonical training jobs")
    return manifest, registry


def _validated_artifact_tree(
    *,
    project_root: Path,
    expected_root: Path,
    record: Mapping[str, object],
) -> None:
    root_text = str(record.get("root", ""))
    if not root_text or Path(root_text).is_absolute():
        raise E10AuditError("E10 completed artifact verification requires a relative root")
    recorded_root = (project_root / root_text).resolve()
    if recorded_root != expected_root.resolve() or not recorded_root.is_dir():
        raise E10AuditError("E10 completed artifact verification found a root mismatch")
    raw_files = record.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise E10AuditError("E10 completed artifact verification requires recorded files")
    recorded: dict[str, str] = {}
    for raw_file in raw_files:
        if not isinstance(raw_file, Mapping):
            raise E10AuditError("E10 completed artifact verification found an invalid file record")
        display_path = str(raw_file.get("display_path", ""))
        if not display_path or Path(display_path).is_absolute() or display_path in recorded:
            raise E10AuditError("E10 completed artifact verification found an invalid display path")
        path = (project_root / display_path).resolve()
        try:
            path.relative_to(recorded_root)
        except ValueError as exc:
            raise E10AuditError("E10 completed artifact verification found a path outside its root") from exc
        recorded[display_path] = str(raw_file.get("sha256", ""))
    actual_files = sorted(path for path in recorded_root.rglob("*") if path.is_file())
    actual_paths = {path.relative_to(project_root).as_posix() for path in actual_files}
    if actual_paths != set(recorded):
        raise E10AuditError("E10 completed artifact verification found changed file membership")
    for path in actual_files:
        display_path = path.relative_to(project_root).as_posix()
        if sha256_file(path) != recorded[display_path]:
            raise E10AuditError("E10 completed artifact verification found a SHA-256 mismatch")


def _validate_completed_training_artifacts(
    *,
    project_root: Path,
    output_root: Path,
    model_root: Path,
    manifest: Mapping[str, object],
    registry: pd.DataFrame,
) -> None:
    registry_path = output_root / "e10_run_registry.csv"
    if sha256_file(registry_path) != str(manifest.get("registry_sha256", "")):
        raise E10AuditError("E10 completed artifact verification found a registry mismatch")

    raw_config_hashes = manifest.get("generated_config_hashes")
    if not isinstance(raw_config_hashes, Mapping):
        raise E10AuditError("E10 completed artifact verification is missing generated config hashes")
    expected_config_keys = {
        f"{variant}/{split_name}.yaml"
        for variant in RETRAINED_VARIANTS
        for split_name in FORMAL_SPLITS
    }
    if set(map(str, raw_config_hashes)) != expected_config_keys:
        raise E10AuditError("E10 completed artifact verification found config membership mismatch")
    actual_configs = {
        path.relative_to(output_root / "configs").as_posix()
        for path in (output_root / "configs").rglob("*.yaml")
        if path.is_file()
    }
    if actual_configs != expected_config_keys:
        raise E10AuditError("E10 completed artifact verification found config membership mismatch")
    for relative_path, expected_hash in raw_config_hashes.items():
        path = output_root / "configs" / str(relative_path)
        if sha256_file(path) != str(expected_hash):
            raise E10AuditError("E10 completed artifact verification found a generated config mismatch")

    raw_manifest_hashes = manifest.get("artifact_manifest_hashes")
    if not isinstance(raw_manifest_hashes, Mapping):
        raise E10AuditError("E10 completed artifact verification is missing artifact manifest hashes")
    expected_manifest_keys = {
        f"artifact_manifests/{variant}/{split_name}.json"
        for variant in RETRAINED_VARIANTS
        for split_name in FORMAL_SPLITS
    }
    if set(map(str, raw_manifest_hashes)) != expected_manifest_keys:
        raise E10AuditError("E10 completed artifact verification found manifest membership mismatch")
    actual_manifests = {
        path.relative_to(output_root).as_posix()
        for path in (output_root / "artifact_manifests").rglob("*.json")
        if path.is_file()
    }
    if actual_manifests != expected_manifest_keys:
        raise E10AuditError("E10 completed artifact verification found manifest membership mismatch")

    for row in registry.itertuples(index=False):
        variant = str(row.canonical_variant)
        split_name = str(row.split)
        manifest_key = f"artifact_manifests/{variant}/{split_name}.json"
        artifact_path = output_root / manifest_key
        if sha256_file(artifact_path) != str(raw_manifest_hashes[manifest_key]):
            raise E10AuditError("E10 completed artifact verification found an artifact manifest mismatch")
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        if (
            payload.get("experiment_id") != EXPERIMENT_ID
            or payload.get("canonical_variant") != variant
            or payload.get("split") != split_name
        ):
            raise E10AuditError("E10 completed artifact verification found an identity mismatch")
        report_record = payload.get("report_artifacts")
        model_record = payload.get("model_artifacts")
        if not isinstance(report_record, Mapping) or not isinstance(model_record, Mapping):
            raise E10AuditError("E10 completed artifact verification found an invalid artifact tree")
        _validated_artifact_tree(
            project_root=project_root,
            expected_root=output_root / "runs" / variant / split_name,
            record=report_record,
        )
        _validated_artifact_tree(
            project_root=project_root,
            expected_root=model_root / variant / split_name,
            record=model_record,
        )


def _normalized_path_text(value: object) -> str:
    return str(value).replace("\\", "/")


def _canonical_config_value(value: object) -> object:
    if isinstance(value, Mapping):
        return tuple(
            (key, _canonical_config_value(item))
            for key, item in sorted(
                value.items(),
                key=lambda pair: (
                    type(pair[0]).__module__,
                    type(pair[0]).__qualname__,
                    repr(pair[0]),
                ),
            )
        )
    if isinstance(value, (list, tuple)):
        return tuple(_canonical_config_value(item) for item in value)
    return value


def _normalization_vector(payload: Mapping[str, object], group: str, name: str) -> np.ndarray:
    group_payload = payload.get(group)
    if not isinstance(group_payload, Mapping) or name not in group_payload:
        raise E10AuditError(f"E10 checkpoint normalization is missing {group}.{name}")
    vector = np.asarray(group_payload[name], dtype=float)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise E10AuditError(f"E10 checkpoint normalization has invalid {group}.{name}")
    return vector


def _validate_retrained_checkpoint_identity(
    *,
    full_checkpoint_path: Path,
    full_normalization_path: Path,
    candidate_checkpoint_path: Path,
    candidate_normalization_path: Path,
    generated_config_path: Path,
    canonical_variant: str,
    split_name: str,
) -> None:
    if canonical_variant not in TRAINING_VARIANT_REGISTRY:
        raise E10AuditError(f"Unknown E10 retrained checkpoint identity: {canonical_variant}")
    full_payload = torch.load(full_checkpoint_path, map_location="cpu", weights_only=False)
    candidate_payload = torch.load(candidate_checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(full_payload, Mapping) or not isinstance(candidate_payload, Mapping):
        raise E10AuditError("E10 checkpoint identity requires mapping payloads")
    full_config = full_payload.get("config")
    candidate_config = candidate_payload.get("config")
    if not isinstance(full_config, Mapping) or not isinstance(candidate_config, Mapping):
        raise E10AuditError("E10 checkpoint identity requires saved training configs")
    generated = _load_yaml(generated_config_path)
    generated_inputs = generated.get("inputs")
    generated_split = generated.get("split")
    generated_outputs = generated.get("outputs")
    generated_ablation = generated.get("feature_ablation")
    if not all(
        isinstance(value, Mapping)
        for value in (generated_inputs, generated_split, generated_outputs, generated_ablation)
    ):
        raise E10AuditError("E10 generated config is missing checkpoint identity sections")

    expected_saved_config = asdict(config_from_yaml(generated))
    if set(candidate_config) != set(expected_saved_config):
        raise E10AuditError("E10 checkpoint config keys do not match generated config")
    for key, expected_value in expected_saved_config.items():
        actual_value = candidate_config.get(key)
        if key in {"model_view_dir", "splits_table", "output_dir", "model_dir"}:
            matches = _normalized_path_text(actual_value) == _normalized_path_text(expected_value)
        else:
            matches = _canonical_config_value(actual_value) == _canonical_config_value(expected_value)
        if not matches:
            raise E10AuditError(f"E10 checkpoint config does not match generated config: {key}")
    if str(candidate_config.get("split_column")) != split_name:
        raise E10AuditError("E10 checkpoint config split identity mismatch")

    ablation_keys = {
        "ablation_policy",
        "disabled_dynamic_features",
        "disabled_dynamic_fill_values",
    }
    path_keys = {"output_dir", "model_dir"}
    full_scientific = {
        key: value for key, value in full_config.items() if key not in ablation_keys | path_keys
    }
    candidate_scientific = {
        key: value for key, value in candidate_config.items() if key not in ablation_keys | path_keys
    }
    if candidate_scientific != full_scientific:
        raise E10AuditError("E10 retrained checkpoint scientific config differs from frozen reference")
    if candidate_payload.get("model_config") != full_payload.get("model_config"):
        raise E10AuditError("E10 retrained checkpoint model config differs from frozen reference")
    if candidate_payload.get("initialization") != full_payload.get("initialization"):
        raise E10AuditError("E10 retrained checkpoint initializer identity differs from frozen reference")
    for key in ("dynamic_features", "static_features", "wavelengths"):
        if list(candidate_payload.get(key, [])) != list(full_payload.get(key, [])):
            raise E10AuditError(f"E10 retrained checkpoint {key} differ from frozen reference")

    expected_variant = TRAINING_VARIANT_REGISTRY[canonical_variant]
    expected_disabled = tuple(expected_variant.disabled_dynamic_features)
    if (
        generated_ablation.get("policy") != TRAINING_CONSTANT_BEFORE_FIT
        or tuple(generated_ablation.get("disabled_dynamic_features", ())) != expected_disabled
        or set((generated_ablation.get("disabled_dynamic_fill_values") or {}).keys())
        != set(expected_disabled)
        or any(
            float((generated_ablation.get("disabled_dynamic_fill_values") or {})[name]) != 0.0
            for name in expected_disabled
        )
    ):
        raise E10AuditError("E10 generated config ablation identity mismatch")

    full_normalization = json.loads(full_normalization_path.read_text(encoding="utf-8"))
    candidate_normalization = json.loads(candidate_normalization_path.read_text(encoding="utf-8"))
    if not isinstance(full_normalization, Mapping) or not isinstance(candidate_normalization, Mapping):
        raise E10AuditError("E10 checkpoint normalization must contain JSON mappings")
    for key in ("dynamic_features", "static_features"):
        if list(candidate_normalization.get(key, [])) != list(full_normalization.get(key, [])):
            raise E10AuditError(f"E10 retrained normalization {key} differ from frozen reference")
    dynamic_features = list(candidate_normalization.get("dynamic_features", []))
    if set(expected_disabled) - set(dynamic_features):
        raise E10AuditError("E10 retrained normalization is missing disabled features")
    disabled_indices = {dynamic_features.index(name) for name in expected_disabled}
    for statistic in ("median", "mean", "scale"):
        full_vector = _normalization_vector(full_normalization, "dynamic", statistic)
        candidate_vector = _normalization_vector(candidate_normalization, "dynamic", statistic)
        if candidate_vector.shape != full_vector.shape or candidate_vector.size != len(dynamic_features):
            raise E10AuditError("E10 retrained dynamic normalization shape mismatch")
        for index in range(candidate_vector.size):
            expected_value = (
                1.0 if statistic == "scale" else 0.0
            ) if index in disabled_indices else full_vector[index]
            if not np.isclose(candidate_vector[index], expected_value, rtol=0.0, atol=1.0e-12):
                raise E10AuditError("E10 retrained disabled-column normalization mismatch")
    for statistic in ("median", "mean", "scale"):
        full_vector = _normalization_vector(full_normalization, "static", statistic)
        candidate_vector = _normalization_vector(candidate_normalization, "static", statistic)
        if candidate_vector.shape != full_vector.shape or not np.allclose(
            candidate_vector,
            full_vector,
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise E10AuditError("E10 retrained static normalization differs from frozen reference")


def _validated_e10_root(project_root: Path, path: Path, *, top_level: str) -> Path:
    resolved = path.resolve()
    relative = Path(_project_relative(project_root, resolved))
    if not relative.parts or relative.parts[0] != top_level:
        raise E10AuditError(f"E10 {top_level} root must stay under {top_level}/")
    ignored = __import__("subprocess").run(
        ["git", "check-ignore", "-q", "--", relative.as_posix()],
        cwd=project_root,
        check=False,
    )
    if ignored.returncode != 0:
        raise E10AuditError(f"E10 {top_level} root must be git-ignored")
    return resolved


def _run_e10_evaluation_impl(
    *,
    project_root: Path | str,
    e00_freeze_manifest: Path | str,
    e00_reproduction_manifest: Path | str,
    e01_manifest: Path | str,
    output_root: Path | str,
    model_root: Path | str,
    device: str = "auto",
) -> dict[str, Path]:
    """Run the preregistered aggregate-only E10 evaluation after training succeeds."""

    root = Path(project_root).resolve()
    destination = _validated_e10_root(root, Path(output_root), top_level="outputs")
    retrained_models = _validated_e10_root(root, Path(model_root), top_level="models")
    training_manifest, training_registry = _validate_training_boundary(destination)
    _validate_completed_training_artifacts(
        project_root=root,
        output_root=destination,
        model_root=retrained_models,
        manifest=training_manifest,
        registry=training_registry,
    )
    before = validate_e10_prerequisites(
        project_root=root,
        e00_freeze_manifest=e00_freeze_manifest,
        e00_reproduction_manifest=e00_reproduction_manifest,
        e01_manifest=e01_manifest,
    )
    recorded_before = training_manifest.get("input_snapshot_before", {})
    recorded_after = training_manifest.get("input_snapshot_after", {})
    if (
        not isinstance(recorded_before, Mapping)
        or not isinstance(recorded_after, Mapping)
        or recorded_before.get("fingerprint") != before.get("fingerprint")
        or recorded_after.get("fingerprint") != before.get("fingerprint")
    ):
        raise E10AuditError("E10 evaluation requires unchanged training-time immutable input snapshots")

    e01_path = Path(e01_manifest)
    if not e01_path.is_absolute():
        e01_path = root / e01_path
    e01 = json.loads(e01_path.read_text(encoding="utf-8"))
    inputs = e01.get("inputs", {})
    if not isinstance(inputs, Mapping):
        raise E10AuditError("E01 manifest is missing input records")
    report_records = inputs.get("report_root", {}).get("required_files", {})
    full_model_records = inputs.get("model_root", {}).get("required_files", {})
    if not isinstance(report_records, Mapping) or not isinstance(full_model_records, Mapping):
        raise E10AuditError("E01 manifest is missing split-specific reference records")
    first_config = _load_yaml(_record_path(root, report_records[FORMAL_SPLITS[0]]))
    first_inputs = first_config.get("inputs", {})
    if not isinstance(first_inputs, Mapping):
        raise E10AuditError("E00-v2 config is missing inputs")
    model_view_dir = (root / str(first_inputs["model_view_dir"])).resolve()
    splits_table = (root / str(first_inputs["splits_table"])).resolve()
    view = load_model_view(model_view_dir)
    resolved_device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)

    combined: dict[str, list[pd.DataFrame]] = {
        table_name: [] for table_name in OUTPUT_TABLE_FILENAMES if table_name != "deltas"
    }
    for split_name in FORMAL_SPLITS:
        config = _load_yaml(_record_path(root, report_records[split_name]))
        split_config = _split_config(config, split_name=split_name, splits_table=splits_table)
        positions = _split_positions(view.samples["sample_id"], split_config)
        full_records = full_model_records[split_name]
        full_checkpoint_path = _record_path(root, full_records["checkpoint"])
        full_normalization_path = _record_path(root, full_records["normalization"])
        full_checkpoint = load_frozen_checkpoint(
            full_checkpoint_path,
            full_normalization_path,
            resolved_device,
        )
        _validate_checkpoint_role(
            full_checkpoint,
            canonical_variant="full_spva_v1",
            split_name=split_name,
        )
        checkpoints: dict[str, FrozenCheckpoint] = {"full_spva_v1": full_checkpoint}
        for variant in RETRAINED_VARIANTS:
            checkpoint_path = retrained_models / variant / split_name / "spva_ag_v1_state.pt"
            normalization_path = retrained_models / variant / split_name / "normalization.json"
            if not checkpoint_path.is_file() or not normalization_path.is_file():
                raise E10AuditError(f"Missing retrained checkpoint artifacts for {variant}/{split_name}")
            _validate_retrained_checkpoint_identity(
                full_checkpoint_path=full_checkpoint_path,
                full_normalization_path=full_normalization_path,
                candidate_checkpoint_path=checkpoint_path,
                candidate_normalization_path=normalization_path,
                generated_config_path=destination / "configs" / variant / f"{split_name}.yaml",
                canonical_variant=variant,
                split_name=split_name,
            )
            checkpoint = load_frozen_checkpoint(checkpoint_path, normalization_path, resolved_device)
            _validate_checkpoint_role(
                checkpoint,
                canonical_variant=variant,
                split_name=split_name,
            )
            checkpoints[variant] = checkpoint

        for variant_name in MODEL_VIEW_REGISTRY:
            if variant_name == "full_spva_modis_occluded":
                checkpoint = full_checkpoint
                predictor = checkpoint_mean_occlusion
            else:
                checkpoint = checkpoints[variant_name]
                predictor = predict_frozen_checkpoint
            evaluated = evaluate_e10_checkpoint(checkpoint, view, positions, predictor=predictor)
            annotated = _annotate_tables(
                evaluated,
                formal_split=split_name,
                model_view=MODEL_VIEW_REGISTRY[variant_name],
            )
            for table_name, frame in annotated.items():
                combined[table_name].append(frame)

    combined_tables = {
        table_name: pd.concat(frames, ignore_index=True) for table_name, frames in combined.items()
    }
    deltas = build_e10_deltas(combined_tables)
    after = validate_e10_prerequisites(
        project_root=root,
        e00_freeze_manifest=e00_freeze_manifest,
        e00_reproduction_manifest=e00_reproduction_manifest,
        e01_manifest=e01_manifest,
    )
    if after.get("fingerprint") != before.get("fingerprint"):
        raise E10AuditError("Immutable E00/E01 inputs changed during E10 evaluation")
    generated = write_e10_audit_package(
        project_root=root,
        output_root=destination,
        tables=combined_tables,
        deltas=deltas,
        input_fingerprint=str(before["fingerprint"]),
        input_snapshot_after_evaluation=after,
    )
    return generated


def run_e10_evaluation(
    *,
    project_root: Path | str,
    e00_freeze_manifest: Path | str,
    e00_reproduction_manifest: Path | str,
    e01_manifest: Path | str,
    output_root: Path | str,
    model_root: Path | str,
    device: str = "auto",
) -> dict[str, Path]:
    """Run E10 evaluation and preserve a sanitized blocker on failure."""

    root = Path(project_root).resolve()
    destination = Path(output_root)
    if not destination.is_absolute():
        destination = root / destination
    destination = destination.resolve()
    blocker_path = destination / "e10_evaluation_blocker.json"
    try:
        generated = _run_e10_evaluation_impl(
            project_root=root,
            e00_freeze_manifest=e00_freeze_manifest,
            e00_reproduction_manifest=e00_reproduction_manifest,
            e01_manifest=e01_manifest,
            output_root=destination,
            model_root=model_root,
            device=device,
        )
    except Exception as exc:
        try:
            _project_relative(root, destination)
            if destination.is_dir():
                _atomic_text(
                    blocker_path,
                    json.dumps(
                        {
                            "experiment_id": EXPERIMENT_ID,
                            "status": "evaluation_failed",
                            "stage": "evaluation",
                            "error_type": type(exc).__name__,
                            "error": _sanitize_message(root, exc),
                        },
                        indent=2,
                        sort_keys=True,
                        ensure_ascii=True,
                    )
                    + "\n",
                )
        except Exception:
            pass
        raise
    blocker_path.unlink(missing_ok=True)
    return generated


__all__ = [
    "E10AuditError",
    "E10ModelView",
    "MODEL_VIEW_REGISTRY",
    "OUTPUT_TABLE_FILENAMES",
    "REQUIRED_OUTPUT_FILENAMES",
    "StratumAssignment",
    "build_e10_deltas",
    "build_serving_time_strata",
    "checkpoint_mean_occlusion",
    "evaluate_e10_checkpoint",
    "run_e10_evaluation",
    "write_e10_audit_package",
]
