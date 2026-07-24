"""Outer-validation metrics for the frozen SPVA-Ag v2 method-paper protocol."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from spva_ag.evaluation.metric_audit import window_slopes
from spva_ag.models.spva_ag_v1 import DEFAULT_DYNAMIC_FEATURES
from spva_ag.training.dataset import load_fit_view, load_serving_view
from spva_ag.training.method_paper import (
    METHOD_PAPER_DYNAMIC_FEATURES,
    METHOD_PAPER_STATIC_FEATURES,
    MethodPaperRuntimeError,
    augment_method_paper_predictors,
    profile_depth_bin_balanced_weights,
    sample_group_power_weights,
    sha256_file,
    weighted_spectrum_metrics,
)
from spva_ag.training.transforms import (
    inverse_log_predictions,
    make_log_targets,
    masked_regression_metrics,
    replace_sentinels_with_nan,
)


REPRESENTATIVE_MAGNITUDES: tuple[int, ...] = (275, 350, 380, 443)
REPRESENTATIVE_SLOPES: tuple[tuple[int, int], ...] = ((275, 295), (380, 443))


@dataclass(frozen=True)
class MethodPaperOuterValidation:
    samples: pd.DataFrame
    raw_dynamic: np.ndarray
    raw_static: np.ndarray
    values: np.ndarray
    observed_mask: np.ndarray
    wavelengths: np.ndarray
    sample_weights: np.ndarray
    component_ids: np.ndarray
    native_support_classes: np.ndarray
    manifest_sha256: str
    split_sha256: str


@dataclass(frozen=True)
class MethodPaperPredictionMetrics:
    overall: pd.DataFrame
    wavelength: pd.DataFrame
    representative: pd.DataFrame
    slopes: pd.DataFrame
    residual_strata: pd.DataFrame
    scatter_pairs: pd.DataFrame


@dataclass(frozen=True)
class MethodPaperOuterServing:
    """Target-free outer-validation predictors after role-boundary checks."""

    samples: pd.DataFrame
    raw_dynamic: np.ndarray
    raw_static: np.ndarray
    wavelengths: np.ndarray
    sample_weights: np.ndarray
    component_ids: np.ndarray
    requested_ids: tuple[str, ...]
    manifest_sha256: str
    split_sha256: str


def load_method_paper_outer_serving(
    outer_bridge_dir: str | Path,
    protocol: Mapping[str, Any],
) -> MethodPaperOuterServing:
    """Load predictors and validate roles without opening either target store."""

    root = Path(outer_bridge_dir)
    boundary = protocol["data_boundary"]
    manifest_path = root / str(
        boundary.get("outer_manifest_name", "v1_style_bridge_manifest.json")
    )
    split_path = root / str(boundary.get("outer_split_name", "splits.parquet"))
    split_column = str(
        boundary.get("outer_split_column", "v1_style_bridge_split")
    )
    manifest_hash = sha256_file(manifest_path)
    split_hash = sha256_file(split_path)
    if manifest_hash != boundary["outer_bridge_manifest_sha256"]:
        raise MethodPaperRuntimeError("outer-validation manifest hash mismatch")
    if split_hash != boundary["outer_bridge_split_sha256"]:
        raise MethodPaperRuntimeError("outer-validation split hash mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    formal_test_rows = manifest.get("counts", {}).get(
        "formal_test_rows_materialized",
        manifest.get("declarations", {}).get("formal_test_rows_materialized", -1),
    )
    if int(formal_test_rows) != 0:
        raise MethodPaperRuntimeError("formal test is present in the outer bridge")
    serving = load_serving_view(root)
    splits = pd.read_parquet(split_path)
    required = {
        "sample_id",
        split_column,
        "quotient_leakage_component_id",
    }
    if not required.issubset(splits.columns):
        raise MethodPaperRuntimeError("outer-validation split schema drifted")
    split_ids = splits["sample_id"].astype(str)
    sample_ids = serving.samples["sample_id"].astype(str)
    if split_ids.duplicated().any() or set(split_ids) != set(sample_ids):
        raise MethodPaperRuntimeError("outer-validation split IDs are invalid")
    aligned = splits.assign(sample_id=split_ids).set_index("sample_id").loc[sample_ids]
    roles = aligned[split_column].astype(str).to_numpy()
    expected_counts = {
        "fit_pool": int(boundary["outer_rows"]["fit_pool"]),
        "outer_validation": int(boundary["outer_rows"]["validation"]),
    }
    if pd.Series(roles).value_counts().to_dict() != expected_counts:
        raise MethodPaperRuntimeError("outer-validation role counts drifted")
    raw_components = aligned["quotient_leakage_component_id"]
    component_text = raw_components.astype("string").str.strip()
    if (
        component_text.isna().any()
        or component_text.str.lower().isin({"", "nan", "none", "null"}).any()
    ):
        raise MethodPaperRuntimeError("outer-validation component IDs are invalid")
    if (
        pd.DataFrame({"component": component_text, "role": roles})
        .groupby("component", sort=False)["role"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise MethodPaperRuntimeError("quotient component crosses outer roles")
    sample_groups = serving.samples["sample_group_id"].astype("string").str.strip()
    if (
        sample_groups.isna().any()
        or sample_groups.str.lower().isin({"", "nan", "none", "null"}).any()
    ):
        raise MethodPaperRuntimeError("outer-validation sample-group IDs are invalid")
    if (
        pd.DataFrame({"sample_group": sample_groups, "role": roles})
        .groupby("sample_group", sort=False)["role"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise MethodPaperRuntimeError("sample group crosses outer roles")
    if bool(boundary.get("quotient_components_cross_roles", True)) or bool(
        boundary.get("sample_groups_cross_roles", True)
    ):
        raise MethodPaperRuntimeError("protocol leakage-boundary declarations failed")
    positions = np.flatnonzero(roles == "outer_validation").astype(np.int64)
    requested_ids = tuple(sample_ids.iloc[positions].tolist())
    selected_samples = serving.samples.iloc[positions].reset_index(drop=True).copy()
    weights = sample_group_power_weights(
        selected_samples,
        power=float(
            protocol["common_neural_training"]["loss"]["sample_group_weighting"][
                "weight_power"
            ]
        ),
    )
    profile_weighting = dict(
        protocol["common_neural_training"]["loss"]["sample_group_weighting"].get(
            "profile_depth_bin_balance", {}
        )
    )
    if bool(profile_weighting.get("enabled", False)):
        weights = profile_depth_bin_balanced_weights(
            selected_samples,
            weights,
            np.full(len(selected_samples), "outer_validation", dtype=object),
            source_file_suffixes=tuple(profile_weighting["source_file_suffixes"]),
            source_file_contains=tuple(profile_weighting["source_file_contains"]),
            depth_bin_width_m=float(profile_weighting["depth_bin_width_m"]),
            require_single_datetime_and_location=bool(
                profile_weighting.get("require_single_datetime_and_location", True)
            ),
            invalid_depth_policy=str(
                profile_weighting.get(
                    "invalid_depth_policy", "retain_base_weight"
                )
            ),
        )
    component_ids = component_text.iloc[positions].astype(str).to_numpy()
    return MethodPaperOuterServing(
        samples=selected_samples,
        raw_dynamic=serving.dynamic[positions].copy(),
        raw_static=serving.static[positions].copy(),
        wavelengths=serving.wavelengths.astype(np.float32),
        sample_weights=weights,
        component_ids=component_ids,
        requested_ids=requested_ids,
        manifest_sha256=manifest_hash,
        split_sha256=split_hash,
    )


def load_method_paper_outer_validation(
    outer_bridge_dir: str | Path,
    protocol: Mapping[str, Any],
) -> MethodPaperOuterValidation:
    """Request target rows only after the target-free role boundary passes."""

    serving_authority = load_method_paper_outer_serving(outer_bridge_dir, protocol)
    target_view = load_fit_view(outer_bridge_dir, serving_authority.requested_ids)
    boundary = protocol["data_boundary"]
    if int(target_view.observed_mask.sum()) != int(
        boundary.get(
            "outer_validation_observed_cells",
            boundary["outer_rows"].get("validation_observed_cells", -1),
        )
    ):
        raise MethodPaperRuntimeError("outer-validation observed-cell count drifted")
    if tuple(target_view.sample_ids) != serving_authority.requested_ids:
        raise MethodPaperRuntimeError("outer-validation target order drifted")
    return MethodPaperOuterValidation(
        samples=serving_authority.samples,
        raw_dynamic=serving_authority.raw_dynamic,
        raw_static=serving_authority.raw_static,
        values=target_view.values,
        observed_mask=target_view.observed_mask,
        wavelengths=target_view.wavelengths.astype(np.float32),
        sample_weights=serving_authority.sample_weights,
        component_ids=serving_authority.component_ids,
        native_support_classes=native_support_class_labels(
            target_view.observed_mask,
            protocol["common_neural_training"]["loss"].get(
                "native_support_interpolation", {}
            ).get("classes"),
        ),
        manifest_sha256=serving_authority.manifest_sha256,
        split_sha256=serving_authority.split_sha256,
    )


def transform_outer_predictors(
    authority: MethodPaperOuterServing | MethodPaperOuterValidation,
    normalization: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a member's frozen ablation and inner-fit normalization."""

    dynamic, dynamic_features = augment_method_paper_predictors(
        authority.samples,
        authority.raw_dynamic,
        tuple(DEFAULT_DYNAMIC_FEATURES),
    )
    if dynamic_features != METHOD_PAPER_DYNAMIC_FEATURES:
        raise MethodPaperRuntimeError("outer dynamic feature order drifted")
    if (
        tuple(normalization.get("dynamic_features", ()))
        != METHOD_PAPER_DYNAMIC_FEATURES
    ):
        raise MethodPaperRuntimeError("member dynamic normalization order drifted")
    if tuple(normalization.get("static_features", ())) != METHOD_PAPER_STATIC_FEATURES:
        raise MethodPaperRuntimeError("member static normalization order drifted")
    static = np.asarray(authority.raw_static, dtype=np.float32).copy()
    dynamic = np.asarray(dynamic, dtype=np.float32).copy()
    fill_values = dict(
        normalization.get(
            "ablation_fill_values",
            normalization.get("disabled_dynamic_fill_values", {}),
        )
        or {}
    )
    for name, raw_value in fill_values.items():
        value = float(raw_value)
        if name in METHOD_PAPER_DYNAMIC_FEATURES:
            dynamic[:, METHOD_PAPER_DYNAMIC_FEATURES.index(name)] = value
        elif name in METHOD_PAPER_STATIC_FEATURES:
            static[:, METHOD_PAPER_STATIC_FEATURES.index(name)] = value
        else:
            raise MethodPaperRuntimeError(
                f"unknown normalization ablation feature: {name}"
            )

    def transform(matrix: np.ndarray, block_name: str, width: int) -> np.ndarray:
        block = normalization.get(block_name, {})
        median = np.asarray(block.get("median", ()), dtype=float)
        mean = np.asarray(block.get("mean", ()), dtype=float)
        scale = np.asarray(block.get("scale", ()), dtype=float)
        if any(array.shape != (width,) for array in (median, mean, scale)):
            raise MethodPaperRuntimeError("member normalization shape drifted")
        if not np.all(np.isfinite(median) & np.isfinite(mean)):
            raise MethodPaperRuntimeError(
                "member normalization contains nonfinite centers"
            )
        if not np.all(np.isfinite(scale) & (scale > 0.0)):
            raise MethodPaperRuntimeError("member normalization scales are invalid")
        clean = replace_sentinels_with_nan(matrix)
        filled = np.where(np.isfinite(clean), clean, median.reshape(1, -1))
        output = (filled - mean.reshape(1, -1)) / scale.reshape(1, -1)
        return np.asarray(output, dtype=np.float32)

    return transform(dynamic, "dynamic", 48), transform(static, "static", 8)


def _metric_rows(
    *,
    experiment_id: str,
    true_linear: np.ndarray,
    prediction_linear: np.ndarray,
    mask: np.ndarray,
    row_weights: np.ndarray,
    baseline_linear: np.ndarray,
) -> list[dict[str, Any]]:
    true_log, log_mask = make_log_targets(true_linear, mask)
    prediction_log, prediction_log_mask = make_log_targets(
        prediction_linear, np.isfinite(prediction_linear)
    )
    log_mask &= prediction_log_mask
    baseline_log = np.log(np.maximum(np.asarray(baseline_linear, dtype=float), 1.0e-8))
    rows: list[dict[str, Any]] = []
    for domain, true, prediction, supported, baseline in (
        ("linear", true_linear, prediction_linear, mask, baseline_linear),
        ("natural_log", true_log, prediction_log, log_mask, baseline_log),
    ):
        rows.append(
            {
                "experiment_id": experiment_id,
                "domain": domain,
                "aggregation": "sample_group_weighted_spectrum",
                **weighted_spectrum_metrics(
                    true,
                    prediction,
                    supported,
                    row_weights,
                    baseline=baseline,
                ),
            }
        )
        micro = masked_regression_metrics(
            true,
            prediction,
            supported,
            baseline=baseline,
        )
        micro["skill_vs_inner_fit_mean"] = micro.pop("skill_vs_train_mean")
        rows.append(
            {
                "experiment_id": experiment_id,
                "domain": domain,
                "aggregation": "observed_cell_micro",
                **micro,
            }
        )
    return rows


def _wavelength_metrics(
    experiment_id: str,
    authority: MethodPaperOuterValidation,
    prediction_linear: np.ndarray,
    baseline_linear: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column, wavelength in enumerate(authority.wavelengths.astype(int)):
        block_rows = _metric_rows(
            experiment_id=experiment_id,
            true_linear=authority.values[:, column : column + 1],
            prediction_linear=prediction_linear[:, column : column + 1],
            mask=authority.observed_mask[:, column : column + 1],
            row_weights=authority.sample_weights,
            baseline_linear=np.asarray(baseline_linear)[column : column + 1],
        )
        for row in block_rows:
            rows.append({"wavelength_nm": int(wavelength), **row})
    return pd.DataFrame(rows)


def _representative_metrics(
    experiment_id: str,
    authority: MethodPaperOuterValidation,
    prediction_linear: np.ndarray,
    baseline_linear: np.ndarray,
    *,
    slope_min_observed: int,
    slope_min_span_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    slope_rows: list[dict[str, Any]] = []
    scatter_frames: list[pd.DataFrame] = []
    wavelengths = authority.wavelengths.astype(int)
    for wavelength in REPRESENTATIVE_MAGNITUDES:
        column = int(np.flatnonzero(wavelengths == wavelength)[0])
        true = authority.values[:, column]
        prediction = prediction_linear[:, column]
        mask = authority.observed_mask[:, column] & np.isfinite(prediction)
        block_rows = _metric_rows(
            experiment_id=experiment_id,
            true_linear=true.reshape(-1, 1),
            prediction_linear=prediction.reshape(-1, 1),
            mask=mask.reshape(-1, 1),
            row_weights=authority.sample_weights,
            baseline_linear=np.asarray([baseline_linear[column]]),
        )
        metric_rows.extend(
            {"output_id": f"ag{wavelength}", **row} for row in block_rows
        )
        scatter_frames.append(
            pd.DataFrame(
                {
                    "experiment_id": experiment_id,
                    "output_id": f"ag{wavelength}",
                    "observed": true[mask],
                    "predicted": prediction[mask],
                }
            )
        )
    for start, end in REPRESENTATIVE_SLOPES:
        shared_support_mask = authority.observed_mask & np.isfinite(prediction_linear)
        true_slope = window_slopes(
            authority.values,
            shared_support_mask,
            authority.wavelengths,
            start,
            end,
            min_observed=slope_min_observed,
            min_span_fraction=slope_min_span_fraction,
        )
        prediction_slope = window_slopes(
            prediction_linear,
            shared_support_mask,
            authority.wavelengths,
            start,
            end,
            min_observed=slope_min_observed,
            min_span_fraction=slope_min_span_fraction,
        )
        baseline_slope = window_slopes(
            np.broadcast_to(
                np.asarray(baseline_linear).reshape(1, -1),
                authority.values.shape,
            ),
            shared_support_mask,
            authority.wavelengths,
            start,
            end,
            min_observed=slope_min_observed,
            min_span_fraction=slope_min_span_fraction,
        )
        valid = np.isfinite(true_slope) & np.isfinite(prediction_slope)
        output_id = f"S{start}-{end}"
        slope_rows.append(
            {
                "experiment_id": experiment_id,
                "output_id": output_id,
                "aggregation": "sample_group_weighted_spectrum",
                **weighted_spectrum_metrics(
                    true_slope.reshape(-1, 1),
                    prediction_slope.reshape(-1, 1),
                    valid.reshape(-1, 1),
                    authority.sample_weights,
                    baseline=baseline_slope.reshape(-1, 1),
                ),
            }
        )
        slope_rows.append(
            {
                "experiment_id": experiment_id,
                "output_id": output_id,
                "aggregation": "observed_cell_micro",
                **masked_regression_metrics(
                    true_slope.reshape(-1, 1),
                    prediction_slope.reshape(-1, 1),
                    valid.reshape(-1, 1),
                    baseline=baseline_slope.reshape(-1, 1),
                ),
            }
        )
        scatter_frames.append(
            pd.DataFrame(
                {
                    "experiment_id": experiment_id,
                    "output_id": output_id,
                    "observed": true_slope[valid],
                    "predicted": prediction_slope[valid],
                }
            )
        )
    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(slope_rows),
        pd.concat(scatter_frames, ignore_index=True),
    )


def _route_support_class(samples: pd.DataFrame) -> np.ndarray:
    if "satellite_available" not in samples or "par_available" not in samples:
        raise MethodPaperRuntimeError("optical/PAR route fields are absent")
    satellite_raw = pd.to_numeric(
        samples["satellite_available"], errors="coerce"
    ).to_numpy(dtype=float)
    par_raw = pd.to_numeric(samples["par_available"], errors="coerce").to_numpy(
        dtype=float
    )
    valid = np.isin(satellite_raw, (0.0, 1.0)) & np.isin(par_raw, (0.0, 1.0))
    satellite = satellite_raw == 1.0
    par = par_raw == 1.0
    return np.select(
        [~valid, satellite & par, satellite & ~par, ~satellite & par],
        [
            "route_flag_missing_or_invalid",
            "satellite_and_par",
            "satellite_only",
            "par_only",
        ],
        default="neither_satellite_nor_par",
    )


def native_support_class_labels(
    observed_mask: np.ndarray,
    classes: Any = None,
) -> np.ndarray:
    """Classify rows by the number of natively observed spectral targets."""

    mask = np.asarray(observed_mask, dtype=bool)
    if mask.ndim != 2:
        raise MethodPaperRuntimeError("native support mask must be two-dimensional")
    contract = list(classes or ())
    if not contract:
        contract = [
            {
                "support_class_id": "unsupported",
                "min_observed": 0,
                "max_observed": 0,
            },
            {
                "support_class_id": "few_band",
                "min_observed": 1,
                "max_observed": 5,
            },
            {
                "support_class_id": "sparse_multiband",
                "min_observed": 6,
                "max_observed": 31,
            },
            {
                "support_class_id": "dense_spectrum",
                "min_observed": 32,
                "max_observed": mask.shape[1],
            },
        ]
    counts = mask.sum(axis=1)
    labels = np.full(len(mask), "", dtype=object)
    for item in contract:
        label = str(item.get("support_class_id", "")).strip()
        lower = int(item.get("min_observed", -1))
        upper = int(item.get("max_observed", -1))
        if not label or lower < 0 or upper < lower:
            raise MethodPaperRuntimeError("native support class contract is invalid")
        selected = (counts >= lower) & (counts <= upper)
        if np.any(labels[selected] != ""):
            raise MethodPaperRuntimeError("native support classes overlap")
        labels[selected] = label
    if np.any(labels == ""):
        raise MethodPaperRuntimeError("native support classes do not cover all rows")
    return labels.astype(str)


def _residual_strata(
    experiment_id: str,
    authority: MethodPaperOuterValidation,
    prediction_linear: np.ndarray,
    baseline_linear: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    depth = pd.to_numeric(authority.samples.get("depth_m"), errors="coerce").to_numpy(
        dtype=float
    )
    depth_known = np.isfinite(depth) & (depth >= 0.0)
    depth_labels = np.select(
        [
            depth_known & (depth <= 20.0),
            depth_known & (depth > 20.0) & (depth <= 200.0),
            depth_known & (depth > 200.0),
        ],
        ["0-20", "20-200", "200_plus"],
        default="missing_or_invalid",
    )
    route_labels = _route_support_class(authority.samples)
    for stratum_type, labels in (
        ("depth_band_m", depth_labels),
        ("support_route", route_labels),
        ("native_spectral_support", authority.native_support_classes),
    ):
        for label in sorted(set(labels.tolist())):
            selected = labels == label
            if not bool(selected.any()):
                continue
            supported_cells = int(authority.observed_mask[selected].sum())
            if supported_cells == 0:
                continue
            metrics = weighted_spectrum_metrics(
                authority.values[selected],
                prediction_linear[selected],
                authority.observed_mask[selected],
                authority.sample_weights[selected],
                baseline=baseline_linear,
            )
            rows.append(
                {
                    "experiment_id": experiment_id,
                    "stratum_type": stratum_type,
                    "stratum": str(label),
                    "n_rows": int(selected.sum()),
                    "stratum_observed_cells": supported_cells,
                    **metrics,
                }
            )
    valid_values = authority.values[authority.observed_mask]
    log_values = np.log(valid_values)
    edges = np.quantile(log_values, [0.0, 0.25, 0.5, 0.75, 1.0])
    for index in range(4):
        lower, upper = float(edges[index]), float(edges[index + 1])
        cell_mask = authority.observed_mask & (
            np.log(np.maximum(authority.values, 1.0e-30)) >= lower
        )
        if index < 3:
            cell_mask &= np.log(np.maximum(authority.values, 1.0e-30)) < upper
        else:
            cell_mask &= np.log(np.maximum(authority.values, 1.0e-30)) <= upper
        rows.append(
            {
                "experiment_id": experiment_id,
                "stratum_type": "observed_target_log_quartile",
                "stratum": f"q{index + 1}",
                "n_rows": int(np.any(cell_mask, axis=1).sum()),
                "lower_log_ag": lower,
                "upper_log_ag": upper,
                **weighted_spectrum_metrics(
                    authority.values,
                    prediction_linear,
                    cell_mask,
                    authority.sample_weights,
                    baseline=baseline_linear,
                ),
            }
        )
    return pd.DataFrame(rows)


def evaluate_method_paper_prediction(
    experiment_id: str,
    authority: MethodPaperOuterValidation,
    prediction_log: np.ndarray,
    baseline_mean_log: np.ndarray,
    *,
    slope_min_observed: int = 6,
    slope_min_span_fraction: float = 0.0,
) -> MethodPaperPredictionMetrics:
    expected_shape = authority.values.shape
    if np.asarray(prediction_log).shape != expected_shape:
        raise MethodPaperRuntimeError("outer-validation prediction shape drifted")
    if not np.all(np.isfinite(prediction_log)):
        raise MethodPaperRuntimeError(
            "outer-validation prediction contains nonfinite values"
        )
    prediction_linear = inverse_log_predictions(prediction_log)
    baseline_linear = inverse_log_predictions(baseline_mean_log)
    overall = pd.DataFrame(
        _metric_rows(
            experiment_id=experiment_id,
            true_linear=authority.values,
            prediction_linear=prediction_linear,
            mask=authority.observed_mask,
            row_weights=authority.sample_weights,
            baseline_linear=baseline_linear,
        )
    )
    wavelength = _wavelength_metrics(
        experiment_id, authority, prediction_linear, baseline_linear
    )
    representative, slopes, scatter = _representative_metrics(
        experiment_id,
        authority,
        prediction_linear,
        baseline_linear,
        slope_min_observed=slope_min_observed,
        slope_min_span_fraction=slope_min_span_fraction,
    )
    strata = _residual_strata(
        experiment_id, authority, prediction_linear, baseline_linear
    )
    return MethodPaperPredictionMetrics(
        overall=overall,
        wavelength=wavelength,
        representative=representative,
        slopes=slopes,
        residual_strata=strata,
        scatter_pairs=scatter,
    )


def component_sufficient_statistics(
    authority: MethodPaperOuterValidation,
    prediction_log: np.ndarray,
    baseline_mean_log: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate primary-estimand sufficient statistics by leakage component."""

    prediction = inverse_log_predictions(prediction_log)
    baseline = inverse_log_predictions(baseline_mean_log)
    true = np.asarray(authority.values, dtype=float)
    mask = authority.observed_mask & np.isfinite(prediction) & np.isfinite(true)
    counts = mask.sum(axis=1).astype(float)
    row_weight = np.divide(
        authority.sample_weights,
        counts,
        out=np.zeros_like(authority.sample_weights, dtype=float),
        where=counts > 0.0,
    )
    residual = np.where(mask, prediction - true, 0.0)
    safe_true = np.where(mask, true, 0.0)
    base_residual = np.where(mask, baseline.reshape(1, -1) - true, 0.0)
    per_row = np.column_stack(
        [
            row_weight * counts,
            row_weight * np.sum(residual**2, axis=1),
            row_weight * np.sum(np.abs(residual), axis=1),
            row_weight * np.sum(residual, axis=1),
            row_weight * np.sum(safe_true, axis=1),
            row_weight * np.sum(safe_true**2, axis=1),
            row_weight * np.sum(base_residual**2, axis=1),
        ]
    )
    codes, components = pd.factorize(authority.component_ids, sort=True)
    output = np.column_stack(
        [np.bincount(codes, weights=per_row[:, column]) for column in range(7)]
    )
    return np.asarray(components, dtype=str), output


def metrics_from_sufficient_statistics(statistics: np.ndarray) -> dict[str, float]:
    totals = np.asarray(statistics, dtype=float).sum(axis=0)
    weight, sse, sae, residual_sum, true_sum, true_square_sum, baseline_sse = totals
    if weight <= 0.0:
        raise MethodPaperRuntimeError("bootstrap statistics have no supported weight")
    mse = sse / weight
    mean = true_sum / weight
    variance = max(true_square_sum / weight - mean**2, 0.0)
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(sae / weight),
        "bias": float(residual_sum / weight),
        "r2": float("nan") if variance <= 1.0e-12 else float(1.0 - mse / variance),
        "skill_vs_inner_fit_mean": (
            float("nan") if baseline_sse <= 1.0e-12 else float(1.0 - sse / baseline_sse)
        ),
    }


def paired_component_bootstrap(
    experiment_id: str,
    statistics: np.ndarray,
    main_statistics: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    if statistics.shape != main_statistics.shape or statistics.ndim != 2:
        raise MethodPaperRuntimeError("paired bootstrap component statistics disagree")
    rng = np.random.default_rng(int(seed))
    n_components = len(statistics)
    values: dict[str, list[float]] = {
        metric: []
        for metric in ("rmse", "mae", "bias", "r2", "skill_vs_inner_fit_mean")
    }
    differences: dict[str, list[float]] = {metric: [] for metric in values}
    for _ in range(int(replicates)):
        selected = rng.integers(0, n_components, size=n_components)
        current = metrics_from_sufficient_statistics(statistics[selected])
        main = metrics_from_sufficient_statistics(main_statistics[selected])
        for metric in values:
            values[metric].append(current[metric])
            differences[metric].append(current[metric] - main[metric])
    rows: list[dict[str, Any]] = []
    for metric in values:
        array = np.asarray(values[metric], dtype=float)
        delta = np.asarray(differences[metric], dtype=float)
        finite = np.isfinite(array)
        finite_delta = np.isfinite(delta)
        rows.append(
            {
                "experiment_id": experiment_id,
                "metric": metric,
                "replicates": int(replicates),
                "estimate": metrics_from_sufficient_statistics(statistics)[metric],
                "ci025": float(np.quantile(array[finite], 0.025)),
                "ci975": float(np.quantile(array[finite], 0.975)),
                "difference_vs_main": metrics_from_sufficient_statistics(statistics)[
                    metric
                ]
                - metrics_from_sufficient_statistics(main_statistics)[metric],
                "difference_ci025": float(np.quantile(delta[finite_delta], 0.025)),
                "difference_ci975": float(np.quantile(delta[finite_delta], 0.975)),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "MethodPaperOuterServing",
    "MethodPaperOuterValidation",
    "MethodPaperPredictionMetrics",
    "REPRESENTATIVE_MAGNITUDES",
    "REPRESENTATIVE_SLOPES",
    "component_sufficient_statistics",
    "evaluate_method_paper_prediction",
    "load_method_paper_outer_validation",
    "load_method_paper_outer_serving",
    "metrics_from_sufficient_statistics",
    "native_support_class_labels",
    "paired_component_bootstrap",
    "transform_outer_predictors",
]
