"""Independent E12 mechanism evaluation and preregistered decision helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from spva_ag.models.spva_ag_v1 import SPVA_AG_V1_PREDICTION_LOG_CLIP
from spva_ag.experiments.e12_contract import (
    E12_EXPERIMENT_ID,
    E12_FORMAL_SPLIT_ORDER,
    E12_PLAIN_HIDDEN_DIMS,
    E12_TRAINED_VARIANT_ORDER,
)
from spva_ag.evaluation.e11_artifacts import (
    load_json_object,
    project_relative,
    resolve_record_path,
)
from spva_ag.evaluation.e11_metrics import (
    load_reference_metric_tables,
    split_positions_from_reference,
)
from spva_ag.evaluation.frozen_checkpoint import load_frozen_checkpoint
from spva_ag.models.plain_mlp import PlainAllFeatureMLP, build_plain_all_feature_mlp
from spva_ag.models.spva_ag_v1 import SPVAAgV1, build_spva_ag_v1
from spva_ag.evaluation.metric_audit import (
    independent_masked_metrics,
    independent_slope_metrics,
    window_slopes,
)
from spva_ag.evaluation.support_audit import KEYBAND_WAVELENGTHS, SLOPE_WINDOWS
from spva_ag.training.dataset import SPVAAgModelView, load_model_view
from spva_ag.training.runner import stable_profile_keys_v1
from spva_ag.training.transforms import TrainFoldStandardizer, inverse_log_predictions


REFERENCE_MODEL_ID = "full_spva_v1"
E12_MODEL_ORDER = (REFERENCE_MODEL_ID, *E12_TRAINED_VARIANT_ORDER)
MECHANISM_DEPTH_BINS = ("0-20", "20-100", "100-500", "500+", "unknown")
PAIR_SEPARATION_BINS = ("all_eligible", "[20,100)", "[100,500)", "[500,infinity)")
QUANTILE_COLUMNS = ("q05", "q25", "q50", "q75", "q95")
QUANTILE_PROBABILITIES = (0.05, 0.25, 0.50, 0.75, 0.95)

METRIC_COLUMNS = (
    "model_id",
    "formal_split",
    "evaluation_split",
    "n_samples",
    "n_profiles",
    "n_observed_cells",
    "target_variance",
    "support_status",
    "rmse",
    "mae",
    "bias",
    "r2",
    "r2_status",
    "skill_vs_train_mean",
    "skill_status",
)
TABLE_SCHEMAS: dict[str, tuple[str, ...]] = {
    "split_metrics": METRIC_COLUMNS,
    "wavelengths": (*METRIC_COLUMNS[:3], "wavelength_nm", *METRIC_COLUMNS[3:]),
    "keybands": (*METRIC_COLUMNS[:3], "band_nm", *METRIC_COLUMNS[3:]),
    "slopes": (
        *METRIC_COLUMNS[:3],
        "slope_name",
        "start_nm",
        "end_nm",
        *METRIC_COLUMNS[3:],
    ),
    "depth_metrics": (
        *METRIC_COLUMNS[:3],
        "depth_scheme",
        "depth_bin",
        *METRIC_COLUMNS[3:],
    ),
    "depth_keybands": (
        *METRIC_COLUMNS[:3],
        "depth_scheme",
        "depth_bin",
        "band_nm",
        *METRIC_COLUMNS[3:],
    ),
    "treatment_compliance": (
        "formal_split",
        "partition",
        "training_scope",
        "depth_bin",
        "n_rows",
        "n_profiles",
        "n_observed_cells",
        "observed_cell_status",
    ),
    "surface_protection_deltas": (
        "row_type",
        "estimand",
        "reference_variant",
        "comparator_variant",
        "table_name",
        "metric_name",
        "key",
        "formal_split",
        "evaluation_split",
        "reference_value",
        "comparator_value",
        "raw_delta_reference_minus_comparator",
        "favorable_delta",
        "paired_support",
        "delta_status",
        "unweighted_favorable_delta",
        "support_weighted_favorable_delta",
        "unweighted_raw_delta",
        "support_weighted_raw_delta",
        "available_split_count",
        "unavailable_split_count",
        "decision_rule",
        "decision_status",
    ),
    "component_diagnostics": (
        "model_id",
        "formal_split",
        "evaluation_split",
        "depth_bin",
        "component",
        "component_status",
        "n_spectra",
        "n_cells",
        "mean",
        *QUANTILE_COLUMNS,
        "threshold_fraction",
        "threshold_definition",
    ),
    "vertical_pair_metrics": (
        "model_id",
        "formal_split",
        "separation_bin",
        "n_pairs",
        "n_common_cells",
        "support_status",
        "rmse",
        "mae",
        "bias",
        "r2",
        "r2_status",
        "pair_macro_rmse",
    ),
    "complexity": (
        "model_id",
        "formal_split",
        "trainer_family",
        "training_scope",
        "trainable_parameters",
        "effective_output_parameters",
        "model_bytes",
    ),
    "profile_selection": (
        "formal_split",
        "selection_status",
        "profile_hash",
        "shallow_depth_m",
        "middle_depth_m",
        "deep_depth_m",
        "common_wavelength_count",
    ),
    "profile_sources": (
        "formal_split",
        "profile_hash",
        "depth_role",
        "depth_m",
        "wavelength_nm",
        "observed_mask",
        "observed_ag",
        "model_id",
        "predicted_ag_postprocessed",
    ),
    "profile_plot_manifest": (
        "formal_split",
        "selection_status",
        "relative_path",
        "sha256",
        "bytes",
    ),
}

OUTPUT_FILENAMES = {
    "split_metrics": "e12_split_metrics.csv",
    "wavelengths": "e12_wavelengths.csv",
    "keybands": "e12_keybands.csv",
    "slopes": "e12_slopes.csv",
    "depth_metrics": "e12_depth_metrics.csv",
    "depth_keybands": "e12_depth_keybands.csv",
    "treatment_compliance": "e12_treatment_compliance.csv",
    "surface_protection_deltas": "e12_surface_protection_deltas.csv",
    "component_diagnostics": "e12_component_diagnostics.csv",
    "vertical_pair_metrics": "e12_vertical_pair_metrics.csv",
    "complexity": "e12_complexity.csv",
    "profile_selection": "e12_profile_selection.csv",
    "profile_sources": "e12_selected_profile_sources.csv",
    "profile_plot_manifest": "e12_profile_plot_manifest.csv",
}
BASE_EVALUATION_FILES = frozenset((*OUTPUT_FILENAMES.values(), "e12_decision_report.md"))


class E12AuditError(ValueError):
    """Raised when the frozen E12 evaluation contract is violated."""


@dataclass(frozen=True)
class PairSelection:
    pair_hash: str
    shallow_position: int
    deep_position: int
    separation_m: float
    common_mask: np.ndarray


@dataclass(frozen=True)
class ProfileSelection:
    status: str
    profile_hash: str
    shallow_position: int | None
    middle_position: int | None
    deep_position: int | None
    common_mask: np.ndarray


@dataclass(frozen=True)
class E12Checkpoint:
    model_id: str
    trainer_family: str
    formal_split: str
    training_scope: str
    seed: int
    model: SPVAAgV1 | PlainAllFeatureMLP
    dynamic_standardizer: TrainFoldStandardizer
    static_standardizer: TrainFoldStandardizer
    dynamic_features: tuple[str, ...]
    static_features: tuple[str, ...]
    wavelengths: np.ndarray
    train_mean_ag: np.ndarray
    batch_size: int
    clip_min: float
    clip_max: float
    device: torch.device
    model_bytes: int


@dataclass(frozen=True)
class E12AuditResult:
    status: str
    generated: dict[str, Path]
    manifest_path: Path
    report_path: Path
    reference_comparison_rows: int
    reference_max_abs_metric_difference: float


def _load_json(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise E12AuditError("E12 normalization is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise E12AuditError("E12 normalization must be a JSON object")
    return payload


def _standardizer(payload: Mapping[str, object], group: str) -> TrainFoldStandardizer:
    raw = payload.get(group)
    if not isinstance(raw, Mapping):
        raise E12AuditError(f"E12 normalization is missing {group} statistics")
    try:
        median_key = "medians" if "medians" in raw else "median"
        mean_key = "means" if "means" in raw else "mean"
        scale_key = "scales" if "scales" in raw else "scale"
        medians = np.asarray(raw[median_key], dtype=float)
        means = np.asarray(raw[mean_key], dtype=float)
        scales = np.asarray(raw[scale_key], dtype=float)
    except KeyError as exc:
        raise E12AuditError(f"E12 normalization is missing {group}.{exc.args[0]}") from exc
    if (
        medians.ndim != 1
        or means.shape != medians.shape
        or scales.shape != medians.shape
        or not np.isfinite(medians).all()
        or not np.isfinite(means).all()
        or not np.isfinite(scales).all()
        or np.any(scales <= 0.0)
    ):
        raise E12AuditError(f"E12 normalization has invalid {group} statistics")
    return TrainFoldStandardizer(medians=medians, means=means, scales=scales)


def _torch_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _train_mean_spectrum(view: SPVAAgModelView, positions: Sequence[int]) -> np.ndarray:
    selected = np.asarray(positions, dtype=np.int64)
    masked = np.where(view.observed_mask[selected], view.values[selected], np.nan)
    counts = np.sum(np.isfinite(masked), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        baseline = np.nanmean(masked, axis=0)
    baseline[counts == 0] = np.nan
    return np.asarray(baseline, dtype=float)


def _train_slope_means(
    view: SPVAAgModelView,
    positions: Sequence[int],
) -> dict[str, float]:
    selected = np.asarray(positions, dtype=np.int64)
    means: dict[str, float] = {}
    for slope_name, start_nm, end_nm in SLOPE_WINDOWS:
        slopes = window_slopes(
            view.values[selected],
            view.observed_mask[selected],
            view.wavelengths,
            start_nm,
            end_nm,
            min_observed=6,
        )
        finite = slopes[np.isfinite(slopes)]
        means[slope_name] = float(finite.mean()) if finite.size else float("nan")
    return means


def load_reference_e12_checkpoint(
    *,
    project_root: Path,
    e01_manifest: Path | str,
    formal_split: str,
    view: SPVAAgModelView,
    train_positions: Sequence[int],
    device: str = "auto",
) -> E12Checkpoint:
    """Wrap the frozen full SPVA checkpoint in the E12 replay interface."""

    manifest_path = Path(e01_manifest)
    if not manifest_path.is_absolute():
        manifest_path = project_root / manifest_path
    e01 = load_json_object(manifest_path, label="E12 E01 manifest")
    records = (
        e01.get("inputs", {})
        .get("model_root", {})
        .get("required_files", {})
    )
    if not isinstance(records, Mapping) or formal_split not in records:
        raise E12AuditError("E12 reference checkpoint record is missing")
    record = records[formal_split]
    if not isinstance(record, Mapping):
        raise E12AuditError("E12 reference checkpoint record is invalid")
    checkpoint_path = resolve_record_path(project_root, record["checkpoint"])
    normalization_path = resolve_record_path(project_root, record["normalization"])
    frozen = load_frozen_checkpoint(checkpoint_path, normalization_path, device=_torch_device(device))
    return E12Checkpoint(
        model_id=REFERENCE_MODEL_ID,
        trainer_family="spva",
        formal_split=formal_split,
        training_scope="all_formal_train",
        seed=0,
        model=frozen.model,
        dynamic_standardizer=frozen.dynamic_standardizer,
        static_standardizer=frozen.static_standardizer,
        dynamic_features=tuple(frozen.dynamic_features),
        static_features=tuple(frozen.static_features),
        wavelengths=np.asarray(frozen.wavelengths, dtype=np.int16),
        train_mean_ag=_train_mean_spectrum(view, train_positions),
        batch_size=int(frozen.batch_size),
        clip_min=float(frozen.prediction_log_clip_min),
        clip_max=float(frozen.prediction_log_clip_max),
        device=frozen.device,
        model_bytes=int(checkpoint_path.stat().st_size),
    )


def load_e12_checkpoint(
    checkpoint_path: Path | str,
    normalization_path: Path | str,
    *,
    expected_variant: str,
    expected_split: str,
    expected_config_sha256: str,
    device: str = "auto",
) -> E12Checkpoint:
    checkpoint_file = Path(checkpoint_path)
    normalization_file = Path(normalization_path)
    if not checkpoint_file.is_file() or not normalization_file.is_file():
        raise E12AuditError("E12 checkpoint and normalization are required")
    resolved_device = _torch_device(device)
    raw = torch.load(checkpoint_file, map_location=resolved_device, weights_only=False)
    if not isinstance(raw, Mapping):
        raise E12AuditError("E12 checkpoint payload must be a mapping")
    config = raw.get("config")
    fit_partition = raw.get("fit_partition")
    if not isinstance(config, Mapping) or not isinstance(fit_partition, Mapping):
        raise E12AuditError("E12 checkpoint is missing config or fit partition")
    family = str(raw.get("model_family", ""))
    expected_family = "spva_ag_v1" if expected_variant not in {
        "surface_only_plain_mlp",
        "all_depth_plain_mlp",
    } else "plain_all_feature_mlp"
    if family != expected_family:
        raise E12AuditError("E12 checkpoint model family mismatch")
    if str(config.get("variant_id", "")) != expected_variant:
        raise E12AuditError("E12 checkpoint variant identity mismatch")
    if str(config.get("split_column", "")) != expected_split:
        raise E12AuditError("E12 checkpoint split identity mismatch")
    if int(raw.get("seed", -1)) != 0 or int(config.get("seed", -1)) != 0:
        raise E12AuditError("E12 checkpoint seed mismatch")
    if str(config.get("source_config_sha256", "")) != expected_config_sha256:
        raise E12AuditError("E12 checkpoint generated-config hash mismatch")
    expected_scope = "surface" if expected_variant == "surface_only_plain_mlp" else "all_nonnegative"
    training_scope = str(fit_partition.get("training_scope", ""))
    if expected_family == "spva_ag_v1":
        expected_scope = "formal_train_validation"
    if training_scope != expected_scope:
        raise E12AuditError("E12 checkpoint training scope mismatch")

    normalization = _load_json(normalization_file)
    dynamic_features = tuple(str(item) for item in raw.get("dynamic_features", ()))
    static_features = tuple(str(item) for item in raw.get("static_features", ()))
    if tuple(normalization.get("dynamic_features", ())) != dynamic_features:
        raise E12AuditError("E12 dynamic feature metadata mismatch")
    if tuple(normalization.get("static_features", ())) != static_features:
        raise E12AuditError("E12 static feature metadata mismatch")
    wavelengths = np.asarray(raw.get("wavelengths", ()), dtype=np.int16)
    train_mean = np.asarray(raw.get("train_mean_ag", ()), dtype=float)
    if wavelengths.ndim != 1 or train_mean.shape != wavelengths.shape or wavelengths.size == 0:
        raise E12AuditError("E12 checkpoint wavelength or train-mean shape mismatch")
    model_config = raw.get("model_config")
    if not isinstance(model_config, Mapping):
        raise E12AuditError("E12 checkpoint is missing model_config")
    if expected_family == "spva_ag_v1":
        mechanism = {
            "no_vertical_adapter_spva": ("residual_mode", "none"),
            "residual_without_surface_gate_spva": ("depth_gate_mode", "all_depths"),
            "unbounded_vertical_residual_spva": ("residual_mode", "linear"),
        }[expected_variant]
        if str(model_config.get(mechanism[0], "")) != mechanism[1]:
            raise E12AuditError("E12 SPVA mechanism configuration mismatch")
        model = build_spva_ag_v1(dict(model_config))
    else:
        if tuple(model_config.get("hidden_dims", ())) != E12_PLAIN_HIDDEN_DIMS:
            raise E12AuditError("E12 plain MLP architecture width mismatch")
        model = build_plain_all_feature_mlp(dict(model_config))
    try:
        model.load_state_dict(raw["model_state_dict"])
    except (KeyError, RuntimeError) as exc:
        raise E12AuditError("E12 checkpoint state does not match its architecture") from exc
    model.to(resolved_device).eval()
    clip = (
        float(config.get("prediction_log_clip_min", SPVA_AG_V1_PREDICTION_LOG_CLIP[0])),
        float(config.get("prediction_log_clip_max", SPVA_AG_V1_PREDICTION_LOG_CLIP[1])),
    )
    if clip[0] >= clip[1]:
        raise E12AuditError("E12 checkpoint prediction clip is invalid")
    return E12Checkpoint(
        model_id=expected_variant,
        trainer_family="spva" if expected_family == "spva_ag_v1" else "plain_mlp",
        formal_split=expected_split,
        training_scope=training_scope,
        seed=0,
        model=model,
        dynamic_standardizer=_standardizer(normalization, "dynamic"),
        static_standardizer=_standardizer(normalization, "static"),
        dynamic_features=dynamic_features,
        static_features=static_features,
        wavelengths=wavelengths,
        train_mean_ag=train_mean,
        batch_size=int(config.get("batch_size", 1024)),
        clip_min=float(clip[0]),
        clip_max=float(clip[1]),
        device=resolved_device,
        model_bytes=int(checkpoint_file.stat().st_size),
    )


def _validate_checkpoint_view(checkpoint: E12Checkpoint, view: SPVAAgModelView) -> None:
    if tuple(view.dynamic_features) != checkpoint.dynamic_features:
        raise E12AuditError("E12 checkpoint dynamic feature order mismatch")
    if tuple(view.static_features) != checkpoint.static_features:
        raise E12AuditError("E12 checkpoint static feature order mismatch")
    if not np.array_equal(np.asarray(view.wavelengths), checkpoint.wavelengths):
        raise E12AuditError("E12 checkpoint wavelength order mismatch")


def postprocess_prediction_log(
    raw_prediction_log: np.ndarray,
    *,
    clip_min: float,
    clip_max: float,
) -> np.ndarray:
    out = np.asarray(raw_prediction_log, dtype=np.float32).copy()
    if out.ndim != 2:
        raise ValueError("prediction log must be two-dimensional")
    if out.size:
        out = np.minimum.accumulate(out, axis=1)
        out = np.clip(out, float(clip_min), float(clip_max))
    return out


def replay_e12_checkpoint_log(
    checkpoint: E12Checkpoint,
    view: SPVAAgModelView,
    positions: Sequence[int],
    *,
    include_components: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    _validate_checkpoint_view(checkpoint, view)
    selected = np.asarray(positions, dtype=np.int64)
    if selected.ndim != 1 or np.any(selected < 0) or np.any(selected >= len(view.samples)):
        raise E12AuditError("E12 replay positions are invalid")
    dynamic = checkpoint.dynamic_standardizer.transform(view.dynamic[selected])
    static = checkpoint.static_standardizer.transform(view.static[selected])
    raw = np.empty((len(selected), len(checkpoint.wavelengths)), dtype=np.float32)
    component_chunks: dict[str, list[np.ndarray]] = {}
    batch_size = max(int(checkpoint.batch_size), 1)
    with torch.no_grad():
        for start in range(0, len(selected), batch_size):
            stop = min(start + batch_size, len(selected))
            x_dynamic = torch.from_numpy(dynamic[start:stop]).to(checkpoint.device)
            x_static = torch.from_numpy(static[start:stop]).to(checkpoint.device)
            components = checkpoint.model.forward_components(x_dynamic, x_static)
            raw[start:stop] = components["spectrum"].detach().cpu().numpy()
            if include_components:
                for name, value in components.items():
                    component_chunks.setdefault(name, []).append(value.detach().cpu().numpy())
    combined = {
        name: np.concatenate(chunks, axis=0) if chunks else np.empty((0,), dtype=float)
        for name, chunks in component_chunks.items()
    }
    return raw, combined


def predict_e12_checkpoint(
    checkpoint: E12Checkpoint,
    view: SPVAAgModelView,
    positions: Sequence[int],
) -> np.ndarray:
    raw, _ = replay_e12_checkpoint_log(checkpoint, view, positions)
    processed = postprocess_prediction_log(
        raw,
        clip_min=checkpoint.clip_min,
        clip_max=checkpoint.clip_max,
    )
    return inverse_log_predictions(processed)


def _target_variance(values: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
    return float(np.var(np.asarray(values, dtype=float)[valid])) if valid.any() else float("nan")


def _support_status(n_samples: int, metrics: Mapping[str, object]) -> str:
    observed = int(metrics.get("n_observed_cells", 0))
    if n_samples == 0:
        return "empty"
    if observed == 0:
        return "unavailable"
    if observed < 2:
        return "low_support"
    if metrics.get("r2_status") == "low_variance_unavailable":
        return "low_variance_unavailable"
    return "ok"


def _e01_depth_labels(depth_m: Sequence[float]) -> np.ndarray:
    depth = np.asarray(depth_m, dtype=float)
    labels = np.full(depth.shape, "unknown", dtype=object)
    finite = np.isfinite(depth) & (depth >= 0.0)
    labels[finite & (depth <= 20.0)] = "0-20"
    labels[finite & (depth > 20.0) & (depth <= 200.0)] = "20-200"
    labels[finite & (depth > 200.0)] = "200+"
    return labels


def _profile_count(samples: pd.DataFrame) -> int:
    return int(stable_profile_keys_v1(samples).nunique(dropna=False)) if len(samples) else 0


def _metric_payload(
    *,
    model_id: str,
    formal_split: str,
    evaluation_split: str,
    samples: pd.DataFrame,
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    baseline: np.ndarray | float,
) -> dict[str, object]:
    metrics = independent_masked_metrics(true, prediction, mask, baseline=baseline)
    return {
        "model_id": model_id,
        "formal_split": formal_split,
        "evaluation_split": evaluation_split,
        "n_samples": int(len(samples)),
        "n_profiles": _profile_count(samples),
        "n_observed_cells": int(metrics["n_observed_cells"]),
        "target_variance": _target_variance(true, mask),
        "support_status": _support_status(len(samples), metrics),
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "bias": metrics["bias"],
        "r2": metrics["r2"],
        "r2_status": metrics["r2_status"],
        "skill_vs_train_mean": metrics["skill_vs_train_mean"],
        "skill_status": metrics["skill_status"],
    }


def evaluate_e12_checkpoint(
    checkpoint: E12Checkpoint,
    view: SPVAAgModelView,
    split_positions: Mapping[str, Sequence[int]],
) -> dict[str, pd.DataFrame]:
    """Evaluate one E12 checkpoint using common postprocessing and observed cells."""

    required_splits = ("train", "validation", "test")
    if tuple(split_positions) != required_splits:
        raise E12AuditError("E12 evaluation requires ordered train, validation, test positions")
    validated: dict[str, np.ndarray] = {}
    occupied = np.empty(0, dtype=np.int64)
    for name in required_splits:
        positions = np.asarray(split_positions[name], dtype=np.int64)
        if positions.ndim != 1 or np.unique(positions).size != positions.size:
            raise E12AuditError("E12 evaluation positions must be unique one-dimensional arrays")
        if positions.size and (positions.min() < 0 or positions.max() >= len(view.samples)):
            raise E12AuditError("E12 evaluation positions are outside the model view")
        if np.intersect1d(occupied, positions).size:
            raise E12AuditError("E12 evaluation partitions overlap")
        occupied = np.concatenate([occupied, positions])
        validated[name] = positions
    if validated["train"].size == 0:
        raise E12AuditError("E12 train partition is required for skill")
    wavelengths = np.asarray(view.wavelengths, dtype=int)
    if any(band not in wavelengths for band in KEYBAND_WAVELENGTHS):
        raise E12AuditError("E12 model view is missing a registered key band")
    baseline = np.asarray(checkpoint.train_mean_ag, dtype=float)
    slope_baselines = _train_slope_means(view, validated["train"])

    tables: dict[str, list[dict[str, object]]] = {
        "split_metrics": [],
        "wavelengths": [],
        "keybands": [],
        "slopes": [],
        "depth_metrics": [],
        "depth_keybands": [],
        "component_diagnostics": [],
    }
    for evaluation_split, positions in validated.items():
        raw_log, components = replay_e12_checkpoint_log(
            checkpoint,
            view,
            positions,
            include_components=True,
        )
        prediction = inverse_log_predictions(
            postprocess_prediction_log(
                raw_log,
                clip_min=checkpoint.clip_min,
                clip_max=checkpoint.clip_max,
            )
        )
        true = np.asarray(view.values[positions], dtype=float)
        mask = np.asarray(view.observed_mask[positions], dtype=bool)
        samples = view.samples.iloc[positions].reset_index(drop=True)
        base = _metric_payload(
            model_id=checkpoint.model_id,
            formal_split=checkpoint.formal_split,
            evaluation_split=evaluation_split,
            samples=samples,
            true=true,
            prediction=prediction,
            mask=mask,
            baseline=baseline,
        )
        tables["split_metrics"].append(base)
        for index, wavelength in enumerate(wavelengths):
            row = _metric_payload(
                model_id=checkpoint.model_id,
                formal_split=checkpoint.formal_split,
                evaluation_split=evaluation_split,
                samples=samples,
                true=true[:, index : index + 1],
                prediction=prediction[:, index : index + 1],
                mask=mask[:, index : index + 1],
                baseline=baseline[index : index + 1],
            )
            tables["wavelengths"].append({**dict(list(row.items())[:3]), "wavelength_nm": int(wavelength), **dict(list(row.items())[3:])})
            if int(wavelength) in KEYBAND_WAVELENGTHS:
                tables["keybands"].append({**dict(list(row.items())[:3]), "band_nm": int(wavelength), **dict(list(row.items())[3:])})
        for slope_name, start_nm, end_nm in SLOPE_WINDOWS:
            metrics = independent_slope_metrics(
                true,
                prediction,
                mask,
                wavelengths,
                start_nm,
                end_nm,
                baseline=np.asarray([slope_baselines[slope_name]]),
                min_observed=6,
            )
            slope_mask = np.isfinite(window_slopes(true, mask, wavelengths, start_nm, end_nm, 6))
            slope_row = {
                "model_id": checkpoint.model_id,
                "formal_split": checkpoint.formal_split,
                "evaluation_split": evaluation_split,
                "slope_name": slope_name,
                "start_nm": start_nm,
                "end_nm": end_nm,
                "n_samples": int(len(samples)),
                "n_profiles": _profile_count(samples.loc[slope_mask]),
                "n_observed_cells": int(metrics["n_observed_cells"]),
                "target_variance": float("nan"),
                "support_status": _support_status(len(samples), metrics),
                **{name: metrics[name] for name in ("rmse", "mae", "bias", "r2", "r2_status", "skill_vs_train_mean", "skill_status")},
            }
            tables["slopes"].append(slope_row)
        depth = pd.to_numeric(samples.get("depth_m"), errors="coerce").to_numpy(float)
        for scheme, labels, levels in (
            ("v1_reporting", _e01_depth_labels(depth), ("0-20", "20-200", "200+", "unknown")),
            ("mechanism_e12", mechanism_depth_labels(depth), MECHANISM_DEPTH_BINS),
        ):
            for level in levels:
                selected = labels == level
                row = _metric_payload(
                    model_id=checkpoint.model_id,
                    formal_split=checkpoint.formal_split,
                    evaluation_split=evaluation_split,
                    samples=samples.loc[selected],
                    true=true[selected],
                    prediction=prediction[selected],
                    mask=mask[selected],
                    baseline=baseline,
                )
                tables["depth_metrics"].append({**dict(list(row.items())[:3]), "depth_scheme": scheme, "depth_bin": level, **dict(list(row.items())[3:])})
                if scheme == "mechanism_e12":
                    for band in KEYBAND_WAVELENGTHS:
                        index = int(np.flatnonzero(wavelengths == band)[0])
                        band_row = _metric_payload(
                            model_id=checkpoint.model_id,
                            formal_split=checkpoint.formal_split,
                            evaluation_split=evaluation_split,
                            samples=samples.loc[selected],
                            true=true[selected, index : index + 1],
                            prediction=prediction[selected, index : index + 1],
                            mask=mask[selected, index : index + 1],
                            baseline=baseline[index : index + 1],
                        )
                        tables["depth_keybands"].append({**dict(list(band_row.items())[:3]), "depth_scheme": scheme, "depth_bin": level, "band_nm": band, **dict(list(band_row.items())[3:])})
        tables["component_diagnostics"].extend(
            component_rows(
                checkpoint=checkpoint,
                evaluation_split=evaluation_split,
                depth_labels=mechanism_depth_labels(depth),
                components=components,
            )
        )
    return {
        name: pd.DataFrame(rows, columns=TABLE_SCHEMAS[name])
        for name, rows in tables.items()
    }


def component_rows(
    *,
    checkpoint: E12Checkpoint,
    evaluation_split: str,
    depth_labels: np.ndarray,
    components: Mapping[str, np.ndarray],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    is_plain = checkpoint.trainer_family == "plain_mlp"
    is_none = checkpoint.model_id == "no_vertical_adapter_spva"
    is_unbounded = checkpoint.model_id == "unbounded_vertical_residual_spva"
    for depth_bin in MECHANISM_DEPTH_BINS:
        selected = np.asarray(depth_labels) == depth_bin
        for name in ("depth_gate", "depth_residual", "gated_depth_residual"):
            if is_plain:
                summary = component_summary(np.empty(0), component_status="not_applicable")
            elif is_none and name in {"depth_residual", "gated_depth_residual"}:
                summary = component_summary(
                    np.zeros((int(selected.sum()), len(checkpoint.wavelengths))),
                    component_status="structural_zero",
                )
            else:
                if name == "depth_gate":
                    values = np.asarray(components.get("depth_gate", np.empty((0, 1))))[selected]
                elif name == "depth_residual":
                    values = np.asarray(components.get("depth_residual", np.empty((0, len(checkpoint.wavelengths)))))[selected]
                else:
                    gate = np.asarray(components.get("depth_gate", np.empty((0, 1))))[selected]
                    residual = np.asarray(components.get("depth_residual", np.empty((0, len(checkpoint.wavelengths)))))[selected]
                    values = gate * residual
                if name == "depth_residual" and not is_none:
                    threshold = 0.35 if is_unbounded else 0.95 * 0.35
                    operator = ">" if is_unbounded else ">="
                    summary = component_summary(values, threshold=threshold, threshold_operator=operator)
                else:
                    summary = component_summary(values)
            rows.append(
                {
                    "model_id": checkpoint.model_id,
                    "formal_split": checkpoint.formal_split,
                    "evaluation_split": evaluation_split,
                    "depth_bin": depth_bin,
                    "component": name,
                    **summary,
                }
            )
    return rows


def _finite_metric_status(n: int, variance: float) -> tuple[str, str]:
    if n == 0:
        return "empty", "unavailable"
    if n < 2:
        return "low_support", "unavailable"
    if not np.isfinite(variance) or variance <= 1.0e-12:
        return "low_variance_unavailable", "low_variance_unavailable"
    return "ok", "ok"


def _vector_metrics(observed: Sequence[float], predicted: Sequence[float]) -> dict[str, object]:
    y = np.asarray(observed, dtype=float)
    yhat = np.asarray(predicted, dtype=float)
    valid = np.isfinite(y) & np.isfinite(yhat)
    y = y[valid]
    yhat = yhat[valid]
    n = int(y.size)
    if n == 0:
        return {
            "n": 0,
            "rmse": np.nan,
            "mae": np.nan,
            "bias": np.nan,
            "r2": np.nan,
            "r2_status": "unavailable",
        }
    diff = yhat - y
    variance = float(np.var(y))
    _, r2_status = _finite_metric_status(n, variance)
    if r2_status == "ok":
        ss_res = float(np.sum(diff * diff))
        ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
        r2 = 1.0 - ss_res / ss_tot
    else:
        r2 = np.nan
    return {
        "n": n,
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "mae": float(np.mean(np.abs(diff))),
        "bias": float(np.mean(diff)),
        "r2": float(r2) if np.isfinite(r2) else np.nan,
        "r2_status": r2_status,
    }


def _pair_bin_mask(separations: np.ndarray, separation_bin: str) -> np.ndarray:
    if separation_bin == "all_eligible":
        return np.ones(separations.shape, dtype=bool)
    if separation_bin == "[20,100)":
        return (separations >= 20.0) & (separations < 100.0)
    if separation_bin == "[100,500)":
        return (separations >= 100.0) & (separations < 500.0)
    if separation_bin == "[500,infinity)":
        return separations >= 500.0
    raise E12AuditError(f"Unknown E12 vertical pair bin: {separation_bin}")


def vertical_pair_metric_rows(
    *,
    checkpoint: E12Checkpoint,
    view: SPVAAgModelView,
    formal_split: str,
    test_positions: Sequence[int],
    max_pairs: int = 20_000,
) -> list[dict[str, object]]:
    positions = np.asarray(test_positions, dtype=np.int64)
    samples = view.samples.iloc[positions].reset_index(drop=True)
    depth = pd.to_numeric(samples.get("depth_m"), errors="coerce").to_numpy(float)
    profile_keys = stable_profile_keys_v1(samples)
    local_pairs = select_vertical_pairs(
        profile_keys,
        depth,
        np.asarray(view.observed_mask[positions], dtype=bool),
        max_pairs=max_pairs,
        seed=0,
    )
    raw_log, _ = replay_e12_checkpoint_log(checkpoint, view, positions)
    true = np.asarray(view.values[positions], dtype=float)
    observed_mask = np.asarray(view.observed_mask[positions], dtype=bool) & np.isfinite(true) & (true > 0)
    separations = np.asarray([pair.separation_m for pair in local_pairs], dtype=float)
    rows: list[dict[str, object]] = []
    for separation_bin in PAIR_SEPARATION_BINS:
        selected_pair_indices = np.flatnonzero(_pair_bin_mask(separations, separation_bin))
        observed_deltas: list[np.ndarray] = []
        predicted_deltas: list[np.ndarray] = []
        pair_rmse: list[float] = []
        n_common = 0
        for pair_index in selected_pair_indices:
            pair = local_pairs[int(pair_index)]
            common = (
                pair.common_mask
                & observed_mask[pair.shallow_position]
                & observed_mask[pair.deep_position]
                & np.isfinite(raw_log[pair.shallow_position])
                & np.isfinite(raw_log[pair.deep_position])
            )
            if not bool(common.any()):
                continue
            obs = np.log(true[pair.deep_position, common]) - np.log(true[pair.shallow_position, common])
            pred = raw_log[pair.deep_position, common] - raw_log[pair.shallow_position, common]
            valid = np.isfinite(obs) & np.isfinite(pred)
            if not bool(valid.any()):
                continue
            obs = obs[valid]
            pred = pred[valid]
            observed_deltas.append(obs)
            predicted_deltas.append(pred)
            n_common += int(obs.size)
            pair_rmse.append(float(np.sqrt(np.mean((pred - obs) ** 2))))
        metrics = _vector_metrics(
            np.concatenate(observed_deltas) if observed_deltas else np.empty(0),
            np.concatenate(predicted_deltas) if predicted_deltas else np.empty(0),
        )
        support, r2_status = _finite_metric_status(
            int(metrics["n"]),
            float(np.nanvar(np.concatenate(observed_deltas))) if observed_deltas else np.nan,
        )
        rows.append(
            {
                "model_id": checkpoint.model_id,
                "formal_split": formal_split,
                "separation_bin": separation_bin,
                "n_pairs": int(len(selected_pair_indices)),
                "n_common_cells": int(n_common),
                "support_status": support,
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "bias": metrics["bias"],
                "r2": metrics["r2"],
                "r2_status": r2_status,
                "pair_macro_rmse": float(np.mean(pair_rmse)) if pair_rmse else np.nan,
            }
        )
    return rows


def mechanism_depth_labels(depth_m: Sequence[float]) -> np.ndarray:
    depth = np.asarray(depth_m, dtype=float)
    labels = np.full(depth.shape, "unknown", dtype=object)
    finite = np.isfinite(depth)
    labels[finite & (depth >= 0.0) & (depth <= 20.0)] = "0-20"
    labels[finite & (depth > 20.0) & (depth <= 100.0)] = "20-100"
    labels[finite & (depth > 100.0) & (depth < 500.0)] = "100-500"
    labels[finite & (depth >= 500.0)] = "500+"
    return labels


def linear_quantiles(values: Sequence[float]) -> dict[str, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {column: float("nan") for column in QUANTILE_COLUMNS}
    result = np.quantile(finite, QUANTILE_PROBABILITIES, method="linear")
    return {column: float(value) for column, value in zip(QUANTILE_COLUMNS, result)}


def component_summary(
    values: np.ndarray,
    *,
    component_status: str = "ok",
    threshold: float | None = None,
    threshold_operator: str = ">=",
) -> dict[str, object]:
    array = np.asarray(values, dtype=float)
    if array.ndim == 2:
        spectra = np.nanmean(np.abs(array), axis=1)
        cells = array[np.isfinite(array)]
    elif array.ndim == 1:
        spectra = array
        cells = array[np.isfinite(array)]
    else:
        raise ValueError("component values must be one- or two-dimensional")
    finite_spectra = spectra[np.isfinite(spectra)]
    summary: dict[str, object] = {
        "component_status": component_status,
        "n_spectra": int(finite_spectra.size),
        "n_cells": int(cells.size),
        "mean": float(np.mean(finite_spectra)) if finite_spectra.size else float("nan"),
        **linear_quantiles(finite_spectra),
        "threshold_fraction": float("nan"),
        "threshold_definition": "unavailable",
    }
    if threshold is not None and cells.size:
        if threshold_operator == ">=":
            selected = np.abs(cells) >= float(threshold)
        elif threshold_operator == ">":
            selected = np.abs(cells) > float(threshold)
        else:
            raise ValueError("threshold_operator must be '>=' or '>'")
        summary["threshold_fraction"] = float(np.mean(selected))
        summary["threshold_definition"] = f"abs(value) {threshold_operator} {threshold:g}"
    return summary


def _profile_hash(key: object) -> str:
    return hashlib.sha256(str(key).encode("utf-8")).hexdigest()


def select_vertical_pairs(
    profile_keys: Sequence[object],
    depth_m: Sequence[float],
    observed_mask: np.ndarray,
    *,
    max_pairs: int = 20_000,
    seed: int = 0,
) -> list[PairSelection]:
    keys = np.asarray(profile_keys, dtype=object)
    depth = np.asarray(depth_m, dtype=float)
    mask = np.asarray(observed_mask, dtype=bool)
    if mask.ndim != 2 or len(keys) != len(depth) or len(keys) != mask.shape[0]:
        raise ValueError("pair selection inputs have inconsistent row counts")
    pairs: list[PairSelection] = []
    for key in sorted(set(keys.tolist()), key=lambda value: _profile_hash(value)):
        positions = np.flatnonzero((keys == key) & np.isfinite(depth) & (depth >= 0.0))
        if positions.size < 2:
            continue
        shallow_depth = float(np.min(depth[positions]))
        deep_depth = float(np.max(depth[positions]))
        shallow = int(positions[depth[positions] == shallow_depth][0])
        deep = int(positions[depth[positions] == deep_depth][0])
        separation = deep_depth - shallow_depth
        common = mask[shallow] & mask[deep]
        if separation < 20.0 or int(common.sum()) < 20:
            continue
        pairs.append(
            PairSelection(
                pair_hash=_profile_hash(key),
                shallow_position=shallow,
                deep_position=deep,
                separation_m=separation,
                common_mask=common.copy(),
            )
        )
    if len(pairs) > max_pairs:
        selected = np.random.default_rng(seed).choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[index] for index in sorted(selected.tolist())]
    return pairs


def select_representative_profile(
    profile_keys: Sequence[object],
    depth_m: Sequence[float],
    observed_mask: np.ndarray,
) -> ProfileSelection:
    keys = np.asarray(profile_keys, dtype=object)
    depth = np.asarray(depth_m, dtype=float)
    mask = np.asarray(observed_mask, dtype=bool)
    if mask.ndim != 2 or len(keys) != len(depth) or len(keys) != mask.shape[0]:
        raise ValueError("profile selection inputs have inconsistent row counts")
    candidates: list[ProfileSelection] = []
    for key in set(keys.tolist()):
        positions = np.flatnonzero((keys == key) & np.isfinite(depth) & (depth >= 0.0))
        if positions.size < 3:
            continue
        shallow_depth = float(np.min(depth[positions]))
        deep_depth = float(np.max(depth[positions]))
        if deep_depth - shallow_depth < 100.0:
            continue
        shallow = int(positions[depth[positions] == shallow_depth][0])
        deep = int(positions[depth[positions] == deep_depth][0])
        remaining = positions[(positions != shallow) & (positions != deep)]
        midpoint = 0.5 * (shallow_depth + deep_depth)
        middle = int(
            sorted(
                remaining.tolist(),
                key=lambda position: (
                    abs(float(depth[position]) - midpoint),
                    float(depth[position]),
                    int(position),
                ),
            )[0]
        )
        common = mask[shallow] & mask[middle] & mask[deep]
        if int(common.sum()) < 20:
            continue
        candidates.append(
            ProfileSelection(
                status="ok",
                profile_hash=_profile_hash(key),
                shallow_position=shallow,
                middle_position=middle,
                deep_position=deep,
                common_mask=common.copy(),
            )
        )
    if not candidates:
        return ProfileSelection(
            status="unavailable",
            profile_hash="",
            shallow_position=None,
            middle_position=None,
            deep_position=None,
            common_mask=np.zeros(mask.shape[1], dtype=bool),
        )
    return min(candidates, key=lambda item: item.profile_hash)


def profile_selection_row(
    *,
    formal_split: str,
    selection: ProfileSelection,
    samples: pd.DataFrame,
) -> dict[str, object]:
    if selection.status != "ok":
        return {
            "formal_split": formal_split,
            "selection_status": selection.status,
            "profile_hash": "",
            "shallow_depth_m": np.nan,
            "middle_depth_m": np.nan,
            "deep_depth_m": np.nan,
            "common_wavelength_count": 0,
        }
    positions = [
        int(selection.shallow_position),
        int(selection.middle_position),
        int(selection.deep_position),
    ]
    depth = pd.to_numeric(samples.iloc[positions]["depth_m"], errors="coerce").to_numpy(float)
    return {
        "formal_split": formal_split,
        "selection_status": selection.status,
        "profile_hash": selection.profile_hash,
        "shallow_depth_m": float(depth[0]),
        "middle_depth_m": float(depth[1]),
        "deep_depth_m": float(depth[2]),
        "common_wavelength_count": int(selection.common_mask.sum()),
    }


def profile_source_rows(
    *,
    checkpoints: Mapping[str, E12Checkpoint],
    view: SPVAAgModelView,
    formal_split: str,
    test_positions: Sequence[int],
    selection: ProfileSelection,
) -> list[dict[str, object]]:
    if selection.status != "ok":
        return []
    local_positions = {
        "shallow": int(selection.shallow_position),
        "middle": int(selection.middle_position),
        "deep": int(selection.deep_position),
    }
    global_positions = {
        role: int(np.asarray(test_positions, dtype=np.int64)[position])
        for role, position in local_positions.items()
    }
    model_predictions = {
        model_id: predict_e12_checkpoint(
            checkpoint,
            view,
            [global_positions["shallow"], global_positions["middle"], global_positions["deep"]],
        )
        for model_id, checkpoint in checkpoints.items()
    }
    role_index = {"shallow": 0, "middle": 1, "deep": 2}
    wavelengths = np.asarray(view.wavelengths, dtype=int)
    rows: list[dict[str, object]] = []
    for role, global_position in global_positions.items():
        depth = pd.to_numeric(
            pd.Series([view.samples.iloc[global_position].get("depth_m")]),
            errors="coerce",
        ).iloc[0]
        for wavelength_index, wavelength_nm in enumerate(wavelengths):
            if not bool(selection.common_mask[wavelength_index]):
                continue
            observed = float(view.values[global_position, wavelength_index])
            observed_valid = bool(view.observed_mask[global_position, wavelength_index])
            for model_id in E12_MODEL_ORDER:
                prediction = model_predictions[model_id][role_index[role], wavelength_index]
                rows.append(
                    {
                        "formal_split": formal_split,
                        "profile_hash": selection.profile_hash,
                        "depth_role": role,
                        "depth_m": float(depth) if pd.notna(depth) else np.nan,
                        "wavelength_nm": int(wavelength_nm),
                        "observed_mask": observed_valid,
                        "observed_ag": observed if observed_valid and np.isfinite(observed) else np.nan,
                        "model_id": model_id,
                        "predicted_ag_postprocessed": float(prediction)
                        if np.isfinite(prediction)
                        else np.nan,
                    }
                )
    return rows


def write_profile_plot(
    *,
    project_root: Path,
    output_root: Path,
    display_path: Path | None = None,
    formal_split: str,
    selection: ProfileSelection,
    profile_sources: pd.DataFrame,
) -> dict[str, object]:
    if selection.status != "ok":
        return {
            "formal_split": formal_split,
            "selection_status": selection.status,
            "relative_path": "",
            "sha256": "",
            "bytes": 0,
        }
    import matplotlib.pyplot as plt

    split_rows = profile_sources.loc[profile_sources["formal_split"] == formal_split].copy()
    if split_rows.empty:
        raise E12AuditError("E12 profile plot requires matching source rows")
    path = output_root / "profiles" / f"profile_{formal_split}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    roles = ("shallow", "middle", "deep")
    colors = {
        REFERENCE_MODEL_ID: "#0b4f9c",
        "no_vertical_adapter_spva": "#d55e00",
        "residual_without_surface_gate_spva": "#009e73",
        "unbounded_vertical_residual_spva": "#cc79a7",
        "surface_only_plain_mlp": "#7f7f7f",
        "all_depth_plain_mlp": "#e69f00",
    }
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8), sharey=True, constrained_layout=True)
    for ax, role in zip(axes, roles, strict=True):
        role_rows = split_rows.loc[split_rows["depth_role"] == role]
        observed = role_rows.drop_duplicates("wavelength_nm")
        ax.scatter(
            observed["wavelength_nm"],
            observed["observed_ag"],
            s=8,
            color="black",
            alpha=0.45,
            linewidths=0,
            label="observed" if role == "shallow" else None,
        )
        for model_id in E12_MODEL_ORDER:
            model_rows = role_rows.loc[role_rows["model_id"] == model_id].sort_values("wavelength_nm")
            ax.plot(
                model_rows["wavelength_nm"],
                model_rows["predicted_ag_postprocessed"],
                lw=1.1 if model_id == REFERENCE_MODEL_ID else 0.9,
                alpha=0.95 if model_id == REFERENCE_MODEL_ID else 0.72,
                color=colors.get(model_id, "#555555"),
                label=model_id if role == "shallow" else None,
            )
        depth_value = role_rows["depth_m"].dropna().iloc[0]
        ax.set_title(f"{role} ({depth_value:.1f} m)", fontsize=8)
        ax.set_xlabel("Wavelength (nm)", fontsize=8)
        ax.tick_params(labelsize=7, top=False, right=False)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    axes[0].set_ylabel(r"$a_g$ (m$^{-1}$)", fontsize=8)
    axes[0].set_yscale("log")
    axes[0].legend(loc="best", fontsize=5.8, frameon=False)
    fig.suptitle(f"E12 selected profile: {formal_split}", fontsize=9)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    record_path = path if display_path is None else display_path
    return {
        "formal_split": formal_split,
        "selection_status": selection.status,
        "relative_path": project_relative(project_root, record_path),
        "sha256": sha256_file(path),
        "bytes": int(path.stat().st_size),
    }


def favorable_delta(metric_name: str, reference: float, comparator: float) -> float:
    if metric_name in {"rmse", "mae", "pair_macro_rmse"}:
        return float(comparator - reference)
    if metric_name in {"r2", "skill_vs_train_mean"}:
        return float(reference - comparator)
    if metric_name == "bias":
        return float(abs(comparator) - abs(reference))
    raise ValueError(f"unknown E12 metric direction: {metric_name}")


def summarize_split_contrast(rows: pd.DataFrame) -> dict[str, object]:
    rows = rows.copy()
    if "raw_delta" not in rows and "raw_delta_reference_minus_comparator" in rows:
        rows["raw_delta"] = rows["raw_delta_reference_minus_comparator"]
    required = {"favorable_delta", "raw_delta", "paired_support", "delta_status"}
    if not required.issubset(rows.columns):
        raise ValueError("contrast rows are missing required columns")
    available = rows.loc[
        (rows["delta_status"] == "available")
        & np.isfinite(pd.to_numeric(rows["favorable_delta"], errors="coerce"))
    ].copy()
    n_available = int(len(available))
    n_unavailable = int(len(rows) - n_available)
    result: dict[str, object] = {
        "available_split_count": n_available,
        "unavailable_split_count": n_unavailable,
        "unweighted_favorable_delta": float("nan"),
        "support_weighted_favorable_delta": float("nan"),
        "unweighted_raw_delta": float("nan"),
        "support_weighted_raw_delta": float("nan"),
        "summary_status": "unavailable",
    }
    if n_available < 4:
        return result
    weights = pd.to_numeric(available["paired_support"], errors="coerce").to_numpy(float)
    favorable = pd.to_numeric(available["favorable_delta"], errors="coerce").to_numpy(float)
    raw = pd.to_numeric(available["raw_delta"], errors="coerce").to_numpy(float)
    valid_weight = np.isfinite(weights) & (weights > 0.0)
    result.update(
        {
            "unweighted_favorable_delta": float(np.mean(favorable)),
            "unweighted_raw_delta": float(np.mean(raw)),
            "summary_status": "available",
        }
    )
    if valid_weight.any():
        result["support_weighted_favorable_delta"] = float(
            np.average(favorable[valid_weight], weights=weights[valid_weight])
        )
        result["support_weighted_raw_delta"] = float(
            np.average(raw[valid_weight], weights=weights[valid_weight])
        )
    return result


def _metric_direction(metric_name: str) -> str:
    if metric_name in {"rmse", "mae", "pair_macro_rmse"}:
        return "lower_is_better"
    if metric_name in {"r2", "skill_vs_train_mean"}:
        return "higher_is_better"
    if metric_name == "bias":
        return "closer_to_zero_is_better"
    raise ValueError(f"unknown E12 metric direction: {metric_name}")


def _row_metric_available(row: pd.Series, metric_name: str) -> bool:
    if metric_name == "r2":
        if str(row.get("r2_status", "unavailable")) != "ok":
            return False
    if metric_name == "skill_vs_train_mean":
        if str(row.get("skill_status", "unavailable")) != "ok":
            return False
    value = pd.to_numeric(pd.Series([row.get(metric_name)]), errors="coerce").iloc[0]
    return bool(np.isfinite(value))


def _table_support(row: pd.Series) -> int:
    for column in ("n_observed_cells", "n_common_cells"):
        if column in row:
            value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
            return int(value) if np.isfinite(value) else 0
    return int(pd.to_numeric(pd.Series([row.get("n_samples", 0)]), errors="coerce").fillna(0).iloc[0])


def _metric_detail_rows(
    *,
    frame: pd.DataFrame,
    estimand: str,
    reference_variant: str,
    comparator_variant: str,
    table_name: str,
    metric_names: Sequence[str],
    key_column: str | None,
    key_values: Sequence[object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for formal_split in E12_FORMAL_SPLIT_ORDER:
        for key_value in key_values:
            ref = frame.loc[
                (frame["model_id"] == reference_variant)
                & (frame["formal_split"] == formal_split)
            ]
            comp = frame.loc[
                (frame["model_id"] == comparator_variant)
                & (frame["formal_split"] == formal_split)
            ]
            evaluation_split = "test"
            if "evaluation_split" in frame.columns:
                ref = ref.loc[ref["evaluation_split"] == "test"]
                comp = comp.loc[comp["evaluation_split"] == "test"]
            if key_column is not None:
                ref = ref.loc[ref[key_column].astype(str) == str(key_value)]
                comp = comp.loc[comp[key_column].astype(str) == str(key_value)]
            key_text = f"{key_column}={key_value}" if key_column else "overall"
            if len(ref) != 1 or len(comp) != 1:
                for metric_name in metric_names:
                    rows.append(
                        {
                            "row_type": "formal_split",
                            "estimand": estimand,
                            "reference_variant": reference_variant,
                            "comparator_variant": comparator_variant,
                            "table_name": table_name,
                            "metric_name": metric_name,
                            "key": key_text,
                            "formal_split": formal_split,
                            "evaluation_split": evaluation_split,
                            "reference_value": np.nan,
                            "comparator_value": np.nan,
                            "raw_delta_reference_minus_comparator": np.nan,
                            "favorable_delta": np.nan,
                            "paired_support": 0,
                            "delta_status": "unavailable",
                            "unweighted_favorable_delta": np.nan,
                            "support_weighted_favorable_delta": np.nan,
                            "unweighted_raw_delta": np.nan,
                            "support_weighted_raw_delta": np.nan,
                            "available_split_count": 0,
                            "unavailable_split_count": 1,
                            "decision_rule": "detail",
                            "decision_status": "unavailable",
                        }
                    )
                continue
            ref_row = ref.iloc[0]
            comp_row = comp.iloc[0]
            paired_support = min(_table_support(ref_row), _table_support(comp_row))
            for metric_name in metric_names:
                reference_value = pd.to_numeric(pd.Series([ref_row.get(metric_name)]), errors="coerce").iloc[0]
                comparator_value = pd.to_numeric(pd.Series([comp_row.get(metric_name)]), errors="coerce").iloc[0]
                available = (
                    paired_support > 0
                    and _row_metric_available(ref_row, metric_name)
                    and _row_metric_available(comp_row, metric_name)
                    and np.isfinite(reference_value)
                    and np.isfinite(comparator_value)
                )
                rows.append(
                    {
                        "row_type": "formal_split",
                        "estimand": estimand,
                        "reference_variant": reference_variant,
                        "comparator_variant": comparator_variant,
                        "table_name": table_name,
                        "metric_name": metric_name,
                        "key": key_text,
                        "formal_split": formal_split,
                        "evaluation_split": evaluation_split,
                        "reference_value": float(reference_value) if available else np.nan,
                        "comparator_value": float(comparator_value) if available else np.nan,
                        "raw_delta_reference_minus_comparator": float(reference_value - comparator_value)
                        if available
                        else np.nan,
                        "favorable_delta": favorable_delta(
                            metric_name,
                            float(reference_value),
                            float(comparator_value),
                        )
                        if available
                        else np.nan,
                        "paired_support": int(paired_support),
                        "delta_status": "available" if available else "unavailable",
                        "unweighted_favorable_delta": np.nan,
                        "support_weighted_favorable_delta": np.nan,
                        "unweighted_raw_delta": np.nan,
                        "support_weighted_raw_delta": np.nan,
                        "available_split_count": 1 if available else 0,
                        "unavailable_split_count": 0 if available else 1,
                        "decision_rule": "detail",
                        "decision_status": "available" if available else "unavailable",
                    }
                )
    return rows


def build_e12_deltas(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    detail_rows: list[dict[str, object]] = []
    detail_rows.extend(
        _metric_detail_rows(
            frame=tables["split_metrics"],
            estimand="surface_noninferiority_plain",
            reference_variant=REFERENCE_MODEL_ID,
            comparator_variant="surface_only_plain_mlp",
            table_name="split_metrics",
            metric_names=("rmse", "mae", "bias", "r2", "skill_vs_train_mean"),
            key_column=None,
            key_values=("overall",),
        )
    )
    detail_rows.extend(
        _metric_detail_rows(
            frame=tables["split_metrics"],
            estimand="surface_noninferiority_no_gate",
            reference_variant=REFERENCE_MODEL_ID,
            comparator_variant="residual_without_surface_gate_spva",
            table_name="split_metrics",
            metric_names=("rmse", "mae", "bias", "r2", "skill_vs_train_mean"),
            key_column=None,
            key_values=("overall",),
        )
    )
    detail_rows.extend(
        _metric_detail_rows(
            frame=tables["split_metrics"],
            estimand="plain_surface_harm",
            reference_variant="all_depth_plain_mlp",
            comparator_variant="surface_only_plain_mlp",
            table_name="split_metrics",
            metric_names=("rmse", "mae", "bias", "r2"),
            key_column=None,
            key_values=("overall",),
        )
    )
    depth = tables["depth_metrics"].loc[tables["depth_metrics"]["depth_scheme"] == "mechanism_e12"].copy()
    for comparator in ("no_vertical_adapter_spva", "surface_only_plain_mlp"):
        detail_rows.extend(
            _metric_detail_rows(
                frame=depth,
                estimand=f"depth_improvement_vs_{comparator}",
                reference_variant=REFERENCE_MODEL_ID,
                comparator_variant=comparator,
                table_name="depth_metrics",
                metric_names=("rmse", "mae", "bias", "r2"),
                key_column="depth_bin",
                key_values=("20-100", "100-500", "500+"),
            )
        )
    detail_rows.extend(
        _metric_detail_rows(
            frame=tables["vertical_pair_metrics"],
            estimand="pair_support_full_vs_no_adapter",
            reference_variant=REFERENCE_MODEL_ID,
            comparator_variant="no_vertical_adapter_spva",
            table_name="vertical_pair_metrics",
            metric_names=("rmse", "mae", "bias", "r2", "pair_macro_rmse"),
            key_column="separation_bin",
            key_values=PAIR_SEPARATION_BINS,
        )
    )
    detail = pd.DataFrame(detail_rows, columns=TABLE_SCHEMAS["surface_protection_deltas"])
    summary_rows: list[dict[str, object]] = []
    group_columns = (
        "estimand",
        "reference_variant",
        "comparator_variant",
        "table_name",
        "metric_name",
        "key",
    )
    for group_key, group in detail.groupby(list(group_columns), sort=False, dropna=False):
        summary = summarize_split_contrast(group)
        unpacked = dict(zip(group_columns, group_key, strict=True))
        summary_rows.append(
            {
                "row_type": "six_split_summary",
                **unpacked,
                "formal_split": "all_six",
                "evaluation_split": "test",
                "reference_value": np.nan,
                "comparator_value": np.nan,
                "raw_delta_reference_minus_comparator": np.nan,
                "favorable_delta": np.nan,
                "paired_support": int(pd.to_numeric(group["paired_support"], errors="coerce").fillna(0).sum()),
                "delta_status": summary["summary_status"],
                **{
                    name: summary[name]
                    for name in (
                        "unweighted_favorable_delta",
                        "support_weighted_favorable_delta",
                        "unweighted_raw_delta",
                        "support_weighted_raw_delta",
                        "available_split_count",
                        "unavailable_split_count",
                    )
                },
                "decision_rule": "six_split_macro",
                "decision_status": summary["summary_status"],
            }
        )
    return pd.concat(
        [
            detail,
            pd.DataFrame(summary_rows, columns=TABLE_SCHEMAS["surface_protection_deltas"]),
        ],
        ignore_index=True,
    )


def treatment_compliance_rows(
    *,
    view: SPVAAgModelView,
    formal_split: str,
    split_positions: Mapping[str, Sequence[int]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for partition in ("train", "validation", "test"):
        positions = np.asarray(split_positions[partition], dtype=np.int64)
        samples = view.samples.iloc[positions].reset_index(drop=True)
        depth = pd.to_numeric(samples.get("depth_m"), errors="coerce").to_numpy(float)
        labels = mechanism_depth_labels(depth)
        scopes = {
            "surface": np.isfinite(depth) & (depth >= 0.0) & (depth <= 20.0),
            "all_nonnegative": np.isfinite(depth) & (depth >= 0.0),
        }
        for training_scope, scope_mask in scopes.items():
            for depth_bin in MECHANISM_DEPTH_BINS:
                selected = scope_mask & (labels == depth_bin)
                observed = int(np.asarray(view.observed_mask[positions], dtype=bool)[selected].sum())
                rows.append(
                    {
                        "formal_split": formal_split,
                        "partition": partition,
                        "training_scope": training_scope,
                        "depth_bin": depth_bin,
                        "n_rows": int(selected.sum()),
                        "n_profiles": _profile_count(samples.loc[selected]),
                        "n_observed_cells": observed,
                        "observed_cell_status": "ok" if observed > 0 else "empty",
                    }
                )
    return rows


def complexity_row(checkpoint: E12Checkpoint) -> dict[str, object]:
    trainable = int(sum(param.numel() for param in checkpoint.model.parameters() if param.requires_grad))
    return {
        "model_id": checkpoint.model_id,
        "formal_split": checkpoint.formal_split,
        "trainer_family": checkpoint.trainer_family,
        "training_scope": checkpoint.training_scope,
        "trainable_parameters": trainable,
        "effective_output_parameters": int(len(checkpoint.wavelengths)),
        "model_bytes": int(checkpoint.model_bytes),
    }


def _split_parts(split_name: object) -> tuple[str, str]:
    text = str(split_name)
    if "/" not in text:
        raise E12AuditError(f"E12 reference split_name is not split/evaluation: {text}")
    formal_split, evaluation_split = text.split("/", 1)
    return formal_split, evaluation_split


def _reference_key(row: pd.Series, table_name: str) -> tuple[object, ...]:
    formal_split, evaluation_split = _split_parts(row["split_name"])
    if table_name == "split_level_metrics":
        return (formal_split, evaluation_split)
    if table_name == "keyband_metrics":
        return (formal_split, evaluation_split, int(row["band_nm"]))
    if table_name == "wavelength_metrics":
        return (formal_split, evaluation_split, int(row["wavelength_nm"]))
    if table_name == "slope_metrics":
        return (formal_split, evaluation_split, str(row["slope_name"]))
    if table_name == "depth_bin_metrics":
        return (
            formal_split,
            evaluation_split,
            "v1_reporting",
            str(row.get("depth_bin", row.get("depth_bin_m", "unknown"))),
        )
    raise E12AuditError(f"Unsupported E12 reference table: {table_name}")


def _e12_key(row: pd.Series, source_table: str) -> tuple[object, ...]:
    if source_table == "split_level_metrics":
        return (str(row["formal_split"]), str(row["evaluation_split"]))
    if source_table == "keyband_metrics":
        return (str(row["formal_split"]), str(row["evaluation_split"]), int(row["band_nm"]))
    if source_table == "wavelength_metrics":
        return (str(row["formal_split"]), str(row["evaluation_split"]), int(row["wavelength_nm"]))
    if source_table == "slope_metrics":
        return (str(row["formal_split"]), str(row["evaluation_split"]), str(row["slope_name"]))
    if source_table == "depth_bin_metrics":
        return (
            str(row["formal_split"]),
            str(row["evaluation_split"]),
            str(row["depth_scheme"]),
            str(row["depth_bin"]),
        )
    raise E12AuditError(f"Unsupported E12 target table: {source_table}")


def _row_index(frame: pd.DataFrame, table_name: str, *, source_side: bool) -> dict[tuple[object, ...], pd.Series]:
    keys = frame.apply(
        lambda row: _reference_key(row, table_name) if source_side else _e12_key(row, table_name),
        axis=1,
    )
    if keys.duplicated(keep=False).any():
        raise E12AuditError(f"E12 reference comparison has duplicate keys in {table_name}")
    return {keys.iloc[index]: row for index, (_, row) in enumerate(frame.iterrows())}


def _finite_difference(left: object, right: object) -> float:
    a = pd.to_numeric(pd.Series([left]), errors="coerce").iloc[0]
    b = pd.to_numeric(pd.Series([right]), errors="coerce").iloc[0]
    if pd.isna(a) and pd.isna(b):
        return 0.0
    if pd.isna(a) or pd.isna(b):
        raise E12AuditError("E12 reference comparison finite/nonfinite mismatch")
    return abs(float(a) - float(b))


def compare_e12_reference_rows(
    reference_tables: Mapping[str, pd.DataFrame],
    e12_tables: Mapping[str, pd.DataFrame],
    *,
    tolerance: float = 1.0e-10,
) -> tuple[int, float]:
    mapping = {
        "split_level_metrics": "split_metrics",
        "keyband_metrics": "keybands",
        "wavelength_metrics": "wavelengths",
        "slope_metrics": "slopes",
        "depth_bin_metrics": "depth_metrics",
    }
    metric_columns = ("rmse", "mae", "bias", "r2", "skill_vs_train_mean")
    status_columns = ("r2_status", "skill_status")
    rows = 0
    max_abs = 0.0
    for source_name, target_name in mapping.items():
        source = reference_tables[source_name].copy()
        target = e12_tables[target_name].loc[e12_tables[target_name]["model_id"] == REFERENCE_MODEL_ID].copy()
        if source_name == "depth_bin_metrics":
            target = target.loc[target["depth_scheme"] == "v1_reporting"].copy()
        source_index = _row_index(source, source_name, source_side=True)
        target_index = _row_index(target, source_name, source_side=False)
        if set(source_index) != set(target_index):
            missing = sorted(set(source_index) - set(target_index))
            extra = sorted(set(target_index) - set(source_index))
            raise E12AuditError(
                f"E12 full-reference key mismatch in {source_name}: missing={missing[:3]} extra={extra[:3]}"
            )
        for key in sorted(source_index):
            reference = source_index[key]
            candidate = target_index[key]
            for column in ("n_samples", "n_observed_cells"):
                if column in reference and not pd.isna(reference[column]):
                    if int(reference[column]) != int(candidate[column]):
                        raise E12AuditError(f"E12 full-reference count mismatch for {source_name}: {key}")
            for column in metric_columns:
                difference = _finite_difference(reference[column], candidate[column])
                max_abs = max(max_abs, difference)
                if difference > tolerance:
                    raise E12AuditError(
                        f"E12 full-reference metric mismatch for {source_name}.{column}: {key}"
                    )
            for column in status_columns:
                if str(reference[column]) != str(candidate[column]):
                    raise E12AuditError(f"E12 full-reference status mismatch for {source_name}: {key}")
            rows += 1
    return rows, float(max_abs)


def _summary_lookup(deltas: pd.DataFrame, estimand: str, table: str, metric: str, key: str) -> pd.Series | None:
    rows = deltas.loc[
        (deltas["row_type"] == "six_split_summary")
        & (deltas["estimand"] == estimand)
        & (deltas["table_name"] == table)
        & (deltas["metric_name"] == metric)
        & (deltas["key"] == key)
    ]
    return None if rows.empty else rows.iloc[0]


def _detail_rows(deltas: pd.DataFrame, estimand: str, table: str, metric: str, key: str) -> pd.DataFrame:
    return deltas.loc[
        (deltas["row_type"] == "formal_split")
        & (deltas["estimand"] == estimand)
        & (deltas["table_name"] == table)
        & (deltas["metric_name"] == metric)
        & (deltas["key"] == key)
        & (deltas["delta_status"] == "available")
    ].copy()


def _ratio_decision(
    deltas: pd.DataFrame,
    *,
    estimand: str,
    table: str,
    key: str,
    mode: str,
) -> str:
    rmse = _detail_rows(deltas, estimand, table, "rmse", key)
    mae = _detail_rows(deltas, estimand, table, "mae", key)
    r2 = _detail_rows(deltas, estimand, table, "r2", key)
    bias = _detail_rows(deltas, estimand, table, "bias", key)
    if min(len(rmse), len(mae), len(r2), len(bias)) < 4:
        return "indeterminate"
    ratios = rmse["reference_value"].to_numpy(float) / rmse["comparator_value"].to_numpy(float)
    mae_ratios = mae["reference_value"].to_numpy(float) / mae["comparator_value"].to_numpy(float)
    r2_drop = r2["comparator_value"].to_numpy(float) - r2["reference_value"].to_numpy(float)
    bias_worse = np.abs(bias["reference_value"].to_numpy(float)) - np.abs(bias["comparator_value"].to_numpy(float))
    bias_limit = np.maximum(0.1 * np.abs(bias["comparator_value"].to_numpy(float)), 0.02)
    if mode == "noninferiority":
        ok = (
            np.nanmean(ratios) <= 1.05
            and np.average(ratios, weights=rmse["paired_support"].to_numpy(float)) <= 1.05
            and int(np.sum(ratios > 1.10)) <= 2
            and np.nanmean(mae_ratios) <= 1.05
            and np.nanmax(r2_drop) <= 0.02
            and not bool(np.any(bias_worse > bias_limit))
        )
        return "pass" if ok else "fail"
    if mode == "surface_harm":
        comparator_over_reference = 1.0 / ratios
        harmed = (
            np.nanmean(comparator_over_reference) > 1.05
            and np.average(comparator_over_reference, weights=rmse["paired_support"].to_numpy(float)) > 1.05
        )
        improved = (
            np.nanmean(comparator_over_reference) < 0.95
            and np.average(comparator_over_reference, weights=rmse["paired_support"].to_numpy(float)) < 0.95
        )
        if harmed:
            return "surface_only_worse"
        if improved:
            return "surface_only_better"
        return "indeterminate"
    if mode == "depth_improvement":
        ok = (
            np.nanmean(ratios) <= 0.98
            and np.average(ratios, weights=rmse["paired_support"].to_numpy(float)) <= 0.98
            and np.nanmean(mae_ratios) <= 1.00
            and np.nanmax(r2_drop) <= 0.02
        )
        return "pass" if ok else "fail"
    raise E12AuditError(f"Unknown E12 decision mode: {mode}")


def classify_e12_decisions(deltas: pd.DataFrame, component_diagnostics: pd.DataFrame) -> dict[str, object]:
    surface_plain = _ratio_decision(
        deltas,
        estimand="surface_noninferiority_plain",
        table="split_metrics",
        key="overall",
        mode="noninferiority",
    )
    surface_no_gate = _ratio_decision(
        deltas,
        estimand="surface_noninferiority_no_gate",
        table="split_metrics",
        key="overall",
        mode="noninferiority",
    )
    plain_surface = _ratio_decision(
        deltas,
        estimand="plain_surface_harm",
        table="split_metrics",
        key="overall",
        mode="surface_harm",
    )
    depth_results: dict[str, dict[str, str]] = {}
    for comparator in ("no_vertical_adapter_spva", "surface_only_plain_mlp"):
        estimand = f"depth_improvement_vs_{comparator}"
        depth_results[comparator] = {
            depth_bin: _ratio_decision(
                deltas,
                estimand=estimand,
                table="depth_metrics",
                key=f"depth_bin={depth_bin}",
                mode="depth_improvement",
            )
            for depth_bin in ("20-100", "100-500", "500+")
        }
    pair_summary = _summary_lookup(
        deltas,
        "pair_support_full_vs_no_adapter",
        "vertical_pair_metrics",
        "pair_macro_rmse",
        "separation_bin=all_eligible",
    )
    pair_status = "indeterminate"
    if pair_summary is not None and str(pair_summary["delta_status"]) == "available":
        pair_rows = _detail_rows(
            deltas,
            "pair_support_full_vs_no_adapter",
            "vertical_pair_metrics",
            "pair_macro_rmse",
            "separation_bin=all_eligible",
        )
        ratios = pair_rows["reference_value"].to_numpy(float) / pair_rows["comparator_value"].to_numpy(float)
        if len(pair_rows) >= 4 and np.average(ratios, weights=pair_rows["paired_support"].to_numpy(float)) <= 0.98:
            pair_status = "supportive"
        else:
            pair_status = "not_supportive"
    saturation = component_diagnostics.loc[
        component_diagnostics["component"].astype(str) == "depth_residual"
    ].copy()
    threshold_values = pd.to_numeric(saturation["threshold_fraction"], errors="coerce")
    widespread_saturation = bool((threshold_values > 0.05).any())
    depth_passes = {
        comparator: int(sum(value == "pass" for value in results.values()))
        for comparator, results in depth_results.items()
    }
    strong_protection = (
        surface_plain == "pass"
        and surface_no_gate == "pass"
        and plain_surface == "surface_only_worse"
        and all(count >= 2 for count in depth_passes.values())
        and pair_status == "supportive"
        and not widespread_saturation
    )
    return {
        "surface_noninferiority_plain": surface_plain,
        "surface_noninferiority_no_gate": surface_no_gate,
        "plain_surface_harm": plain_surface,
        "depth_results": depth_results,
        "depth_pass_count": depth_passes,
        "vertical_pair_support": pair_status,
        "widespread_residual_saturation": widespread_saturation,
        "strong_surface_protection": "pass" if strong_protection else "not_established",
    }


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


def _output_record(project_root: Path, path: Path) -> dict[str, object]:
    return {
        "display_path": project_relative(project_root, path),
        "sha256": sha256_file(path),
        "bytes": int(path.stat().st_size),
    }


def _validate_no_private_text(project_root: Path, table_name: str, frame: pd.DataFrame) -> None:
    root_text = str(project_root.resolve())
    root_posix = project_root.resolve().as_posix()
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        for value in frame[column].dropna().astype(str):
            if root_text in value or root_posix in value or ":\\\\" in value or ":/" in value:
                raise E12AuditError(f"E12 {table_name} contains a private absolute path")


def validate_e12_output_tables(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    if set(tables) != set(OUTPUT_FILENAMES):
        raise E12AuditError("E12 evaluation requires the exact preregistered table set")
    out: dict[str, pd.DataFrame] = {}
    for name, frame in tables.items():
        out[name] = validate_table_schema(name, frame).copy()
    return out


def decision_report(
    *,
    tables: Mapping[str, pd.DataFrame],
    decisions: Mapping[str, object],
    reference_comparison_rows: int,
    reference_max_abs_metric_difference: float,
) -> str:
    split = tables["split_metrics"]
    test = split.loc[split["evaluation_split"] == "test"].copy()
    headline = test.loc[
        test["model_id"].isin((REFERENCE_MODEL_ID, "no_vertical_adapter_spva", "surface_only_plain_mlp"))
    ]
    lines = [
        "# E12 Surface Protection And Depth Mechanism Decision Package",
        "",
        "- status: `evaluation_complete`",
        "- prediction_cache_written: `false`",
        "- formal_test_tuning_allowed: `false`",
        f"- reference_comparison_rows: `{reference_comparison_rows}`",
        f"- reference_max_abs_metric_difference: `{reference_max_abs_metric_difference}`",
        "",
        "## Registered Decisions",
        "",
        f"- surface_noninferiority_plain: `{decisions.get('surface_noninferiority_plain')}`",
        f"- surface_noninferiority_no_gate: `{decisions.get('surface_noninferiority_no_gate')}`",
        f"- plain_surface_harm: `{decisions.get('plain_surface_harm')}`",
        f"- vertical_pair_support: `{decisions.get('vertical_pair_support')}`",
        f"- widespread_residual_saturation: `{decisions.get('widespread_residual_saturation')}`",
        f"- strong_surface_protection: `{decisions.get('strong_surface_protection')}`",
        "",
        "## Test Split RMSE Snapshot",
        "",
    ]
    for row in headline.sort_values(["formal_split", "model_id"]).itertuples(index=False):
        lines.append(
            "- "
            f"split={row.formal_split}; model={row.model_id}; "
            f"rmse={row.rmse}; mae={row.mae}; r2={row.r2}; "
            f"support={row.support_status}"
        )
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "- Train and validation rows are QA-only.",
            "- Formal decision rows use test partitions across the six preregistered splits.",
            "- Vertical-pair diagnostics use raw log deep-minus-shallow predictions; profile sources use common postprocessed original-scale predictions.",
            "- No row-level prediction cache is written.",
            "",
        ]
    )
    return "\n".join(lines)


def write_e12_audit_package(
    *,
    project_root: Path,
    output_root: Path,
    tables: Mapping[str, pd.DataFrame],
    decisions: Mapping[str, object],
    input_fingerprint: str,
    input_snapshot_after_evaluation: Mapping[str, object],
    reference_comparison_rows: int,
    reference_max_abs_metric_difference: float,
) -> dict[str, Path]:
    project_relative(project_root, output_root)
    manifest_path = output_root / "e12_run_manifest.json"
    registry_path = output_root / "training/e12_run_registry.csv"
    if not manifest_path.is_file() or not registry_path.is_file():
        raise E12AuditError("E12 audit package requires the training manifest and registry")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "training_complete_evaluation_pending":
        raise E12AuditError("E12 evaluation requires training_complete_evaluation_pending status")
    if str(input_snapshot_after_evaluation.get("fingerprint", "")) != str(input_fingerprint):
        raise E12AuditError("E12 after-evaluation snapshot must match the immutable input fingerprint")
    normalized = validate_e12_output_tables(tables)
    for table_name, frame in normalized.items():
        _validate_no_private_text(project_root, table_name, frame)

    formal_names = set(BASE_EVALUATION_FILES)
    existing = sorted(name for name in formal_names if (output_root / name).exists())
    existing_profiles = sorted((output_root / "profiles").glob("profile_*.png")) if (output_root / "profiles").exists() else []
    if existing or existing_profiles:
        raise E12AuditError("E12 formal evaluation outputs are immutable once created")

    staging = output_root / f".evaluation-staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=False, exist_ok=False)
    promoted: list[Path] = []
    original_manifest = manifest_path.read_bytes()
    try:
        plot_rows: list[dict[str, object]] = []
        for selection_row_data in normalized["profile_selection"].itertuples(index=False):
            selection = ProfileSelection(
                status=str(selection_row_data.selection_status),
                profile_hash=str(selection_row_data.profile_hash),
                shallow_position=0 if str(selection_row_data.selection_status) == "ok" else None,
                middle_position=1 if str(selection_row_data.selection_status) == "ok" else None,
                deep_position=2 if str(selection_row_data.selection_status) == "ok" else None,
                common_mask=np.ones(1, dtype=bool),
            )
            final_plot = output_root / "profiles" / f"profile_{selection_row_data.formal_split}.png"
            plot_rows.append(
                write_profile_plot(
                    project_root=project_root,
                    output_root=staging,
                    display_path=final_plot,
                    formal_split=str(selection_row_data.formal_split),
                    selection=selection,
                    profile_sources=normalized["profile_sources"],
                )
            )
        normalized["profile_plot_manifest"] = pd.DataFrame(
            plot_rows,
            columns=TABLE_SCHEMAS["profile_plot_manifest"],
        )
        validate_table_schema("profile_plot_manifest", normalized["profile_plot_manifest"])
        for table_name, filename in OUTPUT_FILENAMES.items():
            _atomic_csv(staging / filename, normalized[table_name])
        _atomic_text(
            staging / "e12_decision_report.md",
            decision_report(
                tables=normalized,
                decisions=decisions,
                reference_comparison_rows=reference_comparison_rows,
                reference_max_abs_metric_difference=reference_max_abs_metric_difference,
            ),
        )
        for filename in sorted(formal_names):
            final_path = output_root / filename
            (staging / filename).replace(final_path)
            promoted.append(final_path)
        if (staging / "profiles").is_dir():
            (output_root / "profiles").mkdir(parents=True, exist_ok=True)
            for staged_profile in sorted((staging / "profiles").glob("profile_*.png")):
                final_path = output_root / "profiles" / staged_profile.name
                staged_profile.replace(final_path)
                promoted.append(final_path)

        generated: dict[str, Path] = {
            filename: output_root / filename for filename in formal_names
        }
        for profile_path in sorted((output_root / "profiles").glob("profile_*.png")) if (output_root / "profiles").exists() else []:
            generated[profile_path.relative_to(output_root).as_posix()] = profile_path
        output_records = {name: _output_record(project_root, path) for name, path in generated.items()}
        output_records[manifest_path.name] = {
            "display_path": project_relative(project_root, manifest_path),
            "sha256": "excluded_self_reference",
        }
        manifest.update(
            {
                "status": "evaluation_complete",
                "formal_test_metrics_written": True,
                "evaluation_input_fingerprint": str(input_fingerprint),
                "input_snapshot_after_evaluation": dict(input_snapshot_after_evaluation),
                "reference_comparison": {
                    "rows": int(reference_comparison_rows),
                    "max_abs_metric_difference": float(reference_max_abs_metric_difference),
                },
                "evaluation_contract": {
                    "model_order": list(E12_MODEL_ORDER),
                    "trained_variant_order": list(E12_TRAINED_VARIANT_ORDER),
                    "formal_split_order": list(E12_FORMAL_SPLIT_ORDER),
                    "prediction_cache_written": False,
                    "component_diagnostics": "raw_before_postprocessing",
                    "profile_sources": "selected_profiles_only_postprocessed_ag",
                    "vertical_pair_metrics": "raw_log_deep_minus_shallow",
                },
                "registered_decisions": dict(decisions),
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


AuthorityValidator = Callable[[Any], Mapping[str, object]]


def _validate_training_boundary(output_root: Path) -> dict[str, object]:
    manifest_path = output_root / "e12_run_manifest.json"
    registry_path = output_root / "training/e12_run_registry.csv"
    if not manifest_path.is_file() or not registry_path.is_file():
        raise E12AuditError("E12 evaluation requires the training manifest and registry")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "training_complete_evaluation_pending":
        raise E12AuditError("E12 evaluation requires training_complete_evaluation_pending status")
    registry = pd.read_csv(registry_path, dtype=str).fillna("")
    if len(registry) != 30 or set(registry["status"]) != {"success"}:
        raise E12AuditError("E12 evaluation requires all 30 training jobs to be successful")
    return manifest


def _expected_checkpoint_path(model_root: Path, formal_split: str, variant: str) -> tuple[Path, Path]:
    root = model_root / formal_split / variant
    return root / "model_state.pt", root / "normalization.json"


def assemble_e12_evaluation_tables(
    *,
    project_root: Path,
    config: Any,
    authority: Mapping[str, object],
    output_root: Path,
    model_root: Path,
    device: str = "auto",
) -> tuple[dict[str, pd.DataFrame], dict[str, object], int, float]:
    from spva_ag.experiments.e12_surface_protection_depth import build_e12_jobs

    jobs = build_e12_jobs(config, authority, device=device)
    view = load_model_view(project_root / str(authority["model_view_dir"]))
    split_positions = split_positions_from_reference(
        view=view,
        split_config_paths=authority["v2_split_config_paths"],
        project_root=project_root,
        splits_table=project_root / str(authority["splits_table"]),
    )
    reference_tables = load_reference_metric_tables(project_root, config.e01_manifest)
    table_rows: dict[str, list[pd.DataFrame]] = {
        "split_metrics": [],
        "wavelengths": [],
        "keybands": [],
        "slopes": [],
        "depth_metrics": [],
        "depth_keybands": [],
        "component_diagnostics": [],
    }
    treatment_rows: list[dict[str, object]] = []
    vertical_rows: list[dict[str, object]] = []
    complexity_rows: list[dict[str, object]] = []
    profile_selection_rows: list[dict[str, object]] = []
    profile_source_records: list[dict[str, object]] = []

    jobs_by_key = {(job.formal_split, job.variant_id): job for job in jobs}
    for formal_split in E12_FORMAL_SPLIT_ORDER:
        positions = split_positions[formal_split]
        split_checkpoints: dict[str, E12Checkpoint] = {
            REFERENCE_MODEL_ID: load_reference_e12_checkpoint(
                project_root=project_root,
                e01_manifest=config.e01_manifest,
                formal_split=formal_split,
                view=view,
                train_positions=positions["train"],
                device=device,
            )
        }
        for variant in E12_TRAINED_VARIANT_ORDER:
            job = jobs_by_key[(formal_split, variant)]
            checkpoint_path, normalization_path = _expected_checkpoint_path(model_root, formal_split, variant)
            split_checkpoints[variant] = load_e12_checkpoint(
                checkpoint_path,
                normalization_path,
                expected_variant=variant,
                expected_split=formal_split,
                expected_config_sha256=job.config_hash,
                device=device,
            )
        for model_id in E12_MODEL_ORDER:
            checkpoint = split_checkpoints[model_id]
            evaluated = evaluate_e12_checkpoint(checkpoint, view, positions)
            for table_name in table_rows:
                table_rows[table_name].append(evaluated[table_name])
            vertical_rows.extend(
                vertical_pair_metric_rows(
                    checkpoint=checkpoint,
                    view=view,
                    formal_split=formal_split,
                    test_positions=positions["test"],
                )
            )
            complexity_rows.append(complexity_row(checkpoint))
        treatment_rows.extend(
            treatment_compliance_rows(
                view=view,
                formal_split=formal_split,
                split_positions=positions,
            )
        )
        test_positions = np.asarray(positions["test"], dtype=np.int64)
        test_samples = view.samples.iloc[test_positions].reset_index(drop=True)
        selection = select_representative_profile(
            stable_profile_keys_v1(test_samples),
            pd.to_numeric(test_samples.get("depth_m"), errors="coerce").to_numpy(float),
            np.asarray(view.observed_mask[test_positions], dtype=bool),
        )
        profile_selection_rows.append(
            profile_selection_row(
                formal_split=formal_split,
                selection=selection,
                samples=test_samples,
            )
        )
        profile_source_records.extend(
            profile_source_rows(
                checkpoints=split_checkpoints,
                view=view,
                formal_split=formal_split,
                test_positions=test_positions,
                selection=selection,
            )
        )

    tables: dict[str, pd.DataFrame] = {
        table_name: pd.concat(frames, ignore_index=True).loc[:, list(TABLE_SCHEMAS[table_name])]
        for table_name, frames in table_rows.items()
    }
    tables["treatment_compliance"] = pd.DataFrame(
        treatment_rows,
        columns=TABLE_SCHEMAS["treatment_compliance"],
    )
    tables["vertical_pair_metrics"] = pd.DataFrame(
        vertical_rows,
        columns=TABLE_SCHEMAS["vertical_pair_metrics"],
    )
    tables["complexity"] = pd.DataFrame(complexity_rows, columns=TABLE_SCHEMAS["complexity"])
    tables["profile_selection"] = pd.DataFrame(
        profile_selection_rows,
        columns=TABLE_SCHEMAS["profile_selection"],
    )
    tables["profile_sources"] = pd.DataFrame(
        profile_source_records,
        columns=TABLE_SCHEMAS["profile_sources"],
    )
    reference_rows, reference_max_abs = compare_e12_reference_rows(reference_tables, tables)
    deltas = build_e12_deltas(tables)
    decisions = classify_e12_decisions(deltas, tables["component_diagnostics"])
    tables["surface_protection_deltas"] = deltas
    tables["profile_plot_manifest"] = pd.DataFrame(
        columns=TABLE_SCHEMAS["profile_plot_manifest"],
    )
    return tables, decisions, reference_rows, reference_max_abs


def _sanitize_message(project_root: Path, error: BaseException) -> str:
    text = str(error).replace(str(project_root), "<project_root>")
    text = text.replace(project_root.as_posix(), "<project_root>")
    return text[:2000]


def _write_e12_evaluation_blocker(config: Any, error: BaseException) -> Path:
    root = Path(config.project_root).resolve()
    blocker_root = root / Path(config.output_root).parent / "blockers"
    blocker_root.mkdir(parents=True, exist_ok=True)
    path = blocker_root / f"evaluation_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    _atomic_text(
        path,
        json.dumps(
            {
                "experiment_id": E12_EXPERIMENT_ID,
                "status": "evaluation_failed",
                "error_type": type(error).__name__,
                "message": _sanitize_message(root, error),
                "created_at_utc": datetime.now(UTC).isoformat(),
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
        )
        + "\n",
    )
    return path


def _run_e12_evaluation_impl(
    *,
    config: Any,
    device: str = "auto",
    authority_validator: AuthorityValidator,
) -> E12AuditResult:
    from spva_ag.experiments.e12_surface_protection_depth import (
        build_e12_jobs,
        validate_completed_e12_training_package,
    )

    root = Path(config.project_root).resolve()
    output_root = (root / config.output_root).resolve()
    model_root = (root / config.model_root).resolve()
    training_manifest = _validate_training_boundary(output_root)
    before = authority_validator(config)
    recorded_before = training_manifest.get("input_snapshot_before", {})
    recorded_after = training_manifest.get("input_snapshot_after", {})
    if (
        not isinstance(recorded_before, Mapping)
        or not isinstance(recorded_after, Mapping)
        or recorded_before.get("fingerprint") != before.get("fingerprint")
        or recorded_after.get("fingerprint") != before.get("fingerprint")
    ):
        raise E12AuditError("E12 evaluation requires unchanged training-time immutable input snapshots")
    jobs = build_e12_jobs(config, before, device=device)
    validate_completed_e12_training_package(output_root, model_root, jobs)
    tables, decisions, reference_rows, reference_max_abs = assemble_e12_evaluation_tables(
        project_root=root,
        config=config,
        authority=before,
        output_root=output_root,
        model_root=model_root,
        device=device,
    )
    after = authority_validator(config)
    if after.get("fingerprint") != before.get("fingerprint"):
        raise E12AuditError("Immutable E00/E01 inputs changed during E12 evaluation")
    generated = write_e12_audit_package(
        project_root=root,
        output_root=output_root,
        tables=tables,
        decisions=decisions,
        input_fingerprint=str(before["fingerprint"]),
        input_snapshot_after_evaluation=after,
        reference_comparison_rows=reference_rows,
        reference_max_abs_metric_difference=reference_max_abs,
    )
    return E12AuditResult(
        status="evaluation_complete",
        generated=generated,
        manifest_path=output_root / "e12_run_manifest.json",
        report_path=output_root / "e12_decision_report.md",
        reference_comparison_rows=reference_rows,
        reference_max_abs_metric_difference=reference_max_abs,
    )


def run_e12_evaluation(
    *,
    config: Any,
    device: str = "auto",
    authority_validator: AuthorityValidator | None = None,
) -> E12AuditResult:
    from spva_ag.experiments.e12_surface_protection_depth import validate_e12_prerequisites

    validator = authority_validator or validate_e12_prerequisites
    try:
        return _run_e12_evaluation_impl(
            config=config,
            device=device,
            authority_validator=validator,
        )
    except Exception as exc:
        try:
            _write_e12_evaluation_blocker(config, exc)
        except Exception:
            pass
        raise


def validate_table_schema(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    expected = TABLE_SCHEMAS[name]
    if tuple(frame.columns) != expected:
        raise E12AuditError(f"E12 {name} schema mismatch")
    return frame


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "BASE_EVALUATION_FILES",
    "E12AuditError",
    "E12AuditResult",
    "E12_MODEL_ORDER",
    "MECHANISM_DEPTH_BINS",
    "OUTPUT_FILENAMES",
    "PAIR_SEPARATION_BINS",
    "ProfileSelection",
    "PairSelection",
    "QUANTILE_COLUMNS",
    "REFERENCE_MODEL_ID",
    "TABLE_SCHEMAS",
    "assemble_e12_evaluation_tables",
    "build_e12_deltas",
    "classify_e12_decisions",
    "compare_e12_reference_rows",
    "component_summary",
    "component_rows",
    "complexity_row",
    "decision_report",
    "evaluate_e12_checkpoint",
    "favorable_delta",
    "linear_quantiles",
    "load_e12_checkpoint",
    "load_reference_e12_checkpoint",
    "mechanism_depth_labels",
    "postprocess_prediction_log",
    "predict_e12_checkpoint",
    "profile_selection_row",
    "profile_source_rows",
    "replay_e12_checkpoint_log",
    "run_e12_evaluation",
    "select_representative_profile",
    "select_vertical_pairs",
    "summarize_split_contrast",
    "treatment_compliance_rows",
    "validate_table_schema",
    "vertical_pair_metric_rows",
    "write_e12_audit_package",
    "write_profile_plot",
]
