from __future__ import annotations

import json
import operator
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

from spva_ag.evaluation.metric_audit import (
    independent_masked_metrics,
    independent_slope_metrics,
    window_slopes,
)
from spva_ag.models.spva_ag_v1 import (
    SPVA_AG_V1_PREDICTION_LOG_CLIP,
    SPVAAgV1,
    SPVAAgV1Config,
)
from spva_ag.training.dataset import SPVAAgModelView
from spva_ag.training.feature_ablation import (
    TRAINING_CONSTANT_BEFORE_FIT,
    neutralize_dynamic_features,
    resolve_disabled_dynamic_fill_values,
    validate_disabled_dynamic_features,
)
from spva_ag.training.transforms import TrainFoldStandardizer, inverse_log_predictions

_KEYBAND_WAVELENGTHS: tuple[int, ...] = (275, 350, 380, 443)
_SLOPE_WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("S275-295", 275, 295),
    ("S380-443", 380, 443),
)
_DEFAULT_BATCH_SIZE = 1024
_DEFAULT_SLOPE_MIN_OBSERVED = 6
_ABLATION_METADATA_KEYS: tuple[str, ...] = (
    "ablation_policy",
    "disabled_dynamic_features",
    "disabled_dynamic_fill_values",
)


@dataclass(frozen=True)
class FrozenCheckpoint:
    model: SPVAAgV1
    dynamic_standardizer: TrainFoldStandardizer
    static_standardizer: TrainFoldStandardizer
    dynamic_features: list[str]
    static_features: list[str]
    wavelengths: np.ndarray
    device: torch.device
    batch_size: int
    enforce_monotonic_log_spectrum: bool
    prediction_log_clip_min: float
    prediction_log_clip_max: float
    split_column: str
    ablation_policy: str | None
    disabled_dynamic_features: tuple[str, ...]
    disabled_dynamic_fill_values: dict[str, float]


@dataclass(frozen=True)
class FrozenCheckpointMetadata:
    split_column: str


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _validated_batch_size(batch_size: Any) -> int:
    if isinstance(batch_size, (bool, np.bool_)):
        raise ValueError("batch_size must be a positive integer")
    try:
        value = operator.index(batch_size)
    except TypeError as exc:
        raise ValueError("batch_size must be a positive integer") from exc
    if value <= 0:
        raise ValueError("batch_size must be a positive integer")
    return int(value)


def _validated_positions(positions: Any, *, n_samples: int, label: str) -> np.ndarray:
    raw = np.asarray(positions)
    if raw.ndim != 1 or isinstance(raw.dtype, np.dtype) and np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{label} must be a 1-D integer array")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{label} must be a 1-D integer array")
    out = raw.astype(np.int64, copy=False)
    if out.size == 0:
        return out
    if bool((out < 0).any()):
        raise ValueError(f"{label} must be nonnegative")
    if bool((out >= int(n_samples)).any()):
        raise ValueError(f"{label} must be less than {int(n_samples)}")
    return out


def _saved_batch_size(config_payload: Mapping[str, Any]) -> int:
    try:
        return _validated_batch_size(config_payload.get("batch_size"))
    except ValueError:
        return _DEFAULT_BATCH_SIZE


def _canonical_ablation_metadata(
    payload: Mapping[str, Any],
    *,
    dynamic_features: list[str],
) -> tuple[bool, str | None, tuple[str, ...], dict[str, float]]:
    declared = any(key in payload for key in _ABLATION_METADATA_KEYS)
    if not declared:
        return False, None, (), {}
    ablation_policy_raw = payload.get("ablation_policy")
    ablation_policy = None if ablation_policy_raw is None else str(ablation_policy_raw).strip() or None
    if ablation_policy not in {None, TRAINING_CONSTANT_BEFORE_FIT}:
        raise ValueError(f"Frozen checkpoint has unknown feature ablation policy: {ablation_policy}")
    disabled_dynamic_features = validate_disabled_dynamic_features(
        dynamic_features,
        payload.get("disabled_dynamic_features", []),
    )
    disabled_dynamic_fill_values = resolve_disabled_dynamic_fill_values(
        dynamic_features,
        disabled_dynamic_features,
        payload.get("disabled_dynamic_fill_values", {}),
    )
    return declared, ablation_policy, disabled_dynamic_features, disabled_dynamic_fill_values


def _resolved_ablation_metadata(
    config_payload: Mapping[str, Any],
    normalization_payload: Mapping[str, Any],
    *,
    dynamic_features: list[str],
) -> tuple[str | None, tuple[str, ...], dict[str, float]]:
    config_declared, config_policy, config_disabled, config_fill_values = _canonical_ablation_metadata(
        config_payload,
        dynamic_features=dynamic_features,
    )
    normalization_declared, normalization_policy, normalization_disabled, normalization_fill_values = (
        _canonical_ablation_metadata(
            normalization_payload,
            dynamic_features=dynamic_features,
        )
    )
    config_empty = config_policy is None and not config_disabled and not config_fill_values
    normalization_empty = (
        normalization_policy is None
        and not normalization_disabled
        and not normalization_fill_values
    )
    if config_empty and normalization_empty:
        return None, (), {}
    if config_declared != normalization_declared:
        raise ValueError(
            "Frozen checkpoint ablation metadata must be present in both checkpoint config and normalization"
        )
    if config_policy != normalization_policy:
        raise ValueError("Frozen checkpoint ablation metadata mismatch: ablation_policy")
    if config_disabled != normalization_disabled:
        raise ValueError("Frozen checkpoint ablation metadata mismatch: disabled_dynamic_features")
    if config_fill_values != normalization_fill_values:
        raise ValueError("Frozen checkpoint ablation metadata mismatch: disabled_dynamic_fill_values")
    return config_policy, config_disabled, config_fill_values


def _standardizer_from_payload(payload: Mapping[str, Any]) -> TrainFoldStandardizer:
    return TrainFoldStandardizer(
        medians=np.asarray(payload["median"], dtype=float),
        means=np.asarray(payload["mean"], dtype=float),
        scales=np.asarray(payload["scale"], dtype=float),
    )


def _normalize_model_config(
    payload: Mapping[str, Any],
    *,
    n_wavelengths: int,
) -> SPVAAgV1Config:
    config_payload = dict(payload)
    for key in ("dynamic_hidden", "static_hidden", "residual_hidden"):
        value = config_payload.get(key)
        if isinstance(value, list):
            config_payload[key] = tuple(int(item) for item in value)
    config_payload.setdefault("n_wavelengths", int(n_wavelengths))
    return SPVAAgV1Config(**config_payload)


def _require_exact_feature_order(expected: list[str], actual: list[str], label: str) -> None:
    if expected != actual:
        raise ValueError(f"Frozen checkpoint requires exact saved {label} feature order")


def _validate_view_features(checkpoint: FrozenCheckpoint, view: SPVAAgModelView) -> None:
    _require_exact_feature_order(checkpoint.dynamic_features, list(view.dynamic_features), "dynamic")
    _require_exact_feature_order(checkpoint.static_features, list(view.static_features), "static")
    if tuple(int(value) for value in np.asarray(view.wavelengths).tolist()) != tuple(
        int(value) for value in checkpoint.wavelengths.tolist()
    ):
        raise ValueError("Frozen checkpoint requires exact saved wavelength order")


def _postprocess_prediction_log(checkpoint: FrozenCheckpoint, raw_prediction_log: np.ndarray) -> np.ndarray:
    out = np.asarray(raw_prediction_log, dtype=np.float32)
    if out.size and checkpoint.enforce_monotonic_log_spectrum:
        out = np.minimum.accumulate(out, axis=1)
    if out.size:
        out = np.clip(out, checkpoint.prediction_log_clip_min, checkpoint.prediction_log_clip_max)
    return out.astype(np.float32, copy=False)


def _depth_bin_label(depth_m: float) -> str:
    if not np.isfinite(depth_m):
        return "unknown"
    if float(depth_m) <= 20.0:
        return "0-20"
    if float(depth_m) <= 200.0:
        return "20-200"
    return "200+"


def _target_variance(values: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
    if not bool(valid.any()):
        return float("nan")
    return float(np.var(np.asarray(values, dtype=float)[valid]))


def _train_mean_spectrum(view: SPVAAgModelView, train_positions: np.ndarray) -> np.ndarray:
    masked = np.where(view.observed_mask[train_positions], view.values[train_positions], np.nan)
    valid = np.isfinite(masked)
    counts = np.sum(valid, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        baseline = np.nanmean(masked, axis=0)
    baseline[counts == 0] = np.nan
    return baseline


def _train_slope_means(view: SPVAAgModelView, train_positions: np.ndarray) -> dict[str, float]:
    means: dict[str, float] = {}
    for label, start_nm, end_nm in _SLOPE_WINDOWS:
        slopes = window_slopes(
            view.values[train_positions],
            view.observed_mask[train_positions],
            view.wavelengths,
            start_nm,
            end_nm,
            min_observed=_DEFAULT_SLOPE_MIN_OBSERVED,
        )
        finite_slopes = slopes[np.isfinite(slopes)]
        means[label] = float(finite_slopes.mean()) if finite_slopes.size else float("nan")
    return means


def load_frozen_checkpoint(
    checkpoint_path: str | Path,
    normalization_path: str | Path,
    device: str | torch.device,
) -> FrozenCheckpoint:
    checkpoint_file = Path(checkpoint_path)
    normalization_file = Path(normalization_path)
    payload = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    normalization = _load_json(normalization_file)

    checkpoint_dynamic_features = list(payload.get("dynamic_features", []))
    checkpoint_static_features = list(payload.get("static_features", []))
    normalization_dynamic_features = list(normalization.get("dynamic_features", []))
    normalization_static_features = list(normalization.get("static_features", []))
    _require_exact_feature_order(checkpoint_dynamic_features, normalization_dynamic_features, "dynamic")
    _require_exact_feature_order(checkpoint_static_features, normalization_static_features, "static")

    wavelengths = np.asarray(payload.get("wavelengths", []), dtype=np.int16)
    if wavelengths.ndim != 1 or wavelengths.size == 0:
        raise ValueError("Frozen checkpoint is missing saved wavelengths")

    config = _normalize_model_config(payload.get("model_config", {}), n_wavelengths=int(wavelengths.size))
    model = SPVAAgV1(config)
    model.load_state_dict(payload["model_state_dict"])
    resolved_device = torch.device(device)
    model = model.to(resolved_device)
    model.eval()

    config_payload = dict(payload.get("config", {}))
    split_column = str(config_payload.get("split_column", payload.get("split_column", ""))).strip()
    if not split_column:
        raise ValueError("Frozen checkpoint is missing saved split_column")
    ablation_policy, disabled_dynamic_features, disabled_dynamic_fill_values = _resolved_ablation_metadata(
        config_payload,
        normalization,
        dynamic_features=checkpoint_dynamic_features,
    )
    return FrozenCheckpoint(
        model=model,
        dynamic_standardizer=_standardizer_from_payload(normalization["dynamic"]),
        static_standardizer=_standardizer_from_payload(normalization["static"]),
        dynamic_features=checkpoint_dynamic_features,
        static_features=checkpoint_static_features,
        wavelengths=wavelengths,
        device=resolved_device,
        batch_size=_saved_batch_size(config_payload),
        enforce_monotonic_log_spectrum=bool(config_payload.get("enforce_monotonic_log_spectrum", True)),
        prediction_log_clip_min=float(
            config_payload.get("prediction_log_clip_min", SPVA_AG_V1_PREDICTION_LOG_CLIP[0])
        ),
        prediction_log_clip_max=float(
            config_payload.get("prediction_log_clip_max", SPVA_AG_V1_PREDICTION_LOG_CLIP[1])
        ),
        split_column=split_column,
        ablation_policy=ablation_policy,
        disabled_dynamic_features=disabled_dynamic_features,
        disabled_dynamic_fill_values=disabled_dynamic_fill_values,
    )


def load_frozen_checkpoint_metadata(checkpoint_path: str | Path) -> FrozenCheckpointMetadata:
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    config_payload = payload.get("config", {})
    if not isinstance(config_payload, Mapping):
        config_payload = {}
    split_column = str(config_payload.get("split_column", payload.get("split_column", ""))).strip()
    if not split_column:
        raise ValueError("Frozen checkpoint is missing saved split_column")
    return FrozenCheckpointMetadata(split_column=split_column)


def replay_frozen_checkpoint_raw_log(
    checkpoint: FrozenCheckpoint,
    view: SPVAAgModelView,
    positions: Any,
    batch_size: int = _DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """Replay batched model forward outputs before registered postprocessing."""
    _validate_view_features(checkpoint, view)
    validated_batch_size = _validated_batch_size(batch_size)
    split_positions = _validated_positions(positions, n_samples=len(view.samples), label="positions")
    if split_positions.size == 0:
        return np.empty((0, len(checkpoint.wavelengths)), dtype=np.float32)

    transformed_view = (
        neutralize_dynamic_features(view, checkpoint.disabled_dynamic_fill_values)
        if checkpoint.ablation_policy == TRAINING_CONSTANT_BEFORE_FIT and checkpoint.disabled_dynamic_fill_values
        else view
    )
    dynamic = checkpoint.dynamic_standardizer.transform(transformed_view.dynamic[split_positions])
    static = checkpoint.static_standardizer.transform(view.static[split_positions])
    raw_prediction_log = np.empty((len(split_positions), len(checkpoint.wavelengths)), dtype=np.float32)

    checkpoint.model.eval()
    with torch.no_grad():
        for start in range(0, len(split_positions), validated_batch_size):
            stop = start + validated_batch_size
            batch_dynamic = torch.from_numpy(dynamic[start:stop]).to(checkpoint.device)
            batch_static = torch.from_numpy(static[start:stop]).to(checkpoint.device)
            raw_batch = checkpoint.model(batch_dynamic, batch_static).detach().cpu().numpy()
            raw_prediction_log[start:stop] = raw_batch
    return raw_prediction_log


def predict_frozen_checkpoint(
    checkpoint: FrozenCheckpoint,
    view: SPVAAgModelView,
    positions: Any,
    batch_size: int = _DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    raw_prediction_log = replay_frozen_checkpoint_raw_log(
        checkpoint,
        view,
        positions,
        batch_size=batch_size,
    )
    prediction_log = _postprocess_prediction_log(checkpoint, raw_prediction_log)
    return inverse_log_predictions(prediction_log)


def evaluate_frozen_checkpoint(
    checkpoint: FrozenCheckpoint,
    view: SPVAAgModelView,
    split_positions: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    _validate_view_features(checkpoint, view)
    batch_size = _validated_batch_size(checkpoint.batch_size)
    n_samples = len(view.samples)
    validated_splits = {
        split_name: _validated_positions(positions_like, n_samples=n_samples, label=f"{split_name} positions")
        for split_name, positions_like in split_positions.items()
    }
    train_positions = validated_splits["train"]
    train_mean = _train_mean_spectrum(view, train_positions)
    train_slope_means = _train_slope_means(view, train_positions)

    split_rows: list[dict[str, Any]] = []
    wavelength_rows: list[dict[str, Any]] = []
    keyband_rows: list[dict[str, Any]] = []
    slope_rows: list[dict[str, Any]] = []
    depth_rows: list[dict[str, Any]] = []
    keyband_set = set(_KEYBAND_WAVELENGTHS)

    for split_name, positions in validated_splits.items():
        if positions.size == 0:
            continue
        prediction = predict_frozen_checkpoint(checkpoint, view, positions, batch_size=batch_size)
        true = np.asarray(view.values[positions], dtype=np.float32)
        mask = np.asarray(view.observed_mask[positions], dtype=bool)
        metrics = independent_masked_metrics(true, prediction, mask, baseline=train_mean)
        split_rows.append({"split": split_name, "n_samples": int(len(positions)), **metrics})

        for wavelength_index, wavelength_nm in enumerate(view.wavelengths):
            wavelength_metrics = independent_masked_metrics(
                true[:, wavelength_index : wavelength_index + 1],
                prediction[:, wavelength_index : wavelength_index + 1],
                mask[:, wavelength_index : wavelength_index + 1],
                baseline=train_mean[wavelength_index : wavelength_index + 1],
            )
            row = {
                "split": split_name,
                "n_samples": int(len(positions)),
                "wavelength_nm": int(wavelength_nm),
                **wavelength_metrics,
            }
            wavelength_rows.append(row)
            if int(wavelength_nm) in keyband_set:
                keyband_rows.append(dict(row))

        for slope_name, start_nm, end_nm in _SLOPE_WINDOWS:
            slope_metrics = independent_slope_metrics(
                true,
                prediction,
                mask,
                view.wavelengths,
                start_nm,
                end_nm,
                baseline=np.asarray([train_slope_means.get(slope_name, np.nan)], dtype=float),
                min_observed=_DEFAULT_SLOPE_MIN_OBSERVED,
            )
            slope_rows.append(
                {
                    "split": split_name,
                    "n_samples": int(len(positions)),
                    "slope_window": slope_name,
                    "start_nm": start_nm,
                    "end_nm": end_nm,
                    **slope_metrics,
                }
            )

        depths_m = pd.to_numeric(view.samples.iloc[positions]["depth_m"], errors="coerce").to_numpy(dtype=float)
        depth_labels = np.asarray([_depth_bin_label(depth) for depth in depths_m], dtype=object)
        for depth_label in ("0-20", "20-200", "200+", "unknown"):
            selected = depth_labels == depth_label
            if not bool(selected.any()):
                continue
            depth_metrics = independent_masked_metrics(
                true[selected],
                prediction[selected],
                mask[selected],
                baseline=train_mean,
            )
            depth_rows.append(
                {
                    "split": split_name,
                    "depth_bin_m": depth_label,
                    "n_samples": int(selected.sum()),
                    "target_variance": _target_variance(true[selected], mask[selected]),
                    **depth_metrics,
                }
            )

    return {
        "split_metrics": pd.DataFrame(split_rows),
        "wavelength_metrics": pd.DataFrame(wavelength_rows),
        "keyband_metrics": pd.DataFrame(keyband_rows),
        "slope_metrics": pd.DataFrame(slope_rows),
        "depth_bin_metrics": pd.DataFrame(depth_rows),
    }


__all__ = [
    "FrozenCheckpoint",
    "FrozenCheckpointMetadata",
    "evaluate_frozen_checkpoint",
    "load_frozen_checkpoint",
    "load_frozen_checkpoint_metadata",
    "predict_frozen_checkpoint",
    "replay_frozen_checkpoint_raw_log",
]
