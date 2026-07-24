"""E11 training-package gates and checkpoint replay.

This module is intentionally independent from metric/report generation: it
only verifies frozen Task 2/3 artifacts and replays saved baseline checkpoints
from serving predictors.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

from spva_ag.experiments.e11_contract import (
    B3_CANDIDATE_RANKS,
    B3_MAX_RANK,
    B3_MIN_OBSERVED_WAVELENGTHS,
    B3_SVD_SEED,
    E11_BASELINE_ORDER,
    E11_FORMAL_SPLIT_ORDER,
    E11_LOG_CLIP,
    E11_N_DYNAMIC,
    E11_N_STATIC,
    E11_SEED,
    E11_VALIDATION_FRACTION,
    validate_e11_contract_payload,
)
from spva_ag.experiments.e11_domain_baselines import (
    E11ExperimentConfig,
    E11Job,
    build_e11_jobs,
    sha256_file,
    validate_completed_e11_training_package,
)
from spva_ag.experiments.local_run_safety import (
    LocalRunSafetyError,
    validate_e11_plain_tree,
)
from spva_ag.models.spectral_baseline import (
    LatentSpectralRegressor,
    LatentSpectralRegressorConfig,
)
from spva_ag.models.spva_ag_v1 import DEFAULT_DYNAMIC_FEATURES, DEFAULT_STATIC_FEATURES
from spva_ag.training.dataset import SPVAAgModelView
from spva_ag.training.transforms import TrainFoldStandardizer, inverse_log_predictions

if TYPE_CHECKING:
    from spva_ag.experiments.e11_spectral_targets import MissingAwarePCABasis


REFERENCE_MODEL_ID = "full_spva_v1"
E11_MODEL_ORDER: tuple[str, ...] = (REFERENCE_MODEL_ID, *E11_BASELINE_ORDER)
EVALUATION_SPLITS: tuple[str, ...] = ("train", "validation", "test")
_B3_BASELINE_ID = "missing_aware_pca_basis"
_B3_PARAMETER_NAMES = tuple(f"pca_score_{index}" for index in range(1, B3_MAX_RANK + 1))
_E11_WAVELENGTH_COUNT = 226


class E11AuditError(ValueError):
    """Raised when the independent E11 evaluation contract fails closed."""


@dataclass(frozen=True)
class E11ModelRecord:
    model_id: str
    aliases: tuple[str, ...]
    retrained: bool
    product_eligible: bool
    evidence_role: str
    macro_weight: int = 1


E11_MODEL_REGISTRY: dict[str, E11ModelRecord] = {
    REFERENCE_MODEL_ID: E11ModelRecord(
        model_id=REFERENCE_MODEL_ID,
        aliases=("SPVA-Ag_v1.0",),
        retrained=False,
        product_eligible=True,
        evidence_role="frozen_reference",
    ),
    "scaled_train_fold_shape": E11ModelRecord(
        model_id="scaled_train_fold_shape",
        aliases=("B1_scaled_train_fold_shape",),
        retrained=True,
        product_eligible=False,
        evidence_role="domain_spectral_baseline",
    ),
    "two_slope_piecewise_exponential": E11ModelRecord(
        model_id="two_slope_piecewise_exponential",
        aliases=("B2_two_slope_piecewise_exponential",),
        retrained=True,
        product_eligible=False,
        evidence_role="domain_spectral_baseline",
    ),
    "missing_aware_pca_basis": E11ModelRecord(
        model_id="missing_aware_pca_basis",
        aliases=("B3_missing_aware_pca_basis",),
        retrained=True,
        product_eligible=False,
        evidence_role="domain_spectral_baseline",
    ),
}


@dataclass(frozen=True)
class E11BaselineCheckpoint:
    baseline_id: str
    split_column: str
    seed: int
    model: LatentSpectralRegressor
    dynamic_standardizer: TrainFoldStandardizer
    static_standardizer: TrainFoldStandardizer
    dynamic_features: list[str]
    static_features: list[str]
    parameter_names: tuple[str, ...]
    target_means: np.ndarray
    target_scales: np.ndarray
    target_payload: Mapping[str, Any]
    selected_rank: int | None
    wavelengths: np.ndarray
    batch_size: int
    device: torch.device
    checkpoint_path: Path | None
    normalization_path: Path | None
    target_payload_path: Path | None
    rank_selection_path: Path | None
    model_bytes: int
    validation_fraction: float
    rank_selection: Mapping[str, Any] | None = None


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _canonical_json(value: Any) -> Any:
    return json.loads(json.dumps(_jsonable(value), sort_keys=True, ensure_ascii=True))


def load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise E11AuditError(f"Required {label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise E11AuditError(f"Required {label} must contain a JSON object")
    return payload


def project_relative(project_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as exc:
        raise E11AuditError("E11 evaluation paths must remain inside the project root") from exc


def resolve_record_path(project_root: Path, record: Mapping[str, object]) -> Path:
    raw = record.get("display_path", record.get("path"))
    if not isinstance(raw, str) or not raw.strip():
        raise E11AuditError("E11 reference record is missing a display path")
    path = Path(raw)
    if path.is_absolute():
        raise E11AuditError("Absolute E11 reference paths are forbidden")
    resolved = (project_root / path).resolve()
    project_relative(project_root, resolved)
    if not resolved.is_file():
        raise E11AuditError(f"Required E11 reference file is missing: {path.as_posix()}")
    expected_hash = str(record.get("sha256", ""))
    if expected_hash and expected_hash != "excluded_self_reference":
        if sha256_file(resolved) != expected_hash:
            raise E11AuditError("E11 reference file SHA-256 mismatch")
    return resolved


def _device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _standardizer_from_payload(payload: Mapping[str, object], group: str) -> TrainFoldStandardizer:
    group_payload = payload.get(group)
    if not isinstance(group_payload, Mapping):
        raise E11AuditError(f"E11 normalization is missing {group} statistics")
    try:
        median_key = "medians" if "medians" in group_payload else "median"
        mean_key = "means" if "means" in group_payload else "mean"
        scale_key = "scales" if "scales" in group_payload else "scale"
        medians = np.asarray(group_payload[median_key], dtype=float)
        means = np.asarray(group_payload[mean_key], dtype=float)
        scales = np.asarray(group_payload[scale_key], dtype=float)
    except KeyError as exc:
        raise E11AuditError(f"E11 normalization is missing {group}.{exc.args[0]}") from exc
    if medians.ndim != 1 or means.shape != medians.shape or scales.shape != medians.shape:
        raise E11AuditError(f"E11 normalization has invalid {group} statistic shapes")
    if (
        not np.isfinite(medians).all()
        or not np.isfinite(means).all()
        or not np.isfinite(scales).all()
        or np.any(scales <= 0.0)
    ):
        raise E11AuditError(f"E11 normalization has invalid {group} statistics")
    return TrainFoldStandardizer(medians=medians, means=means, scales=scales)


def _model_config(payload: Mapping[str, object]) -> LatentSpectralRegressorConfig:
    return LatentSpectralRegressorConfig(
        n_dynamic=int(payload.get("n_dynamic", E11_N_DYNAMIC)),
        n_static=int(payload.get("n_static", E11_N_STATIC)),
        n_outputs=int(payload.get("n_outputs", 1)),
        hidden_dims=tuple(int(value) for value in payload.get("hidden_dims", ())),
        dropout=float(payload.get("dropout", 0.0)),
        layer_norm=bool(payload.get("layer_norm", False)),
        activation=str(payload.get("activation", "gelu")),
    )


def _required_validation_fraction(payload: Mapping[str, object], *, label: str) -> float:
    if "validation_fraction" not in payload:
        raise E11AuditError(f"E11 {label} validation_fraction is required")
    raw = payload.get("validation_fraction")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise E11AuditError(f"E11 {label} validation_fraction must be numeric")
    value = float(raw)
    if value != E11_VALIDATION_FRACTION:
        raise E11AuditError(
            f"E11 {label} validation_fraction must be {E11_VALIDATION_FRACTION}"
        )
    return value


def _checkpoint_validation_fraction(raw: Mapping[str, object]) -> float:
    config = raw.get("config")
    if not isinstance(config, Mapping):
        raise E11AuditError("E11 checkpoint config validation_fraction is required")
    config_fraction = _required_validation_fraction(config, label="checkpoint config")
    split_policy = raw.get("split_policy")
    if not isinstance(split_policy, Mapping):
        raise E11AuditError(
            "E11 checkpoint split_policy validation_fraction is required"
        )
    split_fraction = _required_validation_fraction(
        split_policy, label="checkpoint split_policy"
    )
    if config_fraction != split_fraction:
        raise E11AuditError(
            "E11 checkpoint validation_fraction mismatch between config and split_policy"
        )
    return config_fraction


def _validate_feature_order(dynamic_features: Sequence[str], static_features: Sequence[str]) -> None:
    if list(dynamic_features) != list(DEFAULT_DYNAMIC_FEATURES):
        raise E11AuditError("E11 checkpoint dynamic feature order mismatch")
    if list(static_features) != list(DEFAULT_STATIC_FEATURES):
        raise E11AuditError("E11 checkpoint static feature order mismatch")


def _wavelengths_from_payload(raw: Mapping[str, object]) -> np.ndarray:
    wavelengths = raw.get("wavelengths")
    if wavelengths is None:
        return np.arange(275, 501, dtype=np.int16)
    array = np.asarray(wavelengths, dtype=np.int16)
    if array.ndim != 1:
        raise E11AuditError("E11 checkpoint wavelengths must be one-dimensional")
    return array


def _validate_b3_payload(payload: Mapping[str, object]) -> None:
    mean_log = np.asarray(payload.get("mean_log"), dtype=float)
    components = np.asarray(payload.get("components"), dtype=float)
    if int(payload.get("max_rank", -1)) != B3_MAX_RANK:
        raise E11AuditError("E11 B3 payload max_rank must be 12")
    if int(payload.get("min_observed", -1)) != B3_MIN_OBSERVED_WAVELENGTHS:
        raise E11AuditError("E11 B3 payload min_observed must be 6")
    if int(payload.get("seed", -1)) != B3_SVD_SEED:
        raise E11AuditError("E11 B3 payload seed must be 0")
    if mean_log.shape != (_E11_WAVELENGTH_COUNT,):
        raise E11AuditError("E11 B3 payload mean_log shape must be (226,)")
    if components.shape != (B3_MAX_RANK, _E11_WAVELENGTH_COUNT):
        raise E11AuditError("E11 B3 payload components shape must be (12, 226)")
    if not np.isfinite(mean_log).all() or not np.isfinite(components).all():
        raise E11AuditError("E11 B3 payload arrays must contain finite values")


def _validate_b3_rank_selection(
    rank_selection: Mapping[str, Any],
    *,
    selected_rank: int | None,
) -> None:
    if rank_selection.get("status") != "selected_on_validation_only":
        raise E11AuditError("E11 B3 rank selection status mismatch")
    if selected_rank != int(rank_selection.get("selected_rank", -1)):
        raise E11AuditError("E11 B3 selected rank mismatch")
    if selected_rank not in B3_CANDIDATE_RANKS:
        raise E11AuditError("E11 B3 selected rank is not canonical")
    candidates = rank_selection.get("candidates")
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise E11AuditError("E11 B3 rank candidates must be explicit rows")
    ranks: list[int] = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise E11AuditError("E11 B3 rank candidates must be explicit rows")
        ranks.append(int(candidate.get("rank", -1)))
    if tuple(ranks) != B3_CANDIDATE_RANKS:
        raise E11AuditError("E11 B3 rank candidates must be exactly 3, 6, 12")


def _validate_b3_checkpoint_contract(
    *,
    config: LatentSpectralRegressorConfig,
    parameter_names: tuple[str, ...],
    target_means: np.ndarray,
    target_scales: np.ndarray,
    target_payload: Mapping[str, object],
    selected_rank: int | None,
    rank_selection: Mapping[str, Any] | None,
) -> None:
    if parameter_names != _B3_PARAMETER_NAMES:
        raise E11AuditError("E11 B3 parameter names must be pca_score_1..pca_score_12")
    if config.n_outputs != B3_MAX_RANK:
        raise E11AuditError("E11 B3 model output width must be 12")
    if target_means.shape != (B3_MAX_RANK,) or target_scales.shape != (B3_MAX_RANK,):
        raise E11AuditError("E11 B3 target scaler width must be 12")
    _validate_b3_payload(target_payload)
    if rank_selection is None:
        raise E11AuditError("E11 B3 rank selection is required")
    _validate_b3_rank_selection(rank_selection, selected_rank=selected_rank)


def load_e11_checkpoint(
    checkpoint_path: Path | str,
    normalization_path: Path | str,
    *,
    target_payload_path: Path | str | None = None,
    rank_selection_path: Path | str | None = None,
    device: str = "auto",
    batch_size: int | None = None,
) -> E11BaselineCheckpoint:
    """Reload one frozen E11 baseline checkpoint for independent replay."""

    checkpoint_file = Path(checkpoint_path)
    normalization_file = Path(normalization_path)
    if not checkpoint_file.is_file() or not normalization_file.is_file():
        raise E11AuditError("E11 checkpoint and normalization files are required")
    resolved_device = _device(device)
    raw = torch.load(checkpoint_file, map_location=resolved_device, weights_only=False)
    if not isinstance(raw, Mapping):
        raise E11AuditError("E11 checkpoint payload must be a mapping")
    if raw.get("model_family") != "e11_direct_latent_spectral_regressor":
        raise E11AuditError("E11 checkpoint model family mismatch")
    baseline_id = str(raw.get("baseline_id", ""))
    if baseline_id not in E11_BASELINE_ORDER:
        raise E11AuditError(f"Unknown E11 baseline checkpoint: {baseline_id}")
    split_identity = raw.get("split_identity")
    if not isinstance(split_identity, Mapping) or not split_identity.get("split_column"):
        raise E11AuditError("E11 checkpoint is missing split identity")
    if int(raw.get("seed", -1)) != E11_SEED:
        raise E11AuditError("E11 checkpoint seed mismatch")
    validation_fraction = _checkpoint_validation_fraction(raw)

    dynamic_features = list(raw.get("dynamic_features", []))
    static_features = list(raw.get("static_features", []))
    _validate_feature_order(dynamic_features, static_features)
    normalization = load_json_object(normalization_file, label="E11 normalization")
    if list(normalization.get("dynamic_features", [])) != dynamic_features:
        raise E11AuditError("E11 normalization dynamic feature metadata mismatch")
    if list(normalization.get("static_features", [])) != static_features:
        raise E11AuditError("E11 normalization static feature metadata mismatch")

    config_payload = raw.get("model_config")
    if not isinstance(config_payload, Mapping):
        raise E11AuditError("E11 checkpoint is missing model_config")
    config = _model_config(config_payload)
    if config.n_dynamic != len(dynamic_features) or config.n_static != len(static_features):
        raise E11AuditError("E11 checkpoint model feature width mismatch")

    target_scaler = raw.get("target_scaler")
    if not isinstance(target_scaler, Mapping):
        raise E11AuditError("E11 checkpoint is missing target scaler")
    target_means = np.asarray(target_scaler.get("means"), dtype=float)
    target_scales = np.asarray(target_scaler.get("scales"), dtype=float)
    if target_means.ndim != 1 or target_scales.shape != target_means.shape:
        raise E11AuditError("E11 target scaler has invalid shape")
    if (
        not np.isfinite(target_means).all()
        or not np.isfinite(target_scales).all()
        or np.any(target_scales <= 0.0)
    ):
        raise E11AuditError("E11 target scaler contains invalid values")
    parameter_names = tuple(str(name) for name in raw.get("parameter_names", ()))
    if baseline_id == _B3_BASELINE_ID and parameter_names != _B3_PARAMETER_NAMES:
        raise E11AuditError("E11 B3 parameter names must be pca_score_1..pca_score_12")
    if len(parameter_names) != target_means.size:
        if baseline_id == _B3_BASELINE_ID:
            raise E11AuditError("E11 B3 target scaler width must be 12")
        raise E11AuditError("E11 parameter metadata does not match target scaler")

    target_payload = raw.get("target_payload")
    if not isinstance(target_payload, Mapping):
        raise E11AuditError("E11 checkpoint is missing target payload")
    payload_file = Path(target_payload_path) if target_payload_path is not None else None
    if baseline_id == _B3_BASELINE_ID and payload_file is None:
        raise E11AuditError("E11 B3 target payload sidecar is required")
    if payload_file is not None:
        payload_record = load_json_object(payload_file, label="E11 target payload")
        if payload_record.get("baseline_id") != baseline_id:
            raise E11AuditError("E11 target payload baseline identity mismatch")
        if tuple(payload_record.get("parameter_names", ())) != parameter_names:
            raise E11AuditError("E11 target payload parameter names mismatch")
        if _canonical_json(payload_record.get("fixed_payload")) != _canonical_json(target_payload):
            raise E11AuditError("E11 target payload differs from checkpoint")

    rank_selection: Mapping[str, Any] | None = None
    selected_rank_raw = raw.get("selected_rank")
    selected_rank = None if selected_rank_raw is None else int(selected_rank_raw)
    rank_file = Path(rank_selection_path) if rank_selection_path is not None else None
    if baseline_id == _B3_BASELINE_ID and rank_file is None:
        raise E11AuditError("E11 B3 rank selection is required")
    if rank_file is not None:
        rank_selection = load_json_object(rank_file, label="E11 rank selection")
        if rank_selection.get("baseline_id") != baseline_id:
            raise E11AuditError("E11 rank selection baseline identity mismatch")
        if baseline_id != _B3_BASELINE_ID and (
            rank_selection.get("status") != "not_applicable" or selected_rank is not None
        ):
            raise E11AuditError("E11 non-B3 rank selection must be not_applicable")
    elif baseline_id != _B3_BASELINE_ID and selected_rank is not None:
        raise E11AuditError("E11 non-B3 selected rank must be empty")

    if baseline_id == _B3_BASELINE_ID:
        _validate_b3_checkpoint_contract(
            config=config,
            parameter_names=parameter_names,
            target_means=target_means,
            target_scales=target_scales,
            target_payload=target_payload,
            selected_rank=selected_rank,
            rank_selection=rank_selection,
        )

    model = LatentSpectralRegressor(config).to(resolved_device)
    state = raw.get("model_state_dict")
    if not isinstance(state, Mapping):
        raise E11AuditError("E11 checkpoint is missing model_state_dict")
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise E11AuditError("E11 checkpoint model state does not match model_config") from exc
    model.eval()

    return E11BaselineCheckpoint(
        baseline_id=baseline_id,
        split_column=str(split_identity["split_column"]),
        seed=int(raw["seed"]),
        model=model,
        dynamic_standardizer=_standardizer_from_payload(normalization, "dynamic"),
        static_standardizer=_standardizer_from_payload(normalization, "static"),
        dynamic_features=dynamic_features,
        static_features=static_features,
        parameter_names=parameter_names,
        target_means=target_means,
        target_scales=target_scales,
        target_payload=target_payload,
        selected_rank=selected_rank,
        wavelengths=_wavelengths_from_payload(raw),
        batch_size=int(batch_size or raw.get("batch_size", 4096) or 4096),
        device=resolved_device,
        checkpoint_path=checkpoint_file,
        normalization_path=normalization_file,
        target_payload_path=payload_file,
        rank_selection_path=rank_file,
        model_bytes=int(checkpoint_file.stat().st_size),
        validation_fraction=validation_fraction,
        rank_selection=rank_selection,
    )


def validated_positions(positions: Any, *, n_samples: int, label: str) -> np.ndarray:
    raw = np.asarray(positions)
    if raw.ndim != 1 or np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{label} must be a one-dimensional integer array")
    out = raw.astype(np.int64, copy=False)
    if out.size and (int(out.min()) < 0 or int(out.max()) >= int(n_samples)):
        raise ValueError(f"{label} must stay within the model-view row range")
    if np.unique(out).size != out.size:
        raise ValueError(f"{label} must contain unique positions")
    return out


def validate_checkpoint_view(checkpoint: E11BaselineCheckpoint, view: SPVAAgModelView) -> None:
    if list(checkpoint.dynamic_features) != list(view.dynamic_features):
        raise E11AuditError("E11 replay requires exact saved dynamic feature order")
    if list(checkpoint.static_features) != list(view.static_features):
        raise E11AuditError("E11 replay requires exact saved static feature order")
    if tuple(np.asarray(checkpoint.wavelengths, dtype=int)) != tuple(np.asarray(view.wavelengths, dtype=int)):
        raise E11AuditError("E11 replay requires exact saved wavelength order")


def _predict_parameters(
    checkpoint: E11BaselineCheckpoint,
    view: SPVAAgModelView,
    positions: np.ndarray,
) -> np.ndarray:
    dynamic = checkpoint.dynamic_standardizer.transform(view.dynamic[positions])
    static = checkpoint.static_standardizer.transform(view.static[positions])
    out = np.empty((len(positions), len(checkpoint.parameter_names)), dtype=float)
    checkpoint.model.eval()
    with torch.no_grad():
        for start in range(0, len(positions), int(checkpoint.batch_size)):
            stop = min(start + int(checkpoint.batch_size), len(positions))
            raw = (
                checkpoint.model(
                    torch.from_numpy(dynamic[start:stop]).to(checkpoint.device),
                    torch.from_numpy(static[start:stop]).to(checkpoint.device),
                )
                .detach()
                .cpu()
                .numpy()
            )
            out[start:stop] = raw * checkpoint.target_scales.reshape(1, -1) + checkpoint.target_means.reshape(1, -1)
    return out


def _pca_basis_from_payload(payload: Mapping[str, Any]) -> "MissingAwarePCABasis":
    from spva_ag.experiments.e11_spectral_targets import MissingAwarePCABasis

    return MissingAwarePCABasis(
        mean_log=np.asarray(payload["mean_log"], dtype=float),
        components=np.asarray(payload["components"], dtype=float),
        train_scores=np.empty((0, int(payload["max_rank"])), dtype=float),
        eligible_train_positions=np.empty(0, dtype=np.int64),
        iterations_run=int(payload["iterations_run"]),
        relative_missing_change=float(payload["relative_missing_change"]),
        max_rank=int(payload["max_rank"]),
        min_observed=int(payload["min_observed"]),
        seed=int(payload["seed"]),
    )


def _reconstruct_log(
    checkpoint: E11BaselineCheckpoint,
    parameters: np.ndarray,
    wavelengths: np.ndarray,
) -> np.ndarray:
    if checkpoint.baseline_id == "scaled_train_fold_shape":
        from spva_ag.experiments.e11_spectral_targets import reconstruct_scaled_shape_log

        return reconstruct_scaled_shape_log(parameters, checkpoint.target_payload["shape_log"], clip=E11_LOG_CLIP)
    if checkpoint.baseline_id == "two_slope_piecewise_exponential":
        from spva_ag.experiments.e11_spectral_targets import reconstruct_piecewise_log

        return reconstruct_piecewise_log(parameters, wavelengths, clip=E11_LOG_CLIP)
    if checkpoint.baseline_id == "missing_aware_pca_basis":
        from spva_ag.experiments.e11_spectral_targets import reconstruct_pca_log

        if checkpoint.selected_rank is None:
            raise E11AuditError("E11 B3 replay requires a selected rank")
        return reconstruct_pca_log(
            parameters,
            _pca_basis_from_payload(checkpoint.target_payload),
            rank=int(checkpoint.selected_rank),
            clip=E11_LOG_CLIP,
        )
    raise E11AuditError(f"Unsupported E11 baseline replay: {checkpoint.baseline_id}")


def replay_e11_checkpoint_log(
    checkpoint: E11BaselineCheckpoint,
    view: SPVAAgModelView,
    positions: Any,
) -> tuple[np.ndarray, np.ndarray]:
    validate_checkpoint_view(checkpoint, view)
    validated = validated_positions(positions, n_samples=len(view.samples), label="positions")
    if validated.size == 0:
        return (
            np.empty((0, len(checkpoint.wavelengths)), dtype=float),
            np.empty((0, len(checkpoint.parameter_names)), dtype=float),
        )
    parameters = _predict_parameters(checkpoint, view, validated)
    return _reconstruct_log(checkpoint, parameters, np.asarray(view.wavelengths, dtype=float)), parameters


def replay_e11_checkpoint(
    checkpoint: E11BaselineCheckpoint,
    model_view: SPVAAgModelView,
    positions: Any,
) -> np.ndarray:
    """Replay one E11 checkpoint using serving predictors only."""

    prediction_log, _ = replay_e11_checkpoint_log(checkpoint, model_view, positions)
    return inverse_log_predictions(prediction_log)


_EXPECTED_ARTIFACTS: dict[str, tuple[str, str]] = {
    "checkpoint": ("model_dir", "latent_spectral_regressor.pt"),
    "normalization": ("model_dir", "normalization.json"),
    "target_payload": ("model_dir", "target_payload.json"),
    "history": ("output_dir", "training_history.json"),
    "rank_selection": ("output_dir", "rank_selection.json"),
    "sanitized_config": ("output_dir", "training_config.json"),
    "split_selection": ("output_dir", "split_selection.json"),
}
_EXPECTED_REPORT_FILES = {
    "artifact_manifest.json",
    "rank_selection.json",
    "split_selection.json",
    "training_config.json",
    "training_history.json",
}
_EXPECTED_MODEL_FILES = {
    "latent_spectral_regressor.pt",
    "normalization.json",
    "target_payload.json",
}
_KNOWN_ORCHESTRATION_FILES = {
    "command.json",
    "environment.json",
    "e11_blocker_manifest.json",
    "e11_evaluation_blocker.json",
    "e11_run_manifest.json",
    "e11_run_registry.csv",
}
_KNOWN_EVALUATION_FILES = {
    "domain_baseline_complexity.csv",
    "domain_baseline_deltas.csv",
    "domain_baseline_depth.csv",
    "domain_baseline_keybands.csv",
    "domain_baseline_selection.csv",
    "domain_baseline_shape_qa.csv",
    "domain_baseline_slopes.csv",
    "domain_baseline_split_metrics.csv",
    "domain_baseline_wavelengths.csv",
    "e11_decision_report.md",
}


def _relative_file_set(directory: Path) -> set[str]:
    return {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file()
    }


def _task3_artifact_manifest_path(output_root: Path, job: E11Job) -> Path:
    return output_root / "artifact_manifests" / job.formal_split / f"{job.baseline_id}.json"


def _resolve_project_display_path(
    project_root: Path,
    display_path: object,
    *,
    label: str,
) -> Path:
    relative = Path(str(display_path or ""))
    if relative.is_absolute() or ".." in relative.parts or str(relative) in {"", "."}:
        raise E11AuditError(f"E11 {label} path is not a safe project-relative path")
    candidate = (project_root / relative).resolve(strict=False)
    project_relative(project_root, candidate)
    return candidate


def _add_allowed_project_path(
    *,
    allowed_output: set[str],
    allowed_model: set[str],
    project_root: Path,
    output_root: Path,
    model_root: Path,
    project_relative_path: Path,
    label: str,
) -> None:
    candidate = (project_root / project_relative_path).resolve(strict=False)
    project_relative(project_root, candidate)
    try:
        allowed_output.add(candidate.relative_to(output_root).as_posix())
        return
    except ValueError:
        pass
    try:
        allowed_model.add(candidate.relative_to(model_root).as_posix())
        return
    except ValueError as exc:
        raise E11AuditError(f"E11 {label} path is outside the canonical output/model roots") from exc


def _add_allowed_manifest_files(
    *,
    allowed_output: set[str],
    allowed_model: set[str],
    project_root: Path,
    output_root: Path,
    model_root: Path,
    manifest_path: Path,
) -> None:
    if not manifest_path.is_file():
        return
    manifest = load_json_object(manifest_path, label="E11 Task 3 artifact manifest")
    for section_name in ("report_artifacts", "model_artifacts"):
        section = manifest.get(section_name)
        if not isinstance(section, Mapping):
            raise E11AuditError("E11 Task 3 artifact manifest has invalid artifact section")
        files = section.get("files")
        if not isinstance(files, Sequence) or isinstance(files, (str, bytes)):
            raise E11AuditError("E11 Task 3 artifact manifest has invalid artifact file list")
        for index, record in enumerate(files):
            if not isinstance(record, Mapping):
                raise E11AuditError("E11 Task 3 artifact manifest file record is invalid")
            candidate = _resolve_project_display_path(
                project_root,
                record.get("display_path"),
                label=f"Task 3 {section_name} file {index}",
            )
            try:
                allowed_output.add(candidate.relative_to(output_root).as_posix())
                continue
            except ValueError:
                pass
            try:
                allowed_model.add(candidate.relative_to(model_root).as_posix())
            except ValueError as exc:
                raise E11AuditError("E11 Task 3 artifact manifest references an unexpected root") from exc


def _allowed_dirs(files: set[str]) -> set[str]:
    out: set[str] = set()
    for relative_file in files:
        parent = Path(relative_file).parent
        while parent.as_posix() not in {"", "."}:
            out.add(parent.as_posix())
            parent = parent.parent
    return out


def _validate_exact_tree_membership(root: Path, allowed_files: set[str], *, label: str) -> None:
    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    actual_dirs = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_dir()
    }
    unexpected_files = sorted(actual_files - allowed_files)
    if unexpected_files:
        preview = ", ".join(unexpected_files[:5])
        raise E11AuditError(f"unexpected E11 {label} files: {preview}")
    unexpected_dirs = sorted(actual_dirs - _allowed_dirs(allowed_files))
    if unexpected_dirs:
        preview = ", ".join(unexpected_dirs[:5])
        raise E11AuditError(f"unexpected E11 {label} directories: {preview}")


def validate_e11_tree_membership(
    *,
    project_root: Path,
    output_root: Path,
    model_root: Path,
    config: E11ExperimentConfig,
    snapshot: Mapping[str, object],
) -> None:
    """Fail closed unless output/model trees contain only known E11 package files."""

    try:
        validate_e11_plain_tree(project_root, output_root, kind="outputs")
        validate_e11_plain_tree(project_root, model_root, kind="models")
    except LocalRunSafetyError as exc:
        raise E11AuditError(str(exc)) from exc
    allowed_output = set(_KNOWN_ORCHESTRATION_FILES | _KNOWN_EVALUATION_FILES)
    allowed_model: set[str] = set()
    for job in build_e11_jobs(config, snapshot):
        _add_allowed_project_path(
            allowed_output=allowed_output,
            allowed_model=allowed_model,
            project_root=project_root,
            output_root=output_root,
            model_root=model_root,
            project_relative_path=job.config_path,
            label=f"config {job.formal_split} {job.baseline_id}",
        )
        manifest_path = _task3_artifact_manifest_path(output_root, job)
        allowed_output.add(manifest_path.relative_to(output_root).as_posix())
        _add_allowed_manifest_files(
            allowed_output=allowed_output,
            allowed_model=allowed_model,
            project_root=project_root,
            output_root=output_root,
            model_root=model_root,
            manifest_path=manifest_path,
        )
    _validate_exact_tree_membership(output_root, allowed_output, label="output")
    _validate_exact_tree_membership(model_root, allowed_model, label="model")


def _resolve_job_artifact(
    *,
    project_root: Path,
    declared_root: Path,
    relative_path: object,
    expected_filename: str,
) -> Path:
    relative = Path(str(relative_path))
    if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != expected_filename:
        raise E11AuditError("E11 trainer artifact path is not the canonical filename")
    resolved_root = declared_root.resolve(strict=True)
    candidate = (declared_root / relative).resolve(strict=True)
    project_relative(project_root, candidate)
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise E11AuditError("E11 trainer artifact path escapes its declared root") from exc
    return candidate


def _validate_trainer_artifact_manifest(path: Path, *, project_root: Path, job: E11Job) -> None:
    payload = load_json_object(path, label="E11 trainer artifact manifest")
    if (
        payload.get("baseline_id") != job.baseline_id
        or payload.get("split_column") != job.formal_split
        or int(payload.get("seed", -1)) != E11_SEED
    ):
        raise E11AuditError("E11 trainer artifact manifest identity mismatch")
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(_EXPECTED_ARTIFACTS):
        raise E11AuditError("E11 trainer artifact manifest has unexpected members")
    roots = {
        "model_dir": project_root / job.model_dir,
        "output_dir": project_root / job.output_dir,
    }
    for key, (expected_root_name, expected_filename) in _EXPECTED_ARTIFACTS.items():
        record = artifacts[key]
        if not isinstance(record, Mapping):
            raise E11AuditError("E11 trainer artifact record must be a mapping")
        if str(record.get("root", "")) != expected_root_name:
            raise E11AuditError("E11 trainer artifact root is not canonical")
        artifact_path = _resolve_job_artifact(
            project_root=project_root,
            declared_root=roots[expected_root_name],
            relative_path=record.get("relative_path", ""),
            expected_filename=expected_filename,
        )
        if not artifact_path.is_file() or sha256_file(artifact_path) != str(record.get("sha256", "")):
            raise E11AuditError(f"E11 trainer artifact hash mismatch for {key}")


def _parse_utc(value: object, *, label: str) -> datetime:
    text = str(value or "")
    if not text:
        raise E11AuditError(f"E11 registry missing {label} timestamp")
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise E11AuditError(f"E11 registry has invalid {label} timestamp") from exc


def training_wall_times_by_job(registry: pd.DataFrame) -> dict[tuple[str, str], float]:
    required = {"split", "canonical_baseline", "start_time_utc", "end_time_utc"}
    missing = sorted(required - set(registry.columns))
    if missing:
        raise E11AuditError(f"E11 registry is missing wall-time columns: {missing}")
    out: dict[tuple[str, str], float] = {}
    for row in registry.itertuples(index=False):
        start = _parse_utc(getattr(row, "start_time_utc"), label="start")
        end = _parse_utc(getattr(row, "end_time_utc"), label="end")
        seconds = (end - start).total_seconds()
        if not np.isfinite(seconds) or seconds <= 0.0:
            raise E11AuditError("E11 registry training wall time must be positive")
        key = (str(getattr(row, "split")), str(getattr(row, "canonical_baseline")))
        out[key] = float(seconds)
    return out


def validate_checkpoint_artifact_identity(
    *,
    project_root: Path,
    job: E11Job,
    device: str,
) -> E11BaselineCheckpoint:
    report_dir = project_root / job.output_dir
    model_dir = project_root / job.model_dir
    try:
        validate_e11_plain_tree(project_root, report_dir, kind="outputs")
        validate_e11_plain_tree(project_root, model_dir, kind="models")
    except LocalRunSafetyError as exc:
        raise E11AuditError(str(exc)) from exc
    if _relative_file_set(report_dir) != _EXPECTED_REPORT_FILES:
        raise E11AuditError("E11 report artifact tree contains unexpected files")
    if _relative_file_set(model_dir) != _EXPECTED_MODEL_FILES:
        raise E11AuditError("E11 model artifact tree contains unexpected files")
    _validate_trainer_artifact_manifest(
        report_dir / "artifact_manifest.json",
        project_root=project_root,
        job=job,
    )
    training_config = load_json_object(report_dir / "training_config.json", label="E11 training config")
    training_fraction = _required_validation_fraction(
        training_config, label="sanitized training config"
    )
    if (
        training_config.get("baseline_id") != job.baseline_id
        or training_config.get("split_column") != job.formal_split
        or int(training_config.get("seed", -1)) != E11_SEED
    ):
        raise E11AuditError("E11 sanitized training config identity mismatch")
    try:
        validate_e11_contract_payload(training_config.get("e11_contract") or {})
    except ValueError as exc:
        raise E11AuditError("E11 sanitized training config contract mismatch") from exc
    split_selection = load_json_object(report_dir / "split_selection.json", label="E11 split selection")
    split_selection_fraction = _required_validation_fraction(
        split_selection, label="split selection"
    )
    if split_selection.get("split_column") != job.formal_split:
        raise E11AuditError("E11 split selection identity mismatch")
    checkpoint = load_e11_checkpoint(
        model_dir / "latent_spectral_regressor.pt",
        model_dir / "normalization.json",
        target_payload_path=model_dir / "target_payload.json",
        rank_selection_path=report_dir / "rank_selection.json",
        device=device,
    )
    if checkpoint.baseline_id != job.baseline_id or checkpoint.split_column != job.formal_split:
        raise E11AuditError("E11 checkpoint identity mismatch")
    if (
        training_fraction != split_selection_fraction
        or training_fraction != checkpoint.validation_fraction
        or training_fraction != E11_VALIDATION_FRACTION
    ):
        raise E11AuditError(
            "E11 validation_fraction mismatch across serialized artifacts"
        )
    return checkpoint


def validate_successful_training_artifacts(
    *,
    project_root: Path,
    output_root: Path,
    model_root: Path,
    config: E11ExperimentConfig,
    snapshot: Mapping[str, object],
    device: str,
) -> tuple[list[E11Job], dict[tuple[str, str], E11BaselineCheckpoint], dict[tuple[str, str], float]]:
    registry, _, jobs = validate_completed_e11_training_package(
        project_root=project_root,
        output_root=output_root,
        model_root=model_root,
        config=config,
        snapshot=snapshot,
    )
    wall_times = training_wall_times_by_job(registry)
    checkpoints: dict[tuple[str, str], E11BaselineCheckpoint] = {}
    for job in jobs:
        checkpoints[(job.formal_split, job.baseline_id)] = validate_checkpoint_artifact_identity(
            project_root=project_root,
            job=job,
            device=device,
        )
    expected = {
        (split, baseline)
        for split in E11_FORMAL_SPLIT_ORDER
        for baseline in E11_BASELINE_ORDER
    }
    if set(wall_times) != expected or set(checkpoints) != expected:
        raise E11AuditError("E11 completed package is missing canonical job evidence")
    return jobs, checkpoints, wall_times


__all__ = [
    "E11AuditError",
    "E11BaselineCheckpoint",
    "E11_MODEL_ORDER",
    "E11_MODEL_REGISTRY",
    "EVALUATION_SPLITS",
    "REFERENCE_MODEL_ID",
    "load_e11_checkpoint",
    "load_json_object",
    "project_relative",
    "replay_e11_checkpoint",
    "replay_e11_checkpoint_log",
    "resolve_record_path",
    "training_wall_times_by_job",
    "validate_checkpoint_artifact_identity",
    "validate_checkpoint_view",
    "validate_e11_tree_membership",
    "validate_successful_training_artifacts",
    "validated_positions",
]
