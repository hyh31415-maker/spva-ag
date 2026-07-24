"""One-split E11 latent spectral baseline training."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spva_ag.experiments.e11_contract import (
    B3_CANDIDATE_RANKS,
    B3_MAX_ITERATIONS,
    B3_MAX_RANK,
    B3_MIN_OBSERVED_WAVELENGTHS,
    B3_SVD_SEED,
    B3_TOLERANCE,
    E11_BASELINE_ORDER,
    E11_BATCH_SIZE,
    E11_EARLY_STOPPING_MIN_DELTA,
    E11_LEARNING_RATE,
    E11_MAX_EPOCHS,
    E11_OPTIMIZER,
    E11_PATIENCE,
    E11_SEED,
    E11_VALIDATION_FRACTION,
    E11_WEIGHT_DECAY,
    normalized_e11_contract,
    validate_e11_contract_payload,
)
from spva_ag.experiments.e11_spectral_targets import (
    MissingAwarePCABasis,
    SpectralTargetBundle,
    build_piecewise_targets,
    build_scaled_shape_targets,
    fit_missing_aware_pca,
    select_pca_rank,
)
from spva_ag.experiments.local_run_safety import (
    prepare_e11_staging_directory,
    safe_promote_e11_directory,
    safe_remove_e11_path,
)
from spva_ag.models.spectral_baseline import (
    LatentSpectralRegressor,
    LatentSpectralRegressorConfig,
)
from spva_ag.models.spva_ag_v1 import DEFAULT_DYNAMIC_FEATURES, DEFAULT_STATIC_FEATURES
from spva_ag.training.dataset import load_model_view
from spva_ag.training.runner import _batches, _device, _set_seed, _split_positions
from spva_ag.training.transforms import TrainFoldStandardizer, make_log_targets


_BASELINE_IDS = set(E11_BASELINE_ORDER)


@dataclass(frozen=True)
class SpectralBaselineTrainingConfig:
    baseline_id: str
    model_view_dir: str | Path
    splits_table: str | Path
    split_column: str
    output_dir: str | Path
    model_dir: str | Path
    validation_fraction: float
    seed: int = E11_SEED
    max_epochs: int = E11_MAX_EPOCHS
    patience: int = E11_PATIENCE
    batch_size: int = E11_BATCH_SIZE
    learning_rate: float = E11_LEARNING_RATE
    weight_decay: float = E11_WEIGHT_DECAY
    early_stopping_min_delta: float = E11_EARLY_STOPPING_MIN_DELTA
    optimizer: str = E11_OPTIMIZER
    device: str = "auto"
    train_label: str = "train"
    validation_label: str = "validation"
    test_label: str = "test"
    validation_policy: str = "use_split_labels"
    production_mode: bool = True
    source_config_sha256: str | None = None
    e11_contract: dict[str, Any] | None = None


@dataclass(frozen=True)
class SpectralBaselineTrainingResult:
    checkpoint_path: Path
    normalization_path: Path
    history_path: Path
    artifact_manifest_path: Path
    target_payload_path: Path
    rank_selection_path: Path
    split_selection_path: Path
    sanitized_config_path: Path


def masked_parameter_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    valid = mask & torch.isfinite(target) & torch.isfinite(prediction)
    if not torch.any(valid):
        raise ValueError("parameter batch has no observed targets")
    return torch.mean((prediction[valid] - target[valid]) ** 2)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _safe_config(config: SpectralBaselineTrainingConfig) -> dict[str, Any]:
    payload = asdict(config)
    for field_name in ("model_view_dir", "splits_table", "output_dir", "model_dir"):
        path = Path(payload[field_name])
        payload[field_name] = (
            path.as_posix() if not path.is_absolute() else "<redacted-absolute-path>"
        )
    return _jsonable(payload)


def _prepare_final_directory(
    path: Path,
    *,
    kind: str,
    production_mode: bool,
) -> Path:
    if production_mode:
        return prepare_e11_staging_directory(Path.cwd(), path, kind=kind)  # type: ignore[arg-type]
    if path.exists():
        raise ValueError("E11 final run directory already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=".e11-staging-", dir=path.parent))


def _promote_directories(
    staged_model: Path,
    model_dir: Path,
    staged_output: Path,
    output_dir: Path,
    *,
    production_mode: bool,
) -> None:
    promoted: list[Path] = []
    try:
        if model_dir.exists() or output_dir.exists():
            raise ValueError("E11 final run directory appeared before promotion")
        if production_mode:
            safe_promote_e11_directory(
                Path.cwd(), staged_model, model_dir, kind="models"
            )
        else:
            os.replace(staged_model, model_dir)
        promoted.append(model_dir)
        if not model_dir.is_dir() or output_dir.exists():
            raise ValueError("E11 final run directory appeared before promotion")
        if production_mode:
            safe_promote_e11_directory(
                Path.cwd(), staged_output, output_dir, kind="outputs"
            )
        else:
            os.replace(staged_output, output_dir)
        promoted.append(output_dir)
    except Exception:
        for final in reversed(promoted):
            if production_mode:
                safe_remove_e11_path(
                    Path.cwd(),
                    final,
                    kind="models" if final == model_dir else "outputs",
                )
            else:
                shutil.rmtree(final, ignore_errors=True)
        raise


def _artifact_record(path: Path, root: str, root_path: Path) -> dict[str, str]:
    return {
        "root": root,
        "relative_path": path.relative_to(root_path).as_posix(),
        "sha256": _sha256(path),
    }


def _validate_predictor_boundary(
    dynamic_features: list[str], static_features: list[str]
) -> None:
    expected = [*DEFAULT_DYNAMIC_FEATURES, *DEFAULT_STATIC_FEATURES]
    actual = [*dynamic_features, *static_features]
    if actual != expected:
        raise ValueError(
            "forbidden predictor names or non-serving predictor registry detected"
        )


def _validate_training_contract(config: SpectralBaselineTrainingConfig) -> None:
    if config.optimizer != E11_OPTIMIZER:
        raise ValueError(f"E11 optimizer must be {E11_OPTIMIZER}")
    has_source = config.source_config_sha256 is not None
    has_contract = config.e11_contract is not None
    if has_source != has_contract:
        raise ValueError(
            "E11 source config hash and embedded contract must be provided together"
        )
    if has_source:
        if not re.fullmatch(r"[0-9a-f]{64}", str(config.source_config_sha256)):
            raise ValueError(
                "E11 source config SHA-256 must be a lowercase 64-character digest"
            )
        validate_e11_contract_payload(config.e11_contract or {})
    if not config.production_mode:
        return
    if not has_source:
        raise ValueError(
            "Production E11 training requires config provenance and contract"
        )
    expected_scalars = {
        "seed": E11_SEED,
        "max_epochs": E11_MAX_EPOCHS,
        "patience": E11_PATIENCE,
        "batch_size": E11_BATCH_SIZE,
        "learning_rate": E11_LEARNING_RATE,
        "weight_decay": E11_WEIGHT_DECAY,
        "early_stopping_min_delta": E11_EARLY_STOPPING_MIN_DELTA,
        "validation_fraction": E11_VALIDATION_FRACTION,
        "optimizer": E11_OPTIMIZER,
    }
    for field_name, expected in expected_scalars.items():
        if getattr(config, field_name) != expected:
            raise ValueError(f"Production E11 training constant drift: {field_name}")
    if config.e11_contract != normalized_e11_contract():
        raise ValueError("Production E11 embedded contract is not normalized")


def _fit_parameter_scaler(
    parameters: np.ndarray,
    parameter_mask: np.ndarray,
    train_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    means = np.zeros(parameters.shape[1], dtype=np.float32)
    scales = np.ones(parameters.shape[1], dtype=np.float32)
    for column in range(parameters.shape[1]):
        observed = parameter_mask[train_positions, column] & np.isfinite(
            parameters[train_positions, column]
        )
        if not bool(observed.any()):
            raise ValueError(
                f"training fold has no observed values for parameter {column}"
            )
        values = parameters[train_positions, column][observed]
        means[column] = float(np.mean(values))
        scale = float(np.std(values))
        scales[column] = scale if np.isfinite(scale) and scale > 1.0e-6 else 1.0
    return means, scales


def _standardized_parameters(
    parameters: np.ndarray,
    parameter_mask: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    standardized = (parameters - means.reshape(1, -1)) / scales.reshape(1, -1)
    return np.where(parameter_mask, standardized, np.nan).astype(np.float32)


def _basis_payload(basis: MissingAwarePCABasis) -> dict[str, Any]:
    return {
        "mean_log": basis.mean_log,
        "components": basis.components,
        "iterations_run": basis.iterations_run,
        "relative_missing_change": basis.relative_missing_change,
        "max_rank": basis.max_rank,
        "min_observed": basis.min_observed,
        "seed": basis.seed,
        "eligible_train_row_count": int(basis.eligible_train_positions.size),
    }


def _pca_validation_scores(
    log_values: np.ndarray,
    mask: np.ndarray,
    positions: np.ndarray,
    basis: MissingAwarePCABasis,
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.full((log_values.shape[0], basis.max_rank), np.nan, dtype=np.float32)
    score_mask = np.zeros_like(scores, dtype=bool)
    for position in positions:
        observed = mask[position] & np.isfinite(log_values[position])
        if int(observed.sum()) < int(basis.min_observed):
            continue
        completed = np.where(observed, log_values[position], basis.mean_log)
        scores[position] = (completed - basis.mean_log) @ basis.components.T
        score_mask[position] = True
    return scores, score_mask


def _build_training_targets(
    baseline_id: str,
    values: np.ndarray,
    observed_mask: np.ndarray,
    wavelengths: np.ndarray,
    splits: dict[str, np.ndarray],
) -> tuple[SpectralTargetBundle, dict[str, Any]]:
    train_positions = splits["train"]
    if baseline_id == "scaled_train_fold_shape":
        bundle = build_scaled_shape_targets(
            values, observed_mask, wavelengths, train_positions
        )
        return bundle, _jsonable(bundle.fixed_payload)
    if baseline_id == "two_slope_piecewise_exponential":
        bundle = build_piecewise_targets(
            values, observed_mask, wavelengths, train_positions
        )
        return bundle, _jsonable(bundle.fixed_payload)
    if baseline_id != "missing_aware_pca_basis":
        raise ValueError(f"Unsupported E11 baseline_id: {baseline_id}")

    log_values, log_mask = make_log_targets(values, observed_mask)
    basis = fit_missing_aware_pca(
        log_values,
        log_mask,
        train_positions,
        max_rank=B3_MAX_RANK,
        min_observed=B3_MIN_OBSERVED_WAVELENGTHS,
        max_iterations=B3_MAX_ITERATIONS,
        tolerance=B3_TOLERANCE,
        seed=B3_SVD_SEED,
    )
    parameters = np.full((values.shape[0], basis.max_rank), np.nan, dtype=np.float32)
    parameter_mask = np.zeros_like(parameters, dtype=bool)
    parameters[basis.eligible_train_positions] = basis.train_scores.astype(np.float32)
    parameter_mask[basis.eligible_train_positions] = True
    validation_scores, validation_mask = _pca_validation_scores(
        log_values,
        log_mask,
        splits["validation"],
        basis,
    )
    parameters[splits["validation"]] = np.where(
        validation_mask[splits["validation"]],
        validation_scores[splits["validation"]],
        np.nan,
    )
    parameter_mask[splits["validation"]] = validation_mask[splits["validation"]]
    bundle = SpectralTargetBundle(
        baseline_id=baseline_id,
        parameters=parameters,
        parameter_mask=parameter_mask,
        parameter_names=tuple(
            f"pca_score_{index + 1}" for index in range(basis.max_rank)
        ),
        fixed_payload=_basis_payload(basis),
    )
    return bundle, _basis_payload(basis)


def _evaluate_parameter_loss(
    model: LatentSpectralRegressor,
    dynamic: torch.Tensor,
    static: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    positions: np.ndarray,
    device: torch.device,
) -> float:
    model.eval()
    with torch.no_grad():
        index = torch.as_tensor(
            np.asarray(positions, dtype=np.int64).copy(), dtype=torch.long
        )
        prediction = model(dynamic[index].to(device), static[index].to(device))
        loss = masked_parameter_mse(
            prediction, target[index].to(device), mask[index].to(device)
        )
    return float(loss.detach().cpu())


def _predict_parameters(
    model: LatentSpectralRegressor,
    dynamic: torch.Tensor,
    static: torch.Tensor,
    positions: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        index = torch.as_tensor(
            np.asarray(positions, dtype=np.int64).copy(), dtype=torch.long
        )
        standardized = (
            model(dynamic[index].to(device), static[index].to(device))
            .detach()
            .cpu()
            .numpy()
        )
    return standardized * scales.reshape(1, -1) + means.reshape(1, -1)


def _rank_selection_payload(
    baseline_id: str,
    bundle: SpectralTargetBundle,
    validation_values: np.ndarray,
    validation_mask: np.ndarray,
    predicted_parameters: np.ndarray,
) -> dict[str, Any]:
    if baseline_id != "missing_aware_pca_basis":
        return {"baseline_id": baseline_id, "status": "not_applicable"}
    payload = bundle.fixed_payload
    basis = MissingAwarePCABasis(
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
    selected_rank, rows = select_pca_rank(
        predicted_parameters,
        basis,
        validation_values,
        validation_mask,
        candidate_ranks=B3_CANDIDATE_RANKS,
    )
    return {
        "baseline_id": baseline_id,
        "status": "selected_on_validation_only",
        "selected_rank": selected_rank,
        "candidates": rows,
    }


def train_spectral_baseline_split(
    config: SpectralBaselineTrainingConfig,
) -> SpectralBaselineTrainingResult:
    if config.baseline_id not in _BASELINE_IDS:
        raise ValueError(f"Unsupported E11 baseline_id: {config.baseline_id}")
    if int(config.seed) != E11_SEED:
        raise ValueError(f"E11 spectral baselines require seed {E11_SEED}")
    _validate_training_contract(config)
    if (
        int(config.max_epochs) < 1
        or int(config.patience) < 1
        or int(config.batch_size) < 1
    ):
        raise ValueError("max_epochs, patience, and batch_size must be positive")

    output_dir = Path(config.output_dir)
    model_dir = Path(config.model_dir)
    if output_dir.resolve() == model_dir.resolve():
        raise ValueError("E11 output_dir and model_dir must be different")
    staged_output: Path | None = None
    staged_model: Path | None = None
    try:
        staged_output = _prepare_final_directory(
            output_dir,
            kind="outputs",
            production_mode=bool(config.production_mode),
        )
        staged_model = _prepare_final_directory(
            model_dir,
            kind="models",
            production_mode=bool(config.production_mode),
        )
        _set_seed(int(config.seed))
        device = _device(config.device)
        view = load_model_view(config.model_view_dir)
        _validate_predictor_boundary(view.dynamic_features, view.static_features)
        splits = _split_positions(view.samples["sample_id"], config)  # type: ignore[arg-type]

        usable_values = np.asarray(view.values, dtype=np.float32).copy()
        usable_mask = np.asarray(view.observed_mask, dtype=bool).copy()
        usable_mask[splits["test"]] = False
        bundle, target_payload = _build_training_targets(
            config.baseline_id,
            usable_values,
            usable_mask,
            view.wavelengths,
            splits,
        )
        means, scales = _fit_parameter_scaler(
            bundle.parameters,
            bundle.parameter_mask,
            splits["train"],
        )
        standardized_target = _standardized_parameters(
            bundle.parameters,
            bundle.parameter_mask,
            means,
            scales,
        )
        if not bool(bundle.parameter_mask[splits["validation"]].any()):
            raise ValueError("validation split has no observed parameter targets")

        dynamic_standardizer = TrainFoldStandardizer.fit(view.dynamic, splits["train"])
        static_standardizer = TrainFoldStandardizer.fit(view.static, splits["train"])
        dynamic = torch.from_numpy(dynamic_standardizer.transform(view.dynamic))
        static = torch.from_numpy(static_standardizer.transform(view.static))
        target = torch.from_numpy(standardized_target)
        parameter_mask = torch.from_numpy(bundle.parameter_mask)
        model_config = LatentSpectralRegressorConfig(
            n_outputs=bundle.parameters.shape[1]
        )
        model = LatentSpectralRegressor(model_config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config.learning_rate),
            weight_decay=float(config.weight_decay),
        )

        supervised_train = splits["train"][
            bundle.parameter_mask[splits["train"]].any(axis=1)
        ]
        if supervised_train.size == 0:
            raise ValueError("training split has no observed parameter targets")
        history: list[dict[str, float | int]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_validation = float("inf")
        epochs_without_improvement = 0
        for epoch in range(1, int(config.max_epochs) + 1):
            model.train()
            train_losses: list[float] = []
            for batch in _batches(
                supervised_train,
                int(config.batch_size),
                shuffle=True,
                seed=int(config.seed) + epoch,
            ):
                index = torch.as_tensor(
                    np.asarray(batch, dtype=np.int64).copy(), dtype=torch.long
                )
                optimizer.zero_grad(set_to_none=True)
                prediction = model(dynamic[index].to(device), static[index].to(device))
                loss = masked_parameter_mse(
                    prediction,
                    target[index].to(device),
                    parameter_mask[index].to(device),
                )
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))
            validation_loss = _evaluate_parameter_loss(
                model,
                dynamic,
                static,
                target,
                parameter_mask,
                splits["validation"],
                device,
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_parameter_loss": float(np.mean(train_losses)),
                    "validation_parameter_loss": validation_loss,
                }
            )
            if validation_loss < best_validation - float(
                config.early_stopping_min_delta
            ):
                best_validation = validation_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= int(config.patience):
                break
        if best_state is None:
            raise RuntimeError("E11 training did not retain a validation checkpoint")
        model.load_state_dict(best_state)

        validation_prediction = _predict_parameters(
            model,
            dynamic,
            static,
            splits["validation"],
            means,
            scales,
            device,
        )
        rank_selection = _rank_selection_payload(
            config.baseline_id,
            bundle,
            usable_values[splits["validation"]],
            usable_mask[splits["validation"]],
            validation_prediction,
        )

        checkpoint_path = staged_model / "latent_spectral_regressor.pt"
        normalization_path = staged_model / "normalization.json"
        target_payload_path = staged_model / "target_payload.json"
        history_path = staged_output / "training_history.json"
        rank_selection_path = staged_output / "rank_selection.json"
        split_selection_path = staged_output / "split_selection.json"
        sanitized_config_path = staged_output / "training_config.json"
        artifact_manifest_path = staged_output / "artifact_manifest.json"
        checkpoint = {
            "model_family": "e11_direct_latent_spectral_regressor",
            "baseline_id": config.baseline_id,
            "model_state_dict": model.state_dict(),
            "model_config": asdict(model_config),
            "dynamic_features": view.dynamic_features,
            "static_features": view.static_features,
            "parameter_names": bundle.parameter_names,
            "target_scaler": {"means": means.tolist(), "scales": scales.tolist()},
            "target_payload": target_payload,
            "config": _safe_config(config),
            "split_identity": {"split_column": config.split_column},
            "split_policy": {
                "train_label": config.train_label,
                "validation_label": config.validation_label,
                "test_label": config.test_label,
                "validation_policy": config.validation_policy,
                "validation_fraction": float(config.validation_fraction),
            },
            "selected_rank": rank_selection.get("selected_rank"),
            "seed": int(config.seed),
        }
        torch.save(checkpoint, checkpoint_path)
        _write_json(
            normalization_path,
            {
                "dynamic_features": view.dynamic_features,
                "dynamic": asdict(dynamic_standardizer),
                "static_features": view.static_features,
                "static": asdict(static_standardizer),
            },
        )
        _write_json(
            target_payload_path,
            {
                "baseline_id": bundle.baseline_id,
                "parameter_names": bundle.parameter_names,
                "fixed_payload": target_payload,
            },
        )
        _write_json(history_path, history)
        _write_json(rank_selection_path, rank_selection)
        _write_json(
            split_selection_path,
            {
                "split_column": config.split_column,
                "labels": {
                    "train": config.train_label,
                    "validation": config.validation_label,
                    "test": config.test_label,
                },
                "validation_policy": config.validation_policy,
                "validation_fraction": float(config.validation_fraction),
                "row_counts": {
                    name: int(positions.size) for name, positions in splits.items()
                },
            },
        )
        _write_json(sanitized_config_path, _safe_config(config))
        artifacts = {
            "checkpoint": (checkpoint_path, "model_dir", staged_model),
            "normalization": (normalization_path, "model_dir", staged_model),
            "target_payload": (target_payload_path, "model_dir", staged_model),
            "history": (history_path, "output_dir", staged_output),
            "rank_selection": (rank_selection_path, "output_dir", staged_output),
            "sanitized_config": (sanitized_config_path, "output_dir", staged_output),
            "split_selection": (split_selection_path, "output_dir", staged_output),
        }
        _write_json(
            artifact_manifest_path,
            {
                "baseline_id": config.baseline_id,
                "split_column": config.split_column,
                "seed": int(config.seed),
                "artifact_roots": {
                    "model_dir": "model_dir",
                    "output_dir": "output_dir",
                },
                "artifacts": {
                    name: _artifact_record(path, root, root_path)
                    for name, (path, root, root_path) in artifacts.items()
                },
            },
        )
        _promote_directories(
            staged_model,
            model_dir,
            staged_output,
            output_dir,
            production_mode=bool(config.production_mode),
        )
    except Exception:
        if staged_output is not None:
            if config.production_mode:
                safe_remove_e11_path(Path.cwd(), staged_output, kind="outputs")
            else:
                shutil.rmtree(staged_output, ignore_errors=True)
        if staged_model is not None:
            if config.production_mode:
                safe_remove_e11_path(Path.cwd(), staged_model, kind="models")
            else:
                shutil.rmtree(staged_model, ignore_errors=True)
        raise

    return SpectralBaselineTrainingResult(
        checkpoint_path=model_dir / checkpoint_path.name,
        normalization_path=model_dir / normalization_path.name,
        history_path=output_dir / history_path.name,
        artifact_manifest_path=output_dir / artifact_manifest_path.name,
        target_payload_path=model_dir / target_payload_path.name,
        rank_selection_path=output_dir / rank_selection_path.name,
        split_selection_path=output_dir / split_selection_path.name,
        sanitized_config_path=output_dir / sanitized_config_path.name,
    )


__all__ = [
    "SpectralBaselineTrainingConfig",
    "SpectralBaselineTrainingResult",
    "masked_parameter_mse",
    "train_spectral_baseline_split",
]
