"""Fit-only E12 trainers that never materialize formal-test target rows."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd
import torch
import yaml

from spva_ag.experiments.e12_contract import (
    E12_EXPERIMENT_ID,
    E12_FIT_MODEL_FILES,
    E12_FIT_REPORT_FILES,
    E12_PLAIN_HIDDEN_DIMS,
    E12_PLAIN_PARAMETER_COUNT,
)
from spva_ag.models.plain_mlp import build_plain_all_feature_mlp
from spva_ag.models.spva_ag_v1 import build_spva_ag_v1
from spva_ag.training.config import config_from_yaml
from spva_ag.training.dataset import (
    SPVAAgFitView,
    SPVAAgServingView,
    TargetStoreQuery,
    load_fit_view,
    load_serving_view,
)
from spva_ag.training.feature_ablation import (
    TRAINING_CONSTANT_BEFORE_FIT,
    resolve_disabled_dynamic_fill_values,
    validate_disabled_dynamic_features,
)
from spva_ag.training.losses import spectral_masked_loss_spva
from spva_ag.training.plain_mlp import effective_plain_fit_positions
from spva_ag.training.runner import (
    SPVAAgTrainingConfig,
    _batches,
    _device,
    _evaluate_loss,
    _load_clean_initializer,
    _loss_kwargs,
    _model_config_from_standardization,
    _normalization_payload,
    _sample_weight_vector,
    _set_seed,
    _split_positions,
    _vertical_pair_local_indices,
    _vertical_pair_loss_for_split,
    stable_profile_keys_v1_implementation_sha256,
)
from spva_ag.training.transforms import TrainFoldStandardizer, make_log_targets


TrainerFamily = Literal["spva", "plain_mlp"]
PlainDepthScope = Literal["surface", "all_nonnegative"]


@dataclass(frozen=True)
class E12FitTrainingConfig(SPVAAgTrainingConfig):
    trainer_family: TrainerFamily = "spva"
    variant_id: str = "fit_only"
    plain_depth_scope: PlainDepthScope = "all_nonnegative"
    plain_hidden_dims: tuple[int, ...] = E12_PLAIN_HIDDEN_DIMS
    plain_dropout: float = 0.10
    plain_layer_norm: bool = True
    source_config_sha256: str | None = None
    experiment_id: str = E12_EXPERIMENT_ID

    def __post_init__(self) -> None:
        if self.trainer_family not in {"spva", "plain_mlp"}:
            raise ValueError("E12 trainer family must be 'spva' or 'plain_mlp'")
        if self.plain_depth_scope not in {"surface", "all_nonnegative"}:
            raise ValueError(
                "E12 plain depth scope must be 'surface' or 'all_nonnegative'"
            )
        if self.experiment_id != E12_EXPERIMENT_ID:
            raise ValueError(f"E12 experiment_id must be {E12_EXPERIMENT_ID}")
        if self.source_config_sha256 is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.source_config_sha256
        ):
            raise ValueError("E12 source config SHA-256 must be a lowercase digest")
        if self.trainer_family == "plain_mlp":
            if tuple(self.plain_hidden_dims) != E12_PLAIN_HIDDEN_DIMS:
                raise ValueError(
                    f"E12 plain hidden widths must be {E12_PLAIN_HIDDEN_DIMS}"
                )
            if float(self.vertical_pair_weight) != 0.0:
                raise ValueError("E12 plain vertical-pair weight must be zero")


@dataclass(frozen=True)
class E12FitTrainingResult:
    model_path: Path
    normalization_path: Path
    history_path: Path
    fit_partition_path: Path
    sanitized_config_path: Path
    report_path: Path
    artifact_manifest_path: Path


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(
        _jsonable(payload), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sanitized_config(config: E12FitTrainingConfig) -> dict[str, Any]:
    payload = asdict(config)
    payload["output_dir"] = "<output_dir>"
    payload["model_dir"] = "<model_dir>"
    for field_name in ("model_view_dir", "splits_table", "initializer_model_path"):
        value = payload.get(field_name)
        if value is not None and Path(value).is_absolute():
            payload[field_name] = "<redacted-absolute-path>"
    return _jsonable(payload)


def parse_e12_fit_config(
    source: Mapping[str, Any] | str | Path,
    *,
    trainer_family: TrainerFamily | None = None,
) -> E12FitTrainingConfig:
    """Parse the one E12 fit config shape used by both trainer families."""

    if isinstance(source, Mapping):
        payload = dict(source)
        source_hash = None
    else:
        path = Path(source)
        raw = path.read_bytes()
        payload = yaml.safe_load(raw.decode("utf-8")) or {}
        source_hash = hashlib.sha256(raw).hexdigest()
    base = config_from_yaml(payload)
    e12 = payload.get("e12_fit", {}) or {}
    plain = payload.get("plain_mlp", {}) or {}
    declared_family = e12.get("trainer_family")
    if trainer_family is not None:
        if declared_family is None or str(declared_family) != str(trainer_family):
            raise ValueError(
                "E12 trainer_family override must match the source config"
            )
    family = str(declared_family or trainer_family or "spva")
    return E12FitTrainingConfig(
        **asdict(base),
        trainer_family=family,  # type: ignore[arg-type]
        variant_id=str(e12.get("variant_id", "fit_only")),
        plain_depth_scope=str(
            e12.get("plain_depth_scope", plain.get("fit_depth_scope", "all_nonnegative"))
        ),  # type: ignore[arg-type]
        plain_hidden_dims=tuple(
            int(item) for item in plain.get("hidden_dims", E12_PLAIN_HIDDEN_DIMS)
        ),
        plain_dropout=float(plain.get("dropout", 0.10)),
        plain_layer_norm=bool(plain.get("layer_norm", True)),
        source_config_sha256=source_hash or e12.get("source_config_sha256"),
        experiment_id=str(e12.get("experiment_id", E12_EXPERIMENT_ID)),
    )


def _partition_record(
    serving: SPVAAgServingView,
    positions: np.ndarray,
) -> dict[str, Any]:
    ordered_positions = np.asarray(positions, dtype=int)
    sample_ids = serving.samples.iloc[ordered_positions]["sample_id"].astype(str).tolist()
    return {
        "count": int(len(ordered_positions)),
        "positions_sha256": _sha256_json(ordered_positions.tolist()),
        "sample_ids_sha256": _sha256_json(sample_ids),
    }


def _effective_positions(
    serving: SPVAAgServingView,
    formal: dict[str, np.ndarray],
    config: E12FitTrainingConfig,
) -> dict[str, np.ndarray]:
    if config.trainer_family == "spva":
        effective = {
            "train": np.asarray(formal["train"], dtype=int),
            "validation": np.asarray(formal["validation"], dtype=int),
        }
    else:
        depths = pd.to_numeric(serving.samples.get("depth_m"), errors="coerce").to_numpy(
            dtype=float
        )
        effective = {
            "train": effective_plain_fit_positions(
                depths, formal["train"], config.plain_depth_scope
            ),
            "validation": effective_plain_fit_positions(
                depths, formal["validation"], "surface"
            ),
        }
    for name, positions in effective.items():
        if positions.size == 0:
            raise ValueError(
                f"review_required: effective E12 {name} partition is empty"
            )
    return effective


def _validate_formal_partition_identity(
    serving: SPVAAgServingView,
    formal: Mapping[str, np.ndarray],
    config: E12FitTrainingConfig,
) -> None:
    if config.splits_table is None:
        raise ValueError("E12 formal split identity requires a split table")
    split_frame = pd.read_parquet(
        config.splits_table,
        columns=["sample_id", config.split_column],
    )
    split_ids = split_frame["sample_id"].astype(str)
    serving_ids = serving.samples["sample_id"].astype(str)
    allowed_labels = {
        str(config.train_label),
        str(config.validation_label),
        str(config.test_label),
    }
    labels = split_frame[config.split_column].astype(str)
    invalid_labels = sorted(set(labels) - allowed_labels)
    if (
        split_ids.duplicated().any()
        or len(split_ids) != len(serving_ids)
        or set(split_ids) != set(serving_ids)
        or invalid_labels
    ):
        raise ValueError(
            "E12 formal split identity must contain exactly the serving IDs "
            "and registered labels"
        )

    expected_positions = set(range(len(serving_ids)))
    seen: set[int] = set()
    for name in ("train", "validation", "test"):
        positions = np.asarray(formal.get(name, np.empty(0, dtype=int)), dtype=int)
        current = positions.tolist()
        if not current or len(set(current)) != len(current):
            raise ValueError(
                "E12 formal split identity requires nonempty unique partitions"
            )
        if any(position < 0 or position >= len(serving_ids) for position in current):
            raise ValueError("E12 formal split identity contains an invalid position")
        if seen.intersection(current):
            raise ValueError("E12 formal split identity partitions must be disjoint")
        seen.update(current)
    if seen != expected_positions:
        raise ValueError(
            "E12 formal split identity partitions must cover the serving view"
        )


def _fit_partition_payload(
    serving: SPVAAgServingView,
    formal: dict[str, np.ndarray],
    effective: dict[str, np.ndarray],
    config: E12FitTrainingConfig,
) -> dict[str, Any]:
    return {
        "schema_version": "e12_fit_partition_v1",
        "split_column": config.split_column,
        "trainer_family": config.trainer_family,
        "training_scope": (
            "formal_train_validation"
            if config.trainer_family == "spva"
            else config.plain_depth_scope
        ),
        "validation_scope": (
            "formal_validation" if config.trainer_family == "spva" else "surface"
        ),
        "formal": {
            name: _partition_record(serving, positions)
            for name, positions in formal.items()
        },
        "effective": {
            name: _partition_record(serving, positions)
            for name, positions in effective.items()
        },
    }


def _compact_fit_view(
    serving: SPVAAgServingView,
    effective: dict[str, np.ndarray],
    *,
    target_store_query: TargetStoreQuery | None,
) -> tuple[SPVAAgFitView, dict[str, np.ndarray]]:
    train_ids = serving.samples.iloc[effective["train"]]["sample_id"].astype(str).tolist()
    validation_ids = (
        serving.samples.iloc[effective["validation"]]["sample_id"].astype(str).tolist()
    )
    requested = [*train_ids, *validation_ids]
    if len(set(requested)) != len(requested):
        raise ValueError("E12 effective train and validation IDs must be disjoint")
    fit_view = load_fit_view(
        serving,
        requested,
        target_store_query=target_store_query,
    )
    compact = {
        "train": np.arange(len(train_ids), dtype=int),
        "validation": np.arange(len(train_ids), len(requested), dtype=int),
    }
    for name, positions in compact.items():
        if not fit_view.training_mask[positions].any():
            raise ValueError(
                f"review_required: effective E12 {name} target support is empty"
            )
    return fit_view, compact


def _plain_model_config(config: E12FitTrainingConfig, n_wavelengths: int) -> dict[str, Any]:
    return {
        "n_dynamic": 41,
        "n_static": 8,
        "n_input": 49,
        "n_wavelengths": int(n_wavelengths),
        "hidden_dims": list(config.plain_hidden_dims),
        "dropout": float(config.plain_dropout),
        "layer_norm": bool(config.plain_layer_norm),
        "architecture": "direct_concatenated_all_feature_mlp",
        "uses_film": False,
        "uses_depth_residual_adapter": False,
        "uses_surface_protection_gate": False,
    }


def _prepare_output_dirs(config: E12FitTrainingConfig) -> tuple[Path, Path]:
    output_dir = Path(config.output_dir)
    model_dir = Path(config.model_dir)
    for path in (output_dir, model_dir):
        if path.exists():
            raise FileExistsError(
                f"Fresh E12 fit artifact directory already exists: {path.name}"
            )
    output_dir.mkdir(parents=True)
    try:
        model_dir.mkdir(parents=True)
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise
    return output_dir, model_dir


def _artifact_record(path: Path, root_name: str, root: Path) -> dict[str, Any]:
    return {
        "root": root_name,
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": _sha256_file(path),
        "bytes": int(path.stat().st_size),
    }


def _train_fit_only(
    config: E12FitTrainingConfig,
    *,
    expected_family: TrainerFamily,
    target_store_query: TargetStoreQuery | None,
    expected_plain_parameter_count: int = E12_PLAIN_PARAMETER_COUNT,
) -> E12FitTrainingResult:
    if config.trainer_family != expected_family:
        raise ValueError(
            f"E12 config trainer_family={config.trainer_family!r} cannot use "
            f"the {expected_family!r} trainer"
        )
    _set_seed(config.seed)
    output_dir, model_dir = _prepare_output_dirs(config)
    try:
        device = _device(config.device)
        serving = load_serving_view(config.model_view_dir)
        formal = _split_positions(
            serving.samples["sample_id"], config, samples=serving.samples
        )
        _validate_formal_partition_identity(serving, formal, config)
        effective = _effective_positions(serving, formal, config)
        partition_payload = _fit_partition_payload(
            serving, formal, effective, config
        )
        fit_view, compact = _compact_fit_view(
            serving,
            effective,
            target_store_query=target_store_query,
        )

        ablation_policy = (
            None if config.ablation_policy is None else str(config.ablation_policy).strip() or None
        )
        if ablation_policy not in {None, TRAINING_CONSTANT_BEFORE_FIT}:
            raise ValueError(f"Unknown feature ablation policy: {ablation_policy}")
        disabled_features = validate_disabled_dynamic_features(
            fit_view.dynamic_features, config.disabled_dynamic_features
        )
        disabled_fill_values = resolve_disabled_dynamic_fill_values(
            fit_view.dynamic_features,
            disabled_features,
            config.disabled_dynamic_fill_values,
        )
        if ablation_policy is None and disabled_fill_values:
            raise ValueError(
                "disabled_dynamic_fill_values requires "
                "ablation_policy=training_constant_before_fit"
            )
        dynamic_values = np.array(fit_view.dynamic, copy=True)
        if ablation_policy == TRAINING_CONSTANT_BEFORE_FIT:
            for feature, fill_value in disabled_fill_values.items():
                dynamic_values[:, fit_view.dynamic_features.index(feature)] = fill_value

        dynamic_standardizer = TrainFoldStandardizer.fit(
            dynamic_values, compact["train"]
        )
        static_standardizer = TrainFoldStandardizer.fit(
            fit_view.static, compact["train"]
        )
        x_dynamic = dynamic_standardizer.transform(dynamic_values)
        x_static = static_standardizer.transform(fit_view.static)
        y_log, mask = make_log_targets(fit_view.values, fit_view.training_mask)
        sample_weight_kwargs = (
            {"samples": fit_view.samples}
            if bool(getattr(config, "sample_group_weighting", False))
            else {}
        )
        sample_weight = _sample_weight_vector(
            fit_view.values,
            mask,
            fit_view.wavelengths,
            compact,
            config,
            len(fit_view.samples),
            **sample_weight_kwargs,
        )
        tensors: dict[str, torch.Tensor] = {
            "dynamic": torch.from_numpy(x_dynamic),
            "static": torch.from_numpy(x_static),
            "target": torch.from_numpy(y_log),
            "mask": torch.from_numpy(mask),
            "wavelengths": torch.from_numpy(fit_view.wavelengths.astype(np.float32)),
        }
        if sample_weight is not None:
            tensors["sample_weight"] = torch.from_numpy(sample_weight.astype(np.float32))
        vertical_pairs = {
            name: _vertical_pair_local_indices(
                fit_view.samples,
                positions,
                mask[positions],
                config,
                seed=int(config.seed) + offset,
            )
            for offset, (name, positions) in enumerate(compact.items())
        }

        if expected_family == "spva":
            model_config = _model_config_from_standardization(
                dynamic_standardizer, fit_view.dynamic_features, config
            )
            model = build_spva_ag_v1(model_config)
            model_family = "spva_ag_v1"
        else:
            model_config = _plain_model_config(config, len(fit_view.wavelengths))
            model = build_plain_all_feature_mlp(model_config)
            parameter_count = sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            )
            if parameter_count != int(expected_plain_parameter_count):
                raise ValueError(
                    "Plain model parameter count does not match the caller contract"
                )
            model_family = "plain_all_feature_mlp"
        initialization = _load_clean_initializer(model, config.initializer_model_path)
        model = model.to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        history_rows: list[dict[str, Any]] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_validation = float("inf")
        epochs_without_improvement = 0
        for epoch in range(1, int(config.max_epochs) + 1):
            model.train()
            train_losses: list[float] = []
            loss_parts: dict[str, float] = {}
            for batch in _batches(
                compact["train"],
                int(config.batch_size),
                shuffle=True,
                seed=int(config.seed) + epoch,
            ):
                idx = torch.as_tensor(batch, dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(
                    tensors["dynamic"][idx].to(device),
                    tensors["static"][idx].to(device),
                )
                loss, loss_parts = spectral_masked_loss_spva(
                    prediction,
                    tensors["target"][idx].to(device),
                    tensors["mask"][idx].to(device),
                    **_loss_kwargs(config, tensors["wavelengths"].to(device)),
                    sample_weight=(
                        tensors["sample_weight"][idx].to(device)
                        if "sample_weight" in tensors
                        else None
                    ),
                )
                vertical_loss = _vertical_pair_loss_for_split(
                    model,
                    tensors,
                    compact["train"],
                    vertical_pairs["train"],
                    config,
                    device,
                    seed=int(config.seed) + epoch + len(train_losses),
                )
                if vertical_loss is not None:
                    loss = loss + float(config.vertical_pair_weight) * vertical_loss
                    loss_parts = {
                        **loss_parts,
                        "vertical_pair_loss": float(vertical_loss.detach().cpu()),
                    }
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

            validation_loss = _evaluate_loss(
                model, tensors, compact["validation"], config, device
            )
            with torch.no_grad():
                validation_vertical_loss = _vertical_pair_loss_for_split(
                    model,
                    tensors,
                    compact["validation"],
                    vertical_pairs["validation"],
                    config,
                    device,
                    seed=int(config.seed) + epoch + 100_000,
                )
            if validation_vertical_loss is not None:
                validation_loss += float(config.vertical_pair_weight) * float(
                    validation_vertical_loss.detach().cpu()
                )
            history_rows.append(
                {
                    "epoch": epoch,
                    "train_loss": float(np.mean(train_losses)),
                    "validation_loss": validation_loss,
                    "mse_loss_last_batch": loss_parts.get("mse_loss", float("nan")),
                    "smooth_loss_last_batch": loss_parts.get(
                        "smooth_loss", float("nan")
                    ),
                    "monotonic_loss_last_batch": loss_parts.get(
                        "monotonic_loss", float("nan")
                    ),
                    "adjacent_delta_loss_last_batch": loss_parts.get(
                        "adjacent_delta_loss", float("nan")
                    ),
                    "keyband_loss_last_batch": loss_parts.get(
                        "keyband_loss", float("nan")
                    ),
                    "slope_loss_last_batch": loss_parts.get(
                        "slope_loss", float("nan")
                    ),
                    "vertical_pair_loss_last_batch": loss_parts.get(
                        "vertical_pair_loss", float("nan")
                    ),
                    "validation_vertical_pair_loss": (
                        float(validation_vertical_loss.detach().cpu())
                        if validation_vertical_loss is not None
                        else float("nan")
                    ),
                    "sample_weight_mean": (
                        float(np.nanmean(sample_weight[compact["train"]]))
                        if sample_weight is not None
                        else 1.0
                    ),
                    "sample_weight_max": (
                        float(np.nanmax(sample_weight[compact["train"]]))
                        if sample_weight is not None
                        else 1.0
                    ),
                }
            )
            if validation_loss < best_validation:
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
            raise RuntimeError("review_required: E12 fit retained no validation checkpoint")
        model.load_state_dict(best_state)
        model = model.cpu()

        train_mean = np.nanmean(
            np.where(
                mask[compact["train"]],
                fit_view.values[compact["train"]],
                np.nan,
            ),
            axis=0,
        )
        train_mean = np.where(np.isfinite(train_mean), train_mean, 0.0)
        sanitized = _sanitized_config(config)
        normalization = _normalization_payload(
            dynamic_standardizer,
            static_standardizer,
            fit_view.dynamic_features,
            fit_view.static_features,
            ablation_policy=ablation_policy,
            disabled_dynamic_features=disabled_features,
            disabled_dynamic_fill_values=disabled_fill_values,
        )
        normalization.update(
            {
                "fit_partition": partition_payload,
                "train_mean_ag": train_mean.tolist(),
            }
        )

        model_path = model_dir / "model_state.pt"
        normalization_path = model_dir / "normalization.json"
        history_path = output_dir / "training_history.csv"
        fit_partition_path = output_dir / "fit_partition.json"
        sanitized_config_path = output_dir / "sanitized_config.json"
        report_path = output_dir / "fit_report.md"
        artifact_manifest_path = output_dir / "artifact_manifest.json"
        torch.save(
            {
                "model_family": model_family,
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "config": sanitized,
                "initialization": initialization,
                "dynamic_features": fit_view.dynamic_features,
                "static_features": fit_view.static_features,
                "wavelengths": fit_view.wavelengths.tolist(),
                "fit_partition": partition_payload,
                "train_mean_ag": train_mean.tolist(),
                "seed": int(config.seed),
            },
            model_path,
        )
        _write_json(normalization_path, normalization)
        history = pd.DataFrame(history_rows)
        history.to_csv(history_path, index=False)
        _write_json(fit_partition_path, partition_payload)
        _write_json(sanitized_config_path, sanitized)
        report_path.write_text(
            "\n".join(
                [
                    "# E12 Fit-Only Training Report",
                    "",
                    f"- trainer_family: {config.trainer_family}",
                    f"- variant_id: {config.variant_id}",
                    f"- training_scope: {partition_payload['training_scope']}",
                    f"- validation_scope: {partition_payload['validation_scope']}",
                    f"- effective_train_rows: {len(compact['train'])}",
                    f"- effective_validation_rows: {len(compact['validation'])}",
                    *[
                        f"- formal_{name}_{field}: {record[field]}"
                        for name, record in partition_payload["formal"].items()
                        for field in (
                            "count",
                            "positions_sha256",
                            "sample_ids_sha256",
                        )
                    ],
                    *[
                        f"- effective_{name}_{field}: {record[field]}"
                        for name, record in partition_payload["effective"].items()
                        for field in (
                            "count",
                            "positions_sha256",
                            "sample_ids_sha256",
                        )
                    ],
                    f"- epochs_run: {len(history)}",
                    f"- best_validation_loss: {best_validation}",
                    "- target_access_boundary: sample-ID-filtered fit rows returned to Python only",
                    "- parquet_row_group_scan_absence_claimed: false",
                    "- formal_test_metrics_written: false",
                    "- predictions_written: false",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        artifacts = {
            "model_state": (model_path, "model_dir", model_dir),
            "normalization": (normalization_path, "model_dir", model_dir),
            "training_history": (history_path, "output_dir", output_dir),
            "fit_partition": (fit_partition_path, "output_dir", output_dir),
            "sanitized_config": (sanitized_config_path, "output_dir", output_dir),
            "fit_report": (report_path, "output_dir", output_dir),
        }
        _write_json(
            artifact_manifest_path,
            {
                "schema_version": "e12_fit_artifact_manifest_v1",
                "experiment_id": E12_EXPERIMENT_ID,
                "variant_id": config.variant_id,
                "trainer_family": config.trainer_family,
                "seed": int(config.seed),
                "stable_profile_keys_v1_source_sha256": (
                    stable_profile_keys_v1_implementation_sha256()
                ),
                "fit_partition_sha256": _sha256_file(fit_partition_path),
                "fit_partition": partition_payload,
                "artifacts": {
                    name: _artifact_record(path, root_name, root)
                    for name, (path, root_name, root) in artifacts.items()
                },
            },
        )
        if {path.name for path in output_dir.iterdir()} != E12_FIT_REPORT_FILES:
            raise RuntimeError("E12 fit report artifact membership mismatch")
        if {path.name for path in model_dir.iterdir()} != E12_FIT_MODEL_FILES:
            raise RuntimeError("E12 fit model artifact membership mismatch")
        return E12FitTrainingResult(
            model_path=model_path,
            normalization_path=normalization_path,
            history_path=history_path,
            fit_partition_path=fit_partition_path,
            sanitized_config_path=sanitized_config_path,
            report_path=report_path,
            artifact_manifest_path=artifact_manifest_path,
        )
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        shutil.rmtree(model_dir, ignore_errors=True)
        raise


def train_spva_ag_fit_only(
    config: E12FitTrainingConfig,
    *,
    target_store_query: TargetStoreQuery | None = None,
) -> E12FitTrainingResult:
    return _train_fit_only(
        config,
        expected_family="spva",
        target_store_query=target_store_query,
    )


def train_plain_mlp_fit_only(
    config: E12FitTrainingConfig,
    *,
    target_store_query: TargetStoreQuery | None = None,
    expected_parameter_count: int = E12_PLAIN_PARAMETER_COUNT,
) -> E12FitTrainingResult:
    return _train_fit_only(
        config,
        expected_family="plain_mlp",
        target_store_query=target_store_query,
        expected_plain_parameter_count=expected_parameter_count,
    )


__all__ = [
    "E12FitTrainingConfig",
    "E12FitTrainingResult",
    "parse_e12_fit_config",
    "train_plain_mlp_fit_only",
    "train_spva_ag_fit_only",
]
