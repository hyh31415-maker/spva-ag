from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch

from spva_ag.models.plain_mlp import build_plain_all_feature_mlp
from spva_ag.training.dataset import (
    SPVAAgModelView,
    load_fit_view,
    load_model_view,
    load_serving_view,
)
from spva_ag.training.runner import (
    SPVAAgTrainingConfig,
    SPVAAgTrainingResult,
    FIT_TARGET_ROLES,
    _band_metrics_for_split,
    _batches,
    _depth_metrics_for_split,
    _device,
    _evaluate_loss,
    _fit_only_log_targets,
    _load_clean_initializer,
    _loss_kwargs,
    _normalization_payload,
    _predict_log,
    _profile_metrics_for_split,
    _restore_best_state,
    _sample_weight_vector,
    _set_seed,
    _slope_metrics_for_split,
    _split_positions,
    _vertical_pair_local_indices,
    _vertical_pair_loss_for_split,
    _window_slope,
)
from spva_ag.training.losses import spectral_masked_loss_spva
from spva_ag.training.transforms import (
    TrainFoldStandardizer,
    inverse_log_predictions,
    make_log_targets,
    masked_regression_metrics,
)


@dataclass(frozen=True)
class PlainMLPTrainingConfig(SPVAAgTrainingConfig):
    model_hidden_dims: tuple[int, ...] = (512, 512, 384)
    model_dropout: float = 0.10
    model_layer_norm: bool = True
    fit_depth_scope: Literal["surface", "all_nonnegative"] = "all_nonnegative"

    def __post_init__(self) -> None:
        if self.fit_depth_scope not in {"surface", "all_nonnegative"}:
            raise ValueError(
                "Plain MLP fit depth scope must be 'surface' or 'all_nonnegative'"
            )


def effective_plain_fit_positions(
    depths_m: np.ndarray,
    positions: np.ndarray,
    depth_scope: str,
) -> np.ndarray:
    """Filter formal positions using the registered E12 finite-depth rules."""

    if depth_scope not in {"surface", "all_nonnegative"}:
        raise ValueError(
            "Plain MLP fit depth scope must be 'surface' or 'all_nonnegative'"
        )
    depths = np.asarray(depths_m, dtype=float)
    selected_positions = np.asarray(positions, dtype=int)
    selected_depths = depths[selected_positions]
    eligible = np.isfinite(selected_depths) & (selected_depths >= 0.0)
    if depth_scope == "surface":
        eligible &= selected_depths <= 20.0
    return selected_positions[eligible]


def _plain_model_config(config: PlainMLPTrainingConfig, n_wavelengths: int) -> dict[str, object]:
    return {
        "n_dynamic": 41,
        "n_static": 8,
        "n_input": 49,
        "n_wavelengths": int(n_wavelengths),
        "hidden_dims": [int(item) for item in config.model_hidden_dims],
        "dropout": float(config.model_dropout),
        "layer_norm": bool(config.model_layer_norm),
        "architecture": "direct_concatenated_all_feature_mlp",
        "uses_film": False,
        "uses_depth_residual_adapter": False,
        "uses_surface_protection_gate": False,
    }


def _write_plain_report(
    config: PlainMLPTrainingConfig,
    history: pd.DataFrame,
    metrics: pd.DataFrame,
    band_metrics_path: Path,
    slope_metrics_path: Path,
    depth_metrics_path: Path,
    profile_metrics_path: Path,
    path: Path,
) -> None:
    best = history.sort_values("validation_loss", ascending=True).head(1)
    lines = [
        "# Plain All-Feature MLP Baseline Report",
        "",
        "- baseline_id: plain_all_feature_mlp",
        "- architecture: direct concatenation of 41 dynamic and 8 static clean predictors",
        "- uses_film: false",
        "- uses_depth_residual_adapter: false",
        "- uses_surface_protection_gate: false",
        "- uses_observed_mask_only: true",
        f"- model_view_dir: {config.model_view_dir}",
        f"- split_column: {config.split_column if config.splits_table else 'random_fraction'}",
        f"- epochs_run: {len(history)}",
        f"- best_epoch: {int(best['epoch'].iloc[0]) if not best.empty else 'unavailable'}",
        f"- best_validation_loss: {float(best['validation_loss'].iloc[0]) if not best.empty else 'unavailable'}",
        f"- band_metrics: {band_metrics_path}",
        f"- slope_metrics: {slope_metrics_path}",
        f"- depth_metrics: {depth_metrics_path}",
        f"- profile_metrics: {profile_metrics_path}",
        "",
        "## Metrics",
        "```csv",
        metrics.to_csv(index=False).strip(),
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def train_plain_all_feature_mlp(config: PlainMLPTrainingConfig) -> SPVAAgTrainingResult:
    _set_seed(config.seed)
    output_dir = Path(config.output_dir)
    model_dir = Path(config.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    device = _device(config.device)

    serving_view = load_serving_view(config.model_view_dir)
    splits = _split_positions(
        serving_view.samples["sample_id"], config, samples=serving_view.samples
    )
    fit_positions = np.concatenate([splits[role] for role in FIT_TARGET_ROLES])
    fit_view = load_fit_view(
        serving_view,
        serving_view.samples.iloc[fit_positions]["sample_id"].astype(str).tolist(),
    )
    fit_values = np.full(
        (len(serving_view.samples), len(serving_view.wavelengths)),
        np.nan,
        dtype=np.float32,
    )
    fit_observed_mask = np.zeros_like(fit_values, dtype=bool)
    fit_values[fit_positions] = fit_view.values
    fit_observed_mask[fit_positions] = fit_view.training_mask
    view = SPVAAgModelView(
        samples=serving_view.samples,
        dynamic=serving_view.dynamic,
        static=serving_view.static,
        values=fit_values,
        observed_mask=fit_observed_mask,
        wavelengths=serving_view.wavelengths,
        dynamic_features=serving_view.dynamic_features,
        static_features=serving_view.static_features,
    )
    dynamic_standardizer = TrainFoldStandardizer.fit(view.dynamic, splits["train"])
    static_standardizer = TrainFoldStandardizer.fit(view.static, splits["train"])
    x_dynamic = dynamic_standardizer.transform(view.dynamic)
    x_static = static_standardizer.transform(view.static)
    fit_splits = {role: splits[role] for role in FIT_TARGET_ROLES}
    y_log, mask = _fit_only_log_targets(
        view.values,
        view.observed_mask,
        fit_splits,
    )
    sample_weight_kwargs = (
        {"samples": view.samples} if config.sample_group_weighting else {}
    )
    sample_weight = _sample_weight_vector(
        view.values,
        mask,
        view.wavelengths,
        fit_splits,
        config,
        len(view.samples),
        **sample_weight_kwargs,
    )
    tensors = {
        "dynamic": torch.from_numpy(x_dynamic),
        "static": torch.from_numpy(x_static),
        "target": torch.from_numpy(y_log),
        "mask": torch.from_numpy(mask),
        "wavelengths": torch.from_numpy(view.wavelengths.astype(np.float32)),
    }
    if sample_weight is not None:
        tensors["sample_weight"] = torch.from_numpy(sample_weight.astype(np.float32))
    vertical_pairs = {
        role: _vertical_pair_local_indices(
            view.samples,
            fit_splits[role],
            mask[fit_splits[role]],
            config,
            seed=int(config.seed) + offset,
        )
        for offset, role in enumerate(FIT_TARGET_ROLES)
    }
    model_config = _plain_model_config(config, len(view.wavelengths))
    model = build_plain_all_feature_mlp(model_config)
    initialization = _load_clean_initializer(model, config.initializer_model_path)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history_rows = []
    best_state: dict[str, torch.Tensor] | None = None
    best_validation = float("inf")
    epochs_without_improvement = 0
    for epoch in range(1, int(config.max_epochs) + 1):
        model.train()
        train_losses = []
        loss_parts: dict[str, float] = {}
        for batch in _batches(
            splits["train"],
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
                sample_weight=tensors["sample_weight"][idx].to(device)
                if "sample_weight" in tensors
                else None,
            )
            vertical_loss = _vertical_pair_loss_for_split(
                model,
                tensors,
                splits["train"],
                vertical_pairs.get("train", np.empty((0, 2), dtype=np.int64)),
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

        validation_loss = _evaluate_loss(model, tensors, splits["validation"], config, device)
        with torch.no_grad():
            validation_vertical_loss = _vertical_pair_loss_for_split(
                model,
                tensors,
                splits["validation"],
                vertical_pairs.get("validation", np.empty((0, 2), dtype=np.int64)),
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
                "train_loss": float(np.mean(train_losses)) if train_losses else float("nan"),
                "validation_loss": validation_loss,
                "mse_loss_last_batch": loss_parts.get("mse_loss", float("nan")),
                "smooth_loss_last_batch": loss_parts.get("smooth_loss", float("nan")),
                "monotonic_loss_last_batch": loss_parts.get("monotonic_loss", float("nan")),
                "adjacent_delta_loss_last_batch": loss_parts.get(
                    "adjacent_delta_loss",
                    float("nan"),
                ),
                "keyband_loss_last_batch": loss_parts.get("keyband_loss", float("nan")),
                "slope_loss_last_batch": loss_parts.get("slope_loss", float("nan")),
                "vertical_pair_loss_last_batch": loss_parts.get(
                    "vertical_pair_loss",
                    float("nan"),
                ),
                "validation_vertical_pair_loss": float(validation_vertical_loss.detach().cpu())
                if validation_vertical_loss is not None
                else float("nan"),
                "sample_weight_mean": float(np.nanmean(sample_weight[splits["train"]]))
                if sample_weight is not None
                else 1.0,
                "sample_weight_max": float(np.nanmax(sample_weight[splits["train"]]))
                if sample_weight is not None
                else 1.0,
            }
        )
        if validation_loss < best_validation:
            best_validation = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= int(config.patience):
            break
    _restore_best_state(model, best_state)

    view = load_model_view(config.model_view_dir)
    if not view.samples["sample_id"].astype(str).equals(
        serving_view.samples["sample_id"].astype(str)
    ):
        raise ValueError("Post-selection target view sample order differs from serving view")
    y_log, mask = make_log_targets(view.values, view.observed_mask)
    tensors["target"] = torch.from_numpy(y_log)
    tensors["mask"] = torch.from_numpy(mask)

    train_mean = np.nanmean(
        np.where(mask[splits["train"]], view.values[splits["train"]], np.nan),
        axis=0,
    )
    train_mean = np.where(np.isfinite(train_mean), train_mean, 0.0)
    metric_rows = []
    band_rows = []
    slope_rows = []
    depth_rows = []
    profile_rows = []
    train_slope_means = {}
    for label, start_nm, end_nm in [("S275-295", 275, 295), ("S380-443", 380, 443)]:
        train_slope = _window_slope(
            view.values[splits["train"]],
            mask[splits["train"]],
            view.wavelengths,
            start_nm,
            end_nm,
        )
        train_slope_means[label] = (
            float(np.nanmean(train_slope)) if np.isfinite(train_slope).any() else float("nan")
        )
    for split_name, positions in splits.items():
        if positions.size == 0:
            continue
        pred_log = _predict_log(model, tensors, positions, config, device)
        pred = inverse_log_predictions(pred_log)
        true = view.values[positions]
        split_mask = mask[positions]
        metrics = masked_regression_metrics(true, pred, split_mask, baseline=train_mean)
        metric_rows.append({"split": split_name, "n_samples": int(len(positions)), **metrics})
        band_rows.extend(
            _band_metrics_for_split(
                split_name,
                true,
                pred,
                split_mask,
                view.wavelengths,
                train_mean,
            )
        )
        slope_rows.extend(
            _slope_metrics_for_split(
                split_name,
                true,
                pred,
                split_mask,
                view.wavelengths,
                train_slope_means,
            )
        )
        depth_rows.extend(
            _depth_metrics_for_split(
                split_name,
                true,
                pred,
                split_mask,
                pd.to_numeric(view.samples.iloc[positions]["depth_m"], errors="coerce").to_numpy(
                    dtype=float
                ),
                train_mean,
            )
        )
        profile_rows.extend(
            _profile_metrics_for_split(
                split_name,
                view.samples.iloc[positions].reset_index(drop=True),
                true,
                pred,
                split_mask,
                train_mean,
            )
        )

    model_path = model_dir / "plain_all_feature_mlp_state.pt"
    normalization_path = model_dir / "normalization.json"
    history_path = output_dir / "training_history.csv"
    metrics_path = output_dir / "split_metrics.csv"
    band_metrics_path = output_dir / "band_metrics.csv"
    slope_metrics_path = output_dir / "slope_metrics.csv"
    depth_metrics_path = output_dir / "depth_bin_metrics.csv"
    profile_metrics_path = output_dir / "profile_metrics.csv"
    report_path = output_dir / "training_report.md"
    torch.save(
        {
            "model_family": "plain_all_feature_mlp",
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "model_config": model_config,
            "initialization": initialization,
            "dynamic_features": view.dynamic_features,
            "static_features": view.static_features,
            "wavelengths": view.wavelengths.tolist(),
        },
        model_path,
    )
    normalization_path.write_text(
        json.dumps(
            _normalization_payload(
                dynamic_standardizer,
                static_standardizer,
                view.dynamic_features,
                view.static_features,
                ablation_policy=None,
                disabled_dynamic_features=(),
                disabled_dynamic_fill_values={},
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    history = pd.DataFrame(history_rows)
    metrics = pd.DataFrame(metric_rows)
    band_metrics = pd.DataFrame(band_rows)
    slope_metrics = pd.DataFrame(slope_rows)
    depth_metrics = pd.DataFrame(depth_rows)
    profile_metrics = pd.DataFrame(profile_rows)
    history.to_csv(history_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    band_metrics.to_csv(band_metrics_path, index=False)
    slope_metrics.to_csv(slope_metrics_path, index=False)
    depth_metrics.to_csv(depth_metrics_path, index=False)
    profile_metrics.to_csv(profile_metrics_path, index=False)
    _write_plain_report(
        config,
        history,
        metrics,
        band_metrics_path,
        slope_metrics_path,
        depth_metrics_path,
        profile_metrics_path,
        report_path,
    )
    return SPVAAgTrainingResult(
        model_path=model_path,
        normalization_path=normalization_path,
        history_path=history_path,
        metrics_path=metrics_path,
        band_metrics_path=band_metrics_path,
        slope_metrics_path=slope_metrics_path,
        depth_metrics_path=depth_metrics_path,
        profile_metrics_path=profile_metrics_path,
        report_path=report_path,
    )


__all__ = [
    "PlainMLPTrainingConfig",
    "effective_plain_fit_positions",
    "train_plain_all_feature_mlp",
]
