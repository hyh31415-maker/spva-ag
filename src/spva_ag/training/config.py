from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spva_ag.models.spva_ag_v1 import SPVA_AG_V1_PREDICTION_LOG_CLIP
from spva_ag.training.plain_mlp import PlainMLPTrainingConfig
from spva_ag.training.runner import SPVAAgTrainingConfig


def _tuple_ints(value: object, default: tuple[int, ...]) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        return default
    return tuple(int(item) for item in value)


def _tuple_windows(
    value: object,
    default: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, (list, tuple)):
        return default
    return tuple((int(item[0]), int(item[1])) for item in value)  # type: ignore[index]


def _first_scalar(value: object, default: float) -> float:
    if isinstance(value, (list, tuple)):
        return float(value[0]) if value else float(default)
    if value is None:
        return float(default)
    return float(value)


def config_from_yaml(payload: Mapping[str, Any]) -> SPVAAgTrainingConfig:
    inputs = payload.get("inputs", {})
    training = payload.get("training", {})
    outputs = payload.get("outputs", {})
    split = payload.get("split", {})
    model = payload.get("model", {}) or {}
    initializer = payload.get("initializer", {}) or {}
    loss = payload.get("loss", {}) or {}
    inference = payload.get("inference", {}) or {}
    execution = payload.get("execution", {}) or {}
    feature_ablation = payload.get("feature_ablation", {}) or {}
    vertical_pair = loss.get("vertical_pair", {}) or {}
    vertical_pair_enabled = bool(vertical_pair.get("enabled", False))
    high_value = loss.get("high_value_weighted_loss", {}) or {}
    sample_group_weighting = loss.get("sample_group_weighting", {}) or {}
    high_value_enabled = bool(high_value.get("enabled", False))
    clip = execution.get(
        "prediction_log_clip",
        inference.get("prediction_log_clip", list(SPVA_AG_V1_PREDICTION_LOG_CLIP)),
    )
    validation_policy = split.get("validation_policy", training.get("validation_policy", "use_split_labels"))
    validation_fraction = split.get("validation_fraction", training.get("validation_fraction", 0.15))
    validation_seed = split.get("validation_seed", training.get("validation_seed", 0))
    return SPVAAgTrainingConfig(
        model_view_dir=inputs.get("model_view_dir", "data/local_model_views/window_275_500"),
        splits_table=inputs.get("splits_table"),
        split_column=split.get("column", "random"),
        train_label=split.get("train_label", "train"),
        validation_label=split.get("validation_label", "validation"),
        test_label=split.get("test_label", "test"),
        validation_policy=str(validation_policy),
        output_dir=outputs.get("reports", "outputs/reports/spva_ag_v1"),
        model_dir=outputs.get("models", "models/spva_ag_v1"),
        max_epochs=int(training.get("max_epochs", 50)),
        patience=int(training.get("patience", 10)),
        batch_size=int(training.get("batch_size", 4096)),
        learning_rate=float(training.get("learning_rate", 1.0e-3)),
        weight_decay=float(training.get("weight_decay", 1.0e-4)),
        validation_fraction=float(validation_fraction),
        validation_seed=int(validation_seed),
        leakage_component_column=split.get("leakage_component_column"),
        sample_group_weighting=bool(sample_group_weighting.get("enabled", False)),
        sample_group_column=str(
            sample_group_weighting.get("group_column", "sample_group_id")
        ),
        sample_group_weight_column=str(
            sample_group_weighting.get("weight_column", "sample_group_weight")
        ),
        seed=int(training.get("seed", 42)),
        masked_mse_weight=float(loss.get("masked_mse_weight", 1.0)),
        smoothness_weight=float(
            training.get(
                "smoothness_weight",
                loss.get("smoothness_second_difference_weight", loss.get("smoothness_weight", 0.015)),
            )
        ),
        monotonic_nonincreasing_weight=float(loss.get("monotonic_nonincreasing_weight", 0.0)),
        adjacent_delta_upper_weight=float(loss.get("adjacent_delta_upper_weight", 0.0)),
        adjacent_delta_upper_bound=float(loss.get("adjacent_delta_upper_bound", 0.055)),
        keyband_magnitude_weight=float(loss.get("keyband_magnitude_weight", 0.0)),
        slope_loss_weight=float(loss.get("slope_loss_weight", 0.0)),
        wavelength_weighting=str(loss.get("wavelength_weighting", "uniform")),
        uv_boost_weight=float(loss.get("uv_boost_weight", 1.5)),
        keyband_wavelengths=_tuple_ints(
            loss.get("keyband_wavelengths"),
            (275, 295, 350, 380, 400, 412, 443, 500),
        ),
        slope_windows=_tuple_windows(loss.get("slope_windows"), ((275, 295), (380, 443))),
        slope_min_observed=int(loss.get("slope_min_observed", 6)),
        high_value_weighted=high_value_enabled,
        high_value_bands=_tuple_ints(
            high_value.get("bands", high_value.get("target_bands")),
            (275, 295, 350, 380, 400, 443),
        ),
        high_value_top_quantile=float(high_value.get("top_quantile", 0.85)),
        high_value_weight=_first_scalar(high_value.get("weight", high_value.get("weight_grid")), 3.0),
        high_value_min_observed=int(high_value.get("min_observed", 10)),
        vertical_pair_weight=(
            float(vertical_pair.get("weight", 0.0)) if vertical_pair_enabled else 0.0
        ),
        vertical_pair_batch_size=int(vertical_pair.get("pair_batch_size", 512)),
        vertical_pair_min_depth_separation_m=float(
            vertical_pair.get("min_depth_separation_m", 20.0)
        ),
        vertical_pair_min_common_wavelengths=int(vertical_pair.get("min_common_wavelengths", 20)),
        vertical_pair_max_pairs_per_split=vertical_pair.get("max_pairs_per_split", 20000),
        enforce_monotonic_log_spectrum=bool(inference.get("enforce_monotonic_log_spectrum", True)),
        prediction_log_clip_min=float(clip[0]),
        prediction_log_clip_max=float(clip[1]),
        model_residual_bound_log_units=float(model.get("residual_bound_log_units", 0.35)),
        model_static_integration=str(model.get("static_integration", "film")),
        model_residual_mode=str(model.get("residual_mode", "bounded")),
        model_depth_gate_mode=str(model.get("depth_gate_mode", "surface_protected")),
        initializer_model_path=initializer.get("path"),
        device=str(training.get("device", "auto")),
        ablation_policy=feature_ablation.get("policy"),
        disabled_dynamic_features=tuple(feature_ablation.get("disabled_dynamic_features", []) or []),
        disabled_dynamic_fill_values=dict(feature_ablation.get("disabled_dynamic_fill_values", {}) or {}),
    )


def plain_mlp_config_from_yaml(payload: Mapping[str, Any]) -> PlainMLPTrainingConfig:
    """Parse the standard plain trainer shape, including its explicit fit scope."""

    base = config_from_yaml(payload)
    model = payload.get("model", {}) or {}
    plain = payload.get("plain_mlp", {}) or {}
    return PlainMLPTrainingConfig(
        **base.__dict__,
        model_hidden_dims=_tuple_ints(
            plain.get("hidden_dims", model.get("plain_hidden_dims")),
            (512, 512, 384),
        ),
        model_dropout=float(plain.get("dropout", model.get("plain_dropout", 0.10))),
        model_layer_norm=bool(
            plain.get("layer_norm", model.get("plain_layer_norm", True))
        ),
        fit_depth_scope=str(plain.get("fit_depth_scope", "all_nonnegative")),  # type: ignore[arg-type]
    )


__all__ = ["config_from_yaml", "plain_mlp_config_from_yaml"]
