from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
import hashlib
import inspect
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from spva_ag.models.spva_ag_v1 import SPVA_AG_V1_PREDICTION_LOG_CLIP, build_spva_ag_v1
from spva_ag.training.dataset import (
    SPVAAgModelView,
    load_fit_view,
    load_model_view,
    load_serving_view,
)
from spva_ag.training.feature_ablation import (
    TRAINING_CONSTANT_BEFORE_FIT,
    neutralize_dynamic_features,
    resolve_disabled_dynamic_fill_values,
    validate_disabled_dynamic_features,
)
from spva_ag.training.losses import spectral_masked_loss_spva, vertical_pair_delta_loss
from spva_ag.training.transforms import (
    TrainFoldStandardizer,
    inverse_log_predictions,
    make_log_targets,
    masked_regression_metrics,
)


FIT_TARGET_ROLES = ("train", "validation")


@dataclass(frozen=True)
class SPVAAgTrainingConfig:
    model_view_dir: str | Path
    output_dir: str | Path = "outputs/reports/spva_ag_v1"
    model_dir: str | Path = "models/spva_ag_v1"
    splits_table: str | Path | None = None
    split_column: str = "random"
    train_label: str = "train"
    validation_label: str = "validation"
    test_label: str = "test"
    validation_policy: str = "use_split_labels"
    validation_fraction: float = 0.15
    validation_seed: int = 0
    leakage_component_column: str | None = None
    sample_group_weighting: bool = False
    sample_group_column: str = "sample_group_id"
    sample_group_weight_column: str = "sample_group_weight"
    max_epochs: int = 50
    patience: int = 10
    batch_size: int = 4096
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    masked_mse_weight: float = 1.0
    smoothness_weight: float = 0.015
    monotonic_nonincreasing_weight: float = 0.0
    adjacent_delta_upper_weight: float = 0.0
    adjacent_delta_upper_bound: float = 0.055
    keyband_magnitude_weight: float = 0.0
    slope_loss_weight: float = 0.0
    wavelength_weighting: str = "uniform"
    uv_boost_weight: float = 1.5
    keyband_wavelengths: tuple[int, ...] = (275, 295, 350, 380, 400, 412, 443, 500)
    slope_windows: tuple[tuple[int, int], ...] = ((275, 295), (380, 443))
    slope_min_observed: int = 6
    high_value_weighted: bool = False
    high_value_bands: tuple[int, ...] = (275, 295, 350, 380, 400, 443)
    high_value_top_quantile: float = 0.85
    high_value_weight: float = 3.0
    high_value_min_observed: int = 10
    vertical_pair_weight: float = 0.0
    vertical_pair_batch_size: int = 512
    vertical_pair_min_depth_separation_m: float = 20.0
    vertical_pair_min_common_wavelengths: int = 20
    vertical_pair_max_pairs_per_split: int | None = 20000
    enforce_monotonic_log_spectrum: bool = True
    prediction_log_clip_min: float = SPVA_AG_V1_PREDICTION_LOG_CLIP[0]
    prediction_log_clip_max: float = SPVA_AG_V1_PREDICTION_LOG_CLIP[1]
    model_residual_bound_log_units: float = 0.35
    model_static_integration: str = "film"
    model_residual_mode: str = "bounded"
    model_depth_gate_mode: str = "surface_protected"
    initializer_model_path: str | Path | None = None
    seed: int = 42
    device: str = "auto"
    ablation_policy: str | None = None
    disabled_dynamic_features: tuple[str, ...] = ()
    disabled_dynamic_fill_values: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SPVAAgTrainingResult:
    model_path: Path
    normalization_path: Path
    history_path: Path
    metrics_path: Path
    band_metrics_path: Path
    slope_metrics_path: Path
    depth_metrics_path: Path
    profile_metrics_path: Path
    report_path: Path
    sample_group_metrics_path: Path | None = None


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _random_positions(n_rows: int, validation_fraction: float, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_rows)
    n_validation = max(1, int(round(n_rows * float(validation_fraction)))) if n_rows > 1 else 0
    validation = np.sort(order[:n_validation])
    train = np.sort(order[n_validation:])
    return {"train": train, "validation": validation}


def _split_positions(
    sample_ids: pd.Series,
    config: SPVAAgTrainingConfig,
    *,
    samples: pd.DataFrame | None = None,
) -> dict[str, np.ndarray]:
    validation_policy = str(getattr(config, "validation_policy", "use_split_labels"))
    if validation_policy not in {"use_split_labels", "pooled_train_validation"}:
        raise ValueError(f"Unknown validation policy: {validation_policy}")
    if not config.splits_table:
        if validation_policy == "use_split_labels":
            return _random_positions(len(sample_ids), config.validation_fraction, config.seed)
        raise ValueError("pooled_train_validation requires splits_table with train/validation/test labels")
    splits = pd.read_parquet(config.splits_table)
    required = {"sample_id", config.split_column}
    missing = [column for column in required if column not in splits]
    if missing:
        raise ValueError(f"Split table missing required column(s): {missing}")
    expected_ids = set(sample_ids.astype(str))
    split_ids = splits["sample_id"].astype(str)
    if split_ids.duplicated().any() or set(split_ids) != expected_ids:
        raise ValueError(
            "formal split identity mismatch: sample IDs must exactly match the model view"
        )
    allowed_labels = {
        str(config.train_label),
        str(config.validation_label),
        str(config.test_label),
    }
    unexpected_labels = sorted(
        set(splits[config.split_column].astype(str)) - allowed_labels
    )
    if unexpected_labels:
        raise ValueError(
            f"formal split identity mismatch: unknown label(s) {unexpected_labels}"
        )
    component_column = getattr(config, "leakage_component_column", None)
    if component_column is not None:
        if component_column not in splits:
            raise ValueError(
                f"formal split identity missing leakage component column: {component_column}"
            )
        component_roles = splits.groupby(component_column)[config.split_column].nunique()
        if not bool((component_roles == 1).all()):
            raise ValueError("Leakage component crosses formal split roles")
        if samples is None or component_column not in samples:
            raise ValueError("serving view missing configured leakage component column")
        serving_groups = pd.DataFrame(
            {
                "sample_id": samples["sample_id"].astype(str),
                "_serving_group": samples[component_column].astype(str),
            }
        )
        group_identity = splits[["sample_id", component_column]].copy()
        group_identity["sample_id"] = group_identity["sample_id"].astype(str)
        group_identity = group_identity.merge(
            serving_groups, on="sample_id", how="left", validate="one_to_one"
        )
        if not group_identity[component_column].astype(str).equals(
            group_identity["_serving_group"].astype(str)
        ):
            raise ValueError("formal split leakage component identity drifted")
    if bool(getattr(config, "sample_group_weighting", False)):
        if validation_policy != "use_split_labels":
            raise ValueError(
                "sample-group weighting requires validation_policy=use_split_labels"
            )
        sample_group_column = str(
            getattr(config, "sample_group_column", "sample_group_id")
        )
        if sample_group_column not in splits:
            raise ValueError("formal split identity missing sample-group column")
        sample_group_roles = splits.groupby(sample_group_column)[
            config.split_column
        ].nunique()
        if not bool((sample_group_roles == 1).all()):
            raise ValueError("Sample group crosses formal split roles")
        if samples is None or sample_group_column not in samples:
            raise ValueError("serving view missing configured sample-group column")
        serving_sample_groups = pd.DataFrame(
            {
                "sample_id": samples["sample_id"].astype(str),
                "_serving_sample_group": samples[sample_group_column].astype(str),
            }
        )
        sample_group_identity = splits[
            ["sample_id", sample_group_column]
        ].copy()
        sample_group_identity["sample_id"] = sample_group_identity["sample_id"].astype(
            str
        )
        sample_group_identity = sample_group_identity.merge(
            serving_sample_groups, on="sample_id", how="left", validate="one_to_one"
        )
        if not sample_group_identity[sample_group_column].astype(str).equals(
            sample_group_identity["_serving_sample_group"].astype(str)
        ):
            raise ValueError("formal split sample-group identity drifted")
    ordered = pd.DataFrame({"sample_id": sample_ids.astype(str), "_position": np.arange(len(sample_ids))})
    joined = ordered.merge(
        splits[["sample_id", config.split_column]].astype({"sample_id": str}),
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    if joined[config.split_column].isna().any():
        missing_count = int(joined[config.split_column].isna().sum())
        raise ValueError(f"Split table missing {missing_count} model-view sample id(s)")
    labels = joined[config.split_column].astype(str)
    test_positions = joined.loc[labels == config.test_label, "_position"].to_numpy(dtype=int)
    if validation_policy == "use_split_labels":
        out = {
            "train": joined.loc[labels == config.train_label, "_position"].to_numpy(dtype=int),
            "validation": joined.loc[labels == config.validation_label, "_position"].to_numpy(dtype=int),
            "test": test_positions,
        }
    elif validation_policy == "pooled_train_validation":
        pooled_positions = joined.loc[
            labels.isin([config.train_label, config.validation_label]),
            "_position",
        ].to_numpy(dtype=int)
        validation_seed = int(getattr(config, "validation_seed", 0))
        order = np.random.default_rng(validation_seed).permutation(len(pooled_positions))
        n_validation = int(round(len(pooled_positions) * float(config.validation_fraction)))
        validation_local = np.sort(order[:n_validation])
        train_local = np.sort(order[n_validation:])
        out = {
            "train": np.sort(pooled_positions[train_local]),
            "validation": np.sort(pooled_positions[validation_local]),
            "test": test_positions,
        }
    if out["train"].size == 0:
        raise ValueError("Training split is empty")
    if out["validation"].size == 0:
        raise ValueError("Validation split is empty")
    if out["test"].size == 0:
        raise ValueError("Test split is empty")
    return out


def _batches(positions: np.ndarray, batch_size: int, *, shuffle: bool, seed: int) -> list[np.ndarray]:
    order = np.asarray(positions, dtype=int).copy()
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def _loss_kwargs(config: SPVAAgTrainingConfig, wavelengths: torch.Tensor) -> dict[str, Any]:
    return {
        "wavelengths_nm": wavelengths,
        "masked_mse_weight": config.masked_mse_weight,
        "smoothness_weight": config.smoothness_weight,
        "monotonic_nonincreasing_weight": config.monotonic_nonincreasing_weight,
        "adjacent_delta_upper_weight": config.adjacent_delta_upper_weight,
        "adjacent_delta_upper_bound": config.adjacent_delta_upper_bound,
        "keyband_magnitude_weight": config.keyband_magnitude_weight,
        "slope_loss_weight": config.slope_loss_weight,
        "wavelength_weighting": config.wavelength_weighting,
        "uv_boost_weight": config.uv_boost_weight,
        "keyband_wavelengths": tuple(config.keyband_wavelengths),
        "slope_windows": tuple(tuple(window) for window in config.slope_windows),
        "slope_min_observed": config.slope_min_observed,
    }


def _high_value_sample_weights(
    values: np.ndarray,
    mask: np.ndarray,
    wavelengths: np.ndarray,
    positions: np.ndarray,
    config: SPVAAgTrainingConfig,
) -> np.ndarray | None:
    if not bool(config.high_value_weighted):
        return None
    positions = np.asarray(positions, dtype=int)
    if positions.size == 0:
        return np.empty(0, dtype=np.float32)
    out = np.ones(len(positions), dtype=float)
    selected = np.zeros(len(positions), dtype=bool)
    wavelengths_int = np.asarray(wavelengths, dtype=int)
    for band in tuple(config.high_value_bands):
        idx = np.flatnonzero(wavelengths_int == int(band))
        if len(idx) == 0:
            continue
        column = int(idx[0])
        valid = mask[positions, column] & np.isfinite(values[positions, column])
        if int(valid.sum()) < int(config.high_value_min_observed):
            continue
        threshold = float(np.nanquantile(values[positions[valid], column], float(config.high_value_top_quantile)))
        selected |= valid & (values[positions, column] >= threshold)
    out[selected] = max(float(config.high_value_weight), 1.0)
    out /= max(float(np.nanmean(out)), 1.0e-12)
    return out.astype(np.float32)


def _sample_weight_vector(
    values: np.ndarray,
    mask: np.ndarray,
    wavelengths: np.ndarray,
    splits: dict[str, np.ndarray],
    config: SPVAAgTrainingConfig,
    n_rows: int,
    *,
    samples: pd.DataFrame | None = None,
) -> np.ndarray | None:
    if not bool(config.high_value_weighted) and not bool(config.sample_group_weighting):
        return None
    unexpected_roles = set(splits) - set(FIT_TARGET_ROLES)
    if unexpected_roles:
        raise ValueError(
            "fit-time sample weights accept train/validation roles only; "
            f"received {sorted(unexpected_roles)}"
        )
    if config.sample_group_weighting:
        if samples is None or len(samples) != n_rows:
            raise ValueError("sample-group weighting requires aligned serving samples")
        missing = [
            column
            for column in (config.sample_group_column, config.sample_group_weight_column)
            if column not in samples
        ]
        if missing:
            raise ValueError(f"sample-group weighting fields absent: {missing}")
        group_ids = samples[config.sample_group_column].astype(str)
        if group_ids.eq("").any():
            raise ValueError("sample-group IDs must be nonempty")
        weights = pd.to_numeric(
            samples[config.sample_group_weight_column], errors="coerce"
        ).to_numpy(dtype=np.float32)
        if not np.all(np.isfinite(weights) & (weights > 0.0)):
            raise ValueError("sample-group weights must be finite and positive")
        group_sums = pd.Series(weights).groupby(group_ids.reset_index(drop=True)).sum()
        if not np.allclose(group_sums.to_numpy(), 1.0, rtol=0.0, atol=1.0e-6):
            raise ValueError("sample-group weights must sum to one")
    else:
        group_ids = pd.Series(
            [f"row-{index}" for index in range(n_rows)], dtype=str
        )
        weights = np.ones(n_rows, dtype=np.float32)
    for role in FIT_TARGET_ROLES:
        positions = np.asarray(splits.get(role, np.empty(0, dtype=int)), dtype=int)
        split_weights = _high_value_sample_weights(values, mask, wavelengths, positions, config)
        if split_weights is not None and len(split_weights):
            weights[positions] *= split_weights
            if config.sample_group_weighting:
                role_groups = group_ids.iloc[positions].reset_index(drop=True)
                role_weights = pd.Series(weights[positions])
                normalizers = role_weights.groupby(role_groups).transform("sum").to_numpy(
                    dtype=np.float32
                )
                if not np.all(np.isfinite(normalizers) & (normalizers > 0.0)):
                    raise ValueError("effective sample-group weights cannot be normalized")
                weights[positions] /= normalizers
    return weights


def _fit_only_log_targets(
    values: np.ndarray,
    observed_mask: np.ndarray,
    splits: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Materialize target arrays for train/validation rows and no test rows."""

    unexpected_roles = set(splits) - set(FIT_TARGET_ROLES)
    if unexpected_roles:
        raise ValueError(
            "fit-time targets accept train/validation roles only; "
            f"received {sorted(unexpected_roles)}"
        )
    fit_positions = np.unique(
        np.concatenate(
            [
                np.asarray(splits.get(role, np.empty(0, dtype=int)), dtype=int)
                for role in FIT_TARGET_ROLES
            ]
        )
    )
    target = np.full(values.shape, np.nan, dtype=np.float32)
    mask = np.zeros(values.shape, dtype=bool)
    if fit_positions.size:
        fit_target, fit_mask = make_log_targets(
            values[fit_positions],
            observed_mask[fit_positions],
        )
        target[fit_positions] = fit_target
        mask[fit_positions] = fit_mask
    return target, mask


def _clean_profile_text(value: Any) -> str:
    if value is None:
        return "NA"
    try:
        if pd.isna(value):
            return "NA"
    except TypeError:
        pass
    text = str(value).strip()
    return text if text else "NA"


def _profile_date_key(samples: pd.DataFrame) -> pd.Series:
    if "datetime_utc" in samples:
        dt = pd.to_datetime(samples["datetime_utc"], errors="coerce", utc=True)
        out = dt.dt.strftime("%Y-%m-%dT%H:%M:%SZ").fillna("NA")
        if out.ne("NA").any():
            return out.astype(str)
    year = pd.to_numeric(samples.get("year", pd.Series(np.nan, index=samples.index)), errors="coerce")
    month = pd.to_numeric(samples.get("month", pd.Series(np.nan, index=samples.index)), errors="coerce")
    out = pd.Series("NA", index=samples.index, dtype=object)
    valid = year.notna() & month.notna()
    out.loc[valid] = [f"{int(y):04d}-{int(m):02d}" for y, m in zip(year.loc[valid], month.loc[valid], strict=False)]
    return out.astype(str)


def _profile_coord_key(samples: pd.DataFrame, column: str) -> pd.Series:
    value = pd.to_numeric(samples.get(column, pd.Series(np.nan, index=samples.index)), errors="coerce")
    return value.round(4).astype("string").fillna("NA").astype(str)


def stable_profile_keys_v1(samples: pd.DataFrame) -> pd.Series:
    """Return the frozen v1 profile grouping keys used by training and audit code."""

    pieces: dict[str, pd.Series] = {}
    for column in (
        "source",
        "source_group",
        "dataset_id",
        "cruise_id",
        "experiment_id",
        "station_id",
        "cast_id",
    ):
        if column in samples:
            pieces[column] = samples[column].map(_clean_profile_text).astype(str)
        else:
            pieces[column] = pd.Series("NA", index=samples.index, dtype=object)
    pieces["lat"] = _profile_coord_key(samples, "latitude")
    pieces["lon"] = _profile_coord_key(samples, "longitude")
    pieces["time"] = _profile_date_key(samples)
    frame = pd.DataFrame(pieces, index=samples.index)
    raw = frame.astype(str).agg("|".join, axis=1)
    missing_core = frame[["source", "cruise_id", "station_id", "cast_id", "lat", "lon"]].eq("NA").all(axis=1)
    if missing_core.any():
        fallback_column = "source_file" if "source_file" in samples else "sample_id"
        fallback = samples[fallback_column].map(_clean_profile_text).astype(str)
        raw.loc[missing_core] = "fallback|" + fallback.loc[missing_core]
    return raw


def stable_profile_keys_v1_implementation_sha256() -> str:
    """Hash the public profile-key implementation for reproducibility manifests."""

    source = inspect.getsource(stable_profile_keys_v1).encode("utf-8")
    return hashlib.sha256(source).hexdigest()


def _stable_profile_keys(samples: pd.DataFrame) -> pd.Series:
    return stable_profile_keys_v1(samples)


def _vertical_pair_local_indices(
    samples: pd.DataFrame,
    positions: np.ndarray,
    mask: np.ndarray,
    config: SPVAAgTrainingConfig,
    *,
    seed: int,
) -> np.ndarray:
    if float(config.vertical_pair_weight) <= 0.0:
        return np.empty((0, 2), dtype=np.int64)
    positions = np.asarray(positions, dtype=int)
    if positions.size < 2:
        return np.empty((0, 2), dtype=np.int64)
    sub = samples.iloc[positions].reset_index(drop=True).copy()
    sub["_local_index"] = np.arange(len(sub), dtype=np.int64)
    sub["_profile_id"] = _stable_profile_keys(sub).to_numpy()
    sub["_depth_m"] = pd.to_numeric(sub.get("depth_m"), errors="coerce")
    mask_arr = np.asarray(mask, dtype=bool)
    rows: list[tuple[int, int]] = []
    min_depth = float(config.vertical_pair_min_depth_separation_m)
    min_common = max(int(config.vertical_pair_min_common_wavelengths), 1)
    for _profile_id, group in sub.dropna(subset=["_depth_m"]).groupby("_profile_id", dropna=False):
        if len(group) < 2:
            continue
        ordered = group.sort_values(["_depth_m", "_local_index"])
        shallow = int(ordered["_local_index"].iloc[0])
        deep = int(ordered["_local_index"].iloc[-1])
        depth_delta = float(ordered["_depth_m"].iloc[-1] - ordered["_depth_m"].iloc[0])
        if not np.isfinite(depth_delta) or depth_delta < min_depth:
            continue
        common = int((mask_arr[shallow] & mask_arr[deep]).sum())
        if common >= min_common:
            rows.append((shallow, deep))
    if not rows:
        return np.empty((0, 2), dtype=np.int64)
    pairs = np.asarray(rows, dtype=np.int64)
    max_pairs = config.vertical_pair_max_pairs_per_split
    if max_pairs is not None and len(pairs) > int(max_pairs):
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(np.arange(len(pairs)), size=int(max_pairs), replace=False))
        pairs = pairs[keep]
    return pairs


def _vertical_pair_loss_for_split(
    model: torch.nn.Module,
    tensors: dict[str, torch.Tensor],
    split_positions: np.ndarray,
    pair_indices: np.ndarray,
    config: SPVAAgTrainingConfig,
    device: torch.device,
    *,
    seed: int,
) -> torch.Tensor | None:
    if float(config.vertical_pair_weight) <= 0.0 or pair_indices.size == 0:
        return None
    pairs = np.asarray(pair_indices, dtype=np.int64)
    batch_size = max(int(config.vertical_pair_batch_size), 1)
    if len(pairs) > batch_size:
        rng = np.random.default_rng(seed)
        pairs = pairs[np.sort(rng.choice(np.arange(len(pairs)), size=batch_size, replace=False))]
    unique_local, inverse = np.unique(pairs.reshape(-1), return_inverse=True)
    global_rows = np.asarray(split_positions, dtype=int)[unique_local]
    idx = torch.as_tensor(global_rows, dtype=torch.long)
    prediction = model(
        tensors["dynamic"][idx].to(device),
        tensors["static"][idx].to(device),
    )
    local_pairs = torch.as_tensor(inverse.reshape(-1, 2), dtype=torch.long, device=device)
    sample_weight = tensors.get("sample_weight")
    pair_weight = sample_weight[idx].to(device) if sample_weight is not None else None
    return vertical_pair_delta_loss(
        prediction,
        tensors["target"][idx].to(device),
        tensors["mask"][idx].to(device),
        local_pairs,
        sample_weight=pair_weight,
    )


def _evaluate_loss(
    model: torch.nn.Module,
    tensors: dict[str, torch.Tensor],
    positions: np.ndarray,
    config: SPVAAgTrainingConfig,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in _batches(positions, config.batch_size, shuffle=False, seed=config.seed):
            idx = torch.as_tensor(batch, dtype=torch.long)
            prediction = model(
                tensors["dynamic"][idx].to(device),
                tensors["static"][idx].to(device),
            )
            loss, _ = spectral_masked_loss_spva(
                prediction,
                tensors["target"][idx].to(device),
                tensors["mask"][idx].to(device),
                **_loss_kwargs(config, tensors["wavelengths"].to(device)),
                sample_weight=tensors["sample_weight"][idx].to(device) if "sample_weight" in tensors else None,
            )
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


def _predict_log(
    model: torch.nn.Module,
    tensors: dict[str, torch.Tensor],
    positions: np.ndarray,
    config: SPVAAgTrainingConfig,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for batch in _batches(positions, config.batch_size, shuffle=False, seed=config.seed):
            idx = torch.as_tensor(batch, dtype=torch.long)
            pred = model(tensors["dynamic"][idx].to(device), tensors["static"][idx].to(device))
            chunks.append(pred.detach().cpu().numpy())
    out = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 0), dtype=np.float32)
    if out.size and bool(config.enforce_monotonic_log_spectrum):
        out = np.minimum.accumulate(out, axis=1)
    if out.size:
        out = np.clip(out, float(config.prediction_log_clip_min), float(config.prediction_log_clip_max))
    return out.astype(np.float32, copy=False)


def _normalization_payload(
    dynamic: TrainFoldStandardizer,
    static: TrainFoldStandardizer,
    dynamic_features: list[str],
    static_features: list[str],
    *,
    ablation_policy: str | None,
    disabled_dynamic_features: tuple[str, ...],
    disabled_dynamic_fill_values: dict[str, float],
) -> dict[str, Any]:
    return {
        "dynamic_features": dynamic_features,
        "static_features": static_features,
        "ablation_policy": ablation_policy,
        "disabled_dynamic_features": list(disabled_dynamic_features),
        "disabled_dynamic_fill_values": dict(disabled_dynamic_fill_values),
        "dynamic": {
            "median": dynamic.medians.tolist(),
            "mean": dynamic.means.tolist(),
            "scale": dynamic.scales.tolist(),
        },
        "static": {
            "median": static.medians.tolist(),
            "mean": static.means.tolist(),
            "scale": static.scales.tolist(),
        },
    }


def _model_config_from_standardization(
    dynamic: TrainFoldStandardizer,
    dynamic_features: list[str],
    config: SPVAAgTrainingConfig,
) -> dict[str, Any]:
    if "depth_m" not in dynamic_features:
        raise ValueError("SPVA-Ag v1 depth residual gate requires a depth_m dynamic feature")
    idx = int(dynamic_features.index("depth_m"))
    return {
        "depth_feature_index": idx,
        "depth_mean": float(dynamic.means[idx]),
        "depth_scale": float(dynamic.scales[idx]),
        "residual_bound_log_units": float(config.model_residual_bound_log_units),
        "static_integration": str(config.model_static_integration),
        "residual_mode": str(config.model_residual_mode),
        "depth_gate_mode": str(config.model_depth_gate_mode),
    }


def _load_clean_initializer(model: torch.nn.Module, path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {"requested": False, "status": "not_requested"}
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Initializer checkpoint not found: {source_path}")
    payload = torch.load(source_path, map_location="cpu", weights_only=False)
    source_state = payload.get("model_state_dict", {})
    if not source_state:
        return {"requested": True, "status": "no_state_dict", "path": str(source_path), "loaded_key_count": 0}
    target_state = model.state_dict()
    loaded_keys: list[str] = []
    skipped_keys: list[str] = []
    for key, target_value in target_state.items():
        if key.startswith("depth_residual"):
            skipped_keys.append(key)
            continue
        source_value = source_state.get(key)
        if source_value is None or tuple(source_value.shape) != tuple(target_value.shape):
            skipped_keys.append(key)
            continue
        target_state[key] = source_value.detach().clone()
        loaded_keys.append(key)
    model.load_state_dict(target_state)
    return {
        "requested": True,
        "status": "loaded" if loaded_keys else "no_compatible_keys",
        "path": str(source_path),
        "loaded_key_count": len(loaded_keys),
        "loaded_keys": loaded_keys,
        "skipped_key_count": len(skipped_keys),
        "skipped_keys": skipped_keys,
        "source_model_config": payload.get("model_config", {}),
    }


def _restore_best_state(
    model: torch.nn.Module,
    best_state: dict[str, torch.Tensor] | None,
) -> None:
    """Restore the selected state before any complete evaluation target load."""

    if best_state is not None:
        model.load_state_dict(best_state)


def _band_metrics_for_split(
    split_name: str,
    true: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    wavelengths: np.ndarray,
    train_mean: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for idx, wavelength in enumerate(wavelengths):
        metrics = masked_regression_metrics(
            true[:, idx : idx + 1],
            pred[:, idx : idx + 1],
            mask[:, idx : idx + 1],
            baseline=train_mean[idx : idx + 1],
        )
        rows.append({"split": split_name, "wavelength_nm": int(wavelength), **metrics})
    return rows


def _window_slope(
    values: np.ndarray,
    mask: np.ndarray,
    wavelengths: np.ndarray,
    start_nm: int,
    end_nm: int,
    *,
    min_observed: int = 6,
) -> np.ndarray:
    window = (wavelengths >= start_nm) & (wavelengths <= end_nm)
    x = wavelengths[window].astype(float)
    y = np.asarray(values[:, window], dtype=float)
    observed = np.asarray(mask[:, window], dtype=bool) & np.isfinite(y) & (y > 0)
    out = np.full(y.shape[0], np.nan, dtype=float)
    for row_idx in range(y.shape[0]):
        valid = observed[row_idx]
        if int(valid.sum()) < int(min_observed):
            continue
        coef = np.polyfit(x[valid], np.log(y[row_idx, valid]), 1)[0]
        out[row_idx] = -float(coef)
    return out


def _slope_metrics_for_split(
    split_name: str,
    true: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    wavelengths: np.ndarray,
    train_slope_means: dict[str, float],
) -> list[dict[str, Any]]:
    rows = []
    for label, start_nm, end_nm in [("S275-295", 275, 295), ("S380-443", 380, 443)]:
        true_slope = _window_slope(true, mask, wavelengths, start_nm, end_nm)
        pred_slope = _window_slope(pred, mask, wavelengths, start_nm, end_nm)
        slope_mask = np.isfinite(true_slope) & np.isfinite(pred_slope)
        metrics = masked_regression_metrics(
            true_slope.reshape(-1, 1),
            pred_slope.reshape(-1, 1),
            slope_mask.reshape(-1, 1),
            baseline=np.asarray([train_slope_means.get(label, np.nan)], dtype=float),
        )
        rows.append(
            {
                "split": split_name,
                "slope_window": label,
                "start_nm": start_nm,
                "end_nm": end_nm,
                **metrics,
            }
        )
    return rows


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


def _row_weighted_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    observed_mask: np.ndarray,
    row_weights: np.ndarray,
    *,
    baseline: np.ndarray | None = None,
) -> dict[str, float | int | str]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mask = np.asarray(observed_mask, dtype=bool) & np.isfinite(true) & np.isfinite(pred)
    weights = np.asarray(row_weights, dtype=float).reshape(-1)
    if len(weights) != len(true) or not np.all(np.isfinite(weights) & (weights > 0.0)):
        raise ValueError("metric row weights must be aligned, finite, and positive")
    counts = mask.sum(axis=1).astype(float)
    valid_rows = counts > 0.0
    if not bool(valid_rows.any()):
        return {
            "n_observed_cells": 0,
            "n_weighted_spectra": 0,
            "row_weight_sum": 0.0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "bias": float("nan"),
            "r2": float("nan"),
            "r2_status": "unavailable",
            "skill_vs_train_mean": float("nan"),
            "skill_status": "unavailable",
        }
    cell_weights = np.zeros_like(true, dtype=float)
    cell_weights[valid_rows] = (
        weights[valid_rows] / counts[valid_rows]
    ).reshape(-1, 1)
    cell_weights *= mask
    total_weight = float(cell_weights.sum())
    residual = np.where(mask, pred - true, 0.0)
    safe_true = np.where(mask, true, 0.0)
    mse = float((cell_weights * residual**2).sum() / total_weight)
    mae = float((cell_weights * np.abs(residual)).sum() / total_weight)
    bias = float((cell_weights * residual).sum() / total_weight)
    target_mean = float((cell_weights * safe_true).sum() / total_weight)
    variance = float(
        (cell_weights * np.where(mask, (true - target_mean) ** 2, 0.0)).sum()
        / total_weight
    )
    if int(valid_rows.sum()) < 2:
        r2 = float("nan")
        r2_status = "unavailable"
    elif variance <= 1.0e-12:
        r2 = float("nan")
        r2_status = "low_variance_unavailable"
    else:
        r2 = 1.0 - mse / variance
        r2_status = "ok"
    skill = float("nan")
    skill_status = "unavailable"
    if baseline is not None:
        base = np.asarray(baseline, dtype=float)
        if base.shape != true.shape:
            base = np.broadcast_to(base.reshape(1, -1), true.shape)
        base_valid = mask & np.isfinite(base)
        base_weights = cell_weights * base_valid
        base_weight_sum = float(base_weights.sum())
        if base_weight_sum > 0.0:
            base_residual = np.where(base_valid, base - true, 0.0)
            base_mse = float((base_weights * base_residual**2).sum() / base_weight_sum)
            if base_mse > 1.0e-12:
                skill = 1.0 - mse / base_mse
                skill_status = "ok"
            else:
                skill_status = "low_variance_unavailable"
    return {
        "n_observed_cells": int(mask.sum()),
        "n_weighted_spectra": int(valid_rows.sum()),
        "row_weight_sum": float(weights[valid_rows].sum()),
        "rmse": float(np.sqrt(mse)),
        "mae": mae,
        "bias": bias,
        "r2": float(r2),
        "r2_status": r2_status,
        "skill_vs_train_mean": float(skill),
        "skill_status": skill_status,
    }


def _weighted_wavelength_mean(
    values: np.ndarray,
    mask: np.ndarray,
    row_weights: np.ndarray,
) -> np.ndarray:
    weights = np.asarray(row_weights, dtype=float).reshape(-1, 1)
    if len(weights) != len(values) or not np.all(np.isfinite(weights) & (weights > 0.0)):
        raise ValueError("wavelength-mean row weights are invalid")
    valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
    weighted = np.where(valid, np.asarray(values, dtype=float) * weights, 0.0)
    denominator = (valid * weights).sum(axis=0)
    out = np.divide(
        weighted.sum(axis=0),
        denominator,
        out=np.zeros(values.shape[1], dtype=float),
        where=denominator > 0.0,
    )
    return out


def _depth_metrics_for_split(
    split_name: str,
    true: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    depths_m: np.ndarray,
    train_mean: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    labels = np.asarray([_depth_bin_label(float(depth)) for depth in depths_m], dtype=object)
    for label in ("0-20", "20-200", "200+", "unknown"):
        selected = labels == label
        if not bool(selected.any()):
            continue
        metrics = masked_regression_metrics(
            true[selected],
            pred[selected],
            mask[selected],
            baseline=train_mean,
        )
        rows.append(
            {
                "split": split_name,
                "depth_bin_m": label,
                "n_samples": int(selected.sum()),
                "target_variance": _target_variance(true[selected], mask[selected]),
                **metrics,
            }
        )
    return rows


def _profile_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _profile_metrics_for_split(
    split_name: str,
    samples: pd.DataFrame,
    true: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    train_mean: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    profile_keys = _stable_profile_keys(samples).reset_index(drop=True)
    depths = pd.to_numeric(samples.get("depth_m"), errors="coerce").to_numpy(dtype=float)
    frame = pd.DataFrame(
        {
            "_local_index": np.arange(len(samples), dtype=int),
            "_profile_key": profile_keys.astype(str).to_numpy(),
            "_depth_m": depths,
        }
    )
    for profile_key, group in frame.groupby("_profile_key", sort=True, dropna=False):
        indices = group["_local_index"].to_numpy(dtype=int)
        metrics = masked_regression_metrics(
            true[indices],
            pred[indices],
            mask[indices],
            baseline=train_mean,
        )
        finite_depth = pd.to_numeric(group["_depth_m"], errors="coerce").dropna()
        rows.append(
            {
                "split": split_name,
                "profile_hash": _profile_hash(str(profile_key)),
                "n_samples": int(len(indices)),
                "depth_min_m": float(finite_depth.min()) if not finite_depth.empty else float("nan"),
                "depth_max_m": float(finite_depth.max()) if not finite_depth.empty else float("nan"),
                "depth_mean_m": float(finite_depth.mean()) if not finite_depth.empty else float("nan"),
                **metrics,
            }
        )
    return rows


def _write_report(
    config: SPVAAgTrainingConfig,
    history: pd.DataFrame,
    metrics: pd.DataFrame,
    band_metrics_path: Path,
    slope_metrics_path: Path,
    depth_metrics_path: Path,
    profile_metrics_path: Path,
    sample_group_metrics_path: Path | None,
    path: Path,
    *,
    ablation_policy: str | None,
    disabled_dynamic_features: tuple[str, ...],
    disabled_dynamic_fill_values: dict[str, float],
) -> None:
    best = history.sort_values("validation_loss", ascending=True).head(1)
    if disabled_dynamic_fill_values:
        ablation_lines = [f"  - {name}: {value}" for name, value in disabled_dynamic_fill_values.items()]
    else:
        ablation_lines = ["  - none"]
    lines = [
        "# SPVA-Ag v1 Training Report",
        "",
        f"- model_view_dir: {config.model_view_dir}",
        f"- split_column: {config.split_column if config.splits_table else 'random_fraction'}",
        f"- epochs_run: {len(history)}",
        f"- best_epoch: {int(best['epoch'].iloc[0]) if not best.empty else 'unavailable'}",
        f"- best_validation_loss: {float(best['validation_loss'].iloc[0]) if not best.empty else 'unavailable'}",
        f"- band_metrics: {band_metrics_path}",
        f"- slope_metrics: {slope_metrics_path}",
        f"- depth_metrics: {depth_metrics_path}",
        f"- profile_metrics: {profile_metrics_path}",
        f"- sample_group_metrics: {sample_group_metrics_path or 'not_enabled'}",
        f"- feature_ablation_policy: {ablation_policy or 'none'}",
        f"- disabled_dynamic_features: {list(disabled_dynamic_features)}",
        "- disabled_dynamic_fill_values:",
        *ablation_lines,
        "",
        "## Metrics",
        "```csv",
        metrics.to_csv(index=False).strip(),
        "```",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_spva_ag(config: SPVAAgTrainingConfig) -> SPVAAgTrainingResult:
    _set_seed(config.seed)
    output_dir = Path(config.output_dir)
    model_dir = Path(config.model_dir)
    if output_dir.exists() or model_dir.exists():
        raise FileExistsError(
            "Fresh training artifact directories are required; overwrite refused"
        )
    output_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    progress_path = output_dir / "training_progress.jsonl"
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
    fit_training_mask = np.zeros_like(fit_values, dtype=bool)
    fit_values[fit_positions] = fit_view.values
    fit_training_mask[fit_positions] = fit_view.training_mask
    view = SPVAAgModelView(
        samples=serving_view.samples,
        dynamic=serving_view.dynamic,
        static=serving_view.static,
        values=fit_values,
        observed_mask=fit_training_mask,
        wavelengths=serving_view.wavelengths,
        dynamic_features=serving_view.dynamic_features,
        static_features=serving_view.static_features,
    )
    ablation_policy = None if config.ablation_policy is None else str(config.ablation_policy).strip() or None
    if ablation_policy not in {None, TRAINING_CONSTANT_BEFORE_FIT}:
        raise ValueError(f"Unknown feature ablation policy: {ablation_policy}")
    disabled_dynamic_features = validate_disabled_dynamic_features(
        view.dynamic_features,
        config.disabled_dynamic_features,
    )
    disabled_dynamic_fill_values = resolve_disabled_dynamic_fill_values(
        view.dynamic_features,
        disabled_dynamic_features,
        config.disabled_dynamic_fill_values,
    )
    if ablation_policy is None and disabled_dynamic_fill_values:
        raise ValueError("disabled_dynamic_fill_values requires ablation_policy=training_constant_before_fit")
    training_view = (
        neutralize_dynamic_features(view, disabled_dynamic_fill_values)
        if ablation_policy == TRAINING_CONSTANT_BEFORE_FIT
        else view
    )

    dynamic_standardizer = TrainFoldStandardizer.fit(training_view.dynamic, splits["train"])
    static_standardizer = TrainFoldStandardizer.fit(view.static, splits["train"])
    model_config = _model_config_from_standardization(dynamic_standardizer, view.dynamic_features, config)
    x_dynamic = dynamic_standardizer.transform(training_view.dynamic)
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
    model = build_spva_ag_v1(model_config)
    initialization = _load_clean_initializer(model, config.initializer_model_path)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    history_rows = []
    best_state: dict[str, torch.Tensor] | None = None
    best_validation = float("inf")
    epochs_without_improvement = 0
    for epoch in range(1, int(config.max_epochs) + 1):
        model.train()
        train_losses = []
        for batch in _batches(
            splits["train"],
            int(config.batch_size),
            shuffle=True,
            seed=int(config.seed) + epoch,
        ):
            idx = torch.as_tensor(batch, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(tensors["dynamic"][idx].to(device), tensors["static"][idx].to(device))
            loss, loss_parts = spectral_masked_loss_spva(
                prediction,
                tensors["target"][idx].to(device),
                tensors["mask"][idx].to(device),
                **_loss_kwargs(config, tensors["wavelengths"].to(device)),
                sample_weight=tensors["sample_weight"][idx].to(device) if "sample_weight" in tensors else None,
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
                loss_parts = {**loss_parts, "vertical_pair_loss": float(vertical_loss.detach().cpu())}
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
            validation_loss += float(config.vertical_pair_weight) * float(validation_vertical_loss.detach().cpu())
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "mse_loss_last_batch": loss_parts.get("mse_loss", float("nan")),
                "smooth_loss_last_batch": loss_parts.get("smooth_loss", float("nan")),
                "monotonic_loss_last_batch": loss_parts.get("monotonic_loss", float("nan")),
                "adjacent_delta_loss_last_batch": loss_parts.get("adjacent_delta_loss", float("nan")),
                "keyband_loss_last_batch": loss_parts.get("keyband_loss", float("nan")),
                "slope_loss_last_batch": loss_parts.get("slope_loss", float("nan")),
                "vertical_pair_loss_last_batch": loss_parts.get("vertical_pair_loss", float("nan")),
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
        with progress_path.open("a", encoding="utf-8", newline="\n") as stream:
            progress_row = {
                key: value
                if not isinstance(value, float) or math.isfinite(value)
                else None
                for key, value in history_rows[-1].items()
            }
            stream.write(json.dumps(progress_row, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if validation_loss < best_validation:
            best_validation = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            checkpoint_path = model_dir / "best_checkpoint.pt"
            checkpoint_staging = model_dir / ".best_checkpoint.pt.staging"
            torch.save(
                {
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "model_state_dict": best_state,
                    "seed": int(config.seed),
                },
                checkpoint_staging,
            )
            os.replace(checkpoint_staging, checkpoint_path)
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
    metric_sample_group_weights: np.ndarray | None = None
    sample_group_train_mean: np.ndarray | None = None
    if config.sample_group_weighting:
        metric_sample_group_weights = pd.to_numeric(
            view.samples[config.sample_group_weight_column], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.all(
            np.isfinite(metric_sample_group_weights)
            & (metric_sample_group_weights > 0.0)
        ):
            raise ValueError("sample-group metric weights are invalid")
        sample_group_train_mean = _weighted_wavelength_mean(
            view.values[splits["train"]],
            mask[splits["train"]],
            metric_sample_group_weights[splits["train"]],
        )
    metric_rows = []
    sample_group_metric_rows: list[dict[str, Any]] = []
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
        train_slope_means[label] = float(np.nanmean(train_slope))
    for split_name, positions in splits.items():
        if positions.size == 0:
            continue
        pred_log = _predict_log(model, tensors, positions, config, device)
        pred = inverse_log_predictions(pred_log)
        true = view.values[positions]
        split_mask = mask[positions]
        metrics = masked_regression_metrics(
            true,
            pred,
            split_mask,
            baseline=train_mean,
        )
        metric_rows.append({"split": split_name, "n_samples": int(len(positions)), **metrics})
        sample_group_metric_rows.append(
            {
                "split": split_name,
                "aggregation": "spectrum_unweighted_observed_cells_only",
                "n_samples": int(len(positions)),
                **_row_weighted_regression_metrics(
                    true,
                    pred,
                    split_mask,
                    np.ones(len(positions), dtype=float),
                    baseline=train_mean,
                ),
            }
        )
        if metric_sample_group_weights is not None and sample_group_train_mean is not None:
            sample_group_metric_rows.append(
                {
                    "split": split_name,
                    "aggregation": "sample_group_weighted_spectrum_observed_cells_only",
                    "n_samples": int(len(positions)),
                    **_row_weighted_regression_metrics(
                        true,
                        pred,
                        split_mask,
                        metric_sample_group_weights[positions],
                        baseline=sample_group_train_mean,
                    ),
                }
            )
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
                pd.to_numeric(view.samples.iloc[positions]["depth_m"], errors="coerce").to_numpy(dtype=float),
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

    model_path = model_dir / "spva_ag_v1_state.pt"
    normalization_path = model_dir / "normalization.json"
    history_path = output_dir / "training_history.csv"
    metrics_path = output_dir / "split_metrics.csv"
    band_metrics_path = output_dir / "band_metrics.csv"
    slope_metrics_path = output_dir / "slope_metrics.csv"
    depth_metrics_path = output_dir / "depth_bin_metrics.csv"
    profile_metrics_path = output_dir / "profile_metrics.csv"
    sample_group_metrics_path = output_dir / "sample_group_weighted_metrics.csv"
    report_path = output_dir / "training_report.md"
    config_payload = asdict(config)
    config_payload["ablation_policy"] = ablation_policy
    config_payload["disabled_dynamic_features"] = list(disabled_dynamic_features)
    config_payload["disabled_dynamic_fill_values"] = dict(disabled_dynamic_fill_values)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config_payload,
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
                ablation_policy=ablation_policy,
                disabled_dynamic_features=disabled_dynamic_features,
                disabled_dynamic_fill_values=disabled_dynamic_fill_values,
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
    sample_group_metrics = pd.DataFrame(sample_group_metric_rows)
    history.to_csv(history_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    band_metrics.to_csv(band_metrics_path, index=False)
    slope_metrics.to_csv(slope_metrics_path, index=False)
    depth_metrics.to_csv(depth_metrics_path, index=False)
    profile_metrics.to_csv(profile_metrics_path, index=False)
    sample_group_metrics.to_csv(sample_group_metrics_path, index=False)
    _write_report(
        config,
        history,
        metrics,
        band_metrics_path,
        slope_metrics_path,
        depth_metrics_path,
        profile_metrics_path,
        sample_group_metrics_path,
        report_path,
        ablation_policy=ablation_policy,
        disabled_dynamic_features=disabled_dynamic_features,
        disabled_dynamic_fill_values=disabled_dynamic_fill_values,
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
        sample_group_metrics_path=sample_group_metrics_path,
    )


__all__ = [
    "SPVAAgTrainingConfig",
    "SPVAAgTrainingResult",
    "stable_profile_keys_v1",
    "stable_profile_keys_v1_implementation_sha256",
    "train_spva_ag",
]
