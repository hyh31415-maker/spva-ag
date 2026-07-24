"""Fail-closed train/validation runtime for the SPVA-Ag v2 method paper.

This module is deliberately separate from the production trainer.  It can
materialize targets only from the original-train-only authority and it accepts
only the frozen inner ``train``/``validation`` roles.  Formal-test access is
not represented by any public API in this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from spva_ag.evaluation.metric_audit import window_slopes
from spva_ag.models.plain_mlp import build_plain_all_feature_mlp
from spva_ag.models.spva_ag_v1 import (
    DEFAULT_DYNAMIC_FEATURES,
    DEFAULT_STATIC_FEATURES,
)
from spva_ag.models.v2_promoted_architecture import build_promoted_v2_model
from spva_ag.training.dataset import (
    SPVAAgFitView,
    SPVAAgServingView,
    load_fit_view,
    load_serving_view,
)
from spva_ag.training.losses import spectral_masked_loss_spva
from spva_ag.training.transforms import (
    TrainFoldStandardizer,
    inverse_log_predictions,
    make_log_targets,
    masked_regression_metrics,
    replace_sentinels_with_nan,
)


METHOD_PAPER_DERIVED_DYNAMIC_FEATURES: tuple[str, ...] = (
    "derived_decimal_year_tanh20",
    "derived_datetime_missing",
    "derived_depth_missing",
    "derived_hydrography_missing",
    "derived_biogeochemistry_missing",
    "derived_satellite_missing",
    "derived_dynamic_missing_fraction",
)
METHOD_PAPER_DYNAMIC_FEATURES: tuple[str, ...] = (
    *DEFAULT_DYNAMIC_FEATURES,
    *METHOD_PAPER_DERIVED_DYNAMIC_FEATURES,
)
METHOD_PAPER_STATIC_FEATURES: tuple[str, ...] = DEFAULT_STATIC_FEATURES
FIT_ROLE = "train"
SELECTION_ROLE = "validation"
ALLOWED_INNER_ROLES: tuple[str, ...] = (FIT_ROLE, SELECTION_ROLE)


class MethodPaperRuntimeError(ValueError):
    """Raised when a frozen method-paper runtime contract is violated."""


@dataclass(frozen=True)
class MethodPaperSplit:
    fit_positions: np.ndarray
    selection_positions: np.ndarray
    roles: np.ndarray


@dataclass(frozen=True)
class MethodPaperAblation:
    dynamic: np.ndarray
    static: np.ndarray
    fill_values: dict[str, float]


@dataclass(frozen=True)
class PreparedMethodPaperData:
    samples: pd.DataFrame
    dynamic: np.ndarray
    static: np.ndarray
    values: np.ndarray
    observed_mask: np.ndarray
    training_mask: np.ndarray
    wavelengths: np.ndarray
    dynamic_features: tuple[str, ...]
    static_features: tuple[str, ...]
    split: MethodPaperSplit
    dynamic_standardizer: TrainFoldStandardizer
    static_standardizer: TrainFoldStandardizer
    sample_weights: np.ndarray
    ablation_fill_values: dict[str, float]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise MethodPaperRuntimeError("method-paper configuration must be a mapping")
    return payload


def _datetime_predictors(samples: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "datetime_utc" not in samples:
        raise MethodPaperRuntimeError("datetime_utc is required by the frozen feature contract")
    timestamps = pd.to_datetime(samples["datetime_utc"], utc=True, errors="coerce")
    known = timestamps.notna().to_numpy(dtype=bool)
    decimal_year = np.full(len(samples), np.nan, dtype=np.float32)
    if bool(known.any()):
        decimal_year[known] = (
            timestamps.loc[known].dt.year.to_numpy(dtype=np.float32)
            + (timestamps.loc[known].dt.dayofyear.to_numpy(dtype=np.float32) - 1.0)
            / 365.2425
        )
    time_feature = np.tanh((decimal_year - 2005.0) / 20.0).astype(np.float32)
    time_missing = (~known).astype(np.float32)
    return time_feature, time_missing


def augment_method_paper_predictors(
    samples: pd.DataFrame,
    dynamic: np.ndarray,
    dynamic_features: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Append the exact seven serving-safe predictors frozen in the protocol."""

    feature_order = tuple(str(name) for name in dynamic_features)
    if feature_order != tuple(DEFAULT_DYNAMIC_FEATURES):
        raise MethodPaperRuntimeError("base dynamic predictor order drifted")
    raw = np.asarray(dynamic, dtype=np.float32)
    if raw.ndim != 2 or raw.shape != (len(samples), len(feature_order)):
        raise MethodPaperRuntimeError("base dynamic predictor matrix is misaligned")
    index = {name: offset for offset, name in enumerate(feature_order)}

    def missing(names: Sequence[str]) -> np.ndarray:
        positions = [index[name] for name in names]
        return np.any(~np.isfinite(raw[:, positions]), axis=1).astype(np.float32)

    time_feature, time_missing = _datetime_predictors(samples)
    derived = np.column_stack(
        [
            time_feature,
            time_missing,
            missing(("depth_m", "log1p_depth")),
            missing(("woa_temperature_gapfilled", "woa_salinity_gapfilled")),
            missing(
                (
                    "woa_oxygen_gapfilled",
                    "woa_aou_gapfilled",
                    "woa_nitrate_gapfilled",
                    "woa_phosphate_gapfilled",
                    "woa_silicate_gapfilled",
                )
            ),
            missing(tuple(name for name in feature_order if name.startswith("gated_"))),
            np.mean(~np.isfinite(raw), axis=1).astype(np.float32),
        ]
    ).astype(np.float32)
    augmented = np.concatenate([raw, derived], axis=1)
    features = (*feature_order, *METHOD_PAPER_DERIVED_DYNAMIC_FEATURES)
    if features != METHOD_PAPER_DYNAMIC_FEATURES or augmented.shape[1] != 48:
        raise MethodPaperRuntimeError("frozen 48-feature dynamic contract drifted")
    return augmented, features


def resolve_method_paper_split(
    samples: pd.DataFrame,
    split_table_path: str | Path,
    *,
    split_column: str,
    expected_fit_rows: int | None = None,
    expected_selection_rows: int | None = None,
) -> MethodPaperSplit:
    """Resolve exactly two inner roles and prove groups/components do not cross."""

    if "sample_id" not in samples:
        raise MethodPaperRuntimeError("serving samples are missing sample_id")
    table = pd.read_parquet(split_table_path)
    required = {"sample_id", split_column, "quotient_leakage_component_id"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise MethodPaperRuntimeError(f"inner split table missing columns: {missing}")
    split_ids = table["sample_id"].astype(str)
    sample_ids = samples["sample_id"].astype(str)
    if split_ids.duplicated().any() or sample_ids.duplicated().any():
        raise MethodPaperRuntimeError("inner split sample IDs must be unique")
    if set(split_ids) != set(sample_ids) or len(split_ids) != len(sample_ids):
        raise MethodPaperRuntimeError("inner split must cover the train-only view exactly")
    aligned = table.assign(sample_id=split_ids).set_index("sample_id").loc[sample_ids]
    roles = aligned[split_column].astype(str).to_numpy()
    observed_roles = set(roles.tolist())
    if observed_roles != set(ALLOWED_INNER_ROLES):
        raise MethodPaperRuntimeError(
            f"inner split contains roles other than train/validation: {sorted(observed_roles)}"
        )
    fit = np.flatnonzero(roles == FIT_ROLE).astype(np.int64)
    selection = np.flatnonzero(roles == SELECTION_ROLE).astype(np.int64)
    if expected_fit_rows is not None and len(fit) != int(expected_fit_rows):
        raise MethodPaperRuntimeError("inner fit row count drifted")
    if expected_selection_rows is not None and len(selection) != int(
        expected_selection_rows
    ):
        raise MethodPaperRuntimeError("inner selection row count drifted")
    component_roles = pd.DataFrame(
        {
            "component": aligned["quotient_leakage_component_id"].astype(str).to_numpy(),
            "role": roles,
        }
    ).groupby("component", sort=False)["role"].nunique()
    if bool((component_roles > 1).any()):
        raise MethodPaperRuntimeError("quotient leakage component crosses inner roles")
    if "sample_group_id" not in samples:
        raise MethodPaperRuntimeError("sample_group_id is required for the paper estimand")
    group_roles = pd.DataFrame(
        {"group": samples["sample_group_id"].astype(str), "role": roles}
    ).groupby("group", sort=False)["role"].nunique()
    if bool((group_roles > 1).any()):
        raise MethodPaperRuntimeError("sample group crosses inner roles")
    return MethodPaperSplit(fit_positions=fit, selection_positions=selection, roles=roles)


def neutralize_method_paper_features(
    dynamic: np.ndarray,
    static: np.ndarray,
    *,
    dynamic_features: Sequence[str],
    static_features: Sequence[str],
    fit_positions: np.ndarray,
    neutralized_features: Sequence[str],
) -> MethodPaperAblation:
    """Replace ablated columns by pre-normalization inner-fit medians."""

    dynamic_names = tuple(str(name) for name in dynamic_features)
    static_names = tuple(str(name) for name in static_features)
    requested = tuple(str(name) for name in neutralized_features)
    if len(set(requested)) != len(requested):
        raise MethodPaperRuntimeError("neutralized feature names must be unique")
    unknown = sorted(set(requested) - set(dynamic_names) - set(static_names))
    if unknown:
        raise MethodPaperRuntimeError(f"unknown neutralized features: {unknown}")
    dynamic_out = np.asarray(dynamic, dtype=np.float32).copy()
    static_out = np.asarray(static, dtype=np.float32).copy()
    fills: dict[str, float] = {}

    def neutralize(matrix: np.ndarray, names: tuple[str, ...], name: str) -> None:
        column = names.index(name)
        clean = replace_sentinels_with_nan(matrix[:, column])
        median = float(np.nanmedian(clean[np.asarray(fit_positions, dtype=int)]))
        if not np.isfinite(median):
            median = 0.0
        matrix[:, column] = np.float32(median)
        fills[name] = median

    for name in requested:
        if name in dynamic_names:
            neutralize(dynamic_out, dynamic_names, name)
        else:
            neutralize(static_out, static_names, name)
    return MethodPaperAblation(dynamic=dynamic_out, static=static_out, fill_values=fills)


def sample_group_power_weights(
    samples: pd.DataFrame,
    *,
    power: float,
) -> np.ndarray:
    if not np.isfinite(power) or not 0.0 <= float(power) <= 1.0:
        raise MethodPaperRuntimeError("sample-group weight power must be within [0, 1]")
    required = {"sample_group_id", "sample_group_weight"}
    if not required.issubset(samples.columns):
        raise MethodPaperRuntimeError("sample-group weighting columns are absent")
    groups = samples["sample_group_id"].astype(str).reset_index(drop=True)
    base = pd.to_numeric(samples["sample_group_weight"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if groups.eq("").any() or not np.all(np.isfinite(base) & (base > 0.0)):
        raise MethodPaperRuntimeError("sample-group weights are invalid")
    sums = pd.Series(base).groupby(groups, sort=False).sum().to_numpy(dtype=float)
    if not np.allclose(sums, 1.0, rtol=0.0, atol=1.0e-6):
        raise MethodPaperRuntimeError("authority sample-group weights must sum to one")
    return np.power(base, float(power)).astype(np.float32)


def profile_depth_bin_balanced_weights(
    samples: pd.DataFrame,
    base_weights: np.ndarray,
    roles: np.ndarray,
    *,
    source_file_suffixes: Sequence[str],
    source_file_contains: Sequence[str],
    depth_bin_width_m: float,
    require_single_datetime_and_location: bool = True,
    invalid_depth_policy: str = "retain_base_weight",
) -> np.ndarray:
    """Balance high-frequency casts without deleting or averaging observations.

    Each selected ``source_file`` and depth-bin combination receives total
    effective weight one.  Relative sample-group weights inside a bin are
    preserved.  Files outside the explicitly frozen suffix list retain their
    original weight.
    """

    required = {
        "source",
        "source_file",
        "depth_m",
        "quotient_leakage_component_id",
    }
    if require_single_datetime_and_location:
        required.update({"datetime_utc", "latitude", "longitude"})
    missing = sorted(required - set(samples.columns))
    if missing:
        raise MethodPaperRuntimeError(
            f"profile-depth weighting columns are absent: {missing}"
        )
    width = float(depth_bin_width_m)
    if not np.isfinite(width) or width <= 0.0:
        raise MethodPaperRuntimeError("profile depth-bin width must be positive")
    suffixes = tuple(str(value).strip().casefold() for value in source_file_suffixes)
    if not suffixes or any(not value for value in suffixes):
        raise MethodPaperRuntimeError("profile source-file suffixes must be nonempty")
    if len(set(suffixes)) != len(suffixes):
        raise MethodPaperRuntimeError("profile source-file suffixes must be unique")
    fragments = tuple(
        str(value).strip().replace("\\", "/").casefold()
        for value in source_file_contains
    )
    if not fragments or any(not value for value in fragments):
        raise MethodPaperRuntimeError(
            "profile source-file dataset fragments must be nonempty"
        )
    if len(set(fragments)) != len(fragments):
        raise MethodPaperRuntimeError(
            "profile source-file dataset fragments must be unique"
        )
    if str(invalid_depth_policy) != "retain_base_weight":
        raise MethodPaperRuntimeError(
            "unsupported profile invalid-depth policy"
        )

    weights = np.asarray(base_weights, dtype=np.float64).reshape(-1)
    role_values = np.asarray(roles, dtype=str).reshape(-1)
    if len(weights) != len(samples) or len(role_values) != len(samples):
        raise MethodPaperRuntimeError("profile-depth weighting rows are misaligned")
    if not np.all(np.isfinite(weights) & (weights > 0.0)):
        raise MethodPaperRuntimeError("profile-depth base weights are invalid")

    source_files = (
        samples["source_file"]
        .astype(str)
        .str.replace("\\", "/", regex=False)
        .str.casefold()
    )
    suffix_selected = source_files.str.endswith(suffixes).to_numpy(dtype=bool)
    dataset_selected = np.zeros(len(samples), dtype=bool)
    for fragment in fragments:
        dataset_selected |= source_files.str.contains(
            fragment, regex=False
        ).to_numpy(dtype=bool)
    selected = suffix_selected & dataset_selected
    if not bool(selected.any()):
        raise MethodPaperRuntimeError(
            "profile-depth weighting selected no source files"
        )
    selected_samples = samples.loc[selected].reset_index(drop=True)
    depths = pd.to_numeric(
        selected_samples["depth_m"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    valid_depth = np.isfinite(depths) & (depths >= 0.0)
    if not bool(valid_depth.any()):
        raise MethodPaperRuntimeError("profile-depth weighting has no valid depths")

    cast_columns = ["source", "source_file"]
    if require_single_datetime_and_location:
        cast_cardinality = selected_samples.groupby(
            cast_columns, sort=False, dropna=False
        )[["datetime_utc", "latitude", "longitude"]].nunique(dropna=False)
        if bool((cast_cardinality > 1).any(axis=None)):
            raise MethodPaperRuntimeError(
                "a profile source file contains multiple times or locations"
            )

    balance_selected = selected.copy()
    balance_selected[selected] = valid_depth
    balanced_samples = samples.loc[balance_selected].reset_index(drop=True)
    balanced_depths = pd.to_numeric(
        balanced_samples["depth_m"], errors="raise"
    ).to_numpy(dtype=np.float64)
    depth_bins = np.floor(balanced_depths / width + 1.0e-10).astype(np.int64)
    grouping = pd.DataFrame(
        {
            "source": balanced_samples["source"].astype(str),
            "source_file": balanced_samples["source_file"].astype(str),
            "depth_bin": depth_bins,
            "role": role_values[balance_selected],
            "component": balanced_samples[
                "quotient_leakage_component_id"
            ].astype(str),
        }
    )
    group_columns = ["source", "source_file", "depth_bin"]
    if bool(
        (
            grouping.groupby(group_columns, sort=False, dropna=False)["role"]
            .nunique(dropna=False)
            > 1
        ).any()
    ):
        raise MethodPaperRuntimeError("a profile depth bin crosses inner roles")
    if bool(
        (
            grouping.groupby(group_columns, sort=False, dropna=False)["component"]
            .nunique(dropna=False)
            > 1
        ).any()
    ):
        raise MethodPaperRuntimeError(
            "a profile depth bin crosses leakage components"
        )

    selected_weights = pd.Series(weights[balance_selected], dtype="float64")
    denominators = selected_weights.groupby(
        [grouping[column] for column in group_columns], sort=False
    ).transform("sum")
    denominator_values = denominators.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(denominator_values) & (denominator_values > 0.0)):
        raise MethodPaperRuntimeError("profile depth-bin weight sums are invalid")
    result = weights.copy()
    result[balance_selected] = weights[balance_selected] / denominator_values
    balanced_sums = pd.Series(result[balance_selected]).groupby(
        [grouping[column] for column in group_columns], sort=False
    ).sum()
    if not np.allclose(
        balanced_sums.to_numpy(dtype=float), 1.0, rtol=0.0, atol=1.0e-6
    ):
        raise MethodPaperRuntimeError("profile depth-bin weights do not sum to one")
    return result.astype(np.float32)


def native_support_interpolation_weights(
    observed_mask: np.ndarray,
    loss_config: Mapping[str, Any],
) -> np.ndarray:
    """Resolve a fail-closed per-row interpolation confidence policy."""

    mask = np.asarray(observed_mask, dtype=bool)
    if mask.ndim != 2:
        raise MethodPaperRuntimeError("native observed mask must be two-dimensional")
    default_weight = float(loss_config.get("interpolated_target_weight", 1.0))
    if not np.isfinite(default_weight) or not 0.0 <= default_weight <= 1.0:
        raise MethodPaperRuntimeError(
            "default interpolated target weight must be within [0, 1]"
        )
    policy = dict(loss_config.get("native_support_interpolation", {}))
    if not bool(policy.get("enabled", False)):
        return np.full(len(mask), default_weight, dtype=np.float32)
    classes = list(policy.get("classes", []))
    if not classes:
        raise MethodPaperRuntimeError(
            "native-support interpolation classes are required when enabled"
        )
    counts = mask.sum(axis=1).astype(np.int64)
    assigned = np.zeros(len(mask), dtype=bool)
    weights = np.zeros(len(mask), dtype=np.float64)
    support_domain_coverage = np.zeros(mask.shape[1] + 1, dtype=np.int64)
    for entry in classes:
        if not isinstance(entry, Mapping):
            raise MethodPaperRuntimeError(
                "native-support interpolation class must be a mapping"
            )
        minimum = int(entry["min_observed"])
        maximum = int(entry["max_observed"])
        weight = float(entry["interpolated_target_weight"])
        if minimum < 0 or maximum < minimum or maximum > mask.shape[1]:
            raise MethodPaperRuntimeError(
                "native-support interpolation class bounds are invalid"
            )
        if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
            raise MethodPaperRuntimeError(
                "native-support interpolation class weight must be within [0, 1]"
            )
        support_domain_coverage[minimum : maximum + 1] += 1
        selected = (counts >= minimum) & (counts <= maximum)
        if bool((assigned & selected).any()):
            raise MethodPaperRuntimeError(
                "native-support interpolation classes overlap"
            )
        assigned[selected] = True
        weights[selected] = weight
    if bool((support_domain_coverage > 1).any()):
        raise MethodPaperRuntimeError(
            "native-support interpolation classes overlap"
        )
    if bool((support_domain_coverage == 0).any()):
        missing_domain = np.flatnonzero(support_domain_coverage == 0).astype(int)
        raise MethodPaperRuntimeError(
            "native-support interpolation classes do not cover the full support "
            f"domain: {missing_domain.tolist()}"
        )
    if not bool(assigned.all()):
        missing_counts = sorted(set(counts[~assigned].astype(int).tolist()))
        raise MethodPaperRuntimeError(
            "native-support interpolation classes do not cover observed counts: "
            f"{missing_counts}"
        )
    return weights.astype(np.float32)


def prepare_method_paper_data(
    model_view_dir: str | Path,
    split_table_path: str | Path,
    protocol: Mapping[str, Any],
    *,
    neutralized_features: Sequence[str] = (),
) -> PreparedMethodPaperData:
    """Materialize only the train-only authority and prepare frozen inputs."""

    serving: SPVAAgServingView = load_serving_view(model_view_dir)
    boundary = dict(protocol["data_boundary"])
    split = resolve_method_paper_split(
        serving.samples,
        split_table_path,
        split_column=str(boundary["inner_split_column"]),
        expected_fit_rows=int(boundary["inner_rows"]["fit"]),
        expected_selection_rows=int(boundary["inner_rows"]["selection"]),
    )
    all_positions = np.concatenate([split.fit_positions, split.selection_positions])
    all_positions.sort()
    if not np.array_equal(all_positions, np.arange(len(serving.samples))):
        raise MethodPaperRuntimeError("inner roles do not partition the train-only authority")
    fit_view: SPVAAgFitView = load_fit_view(
        serving,
        serving.samples["sample_id"].astype(str).tolist(),
    )
    dynamic, dynamic_features = augment_method_paper_predictors(
        serving.samples,
        serving.dynamic,
        serving.dynamic_features,
    )
    ablation = neutralize_method_paper_features(
        dynamic,
        serving.static,
        dynamic_features=dynamic_features,
        static_features=serving.static_features,
        fit_positions=split.fit_positions,
        neutralized_features=neutralized_features,
    )
    dynamic_standardizer = TrainFoldStandardizer.fit(
        ablation.dynamic, split.fit_positions
    )
    static_standardizer = TrainFoldStandardizer.fit(
        ablation.static, split.fit_positions
    )
    normalized_dynamic = dynamic_standardizer.transform(ablation.dynamic)
    normalized_static = static_standardizer.transform(ablation.static)
    expected_dynamic = tuple(protocol["feature_contract"]["dynamic_features"])
    expected_static = tuple(protocol["feature_contract"]["static_features"])
    if dynamic_features != expected_dynamic or tuple(serving.static_features) != expected_static:
        raise MethodPaperRuntimeError("prepared predictor order differs from frozen protocol")
    training = dict(protocol["common_neural_training"])
    weighting = dict(training["loss"]["sample_group_weighting"])
    weights = sample_group_power_weights(
        serving.samples, power=float(weighting["weight_power"])
    )
    profile_weighting = dict(weighting.get("profile_depth_bin_balance", {}))
    if bool(profile_weighting.get("enabled", False)):
        weights = profile_depth_bin_balanced_weights(
            serving.samples,
            weights,
            split.roles,
            source_file_suffixes=tuple(profile_weighting["source_file_suffixes"]),
            source_file_contains=tuple(profile_weighting["source_file_contains"]),
            depth_bin_width_m=float(profile_weighting["depth_bin_width_m"]),
            require_single_datetime_and_location=bool(
                profile_weighting.get(
                    "require_single_datetime_and_location", True
                )
            ),
            invalid_depth_policy=str(
                profile_weighting.get(
                    "invalid_depth_policy", "retain_base_weight"
                )
            ),
        )
    return PreparedMethodPaperData(
        samples=serving.samples,
        dynamic=normalized_dynamic,
        static=normalized_static,
        values=fit_view.values,
        observed_mask=fit_view.observed_mask,
        training_mask=fit_view.training_mask,
        wavelengths=fit_view.wavelengths.astype(np.float32),
        dynamic_features=dynamic_features,
        static_features=tuple(serving.static_features),
        split=split,
        dynamic_standardizer=dynamic_standardizer,
        static_standardizer=static_standardizer,
        sample_weights=weights,
        ablation_fill_values=ablation.fill_values,
    )


def prepare_method_paper_refit_data(
    model_view_dir: str | Path,
    protocol: Mapping[str, Any],
) -> PreparedMethodPaperData:
    """Prepare the complete train-only fit pool after model selection is frozen.

    This entry point deliberately has no selection positions.  It is only for
    fixed-epoch refits whose epoch counts were selected on the inner split
    before this function is called.  Consequently, neither outer validation
    nor formal test is representable at this boundary.
    """

    serving: SPVAAgServingView = load_serving_view(model_view_dir)
    boundary = dict(protocol["data_boundary"])
    expected_rows = int(
        boundary.get(
            "train_only_rows",
            int(boundary["inner_rows"]["fit"])
            + int(boundary["inner_rows"]["selection"]),
        )
    )
    if len(serving.samples) != expected_rows:
        raise MethodPaperRuntimeError("refit train-only row count drifted")
    sample_ids = serving.samples["sample_id"].astype(str).tolist()
    fit_view: SPVAAgFitView = load_fit_view(serving, sample_ids)
    if tuple(fit_view.sample_ids) != tuple(sample_ids):
        raise MethodPaperRuntimeError("refit target order drifted")

    fit_positions = np.arange(len(serving.samples), dtype=np.int64)
    roles = np.full(len(serving.samples), "full_fit_pool", dtype=object)
    split = MethodPaperSplit(
        fit_positions=fit_positions,
        selection_positions=np.asarray([], dtype=np.int64),
        roles=roles,
    )
    dynamic, dynamic_features = augment_method_paper_predictors(
        serving.samples,
        serving.dynamic,
        serving.dynamic_features,
    )
    ablation = neutralize_method_paper_features(
        dynamic,
        serving.static,
        dynamic_features=dynamic_features,
        static_features=serving.static_features,
        fit_positions=fit_positions,
        neutralized_features=(),
    )
    dynamic_standardizer = TrainFoldStandardizer.fit(
        ablation.dynamic, fit_positions
    )
    static_standardizer = TrainFoldStandardizer.fit(
        ablation.static, fit_positions
    )
    expected_dynamic = tuple(protocol["feature_contract"]["dynamic_features"])
    expected_static = tuple(protocol["feature_contract"]["static_features"])
    if dynamic_features != expected_dynamic or tuple(serving.static_features) != expected_static:
        raise MethodPaperRuntimeError("refit predictor order differs from frozen protocol")

    training = dict(protocol["common_neural_training"])
    weighting = dict(training["loss"]["sample_group_weighting"])
    weights = sample_group_power_weights(
        serving.samples, power=float(weighting["weight_power"])
    )
    profile_weighting = dict(weighting.get("profile_depth_bin_balance", {}))
    if bool(profile_weighting.get("enabled", False)):
        weights = profile_depth_bin_balanced_weights(
            serving.samples,
            weights,
            roles,
            source_file_suffixes=tuple(profile_weighting["source_file_suffixes"]),
            source_file_contains=tuple(profile_weighting["source_file_contains"]),
            depth_bin_width_m=float(profile_weighting["depth_bin_width_m"]),
            require_single_datetime_and_location=bool(
                profile_weighting.get("require_single_datetime_and_location", True)
            ),
            invalid_depth_policy=str(
                profile_weighting.get("invalid_depth_policy", "retain_base_weight")
            ),
        )
    return PreparedMethodPaperData(
        samples=serving.samples,
        dynamic=dynamic_standardizer.transform(ablation.dynamic),
        static=static_standardizer.transform(ablation.static),
        values=fit_view.values,
        observed_mask=fit_view.observed_mask,
        training_mask=fit_view.training_mask,
        wavelengths=fit_view.wavelengths.astype(np.float32),
        dynamic_features=dynamic_features,
        static_features=tuple(serving.static_features),
        split=split,
        dynamic_standardizer=dynamic_standardizer,
        static_standardizer=static_standardizer,
        sample_weights=weights,
        ablation_fill_values=ablation.fill_values,
    )


def normalization_payload(
    data: PreparedMethodPaperData,
    *,
    fit_roles: Sequence[str] = ("inner_fit",),
) -> dict[str, Any]:
    return {
        "dynamic_features": list(data.dynamic_features),
        "static_features": list(data.static_features),
        "dynamic": {
            "median": data.dynamic_standardizer.medians.tolist(),
            "mean": data.dynamic_standardizer.means.tolist(),
            "scale": data.dynamic_standardizer.scales.tolist(),
        },
        "static": {
            "median": data.static_standardizer.medians.tolist(),
            "mean": data.static_standardizer.means.tolist(),
            "scale": data.static_standardizer.scales.tolist(),
        },
        "ablation_fill_values": dict(data.ablation_fill_values),
        "fit_roles": [str(value) for value in fit_roles],
        "formal_validation_or_test_used": False,
    }


def build_method_paper_model(
    protocol: Mapping[str, Any],
    *,
    model_kind: str,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    feature_contract = dict(protocol["feature_contract"])
    n_dynamic = int(feature_contract["dynamic_feature_count"])
    n_static = int(feature_contract["static_feature_count"])
    n_wavelengths = int(protocol["reporting_contract"]["wavelength_curve_nm"]["count"])
    if model_kind == "promoted_auxiliary_residual_moe":
        parameters = dict(protocol["main_model_reporting"]["architecture"])
        parameters.update(
            {
                "n_dynamic": n_dynamic,
                "n_static": n_static,
                "n_wavelengths": n_wavelengths,
                "depth_feature_index": METHOD_PAPER_DYNAMIC_FEATURES.index("depth_m"),
            }
        )
        return build_promoted_v2_model("auxiliary_residual_moe", {}, parameters)
    if model_kind == "plain_all_feature_mlp":
        baselines = {
            str(item["baseline_id"]): item for item in protocol["baselines"]
        }
        architecture = dict(baselines["plain_all_feature_mlp"]["architecture"])
        architecture.update(
            {
                "n_dynamic": n_dynamic,
                "n_static": n_static,
                "n_wavelengths": n_wavelengths,
            }
        )
        model = build_plain_all_feature_mlp(architecture)
        return model, {
            "architecture_id": "plain_all_feature_mlp",
            "parameters": architecture,
            "trainable_parameters": int(
                sum(value.numel() for value in model.parameters() if value.requires_grad)
            ),
        }
    raise MethodPaperRuntimeError(f"unsupported method-paper model kind: {model_kind}")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _batches(
    positions: np.ndarray,
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
) -> list[np.ndarray]:
    order = np.asarray(positions, dtype=np.int64).copy()
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def method_paper_loss_kwargs(protocol: Mapping[str, Any]) -> dict[str, Any]:
    loss = dict(protocol["common_neural_training"]["loss"])
    return {
        "masked_mse_weight": float(loss["masked_mse_weight"]),
        "smoothness_weight": float(loss["smoothness_second_difference_weight"]),
        "monotonic_nonincreasing_weight": float(
            loss["monotonic_nonincreasing_weight"]
        ),
        "adjacent_delta_upper_weight": float(loss["adjacent_delta_upper_weight"]),
        "adjacent_delta_upper_bound": float(loss["adjacent_delta_upper_bound"]),
        "keyband_magnitude_weight": float(loss["keyband_magnitude_weight"]),
        "slope_loss_weight": float(loss["slope_loss_weight"]),
        "wavelength_weighting": str(loss["wavelength_weighting"]),
        "uv_boost_weight": float(loss["uv_boost_weight"]),
        "keyband_wavelengths": tuple(int(value) for value in loss["keyband_wavelengths"]),
        "slope_windows": tuple(
            (int(window[0]), int(window[1])) for window in loss["slope_windows"]
        ),
        "slope_min_observed": int(loss["slope_min_observed"]),
        "slope_min_span_fraction": float(
            loss.get("slope_min_span_fraction", 0.0)
        ),
        "interpolated_target_weight": float(
            loss.get("interpolated_target_weight", 1.0)
        ),
    }


def weighted_spectrum_metrics(
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    row_weights: np.ndarray,
    *,
    baseline: np.ndarray | None = None,
    allow_empty: bool = False,
) -> dict[str, Any]:
    valid = (
        np.asarray(mask, dtype=bool)
        & np.isfinite(true)
        & np.isfinite(prediction)
    )
    weights = np.asarray(row_weights, dtype=float).reshape(-1)
    if len(weights) != len(true) or not np.all(np.isfinite(weights) & (weights > 0.0)):
        raise MethodPaperRuntimeError("metric row weights are invalid")
    counts = valid.sum(axis=1).astype(float)
    valid_rows = counts > 0.0
    if not bool(valid_rows.any()):
        if allow_empty:
            return {
                "metric_available": False,
                "n_observed_cells": 0,
                "n_weighted_spectra": 0,
                "row_weight_sum": 0.0,
                "target_standard_deviation": float("nan"),
                "rmse": float("nan"),
                "mae": float("nan"),
                "bias": float("nan"),
                "r2": float("nan"),
                "skill_vs_inner_fit_mean": float("nan"),
            }
        raise MethodPaperRuntimeError("metric selection has no observed target cells")
    cell_weights = np.zeros_like(np.asarray(true, dtype=float))
    cell_weights[valid_rows] = (weights[valid_rows] / counts[valid_rows])[:, None]
    cell_weights *= valid
    total = float(cell_weights.sum())
    residual = np.where(valid, np.asarray(prediction) - np.asarray(true), 0.0)
    safe_true = np.where(valid, true, 0.0)
    mse = float(np.sum(cell_weights * residual**2) / total)
    mae = float(np.sum(cell_weights * np.abs(residual)) / total)
    bias = float(np.sum(cell_weights * residual) / total)
    mean = float(np.sum(cell_weights * safe_true) / total)
    variance = float(
        np.sum(cell_weights * np.where(valid, (true - mean) ** 2, 0.0)) / total
    )
    r2 = float("nan") if variance <= 1.0e-12 else 1.0 - mse / variance
    skill = float("nan")
    if baseline is not None:
        base = np.asarray(baseline, dtype=float)
        if base.shape != true.shape:
            base = np.broadcast_to(base.reshape(1, -1), true.shape)
        base_valid = valid & np.isfinite(base)
        base_weights = cell_weights * base_valid
        base_total = float(base_weights.sum())
        if base_total > 0.0:
            base_mse = float(
                np.sum(base_weights * np.where(base_valid, base - true, 0.0) ** 2)
                / base_total
            )
            if base_mse > 1.0e-12:
                skill = 1.0 - mse / base_mse
    return {
        "metric_available": True,
        "n_observed_cells": int(valid.sum()),
        "n_weighted_spectra": int(valid_rows.sum()),
        "row_weight_sum": float(weights[valid_rows].sum()),
        "target_standard_deviation": float(np.sqrt(variance)),
        "rmse": float(np.sqrt(mse)),
        "mae": mae,
        "bias": bias,
        "r2": r2,
        "skill_vs_inner_fit_mean": skill,
    }


def weighted_wavelength_mean(
    values: np.ndarray,
    mask: np.ndarray,
    row_weights: np.ndarray,
) -> np.ndarray:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
    weights = np.asarray(row_weights, dtype=float).reshape(-1, 1)
    numerator = np.where(valid, values * weights, 0.0).sum(axis=0)
    denominator = (valid * weights).sum(axis=0)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros(values.shape[1], dtype=float),
        where=denominator > 0.0,
    )


def _predict_log(
    model: torch.nn.Module,
    data: PreparedMethodPaperData,
    positions: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    clip: tuple[float, float],
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch in _batches(positions, batch_size, shuffle=False, seed=0):
            output = model(
                torch.from_numpy(data.dynamic[batch]).to(device),
                torch.from_numpy(data.static[batch]).to(device),
            )
            chunks.append(output.detach().cpu().numpy())
    prediction = np.concatenate(chunks, axis=0)
    return np.clip(prediction, float(clip[0]), float(clip[1])).astype(np.float32)


def _evaluate_objective(
    model: torch.nn.Module,
    tensors: Mapping[str, torch.Tensor],
    positions: np.ndarray,
    *,
    batch_size: int,
    seed: int,
    device: torch.device,
    loss_kwargs: Mapping[str, Any],
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for batch in _batches(positions, batch_size, shuffle=False, seed=seed):
            idx = torch.as_tensor(batch, dtype=torch.long)
            prediction = model(
                tensors["dynamic"][idx].to(device),
                tensors["static"][idx].to(device),
            )
            loss, _ = spectral_masked_loss_spva(
                prediction,
                tensors["target"][idx].to(device),
                tensors["mask"][idx].to(device),
                wavelengths_nm=tensors["wavelengths"].to(device),
                native_observed_mask=tensors["observed_mask"][idx].to(device),
                interpolated_target_weight=tensors[
                    "interpolated_target_weight"
                ][idx].to(device),
                sample_weight=tensors["sample_weight"][idx].to(device),
                **dict(loss_kwargs),
            )
            losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def train_method_paper_neural_member(
    protocol: Mapping[str, Any],
    data: PreparedMethodPaperData,
    *,
    model_kind: str,
    experiment_id: str,
    seed: int,
    run_dir: str | Path,
    protocol_sha256: str,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Train one frozen neural comparison member on inner roles only."""

    root = Path(run_dir)
    if root.exists():
        raise FileExistsError("method-paper member run directory already exists")
    root.mkdir(parents=True)
    if not torch.cuda.is_available():
        raise MethodPaperRuntimeError("frozen method-paper neural training requires CUDA")
    training = dict(protocol["common_neural_training"])
    if int(seed) not in [int(value) for value in training["seeds"]]:
        raise MethodPaperRuntimeError("seed is outside the frozen method-paper set")
    if str(training["device"]) != "cuda" or str(training["numerical_precision"]) != (
        "torch_float32_no_amp"
    ):
        raise MethodPaperRuntimeError("method-paper CUDA/precision contract drifted")
    _set_seed(int(seed))
    device = torch.device("cuda")
    model, architecture = build_method_paper_model(protocol, model_kind=model_kind)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    if str(training["learning_rate_schedule"]) != "constant":
        raise MethodPaperRuntimeError("only the frozen constant schedule is allowed")
    target_log, target_mask = make_log_targets(data.values, data.training_mask)
    tensors = {
        "dynamic": torch.from_numpy(data.dynamic),
        "static": torch.from_numpy(data.static),
        "target": torch.from_numpy(target_log),
        "mask": torch.from_numpy(target_mask),
        "observed_mask": torch.from_numpy(data.observed_mask),
        "wavelengths": torch.from_numpy(data.wavelengths.astype(np.float32)),
        "sample_weight": torch.from_numpy(data.sample_weights.astype(np.float32)),
        "interpolated_target_weight": torch.from_numpy(
            native_support_interpolation_weights(
                data.observed_mask, dict(training["loss"])
            )
        ),
    }
    loss_kwargs = method_paper_loss_kwargs(protocol)
    loss_kwargs.pop("interpolated_target_weight")
    batch_size = int(training["batch_size"])
    max_epochs = int(training["max_epochs"])
    patience = int(training["patience"])
    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_epoch: int | None = None
    epochs_without_improvement = 0
    checkpoint_path = root / "best_checkpoint.pt"
    progress_path = root / "training_progress.jsonl"
    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        last_parts: dict[str, float] = {}
        for batch in _batches(
            data.split.fit_positions,
            batch_size,
            shuffle=True,
            seed=int(seed) + epoch,
        ):
            idx = torch.as_tensor(batch, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(
                tensors["dynamic"][idx].to(device),
                tensors["static"][idx].to(device),
            )
            loss, last_parts = spectral_masked_loss_spva(
                prediction,
                tensors["target"][idx].to(device),
                tensors["mask"][idx].to(device),
                wavelengths_nm=tensors["wavelengths"].to(device),
                native_observed_mask=tensors["observed_mask"][idx].to(device),
                interpolated_target_weight=tensors[
                    "interpolated_target_weight"
                ][idx].to(device),
                sample_weight=tensors["sample_weight"][idx].to(device),
                **loss_kwargs,
            )
            if not bool(torch.isfinite(loss)):
                raise MethodPaperRuntimeError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        selection_loss = _evaluate_objective(
            model,
            tensors,
            data.split.selection_positions,
            batch_size=batch_size,
            seed=int(seed),
            device=device,
            loss_kwargs=loss_kwargs,
        )
        row = {
            "epoch": epoch,
            "fit_loss": float(np.mean(epoch_losses)),
            "inner_selection_loss": selection_loss,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            **{f"last_{key}": float(value) for key, value in last_parts.items()},
        }
        history.append(row)
        with progress_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if selection_loss < best_loss:
            best_loss = selection_loss
            best_epoch = epoch
            state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            staging = root / ".best_checkpoint.pt.partial"
            torch.save(
                {
                    "epoch": epoch,
                    "inner_selection_loss": selection_loss,
                    "model_state_dict": state,
                    "seed": int(seed),
                    "experiment_id": str(experiment_id),
                    "architecture": architecture,
                    "protocol_sha256": str(protocol_sha256),
                    "provenance": _json_safe(provenance),
                    "formal_validation_or_test_used": False,
                },
                staging,
            )
            os.replace(staging, checkpoint_path)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break
    if best_epoch is None or not checkpoint_path.is_file():
        raise MethodPaperRuntimeError("no valid inner-selection checkpoint was produced")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    clip = tuple(float(value) for value in training["prediction_log_clip"])
    prediction_log = _predict_log(
        model,
        data,
        data.split.selection_positions,
        batch_size=batch_size,
        device=device,
        clip=(clip[0], clip[1]),
    )
    metrics = _inner_selection_metrics(data, prediction_log, protocol)
    normalization_path = root / "normalization.json"
    _write_json(normalization_path, normalization_payload(data))
    pd.DataFrame(history).to_csv(root / "history.csv", index=False)
    _write_json(root / "inner_selection_metrics.json", metrics)
    completed = {
        "status": "method_paper_neural_member_completed_valid",
        "experiment_id": str(experiment_id),
        "model_kind": str(model_kind),
        "seed": int(seed),
        "epochs_run": len(history),
        "best_epoch": int(best_epoch),
        "best_inner_selection_loss": float(best_loss),
        "architecture": architecture,
        "protocol_sha256": str(protocol_sha256),
        "provenance": _json_safe(provenance),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "normalization_sha256": sha256_file(normalization_path),
        "history_sha256": sha256_file(root / "history.csv"),
        "inner_selection_metrics_sha256": sha256_file(
            root / "inner_selection_metrics.json"
        ),
        "fit_rows": int(len(data.split.fit_positions)),
        "inner_selection_rows": int(len(data.split.selection_positions)),
        "formal_validation_rows": 0,
        "formal_test_rows": 0,
        "e16_run": False,
        "e23_run": False,
    }
    _write_json(root / "completed.json", completed)
    return completed


def train_method_paper_neural_refit_member(
    protocol: Mapping[str, Any],
    data: PreparedMethodPaperData,
    *,
    model_kind: str,
    experiment_id: str,
    seed: int,
    fixed_epochs: int,
    run_dir: str | Path,
    protocol_sha256: str,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Refit one frozen member on the full train-only pool for fixed epochs."""

    root = Path(run_dir)
    if root.exists():
        raise FileExistsError("method-paper refit member run directory already exists")
    root.mkdir(parents=True)
    if not torch.cuda.is_available():
        raise MethodPaperRuntimeError("frozen method-paper refit requires CUDA")
    if len(data.split.selection_positions) != 0:
        raise MethodPaperRuntimeError("refit data unexpectedly contains selection rows")
    expected_positions = np.arange(len(data.samples), dtype=np.int64)
    if not np.array_equal(data.split.fit_positions, expected_positions):
        raise MethodPaperRuntimeError("refit fit positions do not cover the full pool")

    training = dict(protocol["common_neural_training"])
    if int(seed) not in [int(value) for value in training["seeds"]]:
        raise MethodPaperRuntimeError("refit seed is outside the frozen set")
    epochs = int(fixed_epochs)
    if epochs < 1 or epochs > int(training["max_epochs"]):
        raise MethodPaperRuntimeError("refit fixed epoch count is outside the frozen range")
    if str(training["device"]) != "cuda" or str(training["numerical_precision"]) != (
        "torch_float32_no_amp"
    ):
        raise MethodPaperRuntimeError("method-paper refit CUDA/precision contract drifted")
    if str(training["learning_rate_schedule"]) != "constant":
        raise MethodPaperRuntimeError("only the frozen constant schedule is allowed")

    _set_seed(int(seed))
    device = torch.device("cuda")
    model, architecture = build_method_paper_model(protocol, model_kind=model_kind)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    target_log, target_mask = make_log_targets(data.values, data.training_mask)
    tensors = {
        "dynamic": torch.from_numpy(data.dynamic),
        "static": torch.from_numpy(data.static),
        "target": torch.from_numpy(target_log),
        "mask": torch.from_numpy(target_mask),
        "observed_mask": torch.from_numpy(data.observed_mask),
        "wavelengths": torch.from_numpy(data.wavelengths.astype(np.float32)),
        "sample_weight": torch.from_numpy(data.sample_weights.astype(np.float32)),
        "interpolated_target_weight": torch.from_numpy(
            native_support_interpolation_weights(
                data.observed_mask, dict(training["loss"])
            )
        ),
    }
    loss_kwargs = method_paper_loss_kwargs(protocol)
    loss_kwargs.pop("interpolated_target_weight")
    batch_size = int(training["batch_size"])
    history: list[dict[str, Any]] = []
    progress_path = root / "refit_progress.jsonl"
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        last_parts: dict[str, float] = {}
        for batch in _batches(
            data.split.fit_positions,
            batch_size,
            shuffle=True,
            seed=int(seed) + epoch,
        ):
            idx = torch.as_tensor(batch, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(
                tensors["dynamic"][idx].to(device),
                tensors["static"][idx].to(device),
            )
            loss, last_parts = spectral_masked_loss_spva(
                prediction,
                tensors["target"][idx].to(device),
                tensors["mask"][idx].to(device),
                wavelengths_nm=tensors["wavelengths"].to(device),
                native_observed_mask=tensors["observed_mask"][idx].to(device),
                interpolated_target_weight=tensors[
                    "interpolated_target_weight"
                ][idx].to(device),
                sample_weight=tensors["sample_weight"][idx].to(device),
                **loss_kwargs,
            )
            if not bool(torch.isfinite(loss)):
                raise MethodPaperRuntimeError("nonfinite refit loss")
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        row = {
            "epoch": epoch,
            "full_fit_loss": float(np.mean(epoch_losses)),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            **{f"last_{key}": float(value) for key, value in last_parts.items()},
        }
        history.append(row)
        with progress_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    checkpoint_path = root / "final_checkpoint.pt"
    checkpoint_staging = root / ".final_checkpoint.pt.partial"
    state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    torch.save(
        {
            "epoch": epochs,
            "checkpoint_selection": "final_epoch_frozen_from_inner_selection",
            "model_state_dict": state,
            "seed": int(seed),
            "experiment_id": str(experiment_id),
            "architecture": architecture,
            "protocol_sha256": str(protocol_sha256),
            "provenance": _json_safe(provenance),
            "outer_validation_or_formal_test_used": False,
        },
        checkpoint_staging,
    )
    os.replace(checkpoint_staging, checkpoint_path)
    normalization_path = root / "normalization.json"
    _write_json(
        normalization_path,
        normalization_payload(data, fit_roles=("full_train_fit_pool",)),
    )
    history_path = root / "history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)
    completed = {
        "status": "method_paper_corrective_refit_member_completed_valid",
        "experiment_id": str(experiment_id),
        "model_kind": str(model_kind),
        "seed": int(seed),
        "epochs_run": epochs,
        "selected_epoch": epochs,
        "checkpoint_selection": "final_epoch_frozen_from_inner_selection",
        "architecture": architecture,
        "protocol_sha256": str(protocol_sha256),
        "provenance": _json_safe(provenance),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "normalization_sha256": sha256_file(normalization_path),
        "history_sha256": sha256_file(history_path),
        "progress_sha256": sha256_file(progress_path),
        "fit_rows": int(len(data.split.fit_positions)),
        "observed_target_cells": int(data.observed_mask.sum()),
        "training_target_cells": int(data.training_mask.sum()),
        "outer_validation_rows": 0,
        "formal_test_rows": 0,
        "e16_run": False,
        "e23_run": False,
    }
    _write_json(root / "completed.json", completed)
    del model, optimizer, state, tensors
    torch.cuda.empty_cache()
    return completed


def _inner_selection_metrics(
    data: PreparedMethodPaperData,
    prediction_log: np.ndarray,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    positions = data.split.selection_positions
    true_linear = data.values[positions]
    observed = data.observed_mask[positions]
    prediction_linear = inverse_log_predictions(prediction_log)
    fit_log, fit_mask = make_log_targets(
        data.values[data.split.fit_positions],
        data.observed_mask[data.split.fit_positions],
    )
    fit_mean_log = weighted_wavelength_mean(
        fit_log,
        fit_mask,
        data.sample_weights[data.split.fit_positions],
    )
    fit_mean_linear = inverse_log_predictions(fit_mean_log)
    metrics: dict[str, Any] = {
        "linear_sample_group_weighted": weighted_spectrum_metrics(
            true_linear,
            prediction_linear,
            observed,
            data.sample_weights[positions],
            baseline=fit_mean_linear,
        ),
        "linear_cell_micro": masked_regression_metrics(
            true_linear,
            prediction_linear,
            observed,
            baseline=fit_mean_linear,
        ),
        "log_sample_group_weighted": weighted_spectrum_metrics(
            make_log_targets(true_linear, observed)[0],
            prediction_log,
            observed,
            data.sample_weights[positions],
            baseline=fit_mean_log,
        ),
    }
    wavelengths = data.wavelengths.astype(int)
    representative: dict[str, Any] = {}
    for output_id in protocol["reporting_contract"]["representative_outputs"][
        "magnitude"
    ]:
        wavelength = int(str(output_id).removeprefix("ag"))
        matches = np.flatnonzero(wavelengths == wavelength)
        if len(matches) != 1:
            raise MethodPaperRuntimeError(
                f"representative wavelength is absent or duplicated: {wavelength}"
            )
        column = int(matches[0])
        representative[str(output_id)] = weighted_spectrum_metrics(
            true_linear[:, column : column + 1],
            prediction_linear[:, column : column + 1],
            observed[:, column : column + 1],
            data.sample_weights[positions],
            baseline=fit_mean_linear[column : column + 1],
            allow_empty=True,
        )
    metrics["representative_magnitudes"] = representative

    loss = dict(protocol["common_neural_training"]["loss"])
    min_observed = int(loss["slope_min_observed"])
    min_span_fraction = float(loss.get("slope_min_span_fraction", 0.0))
    slope_metrics: dict[str, Any] = {}
    for output_id in protocol["reporting_contract"]["representative_outputs"][
        "spectral_window_slopes"
    ]:
        bounds = str(output_id).removeprefix("S").split("-", maxsplit=1)
        if len(bounds) != 2:
            raise MethodPaperRuntimeError(f"invalid slope output ID: {output_id}")
        start, end = (int(value) for value in bounds)
        shared = observed & np.isfinite(prediction_linear)
        true_slope = window_slopes(
            true_linear,
            shared,
            wavelengths,
            start,
            end,
            min_observed=min_observed,
            min_span_fraction=min_span_fraction,
        )
        predicted_slope = window_slopes(
            prediction_linear,
            shared,
            wavelengths,
            start,
            end,
            min_observed=min_observed,
            min_span_fraction=min_span_fraction,
        )
        baseline_slope = window_slopes(
            np.broadcast_to(fit_mean_linear.reshape(1, -1), true_linear.shape),
            shared,
            wavelengths,
            start,
            end,
            min_observed=min_observed,
            min_span_fraction=min_span_fraction,
        )
        valid = np.isfinite(true_slope) & np.isfinite(predicted_slope)
        if not bool(valid.any()):
            slope_metrics[str(output_id)] = {
                "metric_available": False,
                "n_observed_cells": 0,
                "n_weighted_spectra": 0,
                "row_weight_sum": 0.0,
                "target_standard_deviation": float("nan"),
                "rmse": float("nan"),
                "mae": float("nan"),
                "bias": float("nan"),
                "r2": float("nan"),
                "skill_vs_inner_fit_mean": float("nan"),
            }
            continue
        slope_metrics[str(output_id)] = weighted_spectrum_metrics(
            true_slope.reshape(-1, 1),
            predicted_slope.reshape(-1, 1),
            valid.reshape(-1, 1),
            data.sample_weights[positions],
            baseline=baseline_slope.reshape(-1, 1),
        )
    metrics["representative_slopes"] = slope_metrics

    support_counts = observed.sum(axis=1).astype(int)
    support_metrics: dict[str, Any] = {}
    policy = dict(loss.get("native_support_interpolation", {}))
    for entry in policy.get("classes", []):
        support_id = str(entry.get("support_class_id", "")).strip()
        if not support_id:
            continue
        selected = (support_counts >= int(entry["min_observed"])) & (
            support_counts <= int(entry["max_observed"])
        )
        observed_cells = int(observed[selected].sum())
        support_metrics[support_id] = {
            "rows": int(selected.sum()),
            "observed_cells": observed_cells,
            **weighted_spectrum_metrics(
                true_linear[selected],
                prediction_linear[selected],
                observed[selected],
                data.sample_weights[positions][selected],
                baseline=fit_mean_linear,
                allow_empty=True,
            ),
        }
    metrics["native_support_classes"] = support_metrics
    return metrics


def evaluate_inner_selection_prediction(
    data: PreparedMethodPaperData,
    prediction_log: np.ndarray,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate one frozen prediction on native inner-selection support."""

    return _inner_selection_metrics(data, prediction_log, protocol)


def train_method_paper_mean_baseline(
    protocol: Mapping[str, Any],
    data: PreparedMethodPaperData,
    *,
    run_dir: str | Path,
    protocol_sha256: str,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit the no-parameter, inner-fit weighted mean spectral baseline."""

    root = Path(run_dir)
    if root.exists():
        raise FileExistsError("method-paper mean-baseline run directory already exists")
    root.mkdir(parents=True)
    fit_log, fit_mask = make_log_targets(
        data.values[data.split.fit_positions],
        data.training_mask[data.split.fit_positions],
    )
    mean_log = weighted_wavelength_mean(
        fit_log,
        fit_mask,
        data.sample_weights[data.split.fit_positions],
    ).astype(np.float32)
    clip_values = protocol["common_neural_training"]["prediction_log_clip"]
    mean_log = np.clip(mean_log, float(clip_values[0]), float(clip_values[1]))
    prediction_log = np.broadcast_to(
        mean_log.reshape(1, -1),
        (len(data.split.selection_positions), len(mean_log)),
    ).copy()
    metrics = _inner_selection_metrics(data, prediction_log, protocol)
    artifact_path = root / "train_fold_mean.npz"
    np.savez_compressed(
        artifact_path,
        mean_log=mean_log,
        wavelengths_nm=data.wavelengths.astype(np.float32),
    )
    metrics_path = root / "inner_selection_metrics.json"
    _write_json(metrics_path, metrics)
    completed = {
        "status": "method_paper_mean_baseline_completed_valid",
        "experiment_id": "train_fold_mean_spectrum",
        "protocol_sha256": str(protocol_sha256),
        "provenance": _json_safe(provenance),
        "artifact_sha256": sha256_file(artifact_path),
        "inner_selection_metrics_sha256": sha256_file(metrics_path),
        "fit_rows": int(len(data.split.fit_positions)),
        "inner_selection_rows": int(len(data.split.selection_positions)),
        "formal_validation_rows": 0,
        "formal_test_rows": 0,
        "training_started": False,
        "e16_run": False,
        "e23_run": False,
    }
    _write_json(root / "completed.json", completed)
    return completed


def train_method_paper_fixed_pca_ridge(
    protocol: Mapping[str, Any],
    data: PreparedMethodPaperData,
    *,
    run_dir: str | Path,
    protocol_sha256: str,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit the pre-frozen rank-24 PCA--Ridge baseline on inner-fit rows."""

    from sklearn.linear_model import Ridge

    from spva_ag.experiments.e11_spectral_targets import fit_missing_aware_pca

    baselines = {str(item["baseline_id"]): item for item in protocol["baselines"]}
    baseline = dict(baselines["fixed_rank24_pca_ridge"])
    rank = int(baseline["reconstruction_rank"])
    alpha = float(baseline["ridge_alpha"])
    seed = int(baseline["seed"])
    if rank != 24 or alpha != 10.0 or seed != 42:
        raise MethodPaperRuntimeError("fixed PCA--Ridge contract drifted")
    root = Path(run_dir)
    if root.exists():
        raise FileExistsError("method-paper PCA--Ridge run directory already exists")
    root.mkdir(parents=True)
    log_values, training_mask = make_log_targets(data.values, data.training_mask)
    basis = fit_missing_aware_pca(
        log_values,
        training_mask,
        data.split.fit_positions,
        max_rank=rank,
        min_observed=int(baseline["min_observed_wavelengths"]),
        max_iterations=int(baseline["pca_max_iterations"]),
        tolerance=float(baseline["pca_tolerance"]),
        seed=seed,
    )
    if int(basis.max_rank) != rank or basis.components.shape != (rank, 226):
        raise MethodPaperRuntimeError("missing-aware PCA did not return fixed rank 24")
    eligible = np.asarray(basis.eligible_train_positions, dtype=np.int64)
    if not set(eligible.tolist()).issubset(set(data.split.fit_positions.tolist())):
        raise MethodPaperRuntimeError("PCA eligible rows escaped the inner-fit role")
    predictors = np.concatenate([data.dynamic, data.static], axis=1)
    ridge = Ridge(alpha=alpha, fit_intercept=True)
    ridge.fit(
        predictors[eligible],
        basis.train_scores[:, :rank],
        sample_weight=data.sample_weights[eligible],
    )
    scores = ridge.predict(predictors[data.split.selection_positions])
    prediction_log = (
        np.asarray(basis.mean_log, dtype=np.float32).reshape(1, -1)
        + np.asarray(scores, dtype=np.float32)
        @ np.asarray(basis.components[:rank], dtype=np.float32)
    )
    clip_values = protocol["common_neural_training"]["prediction_log_clip"]
    prediction_log = np.clip(
        prediction_log, float(clip_values[0]), float(clip_values[1])
    ).astype(np.float32)
    metrics = _inner_selection_metrics(data, prediction_log, protocol)
    artifact_path = root / "fixed_rank24_pca_ridge.npz"
    np.savez_compressed(
        artifact_path,
        ridge_coef=np.asarray(ridge.coef_, dtype=np.float32),
        ridge_intercept=np.asarray(ridge.intercept_, dtype=np.float32),
        pca_mean_log=np.asarray(basis.mean_log, dtype=np.float32),
        pca_components=np.asarray(basis.components[:rank], dtype=np.float32),
        wavelengths_nm=data.wavelengths.astype(np.float32),
    )
    normalization_path = root / "normalization.json"
    _write_json(normalization_path, normalization_payload(data))
    metrics_path = root / "inner_selection_metrics.json"
    _write_json(metrics_path, metrics)
    completed = {
        "status": "method_paper_fixed_rank24_pca_ridge_completed_valid",
        "experiment_id": "fixed_rank24_pca_ridge",
        "rank": rank,
        "ridge_alpha": alpha,
        "seed": seed,
        "pca_eligible_fit_rows": int(len(eligible)),
        "pca_iterations_run": int(basis.iterations_run),
        "pca_relative_missing_change": float(basis.relative_missing_change),
        "protocol_sha256": str(protocol_sha256),
        "provenance": _json_safe(provenance),
        "artifact_sha256": sha256_file(artifact_path),
        "normalization_sha256": sha256_file(normalization_path),
        "inner_selection_metrics_sha256": sha256_file(metrics_path),
        "fit_rows": int(len(data.split.fit_positions)),
        "inner_selection_rows": int(len(data.split.selection_positions)),
        "formal_validation_rows": 0,
        "formal_test_rows": 0,
        "outer_validation_used_for_rank_or_alpha_selection": False,
        "serialized_sklearn_estimator": False,
        "e16_run": False,
        "e23_run": False,
    }
    _write_json(root / "completed.json", completed)
    return completed


__all__ = [
    "ALLOWED_INNER_ROLES",
    "METHOD_PAPER_DERIVED_DYNAMIC_FEATURES",
    "METHOD_PAPER_DYNAMIC_FEATURES",
    "METHOD_PAPER_STATIC_FEATURES",
    "MethodPaperAblation",
    "MethodPaperRuntimeError",
    "MethodPaperSplit",
    "PreparedMethodPaperData",
    "augment_method_paper_predictors",
    "build_method_paper_model",
    "load_yaml_mapping",
    "method_paper_loss_kwargs",
    "neutralize_method_paper_features",
    "normalization_payload",
    "evaluate_inner_selection_prediction",
    "prepare_method_paper_data",
    "prepare_method_paper_refit_data",
    "resolve_method_paper_split",
    "sample_group_power_weights",
    "sha256_file",
    "train_method_paper_neural_member",
    "train_method_paper_neural_refit_member",
    "train_method_paper_fixed_pca_ridge",
    "train_method_paper_mean_baseline",
    "weighted_spectrum_metrics",
    "weighted_wavelength_mean",
]
