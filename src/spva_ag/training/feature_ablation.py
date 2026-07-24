from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from spva_ag.models.spva_ag_v1 import DEFAULT_BASE_DYNAMIC_FEATURES, DEFAULT_DYNAMIC_FEATURES
from spva_ag.training.dataset import SPVAAgModelView

TRAINING_CONSTANT_BEFORE_FIT = "training_constant_before_fit"
MODIS26_DYNAMIC_FEATURES: tuple[str, ...] = tuple(DEFAULT_DYNAMIC_FEATURES[len(DEFAULT_BASE_DYNAMIC_FEATURES) :])
WOA7_DYNAMIC_FEATURES: tuple[str, ...] = tuple(
    feature for feature in DEFAULT_BASE_DYNAMIC_FEATURES if feature.startswith("woa_")
)
NON_DISABLEABLE_DYNAMIC_FEATURES: tuple[str, ...] = ("depth_m", "log1p_depth")


def validate_disabled_dynamic_features(
    features: Sequence[str],
    disabled: Iterable[str],
) -> tuple[str, ...]:
    feature_order = tuple(str(feature) for feature in features)
    known = set(feature_order)
    requested: list[str] = []
    seen: set[str] = set()
    for raw_name in disabled:
        name = str(raw_name)
        if name not in known:
            raise ValueError(f"Unknown disabled dynamic feature: {name}")
        if name in seen:
            raise ValueError(f"Duplicate disabled dynamic feature: {name}")
        if name in NON_DISABLEABLE_DYNAMIC_FEATURES:
            raise ValueError(f"Cannot disable required dynamic feature: {name}")
        requested.append(name)
        seen.add(name)
    return tuple(feature for feature in feature_order if feature in seen)


def resolve_disabled_dynamic_fill_values(
    features: Sequence[str],
    disabled_dynamic_features: Sequence[str],
    disabled_dynamic_fill_values: Mapping[str, float] | None,
) -> dict[str, float]:
    disabled = validate_disabled_dynamic_features(features, disabled_dynamic_features)
    raw_mapping = dict(disabled_dynamic_fill_values or {})
    if set(raw_mapping) != set(disabled):
        raise ValueError("disabled_dynamic_fill_values must match disabled_dynamic_features exactly")
    resolved: dict[str, float] = {}
    for feature in disabled:
        value = float(raw_mapping[feature])
        if not np.isfinite(value):
            raise ValueError(f"disabled_dynamic_fill_values must be finite: {feature}")
        resolved[feature] = value
    return resolved


def neutralize_dynamic_features(
    view: SPVAAgModelView,
    disabled_dynamic_fill_values: Mapping[str, float],
) -> SPVAAgModelView:
    if not disabled_dynamic_fill_values:
        return view
    resolved_fill_values = resolve_disabled_dynamic_fill_values(
        view.dynamic_features,
        tuple(disabled_dynamic_fill_values),
        disabled_dynamic_fill_values,
    )
    feature_order = tuple(str(feature) for feature in view.dynamic_features)
    dynamic = np.array(view.dynamic, copy=True)
    for name, fill_value in resolved_fill_values.items():
        idx = feature_order.index(name)
        dynamic[:, idx] = float(fill_value)
    return SPVAAgModelView(
        samples=view.samples,
        dynamic=dynamic,
        static=view.static,
        values=view.values,
        observed_mask=view.observed_mask,
        wavelengths=view.wavelengths,
        dynamic_features=list(view.dynamic_features),
        static_features=list(view.static_features),
    )


__all__ = [
    "MODIS26_DYNAMIC_FEATURES",
    "NON_DISABLEABLE_DYNAMIC_FEATURES",
    "TRAINING_CONSTANT_BEFORE_FIT",
    "WOA7_DYNAMIC_FEATURES",
    "neutralize_dynamic_features",
    "resolve_disabled_dynamic_fill_values",
    "validate_disabled_dynamic_features",
]
