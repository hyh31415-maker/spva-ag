from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spva_ag.evaluation.metric_audit import window_slopes
from spva_ag.training.dataset import SPVAAgModelView


KEYBAND_WAVELENGTHS: tuple[int, ...] = (275, 350, 380, 443)
SLOPE_WINDOWS: tuple[tuple[str, int, int], ...] = (
    ("S275-295", 275, 295),
    ("S380-443", 380, 443),
)
DEPTH_SCHEMES: dict[str, tuple[tuple[str, float, float], ...]] = {
    "v1_reporting": (
        ("0-20", float("-inf"), 20.0),
        ("20-200", 20.0, 200.0),
        ("200+", 200.0, float("inf")),
    ),
    "mechanism_e12": (
        ("0-20", float("-inf"), 20.0),
        ("20-100", 20.0, 100.0),
        ("100-500", 100.0, 500.0),
        ("500+", 500.0, float("inf")),
    ),
}
_SLOPE_MIN_OBSERVED = 6


def _validated_positions(positions: Any, *, n_samples: int, label: str) -> np.ndarray:
    raw = np.asarray(positions)
    if raw.ndim != 1 or np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{label} must be a 1-D integer array")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{label} must be a 1-D integer array")
    out = raw.astype(np.int64, copy=False)
    if out.size and (out.min() < 0 or out.max() >= int(n_samples)):
        raise ValueError(f"{label} must stay within the model-view row range")
    if np.unique(out).size != out.size:
        raise ValueError(f"{label} must be unique")
    return out


def _clean_text(value: object) -> str:
    try:
        if pd.isna(value):
            return "NA"
    except TypeError:
        pass
    text = str(value).strip()
    return text if text else "NA"


def _cleaned_column(samples: pd.DataFrame, column: str) -> pd.Series:
    if column not in samples:
        return pd.Series("NA", index=samples.index, dtype=object)
    return samples[column].map(_clean_text).astype(object)


def _prepared_metadata(samples: pd.DataFrame) -> pd.DataFrame:
    source = _cleaned_column(samples, "source")
    cruise_id = _cleaned_column(samples, "cruise_id")
    station_id = _cleaned_column(samples, "station_id")
    cast_id = _cleaned_column(samples, "cast_id")
    source_group = _cleaned_column(samples, "source_group")
    profile_key = (
        "source="
        + source
        + "|cruise_id="
        + cruise_id
        + "|station_id="
        + station_id
        + "|cast_id="
        + cast_id
    )
    return pd.DataFrame(
        {
            "profile_key": profile_key,
            "cruise_id": cruise_id,
            "source_group": source_group,
        },
        index=samples.index,
    )


def _count_unique(series: pd.Series) -> int:
    if series.empty:
        return 0
    return int(series.map(_clean_text).nunique(dropna=False))


def _group_counts(metadata: pd.DataFrame) -> dict[str, int]:
    return {
        "n_spectra": int(len(metadata)),
        "n_profiles": int(metadata["profile_key"].nunique(dropna=False)) if not metadata.empty else 0,
        "n_cruises": int(_count_unique(metadata.get("cruise_id", pd.Series(dtype=object)))),
        "n_source_groups": int(_count_unique(metadata.get("source_group", pd.Series(dtype=object)))),
    }


def _target_variance(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan")
    return float(np.var(finite))


def _depth_bin(depth_m: float, scheme_name: str) -> str:
    if not np.isfinite(depth_m):
        return "unknown"
    for label, lower, upper in DEPTH_SCHEMES[scheme_name]:
        if float(depth_m) <= upper and float(depth_m) > lower:
            return label
    raise ValueError(f"Unhandled depth bin for scheme {scheme_name}: {depth_m}")


def build_support_audit_tables(
    view: SPVAAgModelView,
    *,
    split_column: str,
    split_positions: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    n_samples = len(view.samples)
    validated = {
        split_label: _validated_positions(positions, n_samples=n_samples, label=f"{split_label} positions")
        for split_label, positions in split_positions.items()
    }
    samples = view.samples.reset_index(drop=True)
    if "depth_m" not in samples.columns:
        raise ValueError("support-audit samples must include depth_m")
    values = np.asarray(view.values, dtype=float)
    observed_mask = np.asarray(view.observed_mask, dtype=bool)
    wavelengths = np.asarray(view.wavelengths, dtype=int)
    missing_keybands = [str(wavelength_nm) for wavelength_nm in KEYBAND_WAVELENGTHS if int(wavelength_nm) not in wavelengths]
    if missing_keybands:
        raise ValueError(f"view is missing required keyband wavelengths: {', '.join(missing_keybands)}")
    keyband_indices = {
        int(wavelength_nm): int(np.flatnonzero(wavelengths == int(wavelength_nm))[0])
        for wavelength_nm in KEYBAND_WAVELENGTHS
    }
    seen_positions = np.asarray([], dtype=np.int64)
    for split_label, positions in validated.items():
        if seen_positions.size and np.intersect1d(seen_positions, positions).size:
            raise ValueError("split positions must not overlap across labels")
        seen_positions = np.concatenate([seen_positions, positions])

    wavelength_rows: list[dict[str, object]] = []
    depth_rows: list[dict[str, object]] = []
    source_group_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    metadata = _prepared_metadata(samples)
    depth_values = pd.to_numeric(samples["depth_m"], errors="coerce").to_numpy(dtype=float)

    for split_label, positions in validated.items():
        split_name = f"{split_column}/{split_label}"
        split_metadata = metadata.iloc[positions].reset_index(drop=True)
        split_values = values[positions]
        split_mask = observed_mask[positions]
        split_depths = depth_values[positions]

        for wavelength_index, wavelength_nm in enumerate(wavelengths):
            eligible = split_mask[:, wavelength_index] & np.isfinite(split_values[:, wavelength_index])
            eligible_metadata = split_metadata.loc[eligible].reset_index(drop=True)
            wavelength_rows.append(
                {
                    "split_name": split_name,
                    "wavelength_nm": int(wavelength_nm),
                    **_group_counts(eligible_metadata),
                    "n_observed_cells": int(eligible.sum()),
                    "target_variance": _target_variance(split_values[eligible, wavelength_index]),
                }
            )

        for wavelength_nm, index in keyband_indices.items():
            eligible = split_mask[:, index] & np.isfinite(split_values[:, index])
            eligible_metadata = split_metadata.loc[eligible].reset_index(drop=True)
            diagnostic_rows.append(
                {
                    "split_name": split_name,
                    "diagnostic_kind": "keyband",
                    "diagnostic_name": str(int(wavelength_nm)),
                    **_group_counts(eligible_metadata),
                    "n_observed_cells": int(eligible.sum()),
                    "target_variance": _target_variance(split_values[eligible, index]),
                }
            )

        for slope_name, start_nm, end_nm in SLOPE_WINDOWS:
            slopes = window_slopes(
                split_values,
                split_mask,
                wavelengths,
                start_nm,
                end_nm,
                min_observed=_SLOPE_MIN_OBSERVED,
            )
            eligible = np.isfinite(slopes)
            eligible_metadata = split_metadata.loc[eligible].reset_index(drop=True)
            diagnostic_rows.append(
                {
                    "split_name": split_name,
                    "diagnostic_kind": "slope_window",
                    "diagnostic_name": slope_name,
                    **_group_counts(eligible_metadata),
                    "n_observed_cells": int(eligible.sum()),
                    "target_variance": _target_variance(slopes[eligible]),
                }
            )

        for scheme_name in DEPTH_SCHEMES:
            depth_labels = np.asarray([_depth_bin(depth, scheme_name) for depth in split_depths], dtype=object)
            scheme_bins = [label for label, *_ in DEPTH_SCHEMES[scheme_name]] + ["unknown"]
            for depth_bin in scheme_bins:
                selected = depth_labels == depth_bin
                selected_metadata = split_metadata.loc[selected].reset_index(drop=True)
                selected_values = split_values[selected]
                selected_mask = split_mask[selected]
                observed_values = (
                    selected_values[selected_mask & np.isfinite(selected_values)]
                    if selected_values.size
                    else np.asarray([], dtype=float)
                )
                depth_rows.append(
                    {
                        "split_name": split_name,
                        "depth_scheme": scheme_name,
                        "depth_bin": depth_bin,
                        **_group_counts(selected_metadata),
                        "n_observed_cells": int(
                            (selected_mask & np.isfinite(selected_values)).sum() if selected_values.size else 0
                        ),
                        "target_variance": _target_variance(observed_values),
                    }
                )

        source_groups = split_metadata["source_group"]
        for source_group in sorted(source_groups.unique().tolist()):
            selected = source_groups == source_group
            selected_metadata = split_metadata.loc[selected].reset_index(drop=True)
            selected_values = split_values[selected]
            selected_mask = split_mask[selected]
            observed_values = (
                selected_values[selected_mask & np.isfinite(selected_values)]
                if selected_values.size
                else np.asarray([], dtype=float)
            )
            source_group_rows.append(
                {
                    "split_name": split_name,
                    "source_group": source_group,
                    **_group_counts(selected_metadata),
                    "n_source_groups": 1 if len(selected_metadata) else 0,
                    "n_observed_cells": int(
                        (selected_mask & np.isfinite(selected_values)).sum() if selected_values.size else 0
                    ),
                    "target_variance": _target_variance(observed_values),
                }
            )

    return {
        "support_matrix_by_split_wavelength": pd.DataFrame(wavelength_rows),
        "support_matrix_by_split_depth": pd.DataFrame(depth_rows),
        "support_matrix_by_source_group": pd.DataFrame(source_group_rows),
        "support_matrix_by_split_diagnostic": pd.DataFrame(diagnostic_rows),
    }


__all__ = [
    "DEPTH_SCHEMES",
    "KEYBAND_WAVELENGTHS",
    "SLOPE_WINDOWS",
    "build_support_audit_tables",
]
