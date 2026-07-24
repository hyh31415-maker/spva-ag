from __future__ import annotations

import hashlib
import json
import shutil
import uuid
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from spva_ag.evaluation.e11_artifacts import resolve_record_path
from spva_ag.evaluation.e11_metrics import (
    load_reference_metric_tables,
    split_positions_from_reference,
)
from spva_ag.evaluation.frozen_checkpoint import (
    FrozenCheckpoint,
    load_frozen_checkpoint,
    predict_frozen_checkpoint,
)
from spva_ag.evaluation.metric_audit import (
    independent_masked_metrics,
    independent_slope_metrics,
    window_slopes,
)
from spva_ag.evaluation.support_audit import KEYBAND_WAVELENGTHS, SLOPE_WINDOWS
from spva_ag.experiments.e11_domain_baselines import sha256_file
from spva_ag.experiments.e13_climatology_matched import (
    E13_AGGREGATION_LEVELS,
    E13_EXPERIMENT_ID,
    E13_FORMAL_SPLIT_ORDER,
    E13_MODEL_ID,
    E13_RUN_VERSION,
    E13ExperimentConfig,
)
from spva_ag.experiments.local_run_safety import (
    cleanup_registered_staging_siblings,
    prepare_registered_run_root,
    prepare_registered_staging_directory,
    safe_promote_registered_directory,
)
from spva_ag.training.dataset import SPVAAgModelView, load_model_view
from spva_ag.training.runner import stable_profile_keys_v1


METRIC_COLUMNS: tuple[str, ...] = (
    "model_id",
    "formal_split",
    "aggregation_level",
    "diagnostic_kind",
    "diagnostic_name",
    "n_groups",
    "n_spectra",
    "n_profiles",
    "n_observed_cells",
    "target_variance",
    "support_status",
    "rmse",
    "mae",
    "bias",
    "r2",
    "r2_status",
    "skill_vs_train_mean",
    "skill_status",
)
SUPPORT_COLUMNS: tuple[str, ...] = (
    "formal_split",
    "aggregation_level",
    "grouping_rule",
    "n_groups_total",
    "n_groups_with_observed",
    "n_spectra",
    "n_profiles",
    "n_observed_cells",
    "median_spectra_per_group",
    "max_spectra_per_group",
)
VARIANCE_COLUMNS: tuple[str, ...] = (
    "formal_split",
    "diagnostic_kind",
    "diagnostic_name",
    "aggregation_level",
    "n_observed_values",
    "n_groups",
    "n_years",
    "total_variance",
    "between_bin_variance",
    "within_bin_variance",
    "between_bin_fraction",
    "within_bin_fraction",
    "between_year_within_bin_variance",
    "between_year_fraction_total",
    "between_year_fraction_within_bin",
)
RESIDUAL_COLUMNS: tuple[str, ...] = (
    "formal_split",
    "partition_level",
    "partition_label",
    "partition_hash",
    "diagnostic_kind",
    "diagnostic_name",
    "n_spectra",
    "n_observed_values",
    "mean_residual",
    "mean_abs_residual",
    "median_residual",
    "q05_residual",
    "q95_residual",
)
DELTA_COLUMNS: tuple[str, ...] = (
    "formal_split",
    "aggregation_level",
    "diagnostic_kind",
    "diagnostic_name",
    "point_rmse",
    "aggregate_rmse",
    "rmse_reduction_fraction",
    "point_r2",
    "aggregate_r2",
    "r2_gain",
    "decision_status",
)
OUTPUT_FILENAMES: dict[str, str] = {
    "metrics": "e13_metrics.csv",
    "aggregation_support": "e13_aggregation_support.csv",
    "variance_decomposition": "e13_variance_decomposition.csv",
    "residual_partitions": "e13_residual_partitions.csv",
    "aggregation_deltas": "e13_aggregation_deltas.csv",
}


class E13AuditError(ValueError):
    pass


@dataclass(frozen=True)
class E13AuditResult:
    status: str
    generated: dict[str, Path]
    manifest_path: Path
    report_path: Path
    reference_comparison_rows: int
    reference_max_abs_metric_difference: float


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )


def _combined_hash(payload: object) -> str:
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _hash_text(value: object) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _clean_text(value: object) -> str:
    try:
        if pd.isna(value):
            return "NA"
    except TypeError:
        pass
    text = str(value).strip()
    return text if text else "NA"


def _project_path(root: Path, path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else root / value


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise E13AuditError(f"E13 required JSON is unreadable: {path}") from exc
    if not isinstance(payload, dict):
        raise E13AuditError("E13 required JSON must contain an object")
    return payload


def _output_record(root: Path, path: Path) -> dict[str, object]:
    return {
        "display_path": path.resolve().relative_to(root.resolve()).as_posix(),
        "sha256": sha256_file(path),
        "bytes": int(path.stat().st_size),
    }


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], *, label: str) -> None:
    missing = [column for column in columns if column not in frame]
    if missing:
        raise E13AuditError(f"{label} is missing columns: {missing}")


def _validate_metric_schema(frame: pd.DataFrame) -> pd.DataFrame:
    if tuple(frame.columns) != METRIC_COLUMNS:
        raise E13AuditError("E13 metric schema mismatch")
    return frame


def _validate_positions(positions: Sequence[int], *, n_samples: int, label: str) -> np.ndarray:
    arr = np.asarray(positions)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
        raise E13AuditError(f"{label} positions must be a 1-D integer array")
    out = arr.astype(np.int64, copy=False)
    if out.size and (out.min() < 0 or out.max() >= int(n_samples)):
        raise E13AuditError(f"{label} positions leave the model-view range")
    if np.unique(out).size != out.size:
        raise E13AuditError(f"{label} positions must be unique")
    return out


def _profile_count(samples: pd.DataFrame) -> int:
    return int(stable_profile_keys_v1(samples).nunique(dropna=False)) if len(samples) else 0


def _target_variance(values: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
    return float(np.var(np.asarray(values, dtype=float)[valid])) if valid.any() else float("nan")


def _support_status(n_groups: int, metrics: Mapping[str, object]) -> str:
    observed = int(metrics.get("n_observed_cells", 0))
    if n_groups == 0:
        return "empty"
    if observed == 0:
        return "unavailable"
    if observed < 2:
        return "low_support"
    if metrics.get("r2_status") == "low_variance_unavailable":
        return "low_variance_unavailable"
    return "ok"


def _train_mean_spectrum(view: SPVAAgModelView, positions: np.ndarray) -> np.ndarray:
    masked = np.where(view.observed_mask[positions], view.values[positions], np.nan)
    counts = np.sum(np.isfinite(masked), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        baseline = np.nanmean(masked, axis=0)
    baseline[counts == 0] = np.nan
    return baseline


def _train_slope_means(view: SPVAAgModelView, positions: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, start_nm, end_nm in SLOPE_WINDOWS:
        slopes = window_slopes(
            view.values[positions],
            view.observed_mask[positions],
            view.wavelengths,
            start_nm,
            end_nm,
            min_observed=6,
        )
        finite = slopes[np.isfinite(slopes)]
        out[name] = float(finite.mean()) if finite.size else float("nan")
    return out


def _metric_row(
    *,
    formal_split: str,
    aggregation_level: str,
    diagnostic_kind: str,
    diagnostic_name: str,
    n_groups: int,
    n_spectra: int,
    n_profiles: int,
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    baseline: np.ndarray | float,
) -> dict[str, object]:
    metrics = independent_masked_metrics(true, prediction, mask, baseline=baseline)
    return {
        "model_id": E13_MODEL_ID,
        "formal_split": formal_split,
        "aggregation_level": aggregation_level,
        "diagnostic_kind": diagnostic_kind,
        "diagnostic_name": diagnostic_name,
        "n_groups": int(n_groups),
        "n_spectra": int(n_spectra),
        "n_profiles": int(n_profiles),
        "n_observed_cells": int(metrics["n_observed_cells"]),
        "target_variance": _target_variance(true, mask),
        "support_status": _support_status(int(n_groups), metrics),
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "bias": metrics["bias"],
        "r2": metrics["r2"],
        "r2_status": metrics["r2_status"],
        "skill_vs_train_mean": metrics["skill_vs_train_mean"],
        "skill_status": metrics["skill_status"],
    }


def _slope_metric_row(
    *,
    formal_split: str,
    aggregation_level: str,
    slope_name: str,
    start_nm: int,
    end_nm: int,
    n_groups: int,
    n_spectra: int,
    n_profiles: int,
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    wavelengths: np.ndarray,
    baseline: float,
) -> dict[str, object]:
    metrics = independent_slope_metrics(
        true,
        prediction,
        mask,
        wavelengths,
        start_nm,
        end_nm,
        baseline=np.asarray([baseline], dtype=float),
        min_observed=6,
    )
    slope_mask = np.isfinite(
        window_slopes(true, mask, wavelengths, start_nm, end_nm, min_observed=6)
    )
    return {
        "model_id": E13_MODEL_ID,
        "formal_split": formal_split,
        "aggregation_level": aggregation_level,
        "diagnostic_kind": "slope_window",
        "diagnostic_name": slope_name,
        "n_groups": int(n_groups),
        "n_spectra": int(n_spectra),
        "n_profiles": int(n_profiles),
        "n_observed_cells": int(metrics["n_observed_cells"]),
        "target_variance": float(
            np.var(
                window_slopes(true, mask, wavelengths, start_nm, end_nm, 6)[slope_mask]
            )
        )
        if slope_mask.any()
        else float("nan"),
        "support_status": _support_status(int(n_groups), metrics),
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "bias": metrics["bias"],
        "r2": metrics["r2"],
        "r2_status": metrics["r2_status"],
        "skill_vs_train_mean": metrics["skill_vs_train_mean"],
        "skill_status": metrics["skill_status"],
    }


def depth_labels(depth_m: Sequence[float], scheme: str) -> np.ndarray:
    depth = np.asarray(depth_m, dtype=float)
    labels = np.full(depth.shape, "unknown", dtype=object)
    finite = np.isfinite(depth) & (depth >= 0.0)
    if scheme == "v1_reporting":
        labels[finite & (depth <= 20.0)] = "0-20"
        labels[finite & (depth > 20.0) & (depth <= 200.0)] = "20-200"
        labels[finite & (depth > 200.0)] = "200+"
    elif scheme == "mechanism_e12":
        labels[finite & (depth <= 20.0)] = "0-20"
        labels[finite & (depth > 20.0) & (depth <= 100.0)] = "20-100"
        labels[finite & (depth > 100.0) & (depth < 500.0)] = "100-500"
        labels[finite & (depth >= 500.0)] = "500+"
    else:
        raise E13AuditError(f"Unsupported depth scheme: {scheme}")
    return labels


def product_cell_labels(
    samples: pd.DataFrame,
    *,
    lon_lat_bin_degrees: float,
    depth_scheme: str,
) -> np.ndarray:
    _require_columns(samples, ["longitude", "latitude", "month", "depth_m"], label="samples")
    lon = pd.to_numeric(samples["longitude"], errors="coerce").to_numpy(dtype=float)
    lat = pd.to_numeric(samples["latitude"], errors="coerce").to_numpy(dtype=float)
    month = pd.to_numeric(samples["month"], errors="coerce").to_numpy(dtype=float)
    depth = pd.to_numeric(samples["depth_m"], errors="coerce").to_numpy(dtype=float)
    width = float(lon_lat_bin_degrees)
    lon_bin = np.floor((lon + 180.0) / width).astype(float)
    lat_bin = np.floor((lat + 90.0) / width).astype(float)
    depth_bin = depth_labels(depth, depth_scheme)
    labels = []
    for lo, la, mo, de in zip(lon_bin, lat_bin, month, depth_bin, strict=True):
        if not np.isfinite(lo) or not np.isfinite(la) or not np.isfinite(mo):
            labels.append("missing_product_cell")
        else:
            labels.append(f"lonbin={int(lo)}|latbin={int(la)}|month={int(mo)}|depth={de}")
    return np.asarray(labels, dtype=object)


def cruise_labels(samples: pd.DataFrame) -> np.ndarray:
    pieces: list[pd.Series] = []
    for column in ("source", "source_group", "dataset_id", "cruise_id", "experiment_id"):
        if column in samples:
            pieces.append(samples[column].map(_clean_text).astype(str))
        else:
            pieces.append(pd.Series("NA", index=samples.index, dtype=object))
    raw = pd.concat(pieces, axis=1).astype(str).agg("|".join, axis=1)
    return raw.to_numpy(dtype=object)


def profile_labels(samples: pd.DataFrame) -> np.ndarray:
    return stable_profile_keys_v1(samples).astype(str).to_numpy(dtype=object)


def aggregate_spectra_by_group(
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    group_labels: Sequence[object],
    *,
    min_observed_per_wavelength: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray(group_labels, dtype=object)
    if labels.ndim != 1 or labels.shape[0] != np.asarray(true).shape[0]:
        raise E13AuditError("E13 aggregation labels must match row count")
    unique, inverse = np.unique(labels.astype(str), return_inverse=True)
    n_groups = int(unique.size)
    values = np.asarray(true, dtype=float)
    pred = np.asarray(prediction, dtype=float)
    observed = np.asarray(mask, dtype=bool) & np.isfinite(values) & np.isfinite(pred)
    if values.ndim != 2 or pred.shape != values.shape or observed.shape != values.shape:
        raise E13AuditError("E13 aggregation arrays must share 2-D shape")

    n_wavelengths = values.shape[1]
    counts = np.zeros((n_groups, n_wavelengths), dtype=np.int64)
    sum_true = np.zeros((n_groups, n_wavelengths), dtype=float)
    sum_pred = np.zeros((n_groups, n_wavelengths), dtype=float)
    for column in range(n_wavelengths):
        valid = observed[:, column]
        if not valid.any():
            continue
        group_index = inverse[valid]
        counts[:, column] = np.bincount(group_index, minlength=n_groups)
        sum_true[:, column] = np.bincount(
            group_index,
            weights=values[valid, column],
            minlength=n_groups,
        )
        sum_pred[:, column] = np.bincount(
            group_index,
            weights=pred[valid, column],
            minlength=n_groups,
        )

    aggregate_mask = counts >= int(min_observed_per_wavelength)
    aggregate_true = np.full((n_groups, n_wavelengths), np.nan, dtype=float)
    aggregate_pred = np.full((n_groups, n_wavelengths), np.nan, dtype=float)
    aggregate_true[aggregate_mask] = sum_true[aggregate_mask] / counts[aggregate_mask]
    aggregate_pred[aggregate_mask] = sum_pred[aggregate_mask] / counts[aggregate_mask]
    spectra_per_group = np.bincount(inverse, minlength=n_groups).astype(np.int64)
    return aggregate_true, aggregate_pred, aggregate_mask, unique, spectra_per_group


def _metric_rows_for_arrays(
    *,
    formal_split: str,
    aggregation_level: str,
    samples: pd.DataFrame,
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    wavelengths: np.ndarray,
    baseline: np.ndarray,
    slope_baselines: Mapping[str, float],
    n_groups: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = [
        _metric_row(
            formal_split=formal_split,
            aggregation_level=aggregation_level,
            diagnostic_kind="full_spectrum",
            diagnostic_name="275-500",
            n_groups=n_groups,
            n_spectra=len(samples),
            n_profiles=_profile_count(samples),
            true=true,
            prediction=prediction,
            mask=mask,
            baseline=baseline,
        )
    ]
    for band in KEYBAND_WAVELENGTHS:
        index = int(np.flatnonzero(wavelengths == int(band))[0])
        rows.append(
            _metric_row(
                formal_split=formal_split,
                aggregation_level=aggregation_level,
                diagnostic_kind="keyband",
                diagnostic_name=f"ag{int(band)}",
                n_groups=n_groups,
                n_spectra=len(samples),
                n_profiles=_profile_count(samples),
                true=true[:, index : index + 1],
                prediction=prediction[:, index : index + 1],
                mask=mask[:, index : index + 1],
                baseline=baseline[index : index + 1],
            )
        )
    for slope_name, start_nm, end_nm in SLOPE_WINDOWS:
        rows.append(
            _slope_metric_row(
                formal_split=formal_split,
                aggregation_level=aggregation_level,
                slope_name=slope_name,
                start_nm=int(start_nm),
                end_nm=int(end_nm),
                n_groups=n_groups,
                n_spectra=len(samples),
                n_profiles=_profile_count(samples),
                true=true,
                prediction=prediction,
                mask=mask,
                wavelengths=wavelengths,
                baseline=float(slope_baselines.get(slope_name, np.nan)),
            )
        )
    return rows


def _support_row(
    *,
    formal_split: str,
    aggregation_level: str,
    grouping_rule: str,
    samples: pd.DataFrame,
    aggregate_mask: np.ndarray,
    spectra_per_group: np.ndarray,
) -> dict[str, object]:
    observed_by_group = np.asarray(aggregate_mask, dtype=bool).any(axis=1)
    return {
        "formal_split": formal_split,
        "aggregation_level": aggregation_level,
        "grouping_rule": grouping_rule,
        "n_groups_total": int(len(spectra_per_group)),
        "n_groups_with_observed": int(observed_by_group.sum()),
        "n_spectra": int(len(samples)),
        "n_profiles": _profile_count(samples),
        "n_observed_cells": int(np.asarray(aggregate_mask, dtype=bool).sum()),
        "median_spectra_per_group": float(np.median(spectra_per_group))
        if len(spectra_per_group)
        else float("nan"),
        "max_spectra_per_group": int(np.max(spectra_per_group))
        if len(spectra_per_group)
        else 0,
    }


def _variance_from_vectors(
    values: np.ndarray,
    group_labels: np.ndarray,
    years: np.ndarray,
) -> dict[str, object]:
    valid = np.isfinite(values)
    y = np.asarray(values, dtype=float)[valid]
    groups = np.asarray(group_labels, dtype=object)[valid].astype(str)
    year_values = np.asarray(years, dtype=float)[valid]
    n = int(y.size)
    if n == 0:
        return {
            "n_observed_values": 0,
            "n_groups": 0,
            "n_years": 0,
            "total_variance": np.nan,
            "between_bin_variance": np.nan,
            "within_bin_variance": np.nan,
            "between_bin_fraction": np.nan,
            "within_bin_fraction": np.nan,
            "between_year_within_bin_variance": np.nan,
            "between_year_fraction_total": np.nan,
            "between_year_fraction_within_bin": np.nan,
        }
    _, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=y)
    sums_sq = np.bincount(inv, weights=y * y)
    group_means = sums / counts
    total_mean = float(np.mean(y))
    total_ss = float(np.sum((y - total_mean) ** 2))
    within_ss = float(np.sum(sums_sq - (sums * sums / counts)))
    between_ss = max(total_ss - within_ss, 0.0)

    year_valid = np.isfinite(year_values)
    between_year_ss = 0.0
    n_years = int(np.unique(year_values[year_valid].astype(int)).size) if year_valid.any() else 0
    if year_valid.any():
        combo = np.asarray(
            [
                f"{int(group_index)}|{int(year)}"
                for group_index, year in zip(inv[year_valid], year_values[year_valid], strict=True)
            ],
            dtype=object,
        )
        _, combo_inv = np.unique(combo, return_inverse=True)
        combo_counts = np.bincount(combo_inv)
        combo_sums = np.bincount(combo_inv, weights=y[year_valid])
        combo_means = combo_sums / combo_counts
        combo_group_index = np.asarray([int(str(item).split("|", 1)[0]) for item in np.unique(combo)])
        between_year_ss = float(
            np.sum(combo_counts * (combo_means - group_means[combo_group_index]) ** 2)
        )

    total_var = total_ss / n
    within_var = within_ss / n
    between_var = between_ss / n
    year_var = between_year_ss / n
    return {
        "n_observed_values": n,
        "n_groups": int(counts.size),
        "n_years": n_years,
        "total_variance": total_var,
        "between_bin_variance": between_var,
        "within_bin_variance": within_var,
        "between_bin_fraction": between_ss / total_ss if total_ss > 0 else np.nan,
        "within_bin_fraction": within_ss / total_ss if total_ss > 0 else np.nan,
        "between_year_within_bin_variance": year_var,
        "between_year_fraction_total": between_year_ss / total_ss
        if total_ss > 0
        else np.nan,
        "between_year_fraction_within_bin": between_year_ss / within_ss
        if within_ss > 0
        else np.nan,
    }


def _variance_from_matrix_by_group(
    values: np.ndarray,
    mask: np.ndarray,
    group_labels: np.ndarray,
    years: np.ndarray,
) -> dict[str, object]:
    value_array = np.asarray(values, dtype=float)
    mask_array = np.asarray(mask, dtype=bool)
    if value_array.ndim != 2 or mask_array.shape != value_array.shape:
        raise E13AuditError("E13 matrix variance inputs must share 2-D shape")
    groups = np.asarray(group_labels, dtype=object).astype(str)
    if groups.shape[0] != value_array.shape[0]:
        raise E13AuditError("E13 matrix variance groups must match row count")
    year_values = np.asarray(years, dtype=float)
    if year_values.shape[0] != value_array.shape[0]:
        raise E13AuditError("E13 matrix variance years must match row count")

    _, group_inverse = np.unique(groups, return_inverse=True)
    n_base_groups = int(group_inverse.max() + 1) if group_inverse.size else 0
    total_n = 0
    total_sum = 0.0
    total_sumsq = 0.0
    within_ss = 0.0
    between_year_ss = 0.0
    observed_group_wavelengths = 0
    observed_years: set[int] = set()

    for column in range(value_array.shape[1]):
        valid = mask_array[:, column] & np.isfinite(value_array[:, column])
        if not valid.any():
            continue
        y = value_array[valid, column]
        inv = group_inverse[valid]
        counts = np.bincount(inv, minlength=n_base_groups)
        sums = np.bincount(inv, weights=y, minlength=n_base_groups)
        sums_sq = np.bincount(inv, weights=y * y, minlength=n_base_groups)
        occupied = counts > 0
        observed_group_wavelengths += int(occupied.sum())
        total_n += int(y.size)
        total_sum += float(np.sum(y))
        total_sumsq += float(np.sum(y * y))
        within_ss += float(np.sum(sums_sq[occupied] - (sums[occupied] * sums[occupied] / counts[occupied])))

        valid_year = valid & np.isfinite(year_values)
        if valid_year.any():
            y_year = value_array[valid_year, column]
            inv_year = group_inverse[valid_year]
            year_int = year_values[valid_year].astype(int)
            observed_years.update(int(item) for item in np.unique(year_int).tolist())
            combo_labels = np.asarray(
                [
                    f"{int(group_index)}|{int(year)}"
                    for group_index, year in zip(inv_year, year_int, strict=True)
                ],
                dtype=object,
            )
            combo_unique, combo_inverse = np.unique(combo_labels, return_inverse=True)
            combo_counts = np.bincount(combo_inverse)
            combo_sums = np.bincount(combo_inverse, weights=y_year)
            combo_means = combo_sums / combo_counts
            combo_group_index = np.asarray(
                [int(str(item).split("|", 1)[0]) for item in combo_unique],
                dtype=int,
            )
            group_means = np.full(n_base_groups, np.nan, dtype=float)
            group_means[occupied] = sums[occupied] / counts[occupied]
            between_year_ss += float(
                np.sum(
                    combo_counts
                    * (combo_means - group_means[combo_group_index]) ** 2
                )
            )

    if total_n == 0:
        return {
            "n_observed_values": 0,
            "n_groups": 0,
            "n_years": 0,
            "total_variance": np.nan,
            "between_bin_variance": np.nan,
            "within_bin_variance": np.nan,
            "between_bin_fraction": np.nan,
            "within_bin_fraction": np.nan,
            "between_year_within_bin_variance": np.nan,
            "between_year_fraction_total": np.nan,
            "between_year_fraction_within_bin": np.nan,
        }
    total_ss = max(total_sumsq - (total_sum * total_sum / total_n), 0.0)
    between_ss = max(total_ss - within_ss, 0.0)
    return {
        "n_observed_values": int(total_n),
        "n_groups": int(observed_group_wavelengths),
        "n_years": int(len(observed_years)),
        "total_variance": total_ss / total_n,
        "between_bin_variance": between_ss / total_n,
        "within_bin_variance": within_ss / total_n,
        "between_bin_fraction": between_ss / total_ss if total_ss > 0 else np.nan,
        "within_bin_fraction": within_ss / total_ss if total_ss > 0 else np.nan,
        "between_year_within_bin_variance": between_year_ss / total_n,
        "between_year_fraction_total": between_year_ss / total_ss
        if total_ss > 0
        else np.nan,
        "between_year_fraction_within_bin": between_year_ss / within_ss
        if within_ss > 0
        else np.nan,
    }


def variance_decomposition_rows(
    *,
    formal_split: str,
    samples: pd.DataFrame,
    true: np.ndarray,
    mask: np.ndarray,
    prediction: np.ndarray,
    product_groups: np.ndarray,
    wavelengths: np.ndarray,
) -> list[dict[str, object]]:
    del prediction
    years = pd.to_numeric(samples.get("year", pd.Series(np.nan, index=samples.index)), errors="coerce").to_numpy(float)
    rows: list[dict[str, object]] = []

    rows.append(
        {
            "formal_split": formal_split,
            "diagnostic_kind": "full_spectrum",
            "diagnostic_name": "275-500",
            "aggregation_level": "product_cell_month_depth",
            **_variance_from_matrix_by_group(true, mask, product_groups, years),
        }
    )

    for band in KEYBAND_WAVELENGTHS:
        index = int(np.flatnonzero(wavelengths == int(band))[0])
        values = true[:, index]
        valid = np.asarray(mask[:, index], dtype=bool)
        summary = _variance_from_vectors(values[valid], product_groups[valid], years[valid])
        rows.append(
            {
                "formal_split": formal_split,
                "diagnostic_kind": "keyband",
                "diagnostic_name": f"ag{int(band)}",
                "aggregation_level": "product_cell_month_depth",
                **summary,
            }
        )

    for slope_name, start_nm, end_nm in SLOPE_WINDOWS:
        slopes = window_slopes(true, mask, wavelengths, int(start_nm), int(end_nm), 6)
        valid = np.isfinite(slopes)
        summary = _variance_from_vectors(slopes[valid], product_groups[valid], years[valid])
        rows.append(
            {
                "formal_split": formal_split,
                "diagnostic_kind": "slope_window",
                "diagnostic_name": slope_name,
                "aggregation_level": "product_cell_month_depth",
                **summary,
            }
        )
    return rows


def _residual_summary(values: np.ndarray) -> dict[str, object]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {
            "n_observed_values": 0,
            "mean_residual": np.nan,
            "mean_abs_residual": np.nan,
            "median_residual": np.nan,
            "q05_residual": np.nan,
            "q95_residual": np.nan,
        }
    return {
        "n_observed_values": int(finite.size),
        "mean_residual": float(np.mean(finite)),
        "mean_abs_residual": float(np.mean(np.abs(finite))),
        "median_residual": float(np.median(finite)),
        "q05_residual": float(np.quantile(finite, 0.05)),
        "q95_residual": float(np.quantile(finite, 0.95)),
    }


def _partition_rows_for_diagnostic(
    *,
    formal_split: str,
    partition_level: str,
    partition_labels: np.ndarray,
    diagnostic_kind: str,
    diagnostic_name: str,
    residual: np.ndarray,
    row_support: np.ndarray,
) -> list[dict[str, object]]:
    labels = np.asarray(partition_labels, dtype=object).astype(str)
    unique = np.unique(labels)
    rows: list[dict[str, object]] = []
    for label in unique:
        selected = labels == label
        summary = _residual_summary(residual[selected])
        if int(summary["n_observed_values"]) == 0:
            continue
        rows.append(
            {
                "formal_split": formal_split,
                "partition_level": partition_level,
                "partition_label": label if partition_level == "year" else "hashed",
                "partition_hash": "" if partition_level == "year" else _hash_text(label),
                "diagnostic_kind": diagnostic_kind,
                "diagnostic_name": diagnostic_name,
                "n_spectra": int(np.asarray(row_support, dtype=bool)[selected].sum()),
                **summary,
            }
        )
    return rows


def residual_partition_rows(
    *,
    formal_split: str,
    samples: pd.DataFrame,
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    wavelengths: np.ndarray,
) -> list[dict[str, object]]:
    years = pd.to_numeric(samples.get("year", pd.Series(np.nan, index=samples.index)), errors="coerce")
    year_labels = years.map(lambda value: str(int(value)) if pd.notna(value) else "unknown").to_numpy(object)
    cruise_raw = cruise_labels(samples)
    year_cruise = np.asarray(
        [f"{year}|{cruise}" for year, cruise in zip(year_labels, cruise_raw, strict=True)],
        dtype=object,
    )
    partitions = {
        "year": year_labels,
        "cruise": cruise_raw,
        "year_cruise": year_cruise,
    }
    rows: list[dict[str, object]] = []

    residual = np.where(mask, prediction - true, np.nan)
    row_support = np.isfinite(residual).any(axis=1)
    full_residual = residual.reshape(len(samples), -1)
    for level, labels in partitions.items():
        rows.extend(
            _partition_rows_for_diagnostic(
                formal_split=formal_split,
                partition_level=level,
                partition_labels=labels,
                diagnostic_kind="full_spectrum",
                diagnostic_name="275-500",
                residual=full_residual,
                row_support=row_support,
            )
        )

    for band in KEYBAND_WAVELENGTHS:
        index = int(np.flatnonzero(wavelengths == int(band))[0])
        band_support = np.isfinite(residual[:, index])
        for level, labels in partitions.items():
            rows.extend(
                _partition_rows_for_diagnostic(
                    formal_split=formal_split,
                    partition_level=level,
                    partition_labels=labels,
                    diagnostic_kind="keyband",
                    diagnostic_name=f"ag{int(band)}",
                    residual=residual[:, index],
                    row_support=band_support,
                )
            )

    for slope_name, start_nm, end_nm in SLOPE_WINDOWS:
        true_slope = window_slopes(true, mask, wavelengths, int(start_nm), int(end_nm), 6)
        pred_slope = window_slopes(prediction, mask, wavelengths, int(start_nm), int(end_nm), 6)
        slope_residual = pred_slope - true_slope
        slope_support = np.isfinite(slope_residual)
        for level, labels in partitions.items():
            rows.extend(
                _partition_rows_for_diagnostic(
                    formal_split=formal_split,
                    partition_level=level,
                    partition_labels=labels,
                    diagnostic_kind="slope_window",
                    diagnostic_name=slope_name,
                    residual=slope_residual,
                    row_support=slope_support,
                )
            )
    return rows


def build_aggregation_deltas(
    metrics: pd.DataFrame,
    *,
    r2_gain_threshold: float,
    rmse_reduction_fraction: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    point = metrics.loc[metrics["aggregation_level"] == "point"].copy()
    for row in metrics.loc[metrics["aggregation_level"] != "point"].itertuples(index=False):
        point_match = point.loc[
            (point["formal_split"] == row.formal_split)
            & (point["diagnostic_kind"] == row.diagnostic_kind)
            & (point["diagnostic_name"] == row.diagnostic_name)
        ]
        if point_match.empty:
            continue
        base = point_match.iloc[0]
        point_rmse = float(base["rmse"])
        aggregate_rmse = float(row.rmse)
        point_r2 = float(base["r2"])
        aggregate_r2 = float(row.r2)
        rmse_reduction = (
            (point_rmse - aggregate_rmse) / point_rmse
            if np.isfinite(point_rmse) and point_rmse > 0 and np.isfinite(aggregate_rmse)
            else np.nan
        )
        r2_gain = aggregate_r2 - point_r2 if np.isfinite(aggregate_r2) and np.isfinite(point_r2) else np.nan
        decision = "unavailable"
        if np.isfinite(rmse_reduction) or np.isfinite(r2_gain):
            decision = (
                "material_improvement"
                if (
                    np.isfinite(r2_gain)
                    and r2_gain >= float(r2_gain_threshold)
                )
                or (
                    np.isfinite(rmse_reduction)
                    and rmse_reduction >= float(rmse_reduction_fraction)
                )
                else "not_material"
            )
        rows.append(
            {
                "formal_split": row.formal_split,
                "aggregation_level": row.aggregation_level,
                "diagnostic_kind": row.diagnostic_kind,
                "diagnostic_name": row.diagnostic_name,
                "point_rmse": point_rmse,
                "aggregate_rmse": aggregate_rmse,
                "rmse_reduction_fraction": rmse_reduction,
                "point_r2": point_r2,
                "aggregate_r2": aggregate_r2,
                "r2_gain": r2_gain,
                "decision_status": decision,
            }
        )
    return pd.DataFrame(rows, columns=DELTA_COLUMNS)


def classify_e13_decisions(deltas: pd.DataFrame) -> dict[str, object]:
    full = deltas.loc[deltas["diagnostic_kind"] == "full_spectrum"].copy()
    central = full.loc[
        full["formal_split"].isin(["cruise_experiment", "strict_pangaea", "geographic_block"])
    ]
    material = central.loc[central["decision_status"] == "material_improvement"]
    by_level = (
        full.groupby("aggregation_level")["decision_status"]
        .apply(lambda series: int((series == "material_improvement").sum()))
        .to_dict()
        if not full.empty
        else {}
    )
    if len(material) >= 2:
        status = "supported"
    elif len(material) == 1:
        status = "mixed"
    else:
        status = "not_supported"
    return {
        "representativeness_component": status,
        "material_full_spectrum_central_count": int(len(material)),
        "material_full_spectrum_by_level": by_level,
    }


def _reference_point_parity(
    metrics: pd.DataFrame,
    reference_tables: Mapping[str, pd.DataFrame],
) -> tuple[int, float]:
    ref = reference_tables["split_level_metrics"].copy()
    rows = metrics.loc[
        (metrics["aggregation_level"] == "point")
        & (metrics["diagnostic_kind"] == "full_spectrum")
    ]
    max_diff = 0.0
    count = 0
    for row in rows.itertuples(index=False):
        split_name = f"{row.formal_split}/test"
        match = ref.loc[ref["split_name"] == split_name]
        if match.empty:
            raise E13AuditError(f"E13 point parity missing E01 row: {split_name}")
        ref_row = match.iloc[0]
        for metric in ("rmse", "mae", "bias", "r2", "skill_vs_train_mean"):
            actual = float(getattr(row, metric))
            expected = float(ref_row[metric])
            if np.isfinite(actual) and np.isfinite(expected):
                max_diff = max(max_diff, abs(actual - expected))
                count += 1
            elif not (pd.isna(actual) and pd.isna(expected)):
                raise E13AuditError("E13 point parity metric status mismatch")
    return count, float(max_diff)


def _authority_from_e01(
    *,
    project_root: Path,
    e01_manifest: Path,
) -> dict[str, object]:
    e01_path = _project_path(project_root, e01_manifest)
    e01 = _load_json(e01_path)
    inputs = e01.get("inputs", {})
    if not isinstance(inputs, Mapping):
        raise E13AuditError("E01 manifest inputs are missing")
    report_records = (
        inputs.get("report_root", {}).get("required_files", {})
        if isinstance(inputs.get("report_root"), Mapping)
        else {}
    )
    model_records = (
        inputs.get("model_root", {}).get("required_files", {})
        if isinstance(inputs.get("model_root"), Mapping)
        else {}
    )
    if not isinstance(report_records, Mapping) or not isinstance(model_records, Mapping):
        raise E13AuditError("E01 manifest lacks model/report records")

    split_config_paths: dict[str, str] = {}
    artifact_hashes: dict[str, str] = {}
    for split in E13_FORMAL_SPLIT_ORDER:
        config_record = report_records.get(split)
        model_record = model_records.get(split)
        if not isinstance(config_record, Mapping) or not isinstance(model_record, Mapping):
            raise E13AuditError(f"E01 manifest lacks split records for {split}")
        config_path = resolve_record_path(project_root, config_record)
        split_config_paths[split] = config_path.relative_to(project_root).as_posix()
        artifact_hashes[f"config:{split}"] = sha256_file(config_path)
        for kind in ("checkpoint", "normalization"):
            record = model_record.get(kind)
            if not isinstance(record, Mapping):
                raise E13AuditError(f"E01 model record lacks {split}/{kind}")
            path = resolve_record_path(project_root, record)
            artifact_hashes[f"model:{split}:{kind}"] = sha256_file(path)

    first_config = json.loads(
        json.dumps(
            __import__("yaml").safe_load(
                (project_root / split_config_paths[E13_FORMAL_SPLIT_ORDER[0]]).read_text(
                    encoding="utf-8"
                )
            )
            or {}
        )
    )
    model_view_dir = Path(str(first_config.get("inputs", {}).get("model_view_dir", "")))
    splits_table = Path(str(first_config.get("inputs", {}).get("splits_table", "")))
    for label, path in {"model_view_dir": model_view_dir, "splits_table": splits_table}.items():
        if not path.as_posix():
            raise E13AuditError(f"E13 authority missing {label}")

    model_view_records = (
        inputs.get("model_view_dir", {}).get("required_files", {})
        if isinstance(inputs.get("model_view_dir"), Mapping)
        else {}
    )
    model_view_files = {
        "samples": "samples.parquet",
        "values": "values.parquet",
        "observed_mask": "observed_mask.parquet",
        "manifest": "model_view_manifest.json",
    }
    for key, filename in model_view_files.items():
        record = model_view_records.get(key) if isinstance(model_view_records, Mapping) else None
        expected = str(record.get("sha256", "")) if isinstance(record, Mapping) else ""
        actual_path = _project_path(project_root, model_view_dir / filename)
        if not actual_path.is_file():
            raise E13AuditError(f"E13 model-view file is missing: {filename}")
        actual = sha256_file(actual_path)
        if expected and actual != expected:
            raise E13AuditError(f"E13 model-view hash mismatch: {filename}")
        artifact_hashes[f"model_view:{key}"] = actual

    splits_path = _project_path(project_root, splits_table)
    if not splits_path.is_file():
        raise E13AuditError("E13 split table is missing")
    artifact_hashes["formal_splits"] = sha256_file(splits_path)
    reference_tables = load_reference_metric_tables(project_root, e01_manifest)
    for table_name, table in reference_tables.items():
        artifact_hashes[f"reference_table:{table_name}"] = _combined_hash(
            table.to_dict(orient="split")
        )

    return {
        "artifact_hashes": artifact_hashes,
        "fingerprint": _combined_hash(artifact_hashes),
        "model_records": model_records,
        "model_view_dir": model_view_dir.as_posix(),
        "splits_table": splits_table.as_posix(),
        "v2_split_config_paths": split_config_paths,
    }


def _load_checkpoint_for_split(
    *,
    project_root: Path,
    authority: Mapping[str, object],
    formal_split: str,
    device: str,
) -> FrozenCheckpoint:
    model_records = authority["model_records"]
    if not isinstance(model_records, Mapping):
        raise E13AuditError("E13 authority model records are invalid")
    record = model_records[formal_split]
    checkpoint = resolve_record_path(project_root, record["checkpoint"])
    normalization = resolve_record_path(project_root, record["normalization"])
    resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    loaded = load_frozen_checkpoint(checkpoint, normalization, device=resolved_device)
    if loaded.split_column != formal_split:
        raise E13AuditError("E13 checkpoint split-column mismatch")
    return loaded


def assemble_e13_tables(
    *,
    project_root: Path,
    config: E13ExperimentConfig,
    authority: Mapping[str, object],
    device: str = "auto",
) -> tuple[dict[str, pd.DataFrame], dict[str, object], int, float]:
    view = load_model_view(project_root / str(authority["model_view_dir"]))
    split_positions = split_positions_from_reference(
        view=view,
        split_config_paths=authority["v2_split_config_paths"],
        project_root=project_root,
        splits_table=project_root / str(authority["splits_table"]),
    )
    reference_tables = load_reference_metric_tables(project_root, config.e01_manifest)
    wavelengths = np.asarray(view.wavelengths, dtype=int)
    missing = [band for band in KEYBAND_WAVELENGTHS if int(band) not in wavelengths]
    if missing:
        raise E13AuditError(f"E13 view is missing key bands: {missing}")

    metric_rows: list[dict[str, object]] = []
    support_rows: list[dict[str, object]] = []
    variance_rows: list[dict[str, object]] = []
    residual_rows: list[dict[str, object]] = []

    for formal_split in E13_FORMAL_SPLIT_ORDER:
        positions_by_split = split_positions[formal_split]
        train_positions = _validate_positions(
            positions_by_split["train"],
            n_samples=len(view.samples),
            label=f"{formal_split}/train",
        )
        test_positions = _validate_positions(
            positions_by_split["test"],
            n_samples=len(view.samples),
            label=f"{formal_split}/test",
        )
        checkpoint = _load_checkpoint_for_split(
            project_root=project_root,
            authority=authority,
            formal_split=formal_split,
            device=device,
        )
        train_mean = _train_mean_spectrum(view, train_positions)
        train_slope = _train_slope_means(view, train_positions)
        prediction = predict_frozen_checkpoint(
            checkpoint,
            view,
            test_positions,
            batch_size=checkpoint.batch_size,
        )
        true = np.asarray(view.values[test_positions], dtype=float)
        mask = np.asarray(view.observed_mask[test_positions], dtype=bool)
        samples = view.samples.iloc[test_positions].reset_index(drop=True).copy()

        metric_rows.extend(
            _metric_rows_for_arrays(
                formal_split=formal_split,
                aggregation_level="point",
                samples=samples,
                true=true,
                prediction=prediction,
                mask=mask,
                wavelengths=wavelengths,
                baseline=train_mean,
                slope_baselines=train_slope,
                n_groups=len(samples),
            )
        )

        group_rules = {
            "product_cell_month_depth": product_cell_labels(
                samples,
                lon_lat_bin_degrees=config.aggregation.product_cell_lon_lat_bin_degrees,
                depth_scheme=config.aggregation.product_cell_depth_scheme,
            ),
            "cruise_mean": cruise_labels(samples),
            "profile_mean": profile_labels(samples),
        }
        for level, labels in group_rules.items():
            agg_true, agg_pred, agg_mask, _, spectra_per_group = aggregate_spectra_by_group(
                true,
                prediction,
                mask,
                labels,
                min_observed_per_wavelength=config.aggregation.aggregate_min_observed_per_wavelength,
            )
            metric_rows.extend(
                _metric_rows_for_arrays(
                    formal_split=formal_split,
                    aggregation_level=level,
                    samples=samples,
                    true=agg_true,
                    prediction=agg_pred,
                    mask=agg_mask,
                    wavelengths=wavelengths,
                    baseline=train_mean,
                    slope_baselines=train_slope,
                    n_groups=len(spectra_per_group),
                )
            )
            support_rows.append(
                _support_row(
                    formal_split=formal_split,
                    aggregation_level=level,
                    grouping_rule=level,
                    samples=samples,
                    aggregate_mask=agg_mask,
                    spectra_per_group=spectra_per_group,
                )
            )
        product_groups = np.asarray(group_rules["product_cell_month_depth"], dtype=object)
        variance_rows.extend(
            variance_decomposition_rows(
                formal_split=formal_split,
                samples=samples,
                true=true,
                mask=mask,
                prediction=prediction,
                product_groups=product_groups,
                wavelengths=wavelengths,
            )
        )
        residual_rows.extend(
            residual_partition_rows(
                formal_split=formal_split,
                samples=samples,
                true=true,
                prediction=prediction,
                mask=mask,
                wavelengths=wavelengths,
            )
        )

    metrics = _validate_metric_schema(pd.DataFrame(metric_rows, columns=METRIC_COLUMNS))
    support = pd.DataFrame(support_rows, columns=SUPPORT_COLUMNS)
    variance = pd.DataFrame(variance_rows, columns=VARIANCE_COLUMNS)
    residuals = pd.DataFrame(residual_rows, columns=RESIDUAL_COLUMNS)
    deltas = build_aggregation_deltas(
        metrics,
        r2_gain_threshold=config.aggregation.material_r2_gain_threshold,
        rmse_reduction_fraction=config.aggregation.material_rmse_reduction_fraction,
    )
    decisions = classify_e13_decisions(deltas)
    reference_rows, reference_max_abs = _reference_point_parity(metrics, reference_tables)
    return (
        {
            "metrics": metrics,
            "aggregation_support": support,
            "variance_decomposition": variance,
            "residual_partitions": residuals,
            "aggregation_deltas": deltas,
        },
        decisions,
        reference_rows,
        reference_max_abs,
    )


def _write_report(
    path: Path,
    *,
    decisions: Mapping[str, object],
    deltas: pd.DataFrame,
    reference_rows: int,
    reference_max_abs: float,
) -> None:
    full = deltas.loc[
        (deltas["diagnostic_kind"] == "full_spectrum")
        & (deltas["diagnostic_name"] == "275-500")
    ].copy()
    lines = [
        "# E13 Climatology-Matched Validation Decision Package",
        "",
        "- status: `evaluation_complete`",
        "- prediction_cache_written: `false`",
        "- formal_test_tuning_allowed: `false`",
        f"- reference_comparison_rows: `{reference_rows}`",
        f"- reference_max_abs_metric_difference: `{reference_max_abs}`",
        "",
        "## Registered Decisions",
        "",
    ]
    for key, value in decisions.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Full-Spectrum Aggregation Deltas", ""])
    for row in full.itertuples(index=False):
        lines.append(
            "- "
            f"split={row.formal_split}; level={row.aggregation_level}; "
            f"rmse_reduction_fraction={row.rmse_reduction_fraction}; "
            f"r2_gain={row.r2_gain}; decision={row.decision_status}"
        )
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "- E13 is evaluation-only; no model is retrained or selected.",
            "- Product-cell matching uses the registered validation proxy grid.",
            "- Residual partition tables are aggregate local diagnostics, not row-level prediction caches.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_e13_audit_package(
    *,
    project_root: Path,
    output_root: Path,
    tables: Mapping[str, pd.DataFrame],
    decisions: Mapping[str, object],
    config: E13ExperimentConfig,
    input_snapshot_before: Mapping[str, object],
    input_snapshot_after: Mapping[str, object],
    reference_rows: int,
    reference_max_abs: float,
) -> dict[str, Path]:
    cleanup_registered_staging_siblings(
        project_root,
        kind="outputs",
        experiment_id=E13_EXPERIMENT_ID,
        version=E13_RUN_VERSION,
    )
    prepare_registered_run_root(
        project_root,
        config.output_root,
        kind="outputs",
        experiment_id=E13_EXPERIMENT_ID,
        version=E13_RUN_VERSION,
        allow_existing=False,
    )
    staging = prepare_registered_staging_directory(
        project_root,
        config.output_root,
        kind="outputs",
        experiment_id=E13_EXPERIMENT_ID,
        version=E13_RUN_VERSION,
    )
    try:
        generated: dict[str, Path] = {}
        for table_name, filename in OUTPUT_FILENAMES.items():
            table = tables[table_name]
            path = staging / filename
            table.to_csv(path, index=False)
            generated[filename] = path
        report_path = staging / "e13_decision_report.md"
        _write_report(
            report_path,
            decisions=decisions,
            deltas=tables["aggregation_deltas"],
            reference_rows=reference_rows,
            reference_max_abs=reference_max_abs,
        )
        generated["e13_decision_report.md"] = report_path
        manifest_path = staging / "e13_run_manifest.json"
        manifest = {
            "experiment_id": E13_EXPERIMENT_ID,
            "status": "evaluation_complete",
            "created_at_utc": _utc_now(),
            "source_config": {
                "path": config.source_config_path.as_posix(),
                "sha256": config.source_config_sha256,
            },
            "formal_split_order": list(E13_FORMAL_SPLIT_ORDER),
            "aggregation_levels": list(E13_AGGREGATION_LEVELS),
            "aggregation_config": {
                "product_cell_lon_lat_bin_degrees": config.aggregation.product_cell_lon_lat_bin_degrees,
                "product_cell_depth_scheme": config.aggregation.product_cell_depth_scheme,
                "aggregate_min_observed_per_wavelength": config.aggregation.aggregate_min_observed_per_wavelength,
                "material_r2_gain_threshold": config.aggregation.material_r2_gain_threshold,
                "material_rmse_reduction_fraction": config.aggregation.material_rmse_reduction_fraction,
            },
            "model_id": E13_MODEL_ID,
            "prediction_cache": "forbidden",
            "formal_test_tuning_allowed": False,
            "reference_comparison": {
                "rows": int(reference_rows),
                "max_abs_metric_difference": float(reference_max_abs),
            },
            "registered_decisions": dict(decisions),
            "input_snapshot_before": dict(input_snapshot_before),
            "input_snapshot_after": dict(input_snapshot_after),
            "outputs": {
                name: _output_record(project_root, path)
                for name, path in sorted(generated.items())
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        generated["e13_run_manifest.json"] = manifest_path
        safe_promote_registered_directory(
            project_root,
            staging,
            output_root,
            kind="outputs",
            experiment_id=E13_EXPERIMENT_ID,
            version=E13_RUN_VERSION,
        )
        return {
            name: output_root / path.name
            for name, path in generated.items()
        }
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _write_e13_blocker(config: E13ExperimentConfig, exc: BaseException) -> None:
    root = Path(config.project_root).resolve()
    blockers = root / config.output_root.parent / "blockers"
    blockers.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "blocked",
        "created_at_utc": _utc_now(),
        "error_type": type(exc).__name__,
        "error": str(exc),
        "source_config": config.source_config_path.as_posix(),
    }
    path = blockers / f"e13_blocker_{uuid.uuid4().hex}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_e13_evaluation(
    *,
    config: E13ExperimentConfig,
    device: str = "auto",
) -> E13AuditResult:
    root = Path(config.project_root).resolve()
    output_root = (root / config.output_root).resolve()
    try:
        before = _authority_from_e01(project_root=root, e01_manifest=config.e01_manifest)
        tables, decisions, reference_rows, reference_max_abs = assemble_e13_tables(
            project_root=root,
            config=config,
            authority=before,
            device=device,
        )
        after = _authority_from_e01(project_root=root, e01_manifest=config.e01_manifest)
        if after.get("fingerprint") != before.get("fingerprint"):
            raise E13AuditError("Immutable E01 inputs changed during E13 evaluation")
        generated = write_e13_audit_package(
            project_root=root,
            output_root=output_root,
            tables=tables,
            decisions=decisions,
            config=config,
            input_snapshot_before=before,
            input_snapshot_after=after,
            reference_rows=reference_rows,
            reference_max_abs=reference_max_abs,
        )
        return E13AuditResult(
            status="evaluation_complete",
            generated=generated,
            manifest_path=output_root / "e13_run_manifest.json",
            report_path=output_root / "e13_decision_report.md",
            reference_comparison_rows=reference_rows,
            reference_max_abs_metric_difference=reference_max_abs,
        )
    except Exception as exc:
        try:
            _write_e13_blocker(config, exc)
        except Exception:
            pass
        raise


__all__ = [
    "DELTA_COLUMNS",
    "E13AuditError",
    "E13AuditResult",
    "METRIC_COLUMNS",
    "OUTPUT_FILENAMES",
    "RESIDUAL_COLUMNS",
    "SUPPORT_COLUMNS",
    "VARIANCE_COLUMNS",
    "aggregate_spectra_by_group",
    "assemble_e13_tables",
    "build_aggregation_deltas",
    "classify_e13_decisions",
    "cruise_labels",
    "depth_labels",
    "product_cell_labels",
    "profile_labels",
    "residual_partition_rows",
    "run_e13_evaluation",
    "variance_decomposition_rows",
    "write_e13_audit_package",
]
