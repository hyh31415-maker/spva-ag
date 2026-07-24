"""Frozen transforms and transactional SPVA-only E20 formal evaluation.

The four transform primitives remain pure and target-independent. The formal
orchestrator validates E01 authorities, replays one split at a time, aggregates
in memory, reconciles the frozen-product state, and writes no prediction cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from spva_ag.evaluation.frozen_checkpoint import (
    load_frozen_checkpoint,
    replay_frozen_checkpoint_raw_log,
)
from spva_ag.evaluation.metric_audit import window_slopes
from spva_ag.models.spva_ag_v1 import SPVA_AG_V1_PREDICTION_LOG_CLIP
from spva_ag.training.config import config_from_yaml
from spva_ag.training.dataset import SPVAAgModelView, load_model_view
from spva_ag.training.runner import _split_positions


POSTPROCESSING_STATES = (
    "raw",
    "clip_only",
    "monotonic_only",
    "frozen_product",
)
DEFAULT_LOG_CLIP = SPVA_AG_V1_PREDICTION_LOG_CLIP
LOG_BASE = "natural"
FROZEN_PRODUCT_ORDER = ("monotonic_projection", "log_clip")
STATE_STATUSES = ("available", "unavailable", "not_applicable")
FORMAL_SPLITS = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
KEY_BANDS = (275, 350, 380, 443)
SLOPE_WINDOWS = (("S275-295", 275, 295), ("S380-443", 380, 443))
OUTPUT_FILENAMES = (
    "e20_metric_states.csv",
    "e20_shape_qa_states.csv",
    "e20_correction_magnitude.csv",
    "e20_comparator_fairness.csv",
    "e20_rank_sensitivity.csv",
    "e20_claim_audit.csv",
    "e20_reference_reconciliation.csv",
    "e20_decision_report.md",
    "e20_run_manifest.json",
)
METRIC_COLUMNS = (
    "model_id", "split_name", "estimand", "state", "scale",
    "diagnostic_kind", "diagnostic_name", "n_samples", "n_observed_cells",
    "rmse", "mae", "bias", "r2", "r2_status", "skill_vs_train_mean",
    "skill_status", "status",
)
SHAPE_COLUMNS = (
    "model_id", "split_name", "state", "n_spectra", "n_finite_cells",
    "negative_ag_fraction", "nonmonotonic_pair_fraction",
    "adjacent_delta_violation_fraction", "negative_s275_295_fraction",
    "negative_s380_443_fraction", "clip_low_hit_fraction",
    "clip_high_hit_fraction", "residual_saturation_fraction",
    "residual_saturation_status",
)
CORRECTION_COLUMNS = (
    "model_id", "split_name", "state", "stratum_type", "stratum_name",
    "n_common_finite_cells", "n_spectra", "changed_cell_fraction",
    "changed_spectrum_fraction", "mean_abs_log_correction",
    "median_abs_log_correction", "p95_abs_log_correction",
    "max_abs_log_correction", "mean_relative_ag_correction",
    "median_relative_ag_correction", "p95_relative_ag_correction", "status",
)
FAIRNESS_COLUMNS = (
    "model_id", "estimand", "state", "status", "native_state", "reason",
)
RANK_COLUMNS = (
    "split_name", "scale", "metric", "comparison", "status", "reason",
    "raw_rank", "common_fairness_rank", "rank_shift", "favorable_delta_raw",
    "favorable_delta_common", "rank_sensitive",
)
CLAIM_COLUMNS = (
    "claim_id", "claim_scope", "status", "reason", "sensitive", "required_qualification",
)
RECONCILIATION_COLUMNS = (
    "split_name", "diagnostic_kind", "diagnostic_name", "metric", "candidate",
    "reference", "absolute_difference", "tolerance", "status",
)
TABLE_SCHEMAS = {
    "e20_metric_states.csv": METRIC_COLUMNS,
    "e20_shape_qa_states.csv": SHAPE_COLUMNS,
    "e20_correction_magnitude.csv": CORRECTION_COLUMNS,
    "e20_comparator_fairness.csv": FAIRNESS_COLUMNS,
    "e20_rank_sensitivity.csv": RANK_COLUMNS,
    "e20_claim_audit.csv": CLAIM_COLUMNS,
    "e20_reference_reconciliation.csv": RECONCILIATION_COLUMNS,
}


class E20PostprocessingError(ValueError):
    """Raised when an E20 transform or fairness contract is invalid."""


def _masked_metrics_e14(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    *,
    baseline: np.ndarray | float | None = None,
) -> dict[str, object]:
    """Frozen E14 pooled-cell formula, copied locally to keep E20 independent."""

    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    observed = np.asarray(mask, dtype=bool)
    valid = observed & np.isfinite(true) & np.isfinite(pred)
    n = int(valid.sum())
    result: dict[str, object] = {
        "n_observed_cells": n, "rmse": np.nan, "mae": np.nan, "bias": np.nan,
        "r2": np.nan, "r2_status": "unavailable", "skill_vs_train_mean": np.nan,
        "skill_status": "unavailable",
    }
    if not n:
        return result
    residual = pred[valid] - true[valid]
    squared = residual**2
    result.update(
        rmse=float(np.sqrt(np.mean(squared))), mae=float(np.mean(np.abs(residual))),
        bias=float(np.mean(residual)),
    )
    centered = true[valid] - float(np.mean(true[valid]))
    sst = float(np.sum(centered**2))
    if n >= 2 and sst > 1e-12:
        result.update(r2=float(1.0 - np.sum(squared) / sst), r2_status="ok")
    elif n >= 2:
        result["r2_status"] = "low_variance_unavailable"
    if baseline is not None:
        base = np.asarray(baseline, dtype=float)
        if base.ndim == 0:
            base = np.full(true.shape, float(base))
        elif base.shape == (true.shape[1],):
            base = np.broadcast_to(base[None, :], true.shape)
        elif base.shape != true.shape:
            raise E20PostprocessingError("baseline shape is incompatible")
        supported = valid & np.isfinite(base)
        if supported.any():
            model_mse = float(np.mean((pred[supported] - true[supported]) ** 2))
            base_mse = float(np.mean((base[supported] - true[supported]) ** 2))
            if base_mse > 1e-12:
                result.update(
                    skill_vs_train_mean=float(1.0 - model_mse / base_mse),
                    skill_status="ok",
                )
            else:
                result["skill_status"] = "low_variance_unavailable"
    return result


def _floating_spectra(values: np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2:
        raise E20PostprocessingError(f"{name} must be a two-dimensional spectra array")
    if not np.issubdtype(array.dtype, np.floating):
        raise E20PostprocessingError(f"{name} must have a floating dtype")
    # Every public transform owns its output and never mutates caller storage.
    out = array.copy()
    out[~np.isfinite(out)] = np.nan
    return out


def _clip_bounds(bounds: tuple[float, float]) -> tuple[float, float]:
    if len(bounds) != 2:
        raise E20PostprocessingError("clip_bounds must contain exactly two values")
    low, high = (float(bounds[0]), float(bounds[1]))
    if not np.isfinite(low) or not np.isfinite(high) or low >= high:
        raise E20PostprocessingError("clip_bounds must be finite and strictly increasing")
    return low, high


def clip_log_spectrum(
    prediction_log: np.ndarray,
    *,
    clip_bounds: tuple[float, float] = DEFAULT_LOG_CLIP,
) -> np.ndarray:
    """Apply the registered inclusive, wavelength-invariant log clip."""

    out = _floating_spectra(prediction_log, name="prediction_log")
    low, high = _clip_bounds(clip_bounds)
    return np.clip(out, low, high).astype(out.dtype, copy=False)


def monotonic_log_spectrum(prediction_log: np.ndarray) -> np.ndarray:
    """Project each spectrum to non-increasing order along wavelength.

    This is the frozen ``numpy.minimum.accumulate(..., axis=1)`` operation.
    Nonfinite raw cells are normalized to NaN first, so a missing cell and all
    later wavelengths in that spectrum remain missing under projection.  This
    makes the otherwise implicit NumPy NaN propagation rule explicit.
    """

    out = _floating_spectra(prediction_log, name="prediction_log")
    return np.minimum.accumulate(out, axis=1).astype(out.dtype, copy=False)


def apply_postprocessing_state(
    prediction_log: np.ndarray,
    state: str,
    *,
    clip_bounds: tuple[float, float] = DEFAULT_LOG_CLIP,
) -> np.ndarray:
    """Return one frozen E20 state in log space without reading any target."""

    if state not in POSTPROCESSING_STATES:
        raise E20PostprocessingError(
            f"unknown postprocessing state {state!r}; expected {POSTPROCESSING_STATES}"
        )
    raw = _floating_spectra(prediction_log, name="prediction_log")
    if state == "raw":
        return raw
    if state == "clip_only":
        return clip_log_spectrum(raw, clip_bounds=clip_bounds)
    if state == "monotonic_only":
        return monotonic_log_spectrum(raw)
    # Frozen E01/current-product order: monotonic projection, then numeric clip.
    projected = monotonic_log_spectrum(raw)
    return clip_log_spectrum(projected, clip_bounds=clip_bounds)


def inverse_log_ag(
    prediction_log: np.ndarray,
    *,
    epsilon: float = 1.0e-8,
) -> np.ndarray:
    """Apply the frozen natural-log inverse and numerical nonnegative floor."""

    out = _floating_spectra(prediction_log, name="prediction_log")
    if epsilon < 0 or not np.isfinite(epsilon):
        raise E20PostprocessingError("epsilon must be finite and nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        original = np.clip(np.exp(out.astype(float)) - float(epsilon), 0.0, None)
    original[~np.isfinite(original)] = np.nan
    return original


def correction_magnitude(
    raw_prediction_log: np.ndarray,
    corrected_prediction_log: np.ndarray,
    *,
    changed_tolerance: float = 1.0e-12,
    relative_floor: float = 1.0e-12,
) -> dict[str, int | float]:
    """Summarize preregistered cell/spectrum correction magnitudes.

    Absolute correction is measured in natural-log units. Relative correction
    uses the frozen inverse ``max(exp(x)-1e-8, 0)`` in
    ``abs(inv(corrected)-inv(raw)) / max(abs(inv(raw)), relative_floor)``.
    All denominators use only cells finite in both states.
    """

    raw = _floating_spectra(raw_prediction_log, name="raw_prediction_log")
    corrected = _floating_spectra(
        corrected_prediction_log, name="corrected_prediction_log"
    )
    if raw.shape != corrected.shape:
        raise E20PostprocessingError("raw and corrected arrays must have identical shape")
    if changed_tolerance < 0 or not np.isfinite(changed_tolerance):
        raise E20PostprocessingError("changed_tolerance must be finite and nonnegative")
    if relative_floor <= 0 or not np.isfinite(relative_floor):
        raise E20PostprocessingError("relative_floor must be finite and positive")

    common = np.isfinite(raw) & np.isfinite(corrected)
    absolute = np.full(raw.shape, np.nan, dtype=np.float64)
    absolute[common] = np.abs(corrected[common] - raw[common])
    changed = common & (absolute > float(changed_tolerance))
    raw_ag = inverse_log_ag(raw).astype(np.float64, copy=False)
    corrected_ag = inverse_log_ag(corrected).astype(np.float64, copy=False)
    original_common = common & np.isfinite(raw_ag) & np.isfinite(corrected_ag)
    relative = np.full(raw.shape, np.nan, dtype=np.float64)
    relative[original_common] = np.abs(
        corrected_ag[original_common] - raw_ag[original_common]
    ) / np.maximum(np.abs(raw_ag[original_common]), float(relative_floor))

    n_common = int(common.sum())
    spectra_with_support = common.any(axis=1)
    spectra_changed = changed.any(axis=1) & spectra_with_support
    n_spectra = int(spectra_with_support.sum())
    return {
        "n_common_finite_cells": n_common,
        "n_spectra": n_spectra,
        "changed_cell_fraction": float(changed.sum() / n_common) if n_common else np.nan,
        "changed_spectrum_fraction": (
            float(spectra_changed.sum() / n_spectra) if n_spectra else np.nan
        ),
        "mean_abs_log_correction": float(np.nanmean(absolute)) if n_common else np.nan,
        "median_abs_log_correction": float(np.nanmedian(absolute)) if n_common else np.nan,
        "p95_abs_log_correction": (
            float(np.nanpercentile(absolute, 95.0)) if n_common else np.nan
        ),
        "max_abs_log_correction": float(np.nanmax(absolute)) if n_common else np.nan,
        "mean_relative_ag_correction": (
            float(np.nanmean(relative)) if bool(original_common.any()) else np.nan
        ),
        "median_relative_ag_correction": (
            float(np.nanmedian(relative)) if bool(original_common.any()) else np.nan
        ),
        "p95_relative_ag_correction": (
            float(np.nanpercentile(relative, 95.0))
            if bool(original_common.any())
            else np.nan
        ),
    }


def comparator_state_status(
    *,
    state: str,
    raw_output_available: bool,
    transform_meaningful: bool,
    native_available: bool = True,
) -> str:
    """Resolve a comparator state without inventing unsupported predictions."""

    if state == "native":
        return "available" if native_available else "unavailable"
    if state not in POSTPROCESSING_STATES:
        raise E20PostprocessingError(f"unknown comparator state {state!r}")
    if not transform_meaningful:
        return "not_applicable"
    if not raw_output_available:
        return "unavailable"
    return "available"


def validate_preregistration_config(config: Mapping[str, Any]) -> dict[str, object]:
    """Validate immutable transforms and the current execution authorization."""

    if str(config.get("experiment_id")) != "E20":
        raise E20PostprocessingError("experiment_id must be E20")
    transform = config.get("transforms")
    if not isinstance(transform, Mapping):
        raise E20PostprocessingError("transforms must be a mapping")
    states = tuple(transform.get("states", ()))
    if states != POSTPROCESSING_STATES:
        raise E20PostprocessingError("transforms.states must match the frozen E20 order")
    if str(transform.get("log_base")) != LOG_BASE:
        raise E20PostprocessingError("transforms.log_base must be natural")
    bounds = tuple(transform.get("log_clip", ()))
    if _clip_bounds(bounds) != DEFAULT_LOG_CLIP:  # type: ignore[arg-type]
        raise E20PostprocessingError("E20 log_clip must match frozen E01 [-20.0, 6.0]")
    order = tuple(transform.get("frozen_product_order", ()))
    if order != FROZEN_PRODUCT_ORDER:
        raise E20PostprocessingError("frozen_product_order must be monotonic then clip")
    authorized = config.get("formal_replay_authorized")
    if not isinstance(authorized, bool):
        raise E20PostprocessingError("formal_replay_authorized must be boolean")
    if config.get("inference_batch_policy") != "checkpoint_native":
        raise E20PostprocessingError("inference batch policy must be checkpoint_native")
    if tuple(config.get("formal_splits", ())) != FORMAL_SPLITS:
        raise E20PostprocessingError("formal_splits must match the frozen six-split order")
    outputs = config.get("outputs")
    if not isinstance(outputs, Mapping) or tuple(outputs.get("files", ())) != OUTPUT_FILENAMES:
        raise E20PostprocessingError("outputs.files must match the exact E20 package")
    return {
        "status": "execution_contract_valid" if authorized else "preregistration_valid",
        "states": list(POSTPROCESSING_STATES),
        "log_clip": list(DEFAULT_LOG_CLIP),
        "frozen_product_order": list(FROZEN_PRODUCT_ORDER),
        "formal_replay_authorized": authorized,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise E20PostprocessingError(f"invalid JSON authority: {path}") from exc
    if not isinstance(payload, dict):
        raise E20PostprocessingError(f"JSON authority root must be an object: {path}")
    return payload


def _authority_records(node: object) -> list[Mapping[str, object]]:
    records: list[Mapping[str, object]] = []
    if isinstance(node, Mapping):
        if "display_path" in node and "sha256" in node:
            records.append(node)
        for value in node.values():
            records.extend(_authority_records(value))
    elif isinstance(node, list):
        for value in node:
            records.extend(_authority_records(value))
    return records


def validate_e01_authority(
    project_root: str | Path,
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str,
    external_resolver: Mapping[str, str | Path] | None = None,
) -> dict[str, object]:
    """Validate the pinned E01 manifest and every hashed file it references."""

    root = Path(project_root).resolve()
    manifest = Path(manifest_path)
    if not manifest.is_absolute():
        manifest = root / manifest
    manifest = manifest.resolve()
    if not manifest.is_file() or manifest.is_symlink():
        raise E20PostprocessingError("E01 manifest is missing or linked")
    actual_manifest_hash = _sha256(manifest)
    if actual_manifest_hash != str(expected_manifest_sha256).lower():
        raise E20PostprocessingError("E01 manifest hash mismatch")
    payload = _load_json(manifest)
    if payload.get("overall_status") != "pass":
        raise E20PostprocessingError("E01 authority did not pass")
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for record in _authority_records(payload):
        expected = str(record.get("sha256", ""))
        display = str(record.get("display_path", ""))
        if expected in {"", "unavailable", "excluded_self_reference"} or not display:
            continue
        if display in seen:
            continue
        seen.add(display)
        resolved_override = None if external_resolver is None else external_resolver.get(display)
        path = (Path(resolved_override) if resolved_override is not None else root / display).resolve()
        if resolved_override is None:
            try:
                path.relative_to(root)
            except ValueError as exc:
                raise E20PostprocessingError("E01 authority path escapes project root") from exc
        if not path.is_file() or path.is_symlink():
            raise E20PostprocessingError(f"E01 authority file missing or linked: {display}")
        actual = _sha256(path)
        if actual != expected:
            raise E20PostprocessingError(f"E01 authority hash mismatch: {display}")
        rows.append({"display_path": display, "sha256": actual})
    fingerprint = hashlib.sha256(
        "\n".join(f"{row['display_path']}\t{row['sha256']}" for row in sorted(rows, key=lambda x: x["display_path"])).encode("utf-8")
    ).hexdigest()
    return {
        "manifest_path": manifest.relative_to(root).as_posix(),
        "manifest_sha256": actual_manifest_hash,
        "record_count": len(rows),
        "records": rows,
        "fingerprint": fingerprint,
        "payload": payload,
    }


def _train_mean(view: SPVAAgModelView, positions: np.ndarray) -> np.ndarray:
    masked = np.where(view.observed_mask[positions], view.values[positions], np.nan)
    with np.errstate(invalid="ignore"):
        return np.nanmean(masked, axis=0)


def _train_slope_mean(
    view: SPVAAgModelView,
    positions: np.ndarray,
    start: int,
    end: int,
) -> float:
    values = window_slopes(
        view.values[positions], view.observed_mask[positions], view.wavelengths,
        start, end, min_observed=6,
    )
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if finite.size else np.nan


def _metric_row(
    *, split: str, state: str, scale: str, kind: str, name: str,
    n_samples: int, metrics: Mapping[str, object],
) -> dict[str, object]:
    return {
        "model_id": "spva_ag_v1", "split_name": split,
        "estimand": "native" if state == "frozen_product" else "common_fairness",
        "state": state, "scale": scale, "diagnostic_kind": kind,
        "diagnostic_name": name, "n_samples": int(n_samples),
        **{key: metrics.get(key) for key in (
            "n_observed_cells", "rmse", "mae", "bias", "r2", "r2_status",
            "skill_vs_train_mean", "skill_status",
        )},
        "status": "available",
    }


def aggregate_metric_rows(
    *, split: str, state: str, true_ag: np.ndarray, pred_ag: np.ndarray,
    mask: np.ndarray, wavelengths: np.ndarray, train_mean_ag: np.ndarray,
    train_slope_means: Mapping[str, float],
) -> list[dict[str, object]]:
    """Aggregate E14 core formulas for pooled, wavelength, band, and slopes."""

    rows: list[dict[str, object]] = []
    for scale in ("original_ag", "natural_log_ag"):
        if scale == "original_ag":
            true, pred, baseline, observed = true_ag, pred_ag, train_mean_ag, mask
        else:
            observed = mask & (true_ag > 0) & (pred_ag > 0)
            true = np.where(observed, np.log(true_ag), np.nan)
            pred = np.where(observed, np.log(pred_ag), np.nan)
            baseline = np.where(train_mean_ag > 0, np.log(train_mean_ag), np.nan)
        rows.append(_metric_row(
            split=split, state=state, scale=scale, kind="full_spectrum", name="275-500",
            n_samples=len(true_ag), metrics=_masked_metrics_e14(true, pred, observed, baseline=baseline),
        ))
        for index, wavelength in enumerate(np.asarray(wavelengths, dtype=int)):
            metrics = _masked_metrics_e14(
                true[:, index:index + 1], pred[:, index:index + 1], observed[:, index:index + 1],
                baseline=baseline[index:index + 1],
            )
            rows.append(_metric_row(
                split=split, state=state, scale=scale, kind="wavelength",
                name=str(int(wavelength)), n_samples=len(true_ag), metrics=metrics,
            ))
            if int(wavelength) in KEY_BANDS:
                rows.append(_metric_row(
                    split=split, state=state, scale=scale, kind="key_band",
                    name=str(int(wavelength)), n_samples=len(true_ag), metrics=metrics,
                ))
    for label, start, end in SLOPE_WINDOWS:
        true_slope = window_slopes(true_ag, mask, wavelengths, start, end, min_observed=6)
        pred_slope = window_slopes(pred_ag, mask, wavelengths, start, end, min_observed=6)
        slope_mask = (np.isfinite(true_slope) & np.isfinite(pred_slope)).reshape(-1, 1)
        metrics = _masked_metrics_e14(
            true_slope.reshape(-1, 1), pred_slope.reshape(-1, 1), slope_mask,
            baseline=float(train_slope_means[label]),
        )
        rows.append(_metric_row(
            split=split, state=state, scale="slope_nm_inverse", kind="slope",
            name=label, n_samples=len(true_ag), metrics=metrics,
        ))
    return rows


def shape_qa_row(
    *, split: str, state: str, prediction_log: np.ndarray,
    prediction_ag: np.ndarray, wavelengths: np.ndarray, adjacent_delta_limit: float,
) -> dict[str, object]:
    finite = np.isfinite(prediction_ag)
    pairs = finite[:, :-1] & finite[:, 1:]
    increasing = pairs & (prediction_ag[:, 1:] > prediction_ag[:, :-1] + 1e-12)
    log_pairs = np.isfinite(prediction_log[:, :-1]) & np.isfinite(prediction_log[:, 1:])
    deltas = np.abs(prediction_log[:, 1:] - prediction_log[:, :-1])
    excessive = log_pairs & (deltas > float(adjacent_delta_limit))
    slopes = {}
    full_mask = np.isfinite(prediction_ag) & (prediction_ag > 0)
    for label, start, end in SLOPE_WINDOWS:
        values = window_slopes(prediction_ag, full_mask, wavelengths, start, end, min_observed=6)
        valid = np.isfinite(values)
        slopes[label] = float(np.mean(values[valid] < 0)) if valid.any() else np.nan
    n_finite = int(finite.sum())
    return {
        "model_id": "spva_ag_v1", "split_name": split, "state": state,
        "n_spectra": len(prediction_ag), "n_finite_cells": n_finite,
        "negative_ag_fraction": float(np.mean(prediction_ag[finite] < 0)) if n_finite else np.nan,
        "nonmonotonic_pair_fraction": float(increasing.sum() / pairs.sum()) if pairs.any() else np.nan,
        "adjacent_delta_violation_fraction": float(excessive.sum() / log_pairs.sum()) if log_pairs.any() else np.nan,
        "negative_s275_295_fraction": slopes["S275-295"],
        "negative_s380_443_fraction": slopes["S380-443"],
        "clip_low_hit_fraction": float(np.mean(np.isclose(prediction_log[np.isfinite(prediction_log)], DEFAULT_LOG_CLIP[0], atol=1e-12))) if np.isfinite(prediction_log).any() else np.nan,
        "clip_high_hit_fraction": float(np.mean(np.isclose(prediction_log[np.isfinite(prediction_log)], DEFAULT_LOG_CLIP[1], atol=1e-12))) if np.isfinite(prediction_log).any() else np.nan,
        "residual_saturation_fraction": np.nan,
        "residual_saturation_status": "unavailable_internal_component_not_exposed",
    }


def _correction_rows(
    *, split: str, state: str, raw: np.ndarray, corrected: np.ndarray,
    wavelengths: np.ndarray, samples: pd.DataFrame,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    strata: list[tuple[str, str, np.ndarray, np.ndarray]] = [
        ("overall", "all", np.arange(len(raw)), np.arange(raw.shape[1]))
    ]
    for j, wavelength in enumerate(wavelengths):
        strata.append(("wavelength", str(int(wavelength)), np.arange(len(raw)), np.asarray([j])))
    if "depth_m" in samples:
        depth = pd.to_numeric(samples["depth_m"], errors="coerce").to_numpy(float)
        labels = np.where(~np.isfinite(depth), "unknown", np.where(depth <= 20, "0-20", np.where(depth <= 200, "20-200", "200+")))
        for label in ("0-20", "20-200", "200+", "unknown"):
            strata.append(("depth_bin", label, np.flatnonzero(labels == label), np.arange(raw.shape[1])))
    domain_column = next((name for name in ("domain_class", "domain", "regime") if name in samples), None)
    if domain_column is not None:
        values = samples[domain_column].fillna("unknown").astype(str).to_numpy()
        for label in sorted(set(values)):
            strata.append(("domain", label, np.flatnonzero(values == label), np.arange(raw.shape[1])))
    else:
        rows.append({
            "model_id": "spva_ag_v1", "split_name": split, "state": state,
            "stratum_type": "domain", "stratum_name": "unavailable",
            **{name: np.nan for name in CORRECTION_COLUMNS[5:-1]},
            "status": "unavailable_domain_column_absent",
        })
    for kind, name, row_idx, col_idx in strata:
        if len(row_idx) == 0:
            summary = {column: np.nan for column in CORRECTION_COLUMNS[5:-1]}
            status = "unavailable_no_support"
        else:
            summary = correction_magnitude(raw[np.ix_(row_idx, col_idx)], corrected[np.ix_(row_idx, col_idx)])
            status = "available" if int(summary["n_common_finite_cells"]) else "unavailable_no_support"
        rows.append({
            "model_id": "spva_ag_v1", "split_name": split, "state": state,
            "stratum_type": kind, "stratum_name": name, **summary, "status": status,
        })
    return rows


def fairness_rows() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    native_states = {
        "spva_ag_v1": "frozen_product", "plain_mlp": "unknown",
        "random_forest": "raw", "xgboost": "raw", "c0": "reference_spectrum",
    }
    for model, native in native_states.items():
        native_status = "available" if model == "spva_ag_v1" else "unavailable"
        rows.append({
            "model_id": model, "estimand": "native", "state": native,
            "status": native_status, "native_state": native,
            "reason": "replay_authorized" if model == "spva_ag_v1" else "canonical_replay_authority_absent",
        })
        for state in POSTPROCESSING_STATES:
            if model == "spva_ag_v1":
                status, reason = "available", "authorized_raw_log_replay"
            elif model == "c0":
                status, reason = "not_applicable", "reference_spectrum_has_no_raw_model_output"
            else:
                status, reason = "unavailable", "canonical_raw_replay_authority_absent"
            rows.append({
                "model_id": model, "estimand": "common_fairness", "state": state,
                "status": status, "native_state": native, "reason": reason,
            })
    return pd.DataFrame(rows, columns=FAIRNESS_COLUMNS)


def unavailable_rank_rows() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "split_name": split, "scale": scale, "metric": metric,
            "comparison": "spva_vs_plain_mlp_rf_xgboost_c0",
            "status": "unavailable", "reason": "fewer_than_two_replayable_comparators",
            "raw_rank": np.nan, "common_fairness_rank": np.nan, "rank_shift": np.nan,
            "favorable_delta_raw": np.nan, "favorable_delta_common": np.nan,
            "rank_sensitive": np.nan,
        }
        for split in FORMAL_SPLITS
        for scale in ("original_ag", "natural_log_ag")
        for metric in ("rmse", "r2", "skill_vs_train_mean")
    ], columns=RANK_COLUMNS)


def claim_audit_rows(metrics: pd.DataFrame) -> pd.DataFrame:
    raw = metrics[(metrics["state"] == "raw") & (metrics["diagnostic_kind"] == "full_spectrum")]
    frozen = metrics[(metrics["state"] == "frozen_product") & (metrics["diagnostic_kind"] == "full_spectrum")]
    merged = raw.merge(frozen, on=["split_name", "scale", "diagnostic_kind", "diagnostic_name"], suffixes=("_raw", "_frozen"))
    sensitive = False
    if not merged.empty:
        rmse_rel = np.abs((merged["rmse_frozen"] - merged["rmse_raw"]) / merged["rmse_raw"].replace(0, np.nan))
        r2_delta = np.abs(merged["r2_frozen"] - merged["r2_raw"])
        sensitive = bool((rmse_rel >= 0.02).any() or (r2_delta >= 0.02).any())
    return pd.DataFrame([
        {
            "claim_id": "spva_pooled_skill_is_direct_model_skill",
            "claim_scope": "raw_vs_frozen_product", "status": "evaluated",
            "reason": "four_spva_states_replayed", "sensitive": sensitive,
            "required_qualification": "report_raw_and_frozen_product_separately" if sensitive else "none",
        },
        {
            "claim_id": "spva_ranking_is_postprocessing_robust",
            "claim_scope": "native_vs_common_fairness", "status": "unavailable",
            "reason": "canonical_plain_mlp_rf_xgboost_raw_replays_absent", "sensitive": np.nan,
            "required_qualification": "do_not_claim_rank_robustness",
        },
        {
            "claim_id": "spva_outperforms_c0_under_common_postprocessing",
            "claim_scope": "common_fairness", "status": "not_applicable",
            "reason": "c0_is_reference_spectrum_without_raw_model_state", "sensitive": np.nan,
            "required_qualification": "retain_c0_native_reference_only",
        },
    ], columns=CLAIM_COLUMNS)


def validate_output_tables(tables: Mapping[str, pd.DataFrame]) -> None:
    """Reject missing, reordered, identifier-bearing, or row-level outputs."""

    if set(tables) != set(TABLE_SCHEMAS):
        raise E20PostprocessingError("E20 aggregate table set does not match exact schema")
    forbidden = {"sample_id", "profile_id", "cruise_id", "source_id", "doi", "prediction", "observation"}
    for name, columns in TABLE_SCHEMAS.items():
        frame = tables[name]
        if tuple(frame.columns) != columns:
            raise E20PostprocessingError(f"E20 schema mismatch: {name}")
        if forbidden.intersection(str(column).lower() for column in frame.columns):
            raise E20PostprocessingError(f"row identifiers forbidden in {name}")


def reconcile_frozen_product(
    metrics: pd.DataFrame,
    reference_tables: Mapping[str, pd.DataFrame],
    *,
    tolerance: float = 5.0e-8,
) -> pd.DataFrame:
    """Reconcile every E01 original-scale frozen-product metric cell."""

    kind_map = {
        "split_level_metrics": ("full_spectrum", "split_name", lambda row: "275-500"),
        "keyband_metrics": ("key_band", "band_nm", lambda row: str(int(row["band_nm"]))),
        "wavelength_metrics": ("wavelength", "wavelength_nm", lambda row: str(int(row["wavelength_nm"]))),
        "slope_metrics": ("slope", "slope_name", lambda row: str(row["slope_name"])),
    }
    candidate = metrics[(metrics["state"] == "frozen_product") & (metrics["scale"].isin(["original_ag", "slope_nm_inverse"]))]
    rows: list[dict[str, object]] = []
    for table_name, (kind, _key, name_fn) in kind_map.items():
        if table_name not in reference_tables:
            raise E20PostprocessingError(f"missing E01 reference table: {table_name}")
        for _, reference in reference_tables[table_name].iterrows():
            reference_split = str(reference["split_name"])
            if "/" in reference_split and not reference_split.endswith("/test"):
                continue
            split = reference_split.removesuffix("/test")
            name = name_fn(reference)
            match = candidate[(candidate["split_name"] == split) & (candidate["diagnostic_kind"] == kind) & (candidate["diagnostic_name"] == name)]
            if len(match) != 1:
                raise E20PostprocessingError(f"frozen-product parity key missing or duplicate: {split}/{kind}/{name}")
            actual = match.iloc[0]
            for metric in ("rmse", "mae", "bias", "r2", "skill_vs_train_mean"):
                left, right = float(actual[metric]), float(reference[metric])
                if np.isnan(left) and np.isnan(right):
                    difference, status = 0.0, "pass"
                elif np.isfinite(left) and np.isfinite(right):
                    difference = abs(left - right)
                    status = "pass" if difference <= tolerance else "fail"
                else:
                    difference, status = np.nan, "fail"
                rows.append({
                    "split_name": split, "diagnostic_kind": kind,
                    "diagnostic_name": name, "metric": metric, "candidate": left,
                    "reference": right, "absolute_difference": difference,
                    "tolerance": tolerance, "status": status,
                })
    result = pd.DataFrame(rows, columns=RECONCILIATION_COLUMNS)
    if result.empty or (result["status"] != "pass").any():
        raise E20PostprocessingError("frozen_product does not reconcile exactly to E01")
    return result


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_text(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def write_e20_package(
    *, output_root: str | Path, tables: Mapping[str, pd.DataFrame],
    manifest: Mapping[str, object], report: str,
) -> dict[str, Path]:
    """Write the exact E20 package to a sibling staging tree and promote once."""

    destination = Path(output_root).resolve()
    if destination.exists():
        raise E20PostprocessingError("E20 final output root must be absent")
    validate_output_tables(tables)
    staging = destination.parent / f".{destination.name}.staging-{uuid.uuid4().hex}"
    staging.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=False, exist_ok=False)
    try:
        for filename in TABLE_SCHEMAS:
            _atomic_csv(staging / filename, tables[filename])
        _atomic_text(staging / "e20_decision_report.md", report)
        output_records = {
            path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in sorted(staging.iterdir())
        }
        final_manifest = {**dict(manifest), "outputs": output_records}
        final_manifest["outputs"]["e20_run_manifest.json"] = {"sha256": "excluded_self_reference"}
        _atomic_text(staging / "e20_run_manifest.json", json.dumps(final_manifest, indent=2, sort_keys=True) + "\n")
        if {path.name for path in staging.iterdir()} != set(OUTPUT_FILENAMES):
            raise E20PostprocessingError("E20 staged package inventory mismatch")
        staging.replace(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return {name: destination / name for name in OUTPUT_FILENAMES}


def _record_path(root: Path, record: Mapping[str, object]) -> Path:
    return (root / str(record["display_path"])).resolve()


def load_typed_split_config(path: Path, *, split: str) -> object:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise E20PostprocessingError(f"split config is invalid: {split}")
    return config_from_yaml(payload)


def _decision_report(tables: Mapping[str, pd.DataFrame], reconciliation: pd.DataFrame) -> str:
    metrics = tables["e20_metric_states.csv"]
    corrections = tables["e20_correction_magnitude.csv"]
    overall = corrections[(corrections["stratum_type"] == "overall") & (corrections["state"] == "frozen_product")]
    return "\n".join([
        "# E20 Postprocessing Fairness Decision Report", "",
        "- status: evaluation_complete",
        "- replayed_models: spva_ag_v1_only",
        f"- formal_splits: {metrics['split_name'].nunique()}",
        "- prediction_cache_written: false",
        f"- frozen_product_e01_parity: {'pass' if (reconciliation['status'] == 'pass').all() else 'fail'}",
        f"- max_e01_absolute_difference: {float(reconciliation['absolute_difference'].max())}",
        f"- median_frozen_changed_spectrum_fraction: {float(overall['changed_spectrum_fraction'].median()) if not overall.empty else np.nan}",
        "- comparator_rank_sensitivity: unavailable_without_canonical_raw_comparator_replays",
        "- C0_common_postprocessing: not_applicable",
        "", "Formal evidence was not used to select a postprocessing rule.", "",
    ])


def run_e20_evaluation(
    *,
    project_root: str | Path,
    config_path: str | Path,
    output_root: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, Path]:
    """Run the one-time, SPVA-only E20 replay without retaining predictions."""

    root = Path(project_root).resolve()
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise E20PostprocessingError("E20 config root must be a mapping")
    contract = validate_preregistration_config(config)
    if contract["formal_replay_authorized"] is not True:
        raise E20PostprocessingError("formal E20 replay is not authorized by config")
    authorities = config.get("authorities")
    runtime = config.get("runtime_inputs")
    if not isinstance(authorities, Mapping) or not isinstance(runtime, Mapping):
        raise E20PostprocessingError("authority and runtime input mappings are required")
    manifest_path = str(authorities.get("e01_manifest", ""))
    expected_hash = str(authorities.get("e01_manifest_sha256", ""))
    model_view_dir = (root / str(runtime.get("model_view_dir", ""))).resolve()
    splits_table = (root / str(runtime.get("splits_table", ""))).resolve()
    external_resolver = {
        "external/samples.parquet": model_view_dir / "samples.parquet",
        "external/values.parquet": model_view_dir / "values.parquet",
        "external/observed_mask.parquet": model_view_dir / "observed_mask.parquet",
        "external/model_view_manifest.json": model_view_dir / "model_view_manifest.json",
        "external/formal_source_splits.parquet": splits_table,
    }
    before = validate_e01_authority(
        root, manifest_path, expected_manifest_sha256=expected_hash,
        external_resolver=external_resolver,
    )
    e01 = before["payload"]
    assert isinstance(e01, Mapping)
    view = load_model_view(model_view_dir)
    metric_rows: list[dict[str, object]] = []
    shape_rows: list[dict[str, object]] = []
    correction_rows: list[dict[str, object]] = []
    adjacent_limit = float(config.get("shape_qa", {}).get("adjacent_delta_limit_log_units", 1.0))
    for split in FORMAL_SPLITS:
        model_record = e01["inputs"]["model_root"]["required_files"][split]
        config_record = e01["inputs"]["report_root"]["required_files"][split]
        split_config = load_typed_split_config(
            _record_path(root, config_record), split=split
        )
        positions = _split_positions(view.samples["sample_id"], split_config)
        train_pos = np.asarray(positions["train"], dtype=int)
        test_pos = np.asarray(positions["test"], dtype=int)
        checkpoint = load_frozen_checkpoint(
            _record_path(root, model_record["checkpoint"]),
            _record_path(root, model_record["normalization"]), device=device,
        )
        if not checkpoint.enforce_monotonic_log_spectrum or (
            checkpoint.prediction_log_clip_min, checkpoint.prediction_log_clip_max
        ) != DEFAULT_LOG_CLIP:
            raise E20PostprocessingError(f"checkpoint postprocessing contract mismatch: {split}")
        raw = replay_frozen_checkpoint_raw_log(
            checkpoint,
            view,
            test_pos,
            batch_size=int(checkpoint.batch_size),
        )
        true_ag = np.asarray(view.values[test_pos], dtype=float)
        mask = np.asarray(view.observed_mask[test_pos], dtype=bool)
        baseline = _train_mean(view, train_pos)
        slope_means = {
            label: _train_slope_mean(view, train_pos, start, end)
            for label, start, end in SLOPE_WINDOWS
        }
        sample_rows = view.samples.iloc[test_pos].reset_index(drop=True)
        for state in POSTPROCESSING_STATES:
            state_log = apply_postprocessing_state(raw, state)
            state_ag = inverse_log_ag(state_log)
            metric_rows.extend(aggregate_metric_rows(
                split=split, state=state, true_ag=true_ag, pred_ag=state_ag,
                mask=mask, wavelengths=view.wavelengths, train_mean_ag=baseline,
                train_slope_means=slope_means,
            ))
            shape_rows.append(shape_qa_row(
                split=split, state=state, prediction_log=state_log,
                prediction_ag=state_ag, wavelengths=view.wavelengths,
                adjacent_delta_limit=adjacent_limit,
            ))
            correction_rows.extend(_correction_rows(
                split=split, state=state, raw=raw, corrected=state_log,
                wavelengths=view.wavelengths, samples=sample_rows,
            ))
            del state_log, state_ag
        del raw, true_ag, mask
    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    references = {
        name: pd.read_csv(_record_path(root, e01["outputs"][name]))
        for name in ("split_level_metrics", "keyband_metrics", "wavelength_metrics", "slope_metrics")
    }
    reconciliation = reconcile_frozen_product(metrics, references, tolerance=float(e01.get("tolerance", 5e-8)))
    tables = {
        "e20_metric_states.csv": metrics,
        "e20_shape_qa_states.csv": pd.DataFrame(shape_rows, columns=SHAPE_COLUMNS),
        "e20_correction_magnitude.csv": pd.DataFrame(correction_rows, columns=CORRECTION_COLUMNS),
        "e20_comparator_fairness.csv": fairness_rows(),
        "e20_rank_sensitivity.csv": unavailable_rank_rows(),
        "e20_claim_audit.csv": claim_audit_rows(metrics),
        "e20_reference_reconciliation.csv": reconciliation,
    }
    validate_output_tables(tables)
    after = validate_e01_authority(
        root, manifest_path, expected_manifest_sha256=expected_hash,
        external_resolver=external_resolver,
    )
    if before["fingerprint"] != after["fingerprint"]:
        raise E20PostprocessingError("E01 authority changed during E20 evaluation")
    destination = Path(output_root) if output_root is not None else root / str(config["outputs"]["root"])
    manifest = {
        "status": "evaluation_complete", "experiment_id": "E20", "version": "v3",
        "config_sha256": _sha256(config_file),
        "authority_before": {key: before[key] for key in ("manifest_path", "manifest_sha256", "record_count", "fingerprint")},
        "authority_after": {key: after[key] for key in ("manifest_path", "manifest_sha256", "record_count", "fingerprint")},
        "execution_contract": {
            "replayed_models": ["spva_ag_v1"], "formal_splits": list(FORMAL_SPLITS),
            "states": list(POSTPROCESSING_STATES), "metric_source": "E14_core_formulas",
            "prediction_cache_written": False, "targets_used_for_selection": False,
            "comparators_unavailable": ["plain_mlp", "random_forest", "xgboost"],
            "c0_common_states": "not_applicable",
        },
        "reference_reconciliation": {
            "rows": len(reconciliation),
            "max_absolute_difference": float(reconciliation["absolute_difference"].max()),
            "status": "pass",
        },
    }
    return write_e20_package(
        output_root=destination, tables=tables, manifest=manifest,
        report=_decision_report(tables, reconciliation),
    )


__all__ = [
    "CORRECTION_COLUMNS",
    "DEFAULT_LOG_CLIP",
    "E20PostprocessingError",
    "FAIRNESS_COLUMNS",
    "FORMAL_SPLITS",
    "FROZEN_PRODUCT_ORDER",
    "LOG_BASE",
    "METRIC_COLUMNS",
    "OUTPUT_FILENAMES",
    "POSTPROCESSING_STATES",
    "RECONCILIATION_COLUMNS",
    "SHAPE_COLUMNS",
    "STATE_STATUSES",
    "TABLE_SCHEMAS",
    "aggregate_metric_rows",
    "apply_postprocessing_state",
    "clip_log_spectrum",
    "comparator_state_status",
    "correction_magnitude",
    "fairness_rows",
    "inverse_log_ag",
    "load_typed_split_config",
    "monotonic_log_spectrum",
    "reconcile_frozen_product",
    "run_e20_evaluation",
    "shape_qa_row",
    "unavailable_rank_rows",
    "validate_e01_authority",
    "validate_output_tables",
    "validate_preregistration_config",
    "write_e20_package",
]
