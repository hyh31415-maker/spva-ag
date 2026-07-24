"""E11 aggregate metric assembly, reference parity, and deltas.

The functions here consume already-verified checkpoints and immutable model
views. They do not read or write final report artifacts.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import yaml

from spva_ag.evaluation.e11_artifacts import (
    E11AuditError,
    E11BaselineCheckpoint,
    E11_MODEL_REGISTRY,
    EVALUATION_SPLITS,
    REFERENCE_MODEL_ID,
    replay_e11_checkpoint_log,
    resolve_record_path,
    validate_checkpoint_view,
    validated_positions,
)
from spva_ag.evaluation.metric_audit import (
    independent_masked_metrics,
    independent_slope_metrics,
    window_slopes,
)
from spva_ag.evaluation.support_audit import (
    DEPTH_SCHEMES,
    KEYBAND_WAVELENGTHS,
    SLOPE_WINDOWS,
)
from spva_ag.experiments.e11_contract import (
    B3_CANDIDATE_RANKS,
    E11_BASELINE_ORDER,
    E11_FORMAL_SPLIT_ORDER,
    E11_N_DYNAMIC,
    E11_N_STATIC,
)
from spva_ag.training.dataset import SPVAAgModelView
from spva_ag.training.runner import _split_positions
from spva_ag.training.transforms import inverse_log_predictions


METRIC_NAMES: tuple[str, ...] = (
    "rmse",
    "mae",
    "bias",
    "r2",
    "skill_vs_train_mean",
)
REFERENCE_TABLE_NAMES: tuple[str, ...] = (
    "split_level_metrics",
    "keyband_metrics",
    "wavelength_metrics",
    "slope_metrics",
    "depth_bin_metrics",
)
DELTA_TABLE_KEYS: dict[str, tuple[str, ...]] = {
    "split_metrics": (),
    "keyband_metrics": ("band_nm",),
    "wavelength_metrics": ("wavelength_nm",),
    "slope_metrics": ("slope_name",),
    "depth_metrics": ("depth_scheme", "depth_bin"),
}
METRIC_TABLE_KEYS: dict[str, tuple[str, ...]] = {
    **DELTA_TABLE_KEYS,
    "shape_qa": (),
}


def _numeric_column(samples: pd.DataFrame, column: str) -> np.ndarray:
    if column not in samples:
        return np.full(len(samples), np.nan, dtype=float)
    return pd.to_numeric(samples[column], errors="coerce").to_numpy(dtype=float)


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


def _target_variance(values: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(values)
    return float(np.var(np.asarray(values, dtype=float)[valid])) if bool(valid.any()) else float("nan")


def _support_status(n_samples: int, metrics: Mapping[str, object]) -> str:
    n_observed = int(metrics.get("n_observed_cells", 0))
    if n_samples == 0:
        return "empty"
    if n_observed == 0:
        return "unavailable"
    if n_observed < 2:
        return "low_support"
    if metrics.get("r2_status") == "low_variance_unavailable":
        return "low_variance"
    return "ok"


def _depth_labels(depth: np.ndarray, scheme_name: str) -> tuple[np.ndarray, tuple[str, ...]]:
    levels = tuple(label for label, *_ in DEPTH_SCHEMES[scheme_name]) + ("unknown",)
    labels = np.full(depth.shape, "unknown", dtype=object)
    valid = np.isfinite(depth) & (depth >= 0.0)
    for name, lower, upper in DEPTH_SCHEMES[scheme_name]:
        labels[valid & (depth > lower) & (depth <= upper)] = name
    return labels, levels


def _metric_row(
    *,
    evaluation_split: str,
    n_samples: int,
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    baseline: np.ndarray | float,
) -> dict[str, object]:
    metrics = independent_masked_metrics(true, prediction, mask, baseline=baseline)
    return {
        "evaluation_split": evaluation_split,
        "evidence_role": "formal_test" if evaluation_split == "test" else "qa_only",
        "n_samples": int(n_samples),
        "support_status": _support_status(int(n_samples), metrics),
        **metrics,
    }


def evaluate_e11_checkpoint(
    checkpoint: E11BaselineCheckpoint,
    view: SPVAAgModelView,
    split_positions: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Evaluate one E11 baseline checkpoint without writing predictions."""

    validate_checkpoint_view(checkpoint, view)
    if tuple(split_positions) != EVALUATION_SPLITS:
        raise E11AuditError("E11 evaluation requires exact train, validation, and test split keys")
    validated = {
        name: validated_positions(split_positions[name], n_samples=len(view.samples), label=f"{name} positions")
        for name in EVALUATION_SPLITS
    }
    occupied = np.asarray([], dtype=np.int64)
    for name in EVALUATION_SPLITS:
        if np.intersect1d(occupied, validated[name]).size:
            raise E11AuditError("E11 evaluation split positions must not overlap")
        occupied = np.concatenate([occupied, validated[name]])
    if validated["train"].size == 0:
        raise E11AuditError("E11 train-fold skill baseline requires nonempty train positions")

    wavelengths = np.asarray(view.wavelengths, dtype=int)
    missing_keybands = [band for band in KEYBAND_WAVELENGTHS if band not in wavelengths]
    if missing_keybands:
        raise E11AuditError(f"E11 model view is missing key bands: {missing_keybands}")
    train_mean = _train_mean_spectrum(view, validated["train"])
    train_slope_means = _train_slope_means(view, validated["train"])
    depth = _numeric_column(view.samples.reset_index(drop=True), "depth_m")

    split_rows: list[dict[str, object]] = []
    keyband_rows: list[dict[str, object]] = []
    wavelength_rows: list[dict[str, object]] = []
    slope_rows: list[dict[str, object]] = []
    depth_rows: list[dict[str, object]] = []
    shape_rows: list[dict[str, object]] = []

    for split_name in EVALUATION_SPLITS:
        positions = validated[split_name]
        prediction_log, parameters = replay_e11_checkpoint_log(checkpoint, view, positions)
        prediction = inverse_log_predictions(prediction_log)
        expected_shape = (len(positions), len(wavelengths))
        if prediction.shape != expected_shape:
            raise E11AuditError(
                f"E11 predictor returned shape {prediction.shape}, expected {expected_shape}"
            )
        true = np.asarray(view.values[positions], dtype=np.float32)
        mask = np.asarray(view.observed_mask[positions], dtype=bool)
        split_metric = _metric_row(
            evaluation_split=split_name,
            n_samples=len(positions),
            true=true,
            prediction=prediction,
            mask=mask,
            baseline=train_mean,
        )
        split_rows.append(split_metric)

        for index, wavelength in enumerate(wavelengths):
            row = _metric_row(
                evaluation_split=split_name,
                n_samples=len(positions),
                true=true[:, index : index + 1],
                prediction=prediction[:, index : index + 1],
                mask=mask[:, index : index + 1],
                baseline=train_mean[index : index + 1],
            )
            row["wavelength_nm"] = int(wavelength)
            wavelength_rows.append(row)
            if int(wavelength) in KEYBAND_WAVELENGTHS:
                keyband_rows.append({"band_nm": int(wavelength), **row})

        for slope_name, start_nm, end_nm in SLOPE_WINDOWS:
            metrics = independent_slope_metrics(
                true,
                prediction,
                mask,
                wavelengths,
                start_nm,
                end_nm,
                baseline=np.asarray([train_slope_means[slope_name]], dtype=float),
                min_observed=6,
            )
            slope_rows.append(
                {
                    "evaluation_split": split_name,
                    "evidence_role": "formal_test" if split_name == "test" else "qa_only",
                    "slope_name": slope_name,
                    "start_nm": start_nm,
                    "end_nm": end_nm,
                    "n_samples": int(len(positions)),
                    "support_status": _support_status(int(len(positions)), metrics),
                    **metrics,
                }
            )

        for scheme_name in ("v1_reporting", "mechanism_e12"):
            labels, levels = _depth_labels(depth[positions], scheme_name)
            for level in levels:
                selected = labels == level
                metrics = independent_masked_metrics(
                    true[selected],
                    prediction[selected],
                    mask[selected],
                    baseline=train_mean,
                )
                depth_rows.append(
                    {
                        "evaluation_split": split_name,
                        "evidence_role": "formal_test" if split_name == "test" else "qa_only",
                        "depth_scheme": scheme_name,
                        "depth_bin": level,
                        "n_samples": int(selected.sum()),
                        "n_observed_cells": int(metrics["n_observed_cells"]),
                        "target_variance": _target_variance(true[selected], mask[selected]),
                        "support_status": _support_status(int(selected.sum()), metrics),
                        **{key: value for key, value in metrics.items() if key != "n_observed_cells"},
                    }
                )

        adjacent = np.diff(prediction_log, axis=1) if prediction_log.size else np.empty((0, 0), dtype=float)
        b2_floor_fraction = np.nan
        if checkpoint.baseline_id == "two_slope_piecewise_exponential" and parameters.size:
            b2_floor_fraction = float(np.mean(parameters[:, 1:3] < 0.0))
        shape_rows.append(
            {
                **split_metric,
                "nonmonotonic_adjacent_fraction": float(np.mean(adjacent > 1.0e-12)) if adjacent.size else np.nan,
                "clip_low_fraction": float(np.mean(prediction_log <= -20.0 + 1.0e-12)) if prediction_log.size else np.nan,
                "clip_high_fraction": float(np.mean(prediction_log >= 3.0 - 1.0e-12)) if prediction_log.size else np.nan,
                "b2_negative_slope_floor_fraction": b2_floor_fraction,
            }
        )

    return {
        "split_metrics": pd.DataFrame(split_rows),
        "keyband_metrics": pd.DataFrame(keyband_rows),
        "wavelength_metrics": pd.DataFrame(wavelength_rows),
        "slope_metrics": pd.DataFrame(slope_rows),
        "depth_metrics": pd.DataFrame(depth_rows),
        "shape_qa": pd.DataFrame(shape_rows),
    }


def annotate_table(frame: pd.DataFrame, *, formal_split: str, model_id: str) -> pd.DataFrame:
    model = E11_MODEL_REGISTRY[model_id]
    out = frame.copy()
    out.insert(0, "model_id", model_id)
    out.insert(1, "canonical_baseline", model_id)
    out.insert(2, "aliases", ";".join(model.aliases))
    out.insert(3, "retrained", model.retrained)
    out.insert(4, "product_eligible", model.product_eligible)
    out.insert(5, "model_evidence_role", model.evidence_role)
    out.insert(6, "macro_weight", model.macro_weight)
    out.insert(7, "formal_split", formal_split)
    return out


def split_config_from_reference(
    *,
    reference_config_path: Path,
    splits_table: Path,
) -> SimpleNamespace:
    try:
        payload = yaml.safe_load(reference_config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise E11AuditError("E00-v2 split config is unreadable") from exc
    split = payload.get("split")
    training = payload.get("training", {})
    if not isinstance(split, Mapping):
        raise E11AuditError("E00-v2 split config is missing split section")
    if not isinstance(training, Mapping):
        training = {}
    return SimpleNamespace(
        splits_table=str(splits_table),
        split_column=str(split.get("column")),
        train_label=str(split.get("train_label", "train")),
        validation_label=str(split.get("validation_label", "validation")),
        test_label=str(split.get("test_label", "test")),
        validation_policy=str(split.get("validation_policy", training.get("validation_policy", "use_split_labels"))),
        validation_fraction=float(split.get("validation_fraction", training.get("validation_fraction", 0.15))),
        validation_seed=int(split.get("validation_seed", training.get("validation_seed", 0))),
        seed=int(training.get("seed", 0)),
    )


def split_positions_from_reference(
    *,
    view: SPVAAgModelView,
    split_config_paths: Mapping[str, object],
    project_root: Path,
    splits_table: Path,
) -> dict[str, dict[str, np.ndarray]]:
    return {
        split: _split_positions(
            view.samples["sample_id"],
            split_config_from_reference(
                reference_config_path=project_root / str(split_config_paths[split]),
                splits_table=splits_table,
            ),
        )
        for split in E11_FORMAL_SPLIT_ORDER
    }


def recompute_slope_support(
    view: SPVAAgModelView,
    split_positions: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[tuple[str, str, str], int]:
    support: dict[tuple[str, str, str], int] = {}
    for formal_split in E11_FORMAL_SPLIT_ORDER:
        if formal_split not in split_positions:
            raise E11AuditError(f"Missing split positions for {formal_split}")
        for evaluation_split in EVALUATION_SPLITS:
            positions = validated_positions(
                split_positions[formal_split][evaluation_split],
                n_samples=len(view.samples),
                label=f"{formal_split}/{evaluation_split} positions",
            )
            values = view.values[positions]
            mask = view.observed_mask[positions]
            for slope_name, start_nm, end_nm in SLOPE_WINDOWS:
                slopes = window_slopes(
                    values,
                    mask,
                    view.wavelengths,
                    start_nm,
                    end_nm,
                    min_observed=6,
                )
                support[(formal_split, evaluation_split, slope_name)] = int(np.isfinite(slopes).sum())
    return support


def _split_parts(split_name: object) -> tuple[str, str]:
    text = str(split_name)
    if "/" not in text:
        raise E11AuditError(f"E11 reference split_name is not split/evaluation: {text}")
    split, evaluation = text.split("/", 1)
    if split not in E11_FORMAL_SPLIT_ORDER or evaluation not in EVALUATION_SPLITS:
        raise E11AuditError(f"E11 reference split_name is not canonical: {text}")
    return split, evaluation


def _reference_base(row: pd.Series, *, n_observed_cells: int | None = None) -> dict[str, object]:
    formal_split, evaluation_split = _split_parts(row["split_name"])
    observed = int(n_observed_cells if n_observed_cells is not None else row.get("n_observed_cells", 0))
    metrics = {
        "n_observed_cells": observed,
        "rmse": row.get("rmse", np.nan),
        "mae": row.get("mae", np.nan),
        "bias": row.get("bias", np.nan),
        "r2": row.get("r2", np.nan),
        "r2_status": row.get("r2_status", "unavailable"),
        "skill_vs_train_mean": row.get("skill_vs_train_mean", np.nan),
        "skill_status": row.get("skill_status", "unavailable"),
    }
    return {
        "model_id": REFERENCE_MODEL_ID,
        "canonical_baseline": REFERENCE_MODEL_ID,
        "aliases": ";".join(E11_MODEL_REGISTRY[REFERENCE_MODEL_ID].aliases),
        "retrained": False,
        "product_eligible": True,
        "model_evidence_role": "frozen_reference",
        "macro_weight": 1,
        "formal_split": formal_split,
        "evaluation_split": evaluation_split,
        "evidence_role": "formal_test" if evaluation_split == "test" else "qa_only",
        "n_samples": int(row.get("n_samples", 0)),
        "support_status": _support_status(int(row.get("n_samples", 0)), metrics),
        **metrics,
    }


def reference_tables_to_e11(
    reference_tables: Mapping[str, pd.DataFrame],
    *,
    slope_support: Mapping[tuple[str, str, str], int],
) -> dict[str, pd.DataFrame]:
    slope_rows: list[dict[str, object]] = []
    for _, row in reference_tables["slope_metrics"].iterrows():
        formal_split, evaluation_split = _split_parts(row["split_name"])
        slope_name = str(row["slope_name"])
        key = (formal_split, evaluation_split, slope_name)
        if key not in slope_support:
            raise E11AuditError(f"Missing recomputed E11 slope support for {key}")
        support = int(slope_support[key])
        if "n_observed_cells" in row and not pd.isna(row["n_observed_cells"]):
            if int(row["n_observed_cells"]) != support:
                raise E11AuditError(f"E01 slope support mismatch for {key}")
        slope_rows.append(
            {
                **_reference_base(row, n_observed_cells=support),
                "slope_name": slope_name,
                "start_nm": int(row.get("start_nm", 275 if slope_name == "S275-295" else 380)),
                "end_nm": int(row.get("end_nm", 295 if slope_name == "S275-295" else 443)),
            }
        )

    return {
        "split_metrics": pd.DataFrame(
            [_reference_base(row) for _, row in reference_tables["split_level_metrics"].iterrows()]
        ),
        "keyband_metrics": pd.DataFrame(
            [
                {**_reference_base(row), "band_nm": int(row["band_nm"])}
                for _, row in reference_tables["keyband_metrics"].iterrows()
            ]
        ),
        "wavelength_metrics": pd.DataFrame(
            [
                {**_reference_base(row), "wavelength_nm": int(row["wavelength_nm"])}
                for _, row in reference_tables["wavelength_metrics"].iterrows()
            ]
        ),
        "slope_metrics": pd.DataFrame(slope_rows),
        "depth_metrics": pd.DataFrame(
            [
                {
                    **_reference_base(row),
                    "depth_scheme": str(row.get("depth_scheme", "v1_reporting")),
                    "depth_bin": str(row.get("depth_bin", row.get("depth_bin_m", "unknown"))),
                    "target_variance": row.get("target_variance", np.nan),
                }
                for _, row in reference_tables["depth_bin_metrics"].iterrows()
            ]
        ),
    }


def shape_reference_rows(split_reference: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                **row.to_dict(),
                "nonmonotonic_adjacent_fraction": np.nan,
                "clip_low_fraction": np.nan,
                "clip_high_fraction": np.nan,
                "b2_negative_slope_floor_fraction": np.nan,
            }
            for _, row in split_reference.iterrows()
        ]
    )


def reference_complexity_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model_id": REFERENCE_MODEL_ID,
                "canonical_baseline": REFERENCE_MODEL_ID,
                "formal_split": split,
                "model_parameter_count": np.nan,
                "model_bytes": np.nan,
                "serving_predictor_count": E11_N_DYNAMIC + E11_N_STATIC,
                "reconstruction_degrees_of_freedom": 226,
                "training_wall_time_seconds": np.nan,
            }
            for split in E11_FORMAL_SPLIT_ORDER
        ]
    )


def reference_selection_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model_id": REFERENCE_MODEL_ID,
                "canonical_baseline": REFERENCE_MODEL_ID,
                "formal_split": split,
                "selection_status": "not_applicable",
                "selected_rank": np.nan,
                "rank_3_validation_rmse": np.nan,
                "rank_6_validation_rmse": np.nan,
                "rank_12_validation_rmse": np.nan,
            }
            for split in E11_FORMAL_SPLIT_ORDER
        ]
    )


def complexity_row(
    checkpoint: E11BaselineCheckpoint,
    *,
    formal_split: str,
    training_wall_time_seconds: float,
) -> dict[str, object]:
    if training_wall_time_seconds <= 0.0 or not np.isfinite(training_wall_time_seconds):
        raise E11AuditError("E11 training wall time must be positive")
    dof = 1 if checkpoint.baseline_id == "scaled_train_fold_shape" else 3
    if checkpoint.baseline_id == "missing_aware_pca_basis":
        dof = int(checkpoint.selected_rank or 0)
    return {
        "model_id": checkpoint.baseline_id,
        "canonical_baseline": checkpoint.baseline_id,
        "formal_split": formal_split,
        "model_parameter_count": int(sum(parameter.numel() for parameter in checkpoint.model.parameters())),
        "model_bytes": int(checkpoint.model_bytes),
        "serving_predictor_count": len(checkpoint.dynamic_features) + len(checkpoint.static_features),
        "reconstruction_degrees_of_freedom": dof,
        "training_wall_time_seconds": float(training_wall_time_seconds),
    }


def selection_row(checkpoint: E11BaselineCheckpoint, *, formal_split: str) -> dict[str, object]:
    row = {
        "model_id": checkpoint.baseline_id,
        "canonical_baseline": checkpoint.baseline_id,
        "formal_split": formal_split,
        "selection_status": "not_applicable",
        "selected_rank": np.nan,
        "rank_3_validation_rmse": np.nan,
        "rank_6_validation_rmse": np.nan,
        "rank_12_validation_rmse": np.nan,
    }
    if checkpoint.baseline_id != "missing_aware_pca_basis":
        return row
    rank_selection = checkpoint.rank_selection or {}
    row["selection_status"] = str(rank_selection.get("status", "selected_on_validation_only"))
    row["selected_rank"] = int(checkpoint.selected_rank or rank_selection.get("selected_rank", 0))
    for candidate in rank_selection.get("candidates", []):
        if isinstance(candidate, Mapping):
            rank = int(candidate.get("rank", -1))
            if rank in B3_CANDIDATE_RANKS:
                row[f"rank_{rank}_validation_rmse"] = candidate.get("validation_rmse", np.nan)
    return row


def _nan_metric_row(
    *,
    model_id: str,
    formal_split: str,
    evaluation_split: str,
    key_values: Mapping[str, object],
) -> dict[str, object]:
    model = E11_MODEL_REGISTRY[model_id]
    metrics = {
        "n_observed_cells": 0,
        "rmse": np.nan,
        "mae": np.nan,
        "bias": np.nan,
        "r2": np.nan,
        "r2_status": "unavailable",
        "skill_vs_train_mean": np.nan,
        "skill_status": "unavailable",
    }
    return {
        "model_id": model_id,
        "canonical_baseline": model_id,
        "aliases": ";".join(model.aliases),
        "retrained": model.retrained,
        "product_eligible": model.product_eligible,
        "model_evidence_role": model.evidence_role,
        "macro_weight": model.macro_weight,
        "formal_split": formal_split,
        "evaluation_split": evaluation_split,
        "evidence_role": "formal_test" if evaluation_split == "test" else "qa_only",
        "n_samples": 0,
        "support_status": "empty",
        **metrics,
        **dict(key_values),
    }


def add_reference_placeholders(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out = {name: frame.copy() for name, frame in tables.items()}
    for table_name, key_columns in DELTA_TABLE_KEYS.items():
        frame = out[table_name]
        expected_keys = {
            tuple(row)
            for row in frame.loc[
                frame["model_id"] != REFERENCE_MODEL_ID, list(key_columns)
            ].drop_duplicates().itertuples(index=False, name=None)
        } if key_columns else {()}
        existing_reference = frame.loc[frame["model_id"] == REFERENCE_MODEL_ID]
        existing_keys = {
            (
                row.formal_split,
                row.evaluation_split,
                *tuple(getattr(row, column) for column in key_columns),
            )
            for row in existing_reference.itertuples(index=False)
        }
        rows: list[dict[str, object]] = []
        for formal_split in E11_FORMAL_SPLIT_ORDER:
            for evaluation_split in EVALUATION_SPLITS:
                for key_tuple in sorted(expected_keys):
                    lookup = (formal_split, evaluation_split, *key_tuple)
                    if lookup in existing_keys:
                        continue
                    rows.append(
                        _nan_metric_row(
                            model_id=REFERENCE_MODEL_ID,
                            formal_split=formal_split,
                            evaluation_split=evaluation_split,
                            key_values=dict(zip(key_columns, key_tuple, strict=True)),
                        )
                    )
        if rows:
            out[table_name] = pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)
    return out


def load_reference_metric_tables(project_root: Path, e01_manifest: Path | str) -> dict[str, pd.DataFrame]:
    e01_path = Path(e01_manifest)
    if not e01_path.is_absolute():
        e01_path = project_root / e01_path
    try:
        e01 = __import__("json").loads(e01_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise E11AuditError("E01 manifest is unreadable") from exc
    records = e01.get("outputs") if isinstance(e01, Mapping) else {}
    tables: dict[str, pd.DataFrame] = {}
    for table_name in REFERENCE_TABLE_NAMES:
        record = records.get(table_name) if isinstance(records, Mapping) else None
        if not isinstance(record, Mapping):
            inputs = e01.get("inputs", {}) if isinstance(e01, Mapping) else {}
            reference_root = inputs.get("reference_metrics_root", {}) if isinstance(inputs, Mapping) else {}
            required = reference_root.get("required_files", {}) if isinstance(reference_root, Mapping) else {}
            record = required.get(table_name)
        if not isinstance(record, Mapping):
            raise E11AuditError(f"E01 manifest is missing {table_name}")
        tables[table_name] = pd.read_csv(resolve_record_path(project_root, record))
    return tables


def _reference_key(row: pd.Series, table_name: str) -> tuple[object, ...]:
    formal_split, evaluation_split = _split_parts(row["split_name"])
    if table_name == "split_level_metrics":
        return (formal_split, evaluation_split)
    if table_name == "keyband_metrics":
        return (formal_split, evaluation_split, int(row["band_nm"]))
    if table_name == "wavelength_metrics":
        return (formal_split, evaluation_split, int(row["wavelength_nm"]))
    if table_name == "slope_metrics":
        return (formal_split, evaluation_split, str(row["slope_name"]))
    if table_name == "depth_bin_metrics":
        return (
            formal_split,
            evaluation_split,
            str(row.get("depth_scheme", "v1_reporting")),
            str(row.get("depth_bin", row.get("depth_bin_m", "unknown"))),
        )
    raise E11AuditError(f"Unsupported E11 reference comparison table: {table_name}")


def _e11_key(row: pd.Series, table_name: str) -> tuple[object, ...]:
    if table_name == "split_level_metrics":
        return (str(row["formal_split"]), str(row["evaluation_split"]))
    if table_name == "keyband_metrics":
        return (str(row["formal_split"]), str(row["evaluation_split"]), int(row["band_nm"]))
    if table_name == "wavelength_metrics":
        return (str(row["formal_split"]), str(row["evaluation_split"]), int(row["wavelength_nm"]))
    if table_name == "slope_metrics":
        return (str(row["formal_split"]), str(row["evaluation_split"]), str(row["slope_name"]))
    if table_name == "depth_bin_metrics":
        return (
            str(row["formal_split"]),
            str(row["evaluation_split"]),
            str(row.get("depth_scheme", "v1_reporting")),
            str(row["depth_bin"]),
        )
    raise E11AuditError(f"Unsupported E11 reference comparison table: {table_name}")


def _table_index(frame: pd.DataFrame, table_name: str, *, side: str) -> dict[tuple[object, ...], pd.Series]:
    keys = frame.apply(lambda row: _reference_key(row, table_name) if side == "reference" else _e11_key(row, table_name), axis=1)
    if keys.duplicated(keep=False).any():
        duplicates = sorted({keys.iloc[index] for index in np.flatnonzero(keys.duplicated(keep=False).to_numpy())})
        raise E11AuditError(f"Duplicate {side} E11 reference keys in {table_name}: {duplicates[:3]}")
    return {keys.iloc[index]: row for index, (_, row) in enumerate(frame.iterrows())}


def _finite_difference(a: object, b: object) -> float:
    left = pd.to_numeric(pd.Series([a]), errors="coerce").iloc[0]
    right = pd.to_numeric(pd.Series([b]), errors="coerce").iloc[0]
    if pd.isna(left) and pd.isna(right):
        return 0.0
    if pd.isna(left) or pd.isna(right):
        raise E11AuditError("E11 reference numeric metric finite/nonfinite mismatch")
    return abs(float(left) - float(right))


def _checked_numeric_difference(
    reference_row: pd.Series,
    candidate: pd.Series,
    *,
    column: str,
    table_name: str,
    key: tuple[object, ...],
) -> float:
    difference = _finite_difference(reference_row[column], candidate[column])
    if difference > 1.0e-12:
        raise E11AuditError(
            f"E11 full-reference numeric mismatch for {table_name}.{column}: {key}"
        )
    return difference


def compare_reference_rows(
    reference_tables: Mapping[str, pd.DataFrame],
    e11_tables: Mapping[str, pd.DataFrame],
) -> tuple[int, float]:
    """Verify copied full-reference E11 rows reproduce E01 rows exactly."""

    mapping = {
        "split_level_metrics": ("split_metrics", ("n_samples", "n_observed_cells"), ()),
        "keyband_metrics": ("keyband_metrics", ("n_samples", "n_observed_cells"), ()),
        "wavelength_metrics": ("wavelength_metrics", ("n_samples", "n_observed_cells"), ()),
        "slope_metrics": ("slope_metrics", ("n_samples",), ("n_observed_cells",)),
        "depth_bin_metrics": ("depth_metrics", ("n_samples", "n_observed_cells"), ("target_variance",)),
    }
    max_abs = 0.0
    n_rows = 0
    for source_name, (target_name, exact_counts, extra_numeric) in mapping.items():
        source = reference_tables[source_name].copy()
        target = e11_tables[target_name].loc[e11_tables[target_name]["model_id"] == REFERENCE_MODEL_ID].copy()
        if source_name == "depth_bin_metrics":
            target = target.loc[target["depth_scheme"] == "v1_reporting"].copy()
        reference_index = _table_index(source, source_name, side="reference")
        target_index = _table_index(target, source_name, side="target")
        if set(reference_index) != set(target_index):
            missing = sorted(set(reference_index) - set(target_index))
            extra = sorted(set(target_index) - set(reference_index))
            raise E11AuditError(f"E11 full-reference key mismatch in {source_name}: missing={missing[:3]} extra={extra[:3]}")
        for key in sorted(reference_index):
            reference_row = reference_index[key]
            candidate = target_index[key]
            for column in exact_counts:
                if column in reference_row and not pd.isna(reference_row[column]):
                    if int(reference_row[column]) != int(candidate[column]):
                        raise E11AuditError(f"E11 full-reference count mismatch for {source_name}: {key}")
            for column in extra_numeric:
                if column not in reference_row:
                    if column == "n_observed_cells":
                        continue
                    raise E11AuditError(
                        f"E11 full-reference required numeric field missing for {source_name}.{column}: {key}"
                    )
                max_abs = max(
                    max_abs,
                    _checked_numeric_difference(
                        reference_row,
                        candidate,
                        column=column,
                        table_name=source_name,
                        key=key,
                    ),
                )
            for column in METRIC_NAMES:
                max_abs = max(
                    max_abs,
                    _checked_numeric_difference(
                        reference_row,
                        candidate,
                        column=column,
                        table_name=source_name,
                        key=key,
                    ),
                )
            for column in ("r2_status", "skill_status"):
                if str(reference_row[column]) != str(candidate[column]):
                    raise E11AuditError(f"E11 full-reference status mismatch for {source_name}: {key}")
            n_rows += 1
    return n_rows, float(max_abs)


def _metric_direction(metric_name: str) -> str:
    if metric_name in {"rmse", "mae"}:
        return "lower_is_better"
    if metric_name in {"r2", "skill_vs_train_mean"}:
        return "higher_is_better"
    if metric_name == "bias":
        return "closer_to_zero_is_better"
    raise ValueError(f"Unknown E11 metric direction: {metric_name}")


def _favorable_delta(metric_name: str, reference: float, comparator: float) -> float:
    if metric_name in {"rmse", "mae"}:
        return comparator - reference
    if metric_name in {"r2", "skill_vs_train_mean"}:
        return reference - comparator
    if metric_name == "bias":
        return abs(comparator) - abs(reference)
    raise ValueError(f"Unknown E11 metric direction: {metric_name}")


def _row_status(row: pd.Series, metric_name: str) -> str:
    if metric_name == "r2":
        return str(row.get("r2_status", "unavailable"))
    if metric_name == "skill_vs_train_mean":
        return str(row.get("skill_status", "unavailable"))
    value = pd.to_numeric(pd.Series([row.get(metric_name)]), errors="coerce").iloc[0]
    return "ok" if np.isfinite(value) else "unavailable"


def _key_text(row: pd.Series, key_columns: Sequence[str]) -> str:
    return ";".join(f"{column}={row[column]}" for column in key_columns) if key_columns else "overall"


def build_e11_deltas(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Build full-SPVA minus each E11 baseline favorable deltas on test rows."""

    detail_rows: list[dict[str, object]] = []
    for baseline_id in E11_BASELINE_ORDER:
        estimand_name = f"full_minus_{baseline_id}"
        reference_metadata = E11_MODEL_REGISTRY[REFERENCE_MODEL_ID]
        comparator_metadata = E11_MODEL_REGISTRY[baseline_id]
        for table_name, key_suffix in DELTA_TABLE_KEYS.items():
            frame = tables[table_name]
            required = {
                "model_id",
                "formal_split",
                "evaluation_split",
                "n_observed_cells",
                *key_suffix,
                *METRIC_NAMES,
            }
            missing = sorted(required - set(frame.columns))
            if missing:
                raise E11AuditError(f"{table_name} is missing delta columns: {missing}")
            test = frame.loc[frame["evaluation_split"] == "test"].copy()
            key_columns = ("formal_split", *key_suffix)
            reference = test.loc[test["model_id"] == REFERENCE_MODEL_ID]
            comparator = test.loc[test["model_id"] == baseline_id]
            for model_id, rows in ((REFERENCE_MODEL_ID, reference), (baseline_id, comparator)):
                if rows.duplicated(list(key_columns), keep=False).any():
                    raise E11AuditError(f"{table_name} contains duplicate formal test keys for {model_id}")
            merged = reference.merge(
                comparator,
                on=list(key_columns),
                how="outer",
                suffixes=("_reference", "_comparator"),
                indicator=True,
            )
            if not bool((merged["_merge"] == "both").all()):
                raise E11AuditError(f"{table_name} requires matched rows for E11 estimand {estimand_name}")
            if set(merged["formal_split"].astype(str)) != set(E11_FORMAL_SPLIT_ORDER):
                raise E11AuditError(f"{table_name} requires all six E11 formal splits")
            for _, merged_row in merged.iterrows():
                reference_row = pd.Series(
                    {
                        column.removesuffix("_reference"): value
                        for column, value in merged_row.items()
                        if column.endswith("_reference")
                    }
                )
                comparator_row = pd.Series(
                    {
                        column.removesuffix("_comparator"): value
                        for column, value in merged_row.items()
                        if column.endswith("_comparator")
                    }
                )
                key_source = pd.Series({column: merged_row[column] for column in key_columns})
                paired_support = min(int(reference_row["n_observed_cells"]), int(comparator_row["n_observed_cells"]))
                for metric_name in METRIC_NAMES:
                    reference_value = float(reference_row[metric_name])
                    comparator_value = float(comparator_row[metric_name])
                    valid = (
                        _row_status(reference_row, metric_name) == "ok"
                        and _row_status(comparator_row, metric_name) == "ok"
                        and np.isfinite(reference_value)
                        and np.isfinite(comparator_value)
                        and paired_support > 0
                    )
                    detail_rows.append(
                        {
                            "row_type": "formal_split",
                            "estimand": estimand_name,
                            "canonical_variant": REFERENCE_MODEL_ID,
                            "reference_variant": REFERENCE_MODEL_ID,
                            "reference_retrained": reference_metadata.retrained,
                            "reference_product_eligible": reference_metadata.product_eligible,
                            "reference_evidence_role": reference_metadata.evidence_role,
                            "comparator_variant": baseline_id,
                            "comparator_aliases": ";".join(comparator_metadata.aliases),
                            "comparator_retrained": comparator_metadata.retrained,
                            "comparator_product_eligible": comparator_metadata.product_eligible,
                            "comparator_evidence_role": comparator_metadata.evidence_role,
                            "table_name": table_name,
                            "metric_name": metric_name,
                            "key": _key_text(key_source, key_suffix),
                            "formal_split": str(merged_row["formal_split"]),
                            "evaluation_split": "test",
                            "favorable_direction": _metric_direction(metric_name),
                            "reference_value": reference_value,
                            "comparator_value": comparator_value,
                            "raw_delta_reference_minus_comparator": reference_value - comparator_value if valid else np.nan,
                            "favorable_delta": _favorable_delta(metric_name, reference_value, comparator_value) if valid else np.nan,
                            "paired_support": paired_support,
                            "delta_status": "ok" if valid else "unavailable",
                            "unweighted_favorable_delta": np.nan,
                            "support_weighted_favorable_delta": np.nan,
                            "unweighted_raw_delta": np.nan,
                            "support_weighted_raw_delta": np.nan,
                            "available_split_count": 1 if valid else 0,
                            "unavailable_split_count": 0 if valid else 1,
                        }
                    )
    detail = pd.DataFrame(detail_rows)
    if detail.empty:
        return detail
    summary_keys = [
        "estimand",
        "reference_variant",
        "reference_retrained",
        "reference_product_eligible",
        "reference_evidence_role",
        "comparator_variant",
        "comparator_aliases",
        "comparator_retrained",
        "comparator_product_eligible",
        "comparator_evidence_role",
        "table_name",
        "metric_name",
        "key",
        "favorable_direction",
    ]
    summary_rows: list[dict[str, object]] = []
    for keys, group in detail.groupby(summary_keys, sort=False, dropna=False):
        if set(group["formal_split"]) != set(E11_FORMAL_SPLIT_ORDER) or len(group) != len(E11_FORMAL_SPLIT_ORDER):
            raise E11AuditError("E11 macro summaries require all six formal test splits exactly once")
        valid_group = group.loc[group["delta_status"] == "ok"].copy()
        unpacked = dict(zip(summary_keys, keys, strict=True))
        available = int(len(valid_group))
        weights = valid_group["paired_support"].to_numpy(dtype=float)
        favorable = valid_group["favorable_delta"].to_numpy(dtype=float)
        raw = valid_group["raw_delta_reference_minus_comparator"].to_numpy(dtype=float)
        valid = available > 0 and bool(np.isfinite(favorable).all()) and bool(np.isfinite(raw).all()) and float(weights.sum()) > 0
        summary_rows.append(
            {
                "row_type": "six_split_summary",
                "canonical_variant": unpacked["reference_variant"],
                **unpacked,
                "formal_split": "all_six",
                "evaluation_split": "test",
                "reference_value": np.nan,
                "comparator_value": np.nan,
                "raw_delta_reference_minus_comparator": np.nan,
                "favorable_delta": np.nan,
                "paired_support": int(weights.sum()) if weights.size else 0,
                "delta_status": "ok" if valid else "unavailable_in_all_splits",
                "unweighted_favorable_delta": float(np.mean(favorable)) if valid else np.nan,
                "support_weighted_favorable_delta": float(np.average(favorable, weights=weights)) if valid else np.nan,
                "unweighted_raw_delta": float(np.mean(raw)) if valid else np.nan,
                "support_weighted_raw_delta": float(np.average(raw, weights=weights)) if valid else np.nan,
                "available_split_count": available,
                "unavailable_split_count": int(len(group) - available),
            }
        )
    return pd.concat([detail, pd.DataFrame(summary_rows)], ignore_index=True)


__all__ = [
    "DELTA_TABLE_KEYS",
    "METRIC_NAMES",
    "METRIC_TABLE_KEYS",
    "REFERENCE_TABLE_NAMES",
    "add_reference_placeholders",
    "annotate_table",
    "build_e11_deltas",
    "compare_reference_rows",
    "complexity_row",
    "evaluate_e11_checkpoint",
    "load_reference_metric_tables",
    "recompute_slope_support",
    "reference_complexity_rows",
    "reference_selection_rows",
    "reference_tables_to_e11",
    "selection_row",
    "shape_reference_rows",
    "split_positions_from_reference",
]
