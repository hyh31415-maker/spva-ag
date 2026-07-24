from __future__ import annotations

import importlib
import json
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spva_ag.training.dataset import load_model_view
from spva_ag.training.non_neural_smoke import _predictor_eligibility
from spva_ag.training.runner import (
    _band_metrics_for_split,
    _depth_metrics_for_split,
    _profile_metrics_for_split,
    _slope_metrics_for_split,
    _split_positions,
    _window_slope,
)
from spva_ag.training.transforms import (
    TrainFoldStandardizer,
    inverse_log_predictions,
    make_log_targets,
    masked_regression_metrics,
)


@dataclass(frozen=True)
class NonNeuralBaselineConfig:
    model_view_dir: str | Path
    output_dir: str | Path = "outputs/reports/non_neural_baseline"
    splits_table: str | Path | None = None
    split_column: str = "random"
    train_label: str = "train"
    validation_label: str = "validation"
    test_label: str = "test"
    validation_fraction: float = 0.15
    estimator: str = "random_forest"
    n_estimators: int = 100
    max_depth: int | None = 18
    min_samples_leaf: int = 3
    max_features: float | str | None = 0.5
    bootstrap: bool = True
    max_samples: float | None = 0.75
    learning_rate: float = 0.05
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    tree_method: str = "hist"
    n_jobs: int = 1
    min_train_targets: int = 10
    seed: int = 42


@dataclass(frozen=True)
class NonNeuralBaselineResult:
    metrics_path: Path
    band_metrics_path: Path
    slope_metrics_path: Path
    depth_metrics_path: Path
    profile_metrics_path: Path
    training_status_path: Path
    feature_importance_path: Path
    manifest_path: Path
    report_path: Path


def _train_mean_spectrum(values: np.ndarray, mask: np.ndarray, train_positions: np.ndarray) -> np.ndarray:
    train_values = np.where(mask[train_positions], values[train_positions], np.nan)
    mean = np.nanmean(train_values, axis=0)
    return np.where(np.isfinite(mean), mean, 0.0)


def _train_slope_means(
    values: np.ndarray,
    mask: np.ndarray,
    wavelengths: np.ndarray,
    train_positions: np.ndarray,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for label, start_nm, end_nm in [("S275-295", 275, 295), ("S380-443", 380, 443)]:
        slope = _window_slope(
            values[train_positions],
            mask[train_positions],
            wavelengths,
            start_nm,
            end_nm,
        )
        out[label] = float(np.nanmean(slope)) if np.isfinite(slope).any() else float("nan")
    return out


def _feature_matrix(view: Any, train_positions: np.ndarray) -> tuple[np.ndarray, list[str]]:
    dynamic_standardizer = TrainFoldStandardizer.fit(view.dynamic, train_positions)
    static_standardizer = TrainFoldStandardizer.fit(view.static, train_positions)
    x_dynamic = dynamic_standardizer.transform(view.dynamic)
    x_static = static_standardizer.transform(view.static)
    return (
        np.concatenate([x_dynamic, x_static], axis=1).astype(np.float32),
        [*view.dynamic_features, *view.static_features],
    )


def _build_estimator(config: NonNeuralBaselineConfig, wavelength_nm: int) -> Any:
    estimator = config.estimator.lower().strip()
    random_state = int(config.seed) + int(wavelength_nm)
    if estimator == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        params: dict[str, Any] = {
            "n_estimators": int(config.n_estimators),
            "max_depth": config.max_depth,
            "min_samples_leaf": int(config.min_samples_leaf),
            "max_features": config.max_features,
            "bootstrap": bool(config.bootstrap),
            "n_jobs": int(config.n_jobs),
            "random_state": random_state,
        }
        if bool(config.bootstrap) and config.max_samples is not None:
            params["max_samples"] = float(config.max_samples)
        return RandomForestRegressor(**params)
    if estimator == "xgboost":
        try:
            xgboost = importlib.import_module("xgboost")
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(f"missing_optional_dependency:xgboost:{exc}") from exc
        return xgboost.XGBRegressor(
            n_estimators=int(config.n_estimators),
            max_depth=int(config.max_depth or 6),
            learning_rate=float(config.learning_rate),
            subsample=float(config.subsample),
            colsample_bytree=float(config.colsample_bytree),
            random_state=random_state,
            n_jobs=int(config.n_jobs),
            objective="reg:squarederror",
            tree_method=str(config.tree_method),
        )
    raise ValueError(f"Unsupported non-neural baseline estimator: {config.estimator}")


def _empty_feature_importance_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "split_column",
            "estimator",
            "wavelength_nm",
            "feature",
            "importance",
        ]
    )


def _write_report(
    config: NonNeuralBaselineConfig,
    metrics: pd.DataFrame,
    status: pd.DataFrame,
    result: NonNeuralBaselineResult,
    elapsed_seconds: float,
    peak_memory_mb: float,
) -> None:
    status_counts = status["status"].value_counts().to_dict() if not status.empty else {}
    lines = [
        "# Non-Neural Full Baseline Report",
        "",
        "- baseline_id: rf_or_xgboost_baseline",
        f"- estimator: {config.estimator}",
        f"- split_column: {config.split_column}",
        "- training_scope: full target window, per-wavelength observed-only fits",
        "- predictor_use: clean 49 primary predictors",
        "- model_artifacts: none",
        f"- elapsed_seconds: {elapsed_seconds:.3f}",
        f"- peak_memory_mb: {peak_memory_mb:.3f}",
        f"- split_metrics: {result.metrics_path}",
        f"- band_metrics: {result.band_metrics_path}",
        f"- slope_metrics: {result.slope_metrics_path}",
        f"- depth_metrics: {result.depth_metrics_path}",
        f"- profile_metrics: {result.profile_metrics_path}",
        f"- training_status: {result.training_status_path}",
        f"- feature_importance: {result.feature_importance_path}",
        "",
        "## Training Status Counts",
        "```json",
        json.dumps(status_counts, indent=2, sort_keys=True),
        "```",
        "",
        "## Split Metrics",
        "```csv",
        metrics.to_csv(index=False).strip(),
        "```",
        "",
    ]
    result.report_path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_non_neural_baseline(config: NonNeuralBaselineConfig) -> NonNeuralBaselineResult:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = NonNeuralBaselineResult(
        metrics_path=output_dir / "split_metrics.csv",
        band_metrics_path=output_dir / "band_metrics.csv",
        slope_metrics_path=output_dir / "slope_metrics.csv",
        depth_metrics_path=output_dir / "depth_bin_metrics.csv",
        profile_metrics_path=output_dir / "profile_metrics.csv",
        training_status_path=output_dir / "training_status.csv",
        feature_importance_path=output_dir / "feature_importance.csv",
        manifest_path=output_dir / "non_neural_baseline_manifest.json",
        report_path=output_dir / "non_neural_baseline_report.md",
    )

    view = load_model_view(config.model_view_dir)
    feature_names = [*view.dynamic_features, *view.static_features]
    eligibility = _predictor_eligibility(feature_names)
    if eligibility["status"] != "passed":
        raise ValueError(
            "Forbidden predictor-like feature names were found: "
            f"{eligibility['forbidden_features']}"
        )

    splits = _split_positions(view.samples["sample_id"], config)  # type: ignore[arg-type]
    train_positions = splits["train"]
    x_all, feature_names = _feature_matrix(view, train_positions)
    y_log, mask = make_log_targets(view.values, view.observed_mask)
    prediction_log = np.full_like(y_log, np.nan, dtype=np.float32)

    status_rows: list[dict[str, Any]] = []
    importance_rows: list[dict[str, Any]] = []
    tracemalloc.start()
    started = time.perf_counter()
    for wavelength_idx, wavelength in enumerate(view.wavelengths):
        train_valid = (
            mask[train_positions, wavelength_idx]
            & np.isfinite(y_log[train_positions, wavelength_idx])
        )
        n_train = int(train_valid.sum())
        if n_train < int(config.min_train_targets):
            status_rows.append(
                {
                    "split_column": config.split_column,
                    "estimator": config.estimator,
                    "wavelength_nm": int(wavelength),
                    "status": "skipped_too_few_targets",
                    "n_train": n_train,
                    "elapsed_seconds": 0.0,
                }
            )
            continue
        model_started = time.perf_counter()
        model = _build_estimator(config, int(wavelength))
        model.fit(
            x_all[train_positions][train_valid],
            y_log[train_positions, wavelength_idx][train_valid],
        )
        for positions in splits.values():
            if positions.size:
                prediction_log[positions, wavelength_idx] = model.predict(x_all[positions]).astype(
                    np.float32
                )
        model_elapsed = time.perf_counter() - model_started
        status_rows.append(
            {
                "split_column": config.split_column,
                "estimator": config.estimator,
                "wavelength_nm": int(wavelength),
                "status": "trained",
                "n_train": n_train,
                "elapsed_seconds": round(float(model_elapsed), 6),
            }
        )
        importances = getattr(model, "feature_importances_", None)
        if importances is not None:
            for feature, importance in zip(feature_names, np.asarray(importances, dtype=float)):
                importance_rows.append(
                    {
                        "split_column": config.split_column,
                        "estimator": config.estimator,
                        "wavelength_nm": int(wavelength),
                        "feature": feature,
                        "importance": float(importance),
                    }
                )
    elapsed = time.perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_memory_mb = float(peak) / (1024.0 * 1024.0)

    pred = inverse_log_predictions(prediction_log)
    train_mean = _train_mean_spectrum(view.values, mask, train_positions)
    train_slope_means = _train_slope_means(view.values, mask, view.wavelengths, train_positions)
    depths = pd.to_numeric(view.samples.get("depth_m"), errors="coerce").to_numpy(dtype=float)
    metric_rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []
    slope_rows: list[dict[str, Any]] = []
    depth_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    for split_name, positions in splits.items():
        positions = np.asarray(positions, dtype=int)
        if positions.size == 0:
            continue
        true = view.values[positions]
        split_pred = pred[positions]
        split_mask = mask[positions]
        metrics = masked_regression_metrics(true, split_pred, split_mask, baseline=train_mean)
        metric_rows.append({"split": split_name, "n_samples": int(len(positions)), **metrics})
        band_rows.extend(
            _band_metrics_for_split(
                split_name,
                true,
                split_pred,
                split_mask,
                view.wavelengths,
                train_mean,
            )
        )
        slope_rows.extend(
            _slope_metrics_for_split(
                split_name,
                true,
                split_pred,
                split_mask,
                view.wavelengths,
                train_slope_means,
            )
        )
        depth_rows.extend(
            _depth_metrics_for_split(
                split_name,
                true,
                split_pred,
                split_mask,
                depths[positions],
                train_mean,
            )
        )
        profile_rows.extend(
            _profile_metrics_for_split(
                split_name,
                view.samples.iloc[positions].reset_index(drop=True),
                true,
                split_pred,
                split_mask,
                train_mean,
            )
        )

    metrics = pd.DataFrame(metric_rows)
    band_metrics = pd.DataFrame(band_rows)
    slope_metrics = pd.DataFrame(slope_rows)
    depth_metrics = pd.DataFrame(depth_rows)
    profile_metrics = pd.DataFrame(profile_rows)
    status = pd.DataFrame(status_rows)
    importance = (
        pd.DataFrame(importance_rows)
        if importance_rows
        else _empty_feature_importance_frame()
    )
    metrics.to_csv(result.metrics_path, index=False)
    band_metrics.to_csv(result.band_metrics_path, index=False)
    slope_metrics.to_csv(result.slope_metrics_path, index=False)
    depth_metrics.to_csv(result.depth_metrics_path, index=False)
    profile_metrics.to_csv(result.profile_metrics_path, index=False)
    status.to_csv(result.training_status_path, index=False)
    importance.to_csv(result.feature_importance_path, index=False)
    result.manifest_path.write_text(
        json.dumps(
            {
                "baseline_id": "rf_or_xgboost_baseline",
                "estimator": config.estimator,
                "split_column": config.split_column,
                "config": asdict(config),
                "predictor_eligibility": eligibility,
                "model_artifacts": "none",
                "target_wavelengths": [int(value) for value in view.wavelengths],
                "training_status_counts": status["status"].value_counts().to_dict()
                if not status.empty
                else {},
                "elapsed_seconds": round(float(elapsed), 6),
                "peak_memory_mb": round(float(peak_memory_mb), 6),
                "outputs": {key: str(value) for key, value in asdict(result).items()},
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_report(config, metrics, status, result, elapsed, peak_memory_mb)
    return result


__all__ = [
    "NonNeuralBaselineConfig",
    "NonNeuralBaselineResult",
    "evaluate_non_neural_baseline",
]
