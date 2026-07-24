from __future__ import annotations

import importlib
import json
import re
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spva_ag.training.dataset import load_model_view
from spva_ag.training.runner import _split_positions
from spva_ag.training.transforms import (
    TrainFoldStandardizer,
    inverse_log_predictions,
    make_log_targets,
    masked_regression_metrics,
)

KEYBAND_WAVELENGTHS: tuple[int, ...] = (275, 350, 380, 443)
FORBIDDEN_PREDICTOR_TOKENS: tuple[str, ...] = (
    "ag",
    "doc",
    "poc",
    "toc",
    "don",
    "dop",
    "dic",
    "tic",
    "alkalinity",
    "pco2",
    "fco2",
    "cdom",
    "gelbstoff",
    "absorption",
    "target",
)
FORBIDDEN_PREDICTOR_PHRASES: tuple[str, ...] = (
    "spectral_slope",
    "cdom_slope",
    "gelbstoff_slope",
    "absorption_slope",
    "measured_slope",
    "target_slope",
)


@dataclass(frozen=True)
class NonNeuralSmokeConfig:
    model_view_dir: str | Path
    output_dir: str | Path = "outputs/reports/non_neural_baseline_smoke"
    splits_table: str | Path | None = None
    split_column: str = "random"
    train_label: str = "train"
    validation_label: str = "validation"
    test_label: str = "test"
    validation_fraction: float = 0.15
    estimator: str = "random_forest"
    train_sample_limit: int = 2000
    eval_sample_limit: int = 1000
    max_wavelengths: int = 16
    n_estimators: int = 16
    max_depth: int | None = 12
    runtime_limit_seconds: float = 300.0
    memory_limit_mb: float = 2048.0
    seed: int = 42


@dataclass(frozen=True)
class NonNeuralSmokeResult:
    metrics_path: Path
    manifest_path: Path
    report_path: Path


def _predictor_eligibility(feature_names: list[str]) -> dict[str, Any]:
    forbidden = []
    for feature in feature_names:
        lower = feature.lower()
        tokens = [token for token in re.split(r"[^a-z0-9]+", lower) if token]
        normalized = "_".join(tokens)
        if any(token in FORBIDDEN_PREDICTOR_TOKENS for token in tokens) or any(
            phrase in normalized for phrase in FORBIDDEN_PREDICTOR_PHRASES
        ):
            forbidden.append(feature)
    return {
        "status": "passed" if not forbidden else "blocked",
        "forbidden_features": forbidden,
        "checked_feature_count": len(feature_names),
    }


def _selected_wavelength_indices(wavelengths: np.ndarray, max_wavelengths: int) -> np.ndarray:
    wavelengths = np.asarray(wavelengths, dtype=int)
    key_indices = []
    for target in KEYBAND_WAVELENGTHS:
        key_indices.append(int(np.argmin(np.abs(wavelengths - target))))
    selected = set(key_indices)
    remaining = max(0, int(max_wavelengths) - len(selected))
    if remaining > 0:
        grid = np.linspace(0, len(wavelengths) - 1, remaining + 2, dtype=int)[1:-1]
        selected.update(int(item) for item in grid)
    return np.asarray(sorted(selected), dtype=int)


def _bounded_sample(positions: np.ndarray, limit: int, seed: int) -> np.ndarray:
    positions = np.asarray(positions, dtype=int)
    if positions.size <= int(limit):
        return np.sort(positions)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(positions, size=int(limit), replace=False))


def _deferred_result(
    config: NonNeuralSmokeConfig,
    *,
    failure_mode: str,
    notes: str,
    extra_manifest: dict[str, Any] | None = None,
) -> NonNeuralSmokeResult:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "non_neural_smoke_metrics.csv"
    manifest_path = output / "non_neural_smoke_manifest.json"
    report_path = output / "non_neural_smoke_report.md"
    row = {
        "baseline_id": "rf_or_xgboost_baseline",
        "estimator": config.estimator,
        "status": "deferred",
        "decision": "do_not_run_full_baseline",
        "failure_mode": failure_mode,
        "train_rows": 0,
        "eval_rows": 0,
        "selected_wavelengths_nm": "[]",
        "rmse": np.nan,
        "mae": np.nan,
        "bias": np.nan,
        "r2": np.nan,
        "r2_status": "unavailable",
        "skill_vs_train_mean": np.nan,
        "skill_status": "unavailable",
        "elapsed_seconds": 0.0,
        "peak_memory_mb": 0.0,
        "notes": notes,
    }
    pd.DataFrame([row]).to_csv(metrics_path, index=False)
    payload = {
        "baseline_id": "rf_or_xgboost_baseline",
        "status": "deferred",
        "decision": "do_not_run_full_baseline",
        "failure_mode": failure_mode,
        "config": asdict(config),
        "outputs": {
            "metrics_path": str(metrics_path),
            "manifest_path": str(manifest_path),
            "report_path": str(report_path),
        },
    }
    if extra_manifest:
        payload.update(extra_manifest)
    manifest_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    report_path.write_text(
        "\n".join(
            [
                "# Non-Neural Baseline Smoke Gate Report",
                "",
                "- baseline_id: rf_or_xgboost_baseline",
                f"- estimator: {config.estimator}",
                "- status: deferred",
                "- decision: do_not_run_full_baseline",
                f"- failure_mode: {failure_mode}",
                f"- notes: {notes}",
                "",
                "This report is a bounded smoke gate, not a full baseline.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return NonNeuralSmokeResult(
        metrics_path=metrics_path,
        manifest_path=manifest_path,
        report_path=report_path,
    )


def _build_estimator(config: NonNeuralSmokeConfig) -> Any:
    estimator = config.estimator.lower().strip()
    if estimator == "random_forest":
        try:
            from sklearn.ensemble import RandomForestRegressor
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(f"missing_optional_dependency:sklearn:{exc}") from exc
        return RandomForestRegressor(
            n_estimators=int(config.n_estimators),
            max_depth=config.max_depth,
            random_state=int(config.seed),
            n_jobs=1,
        )
    if estimator == "xgboost":
        try:
            xgboost = importlib.import_module("xgboost")
            from sklearn.multioutput import MultiOutputRegressor
        except Exception as exc:
            raise RuntimeError(f"missing_optional_dependency:xgboost:{exc}") from exc
        base = xgboost.XGBRegressor(
            n_estimators=int(config.n_estimators),
            max_depth=int(config.max_depth or 6),
            random_state=int(config.seed),
            n_jobs=1,
            objective="reg:squarederror",
        )
        return MultiOutputRegressor(base)
    raise ValueError(f"Unsupported non-neural smoke estimator: {config.estimator}")


def _fit_target_matrix(y_log: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = np.nanmean(np.where(mask, y_log, np.nan), axis=0)
    means = np.where(np.isfinite(means), means, 0.0)
    filled = np.where(mask, y_log, means.reshape(1, -1))
    return filled.astype(np.float32), means.astype(np.float32)


def _write_report(
    config: NonNeuralSmokeConfig,
    row: dict[str, Any],
    result: NonNeuralSmokeResult,
) -> None:
    lines = [
        "# Non-Neural Baseline Smoke Gate Report",
        "",
        "- baseline_id: rf_or_xgboost_baseline",
        f"- estimator: {config.estimator}",
        f"- status: {row['status']}",
        f"- decision: {row['decision']}",
        f"- split_column: {config.split_column}",
        f"- train_rows: {row['train_rows']}",
        f"- eval_rows: {row['eval_rows']}",
        f"- selected_wavelengths_nm: {row['selected_wavelengths_nm']}",
        f"- elapsed_seconds: {row['elapsed_seconds']}",
        f"- peak_memory_mb: {row['peak_memory_mb']}",
        f"- metrics: {result.metrics_path}",
        "",
        "This report is a bounded smoke gate, not a full baseline.",
        "A full RF/XGBoost baseline still requires explicit human approval.",
        "",
        "## Metrics",
        "```csv",
        pd.DataFrame([row]).to_csv(index=False).strip(),
        "```",
        "",
    ]
    result.report_path.write_text("\n".join(lines), encoding="utf-8")


def run_non_neural_smoke_gate(config: NonNeuralSmokeConfig) -> NonNeuralSmokeResult:
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "non_neural_smoke_metrics.csv"
    manifest_path = output / "non_neural_smoke_manifest.json"
    report_path = output / "non_neural_smoke_report.md"
    result = NonNeuralSmokeResult(
        metrics_path=metrics_path,
        manifest_path=manifest_path,
        report_path=report_path,
    )

    view = load_model_view(config.model_view_dir)
    feature_names = [*view.dynamic_features, *view.static_features]
    eligibility = _predictor_eligibility(feature_names)
    if eligibility["status"] != "passed":
        return _deferred_result(
            config,
            failure_mode="predictor_eligibility_blocked",
            notes="Forbidden predictor-like feature names were found.",
            extra_manifest={"predictor_eligibility": eligibility},
        )

    try:
        estimator = _build_estimator(config)
    except RuntimeError as exc:
        return _deferred_result(
            config,
            failure_mode=str(exc),
            notes="Optional estimator dependency is unavailable.",
            extra_manifest={"predictor_eligibility": eligibility},
        )

    splits = _split_positions(view.samples["sample_id"], config)  # type: ignore[arg-type]
    eval_source = splits.get("test", splits.get("validation", np.array([], dtype=int)))
    train_positions = _bounded_sample(splits["train"], config.train_sample_limit, config.seed)
    eval_positions = _bounded_sample(eval_source, config.eval_sample_limit, config.seed + 1)
    wavelength_idx = _selected_wavelength_indices(view.wavelengths, config.max_wavelengths)
    selected_wavelengths = [int(view.wavelengths[idx]) for idx in wavelength_idx]

    y_log, mask = make_log_targets(view.values, view.observed_mask)
    train_mask = mask[np.ix_(train_positions, wavelength_idx)]
    eval_mask = mask[np.ix_(eval_positions, wavelength_idx)]
    observed_train_rows = train_mask.any(axis=1)
    observed_eval_rows = eval_mask.any(axis=1)
    train_positions = train_positions[observed_train_rows]
    eval_positions = eval_positions[observed_eval_rows]
    if train_positions.size == 0 or eval_positions.size == 0:
        return _deferred_result(
            config,
            failure_mode="insufficient_observed_smoke_rows",
            notes="No bounded train/eval rows had observed selected wavelengths.",
            extra_manifest={"predictor_eligibility": eligibility},
        )

    dynamic_scaler = TrainFoldStandardizer.fit(view.dynamic, splits["train"])
    static_scaler = TrainFoldStandardizer.fit(view.static, splits["train"])
    x_all = np.concatenate(
        [dynamic_scaler.transform(view.dynamic), static_scaler.transform(view.static)],
        axis=1,
    )
    train_y, train_log_mean = _fit_target_matrix(
        y_log[np.ix_(train_positions, wavelength_idx)],
        mask[np.ix_(train_positions, wavelength_idx)],
    )

    tracemalloc.start()
    started = time.perf_counter()
    estimator.fit(x_all[train_positions], train_y)
    prediction_log = np.asarray(estimator.predict(x_all[eval_positions]), dtype=float)
    elapsed = time.perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = float(peak) / (1024.0 * 1024.0)

    pred = inverse_log_predictions(prediction_log)
    true = view.values[np.ix_(eval_positions, wavelength_idx)]
    eval_observed = mask[np.ix_(eval_positions, wavelength_idx)]
    train_mean_original = inverse_log_predictions(train_log_mean)
    metrics = masked_regression_metrics(true, pred, eval_observed, baseline=train_mean_original)
    resource_ok = elapsed <= float(config.runtime_limit_seconds) and peak_mb <= float(
        config.memory_limit_mb
    )
    status = "passed" if resource_ok else "deferred"
    decision = (
        "full_run_requires_explicit_human_approval"
        if resource_ok
        else "do_not_run_full_baseline"
    )
    failure_mode = "" if resource_ok else "resource_limit_exceeded"
    row = {
        "baseline_id": "rf_or_xgboost_baseline",
        "estimator": config.estimator,
        "status": status,
        "decision": decision,
        "failure_mode": failure_mode,
        "train_rows": int(train_positions.size),
        "eval_rows": int(eval_positions.size),
        "selected_wavelengths_nm": json.dumps(selected_wavelengths),
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "bias": metrics["bias"],
        "r2": metrics["r2"],
        "r2_status": metrics["r2_status"],
        "skill_vs_train_mean": metrics["skill_vs_train_mean"],
        "skill_status": metrics["skill_status"],
        "elapsed_seconds": round(float(elapsed), 6),
        "peak_memory_mb": round(float(peak_mb), 6),
        "notes": "bounded smoke gate only; missing selected labels filled with train means for fitting",
    }
    pd.DataFrame([row]).to_csv(metrics_path, index=False)
    manifest = {
        "baseline_id": "rf_or_xgboost_baseline",
        "status": status,
        "decision": decision,
        "failure_mode": failure_mode,
        "config": asdict(config),
        "predictor_eligibility": eligibility,
        "resource_observation": {
            "elapsed_seconds": row["elapsed_seconds"],
            "peak_memory_mb": row["peak_memory_mb"],
            "runtime_limit_seconds": float(config.runtime_limit_seconds),
            "memory_limit_mb": float(config.memory_limit_mb),
        },
        "selected_wavelengths_nm": selected_wavelengths,
        "outputs": {
            "metrics_path": str(metrics_path),
            "manifest_path": str(manifest_path),
            "report_path": str(report_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    _write_report(config, row, result)
    return result


__all__ = [
    "NonNeuralSmokeConfig",
    "NonNeuralSmokeResult",
    "run_non_neural_smoke_gate",
]
