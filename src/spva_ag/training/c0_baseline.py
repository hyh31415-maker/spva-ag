from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spva_ag.training.dataset import load_model_view
from spva_ag.training.runner import (
    _band_metrics_for_split,
    _depth_metrics_for_split,
    _profile_metrics_for_split,
    _slope_metrics_for_split,
    _split_positions,
    _window_slope,
)
from spva_ag.training.transforms import masked_regression_metrics


@dataclass(frozen=True)
class C0BaselineConfig:
    model_view_dir: str | Path
    output_dir: str | Path = "outputs/reports/c0_split_clean_naive_augmented"
    splits_table: str | Path | None = None
    split_column: str = "random"
    train_label: str = "train"
    validation_label: str = "validation"
    test_label: str = "test"
    validation_fraction: float = 0.15
    seed: int = 42


@dataclass(frozen=True)
class C0BaselineResult:
    metrics_path: Path
    band_metrics_path: Path
    slope_metrics_path: Path
    depth_metrics_path: Path
    profile_metrics_path: Path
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


def _prediction(n_rows: int, train_mean: np.ndarray) -> np.ndarray:
    return np.tile(train_mean.reshape(1, -1), (int(n_rows), 1))


def _write_report(
    config: C0BaselineConfig,
    metrics: pd.DataFrame,
    result: C0BaselineResult,
) -> None:
    lines = [
        "# C0 Split-Clean Naive Augmented Baseline Report",
        "",
        f"- baseline_id: c0_split_clean_naive_augmented",
        f"- baseline_definition: train-fold mean spectrum evaluated per split",
        f"- model_view_dir: {config.model_view_dir}",
        f"- split_column: {config.split_column if config.splits_table else 'random_fraction'}",
        f"- predictor_use: none",
        f"- model_artifacts: none",
        f"- split_metrics: {result.metrics_path}",
        f"- band_metrics: {result.band_metrics_path}",
        f"- slope_metrics: {result.slope_metrics_path}",
        f"- depth_metrics: {result.depth_metrics_path}",
        f"- profile_metrics: {result.profile_metrics_path}",
        "",
        "## Metrics",
        "```csv",
        metrics.to_csv(index=False).strip(),
        "```",
        "",
    ]
    result.report_path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_c0_baseline(config: C0BaselineConfig) -> C0BaselineResult:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    view = load_model_view(config.model_view_dir)
    splits = _split_positions(view.samples["sample_id"], config)  # type: ignore[arg-type]
    train_positions = splits["train"]
    train_mean = _train_mean_spectrum(view.values, view.observed_mask, train_positions)
    train_slope_means = _train_slope_means(
        view.values,
        view.observed_mask,
        view.wavelengths,
        train_positions,
    )

    split_rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []
    slope_rows: list[dict[str, Any]] = []
    depth_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    depths = pd.to_numeric(view.samples.get("depth_m"), errors="coerce").to_numpy(dtype=float)

    for split_name, positions in splits.items():
        positions = np.asarray(positions, dtype=int)
        true = view.values[positions]
        mask = view.observed_mask[positions]
        pred = _prediction(len(positions), train_mean)
        metrics = masked_regression_metrics(true, pred, mask, baseline=train_mean)
        split_rows.append({"split": split_name, "n_samples": int(len(positions)), **metrics})
        band_rows.extend(
            _band_metrics_for_split(split_name, true, pred, mask, view.wavelengths, train_mean)
        )
        slope_rows.extend(
            _slope_metrics_for_split(
                split_name,
                true,
                pred,
                mask,
                view.wavelengths,
                train_slope_means,
            )
        )
        depth_rows.extend(
            _depth_metrics_for_split(
                split_name,
                true,
                pred,
                mask,
                depths[positions],
                train_mean,
            )
        )
        profile_rows.extend(
            _profile_metrics_for_split(
                split_name,
                view.samples.iloc[positions].reset_index(drop=True),
                true,
                pred,
                mask,
                train_mean,
            )
        )

    metrics = pd.DataFrame(split_rows)
    band_metrics = pd.DataFrame(band_rows)
    slope_metrics = pd.DataFrame(slope_rows)
    depth_metrics = pd.DataFrame(depth_rows)
    profile_metrics = pd.DataFrame(profile_rows)
    result = C0BaselineResult(
        metrics_path=output_dir / "split_metrics.csv",
        band_metrics_path=output_dir / "band_metrics.csv",
        slope_metrics_path=output_dir / "slope_metrics.csv",
        depth_metrics_path=output_dir / "depth_bin_metrics.csv",
        profile_metrics_path=output_dir / "profile_metrics.csv",
        manifest_path=output_dir / "c0_baseline_manifest.json",
        report_path=output_dir / "c0_baseline_report.md",
    )
    metrics.to_csv(result.metrics_path, index=False)
    band_metrics.to_csv(result.band_metrics_path, index=False)
    slope_metrics.to_csv(result.slope_metrics_path, index=False)
    depth_metrics.to_csv(result.depth_metrics_path, index=False)
    profile_metrics.to_csv(result.profile_metrics_path, index=False)
    result.manifest_path.write_text(
        json.dumps(
            {
                "baseline_id": "c0_split_clean_naive_augmented",
                "baseline_definition": "train-fold mean spectrum evaluated per split",
                "config": asdict(config),
                "outputs": {key: str(value) for key, value in asdict(result).items()},
                "train_rows": int(len(train_positions)),
                "target_wavelengths": [int(value) for value in view.wavelengths],
                "predictor_use": "none",
                "model_artifacts": "none",
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_report(config, metrics, result)
    return result


__all__ = [
    "C0BaselineConfig",
    "C0BaselineResult",
    "evaluate_c0_baseline",
]
