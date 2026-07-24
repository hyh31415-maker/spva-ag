"""Run the controlled synthetic SPVA-Ag contract mechanism benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "spva_ag_synthetic_contract_benchmark_r1.yaml"
DEFAULT_OUTPUT = (
    ROOT / "outputs" / "spva_ag_synthetic_contract_benchmark_20260724_r1"
)
INK = "#17242D"
BLUE = "#1976A7"
ORANGE = "#D96600"
TEAL = "#2A9D8F"
GREY = "#87949C"


class SyntheticBenchmarkError(RuntimeError):
    """Raised when the synthetic benchmark contract is violated."""


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SyntheticBenchmarkError("benchmark config is not a mapping")
    if payload.get("status") != "frozen_synthetic_mechanism_benchmark":
        raise SyntheticBenchmarkError("benchmark config status drifted")
    execution = dict(payload.get("execution", {}))
    for field in (
        "real_data_allowed",
        "real_checkpoints_allowed",
        "formal_test_allowed",
        "training_of_real_model_allowed",
        "e16_allowed",
        "e23_allowed",
        "internet_allowed",
    ):
        if execution.get(field) is not False:
            raise SyntheticBenchmarkError(f"unsafe execution field: {field}")
    if execution.get("no_overwrite") is not True:
        raise SyntheticBenchmarkError("no-overwrite gate is not enabled")
    return payload


def metrics(observed: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    observed = np.asarray(observed, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    valid = np.isfinite(observed) & np.isfinite(predicted)
    if valid.sum() < 2:
        raise SyntheticBenchmarkError("insufficient finite metric pairs")
    residual = predicted[valid] - observed[valid]
    return float(np.sqrt(np.mean(residual**2))), float(
        r2_score(observed[valid], predicted[valid])
    )


def _standardize(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1.0e-8] = 1.0
    return (train - mean) / scale, (test - mean) / scale


def run_evidence_dependence(
    config: dict[str, Any], rng: np.random.Generator, replicate: int
) -> list[dict[str, Any]]:
    spec = dict(config["evidence_dependence"])
    n_components = int(spec["components"])
    rows_per_component = int(spec["rows_per_component"])
    n_predictors = int(spec["predictor_count"])
    n_channels = int(spec["output_channels"])
    test_fraction = float(spec["test_fraction"])

    component_x = rng.normal(size=(n_components, n_predictors))
    beta = rng.normal(
        scale=0.55 / np.sqrt(n_predictors),
        size=(n_predictors, n_channels),
    )
    wavelength = np.linspace(0.0, 1.0, n_channels)
    shape_basis = np.vstack(
        [
            np.ones(n_channels),
            np.sin(np.pi * wavelength),
            np.cos(2.0 * np.pi * wavelength),
        ]
    )
    random_coefficients = rng.normal(
        scale=float(spec["component_random_effect_sd"]),
        size=(n_components, shape_basis.shape[0]),
    )
    component_target = component_x @ beta + random_coefficients @ shape_basis

    component_id = np.repeat(np.arange(n_components), rows_per_component)
    x = np.repeat(component_x, rows_per_component, axis=0)
    x += rng.normal(
        scale=float(spec["predictor_jitter_sd"]),
        size=x.shape,
    )
    y = np.repeat(component_target, rows_per_component, axis=0)
    y += rng.normal(
        scale=float(spec["observation_noise_sd"]),
        size=y.shape,
    )

    row_order = rng.permutation(len(x))
    row_test_count = round(test_fraction * len(x))
    row_test = row_order[:row_test_count]
    row_train = row_order[row_test_count:]

    component_order = rng.permutation(n_components)
    component_test_count = round(test_fraction * n_components)
    test_components = component_order[:component_test_count]
    safe_test_mask = np.isin(component_id, test_components)
    safe_test = np.flatnonzero(safe_test_mask)
    safe_train = np.flatnonzero(~safe_test_mask)

    rows = []
    for condition, train_index, test_index in (
        ("naive_row_random", row_train, row_test),
        ("component_safe", safe_train, safe_test),
    ):
        train_x, test_x = _standardize(x[train_index], x[test_index])
        model = KNeighborsRegressor(n_neighbors=1, weights="uniform", n_jobs=1)
        model.fit(train_x, y[train_index])
        prediction = model.predict(test_x)
        rmse, r2 = metrics(y[test_index], prediction)
        train_components = set(component_id[train_index].tolist())
        test_components_set = set(component_id[test_index].tolist())
        crossings = len(train_components & test_components_set)
        rows.append(
            {
                "replicate": replicate,
                "mechanism": "evidence_dependence",
                "condition": condition,
                "rmse": rmse,
                "r2": r2,
                "crossing_components": crossings,
                "train_rows": len(train_index),
                "test_rows": len(test_index),
                "evaluated_cells": int(len(test_index) * n_channels),
            }
        )
    return rows


def centered_metrics(
    target: np.ndarray, prediction: np.ndarray
) -> tuple[float, float]:
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    target_centered = target - target.mean(axis=1, keepdims=True)
    prediction_centered = prediction - prediction.mean(axis=1, keepdims=True)
    return metrics(target_centered, prediction_centered)


def run_target_support(
    config: dict[str, Any], rng: np.random.Generator, replicate: int
) -> list[dict[str, Any]]:
    spec = dict(config["target_support"])
    n_spectra = int(spec["spectra"])
    n_channels = int(spec["output_channels"])
    native_index = np.asarray(spec["native_channel_indices"], dtype=int)
    if (
        native_index[0] != 0
        or native_index[-1] != n_channels - 1
        or np.any(np.diff(native_index) <= 0)
    ):
        raise SyntheticBenchmarkError("native channel indices are invalid")

    wavelength = np.linspace(0.0, 1.0, n_channels)
    amplitude = rng.normal(scale=0.55, size=(n_spectra, 1))
    slope = rng.uniform(0.45, 1.25, size=(n_spectra, 1))
    curvature = rng.normal(loc=-0.08, scale=0.06, size=(n_spectra, 1))
    baseline = amplitude - slope * wavelength + curvature * wavelength**2

    available_centres = 0.5 * (
        wavelength[native_index[:-1]] + wavelength[native_index[1:]]
    )
    centre = rng.choice(available_centres[1:-1], size=(n_spectra, 1))
    hidden_amplitude = rng.normal(
        scale=float(spec["hidden_feature_amplitude_sd"]),
        size=(n_spectra, 1),
    )
    width = float(spec["hidden_feature_width_fraction"])
    hidden_feature = hidden_amplitude * np.exp(
        -0.5 * ((wavelength - centre) / width) ** 2
    )
    dense_truth = baseline + hidden_feature

    interpolated_truth = np.vstack(
        [
            np.interp(
                wavelength,
                wavelength[native_index],
                dense_truth[row, native_index],
            )
            for row in range(n_spectra)
        ]
    )
    smooth_coefficient = rng.normal(
        scale=float(spec["prediction_smooth_error_sd"]),
        size=(n_spectra, 1),
    )
    smooth_error = smooth_coefficient * np.sin(2.0 * np.pi * wavelength)
    prediction = interpolated_truth + smooth_error + rng.normal(
        scale=float(spec["prediction_noise_sd"]),
        size=interpolated_truth.shape,
    )

    comparisons = (
        (
            "native_only",
            dense_truth[:, native_index],
            prediction[:, native_index],
        ),
        (
            "interpolated_cells_as_truth",
            interpolated_truth,
            prediction,
        ),
        ("synthetic_dense_oracle", dense_truth, prediction),
    )
    rows = []
    for condition, target, predicted in comparisons:
        rmse, r2 = centered_metrics(target, predicted)
        rows.append(
            {
                "replicate": replicate,
                "mechanism": "target_support",
                "condition": condition,
                "rmse": rmse,
                "r2": r2,
                "crossing_components": np.nan,
                "train_rows": 0,
                "test_rows": int(n_spectra),
                "evaluated_cells": int(target.size),
            }
        )
    return rows


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mechanism, condition), group in frame.groupby(
        ["mechanism", "condition"], sort=False
    ):
        for metric in ("rmse", "r2", "crossing_components"):
            values = group[metric].dropna().to_numpy(float)
            if len(values) == 0:
                continue
            rows.append(
                {
                    "mechanism": mechanism,
                    "condition": condition,
                    "metric": metric,
                    "replicates": len(values),
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "q025": float(np.quantile(values, 0.025)),
                    "q975": float(np.quantile(values, 0.975)),
                }
            )
    return pd.DataFrame(rows)


def _stripplot(
    axis: mpl.axes.Axes,
    frame: pd.DataFrame,
    conditions: list[str],
    metric: str,
    labels: list[str],
    colours: list[str],
    seed: int,
) -> None:
    jitter_rng = np.random.default_rng(seed)
    for index, (condition, colour) in enumerate(zip(conditions, colours, strict=True)):
        values = frame.loc[frame["condition"] == condition, metric].to_numpy(float)
        x = index + jitter_rng.uniform(-0.10, 0.10, size=len(values))
        axis.scatter(
            x,
            values,
            s=10,
            color=colour,
            alpha=0.45,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        q025, median, q975 = np.quantile(values, [0.025, 0.5, 0.975])
        axis.plot([index, index], [q025, q975], color=INK, lw=1.0, zorder=3)
        axis.scatter(
            [index],
            [median],
            s=27,
            marker="D",
            color=colour,
            edgecolor=INK,
            linewidth=0.55,
            zorder=4,
        )
    axis.set_xticks(np.arange(len(labels)), labels)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#D8E0E5", lw=0.45, alpha=0.65)
    axis.set_axisbelow(True)


def render_figure(frame: pd.DataFrame, output_root: Path) -> list[Path]:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "axes.titlesize": 8.2,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(7.15, 2.35))
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.22,
        top=0.84,
        wspace=0.42,
    )
    leakage = frame.loc[frame["mechanism"] == "evidence_dependence"]
    support = frame.loc[frame["mechanism"] == "target_support"]

    _stripplot(
        axes[0],
        leakage,
        ["naive_row_random", "component_safe"],
        "crossing_components",
        ["Row-random", "Component-safe"],
        [ORANGE, BLUE],
        1101,
    )
    axes[0].set_ylabel("Components crossing roles")
    axes[0].set_title("a  Evidence crossing", loc="left", fontweight="bold")

    _stripplot(
        axes[1],
        leakage,
        ["naive_row_random", "component_safe"],
        "r2",
        ["Row-random", "Component-safe"],
        [ORANGE, BLUE],
        1102,
    )
    axes[1].set_ylabel(r"Test $R^2$")
    axes[1].set_title("b  Apparent predictive skill", loc="left", fontweight="bold")

    _stripplot(
        axes[2],
        support,
        [
            "native_only",
            "interpolated_cells_as_truth",
            "synthetic_dense_oracle",
        ],
        "r2",
        ["Native\nonly", "Interpolated\nas truth", "Dense\noracle"],
        [BLUE, ORANGE, TEAL],
        1103,
    )
    axes[2].set_ylabel(r"Centered-spectrum $R^2$")
    axes[2].set_title("c  Target-support semantics", loc="left", fontweight="bold")
    axes[2].axhline(0, color=GREY, lw=0.6, ls="--")

    figure.suptitle(
        "Controlled synthetic benchmark of evidence and target-support contracts",
        fontsize=9.2,
        fontweight="bold",
        y=0.98,
    )
    png = output_root / "synthetic_contract_benchmark_r1.png"
    pdf = output_root / "synthetic_contract_benchmark_r1.pdf"
    figure.savefig(png, dpi=600, facecolor="white", transparent=False)
    figure.savefig(pdf, dpi=600, facecolor="white", transparent=False)
    plt.close(figure)
    return [png, pdf]


def write_report(frame: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    lookup = summary.set_index(["mechanism", "condition", "metric"])
    row_cross = lookup.loc[
        ("evidence_dependence", "naive_row_random", "crossing_components")
    ]
    safe_cross = lookup.loc[
        ("evidence_dependence", "component_safe", "crossing_components")
    ]
    row_r2 = lookup.loc[("evidence_dependence", "naive_row_random", "r2")]
    safe_r2 = lookup.loc[("evidence_dependence", "component_safe", "r2")]
    pseudo_r2 = lookup.loc[
        ("target_support", "interpolated_cells_as_truth", "r2")
    ]
    oracle_r2 = lookup.loc[("target_support", "synthetic_dense_oracle", "r2")]
    content = f"""# Synthetic contract benchmark R1

This benchmark uses only generated data. It does not read real observations,
model checkpoints, formal-test values, E16 outputs, or E23 outputs.

Across {frame['replicate'].nunique()} deterministic Monte Carlo replicates, the
row-random split placed a median of {row_cross['median']:.0f} components across
training and test roles, compared with {safe_cross['median']:.0f} for the
component-safe split. Median one-nearest-neighbour test R2 was
{row_r2['median']:.3f} under row-random splitting and {safe_r2['median']:.3f}
under component-safe splitting.

For the target-support mechanism, treating linearly interpolated cells as
dense truth produced a median centered-spectrum R2 of {pseudo_r2['median']:.3f}.
When the same predictions were compared with the synthetic dense oracle,
median centered-spectrum R2 was {oracle_r2['median']:.3f}. Native-only
evaluation remains valid for the measured anchors but cannot convert the
unobserved between-anchor curve into observed evidence.

These results demonstrate failure mechanisms under the declared simulation.
They do not estimate the magnitude of metric inflation in the real CDOM
archive and are not used for model selection.
"""
    path.write_text(content, encoding="utf-8")


def run(config: dict[str, Any]) -> pd.DataFrame:
    count = int(config["replicates"]["count"])
    base_seed = int(config["replicates"]["base_seed"])
    rows: list[dict[str, Any]] = []
    for replicate in range(count):
        rng = np.random.default_rng(base_seed + replicate)
        rows.extend(run_evidence_dependence(config, rng, replicate))
        rows.extend(run_target_support(config, rng, replicate))
    frame = pd.DataFrame(rows)
    if (
        not (
            frame.loc[
                (frame["mechanism"] == "evidence_dependence")
                & (frame["condition"] == "component_safe"),
                "crossing_components",
            ]
            == 0
        ).all()
        or frame["replicate"].nunique() != count
    ):
        raise SyntheticBenchmarkError("synthetic benchmark invariants failed")
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--expected-config-sha256")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config_sha = sha256_path(config_path)
    if args.expected_config_sha256 and config_sha != args.expected_config_sha256:
        raise SyntheticBenchmarkError("benchmark config SHA-256 drifted")
    config = load_config(config_path)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=False)

    frame = run(config)
    summary = summarize(frame)
    replicate_path = output_root / "replicate_metrics.csv"
    summary_path = output_root / "summary_metrics.csv"
    frame.to_csv(replicate_path, index=False)
    summary.to_csv(summary_path, index=False)
    figure_paths = render_figure(frame, output_root)
    report_path = output_root / "benchmark_report.md"
    write_report(frame, summary, report_path)
    alt_path = output_root / "synthetic_contract_benchmark_alt_text.txt"
    alt_path.write_text(
        "Three-panel controlled synthetic benchmark. Row-random splitting leaves many synthetic evidence components across training and test roles, while component-safe splitting leaves zero. One-nearest-neighbour test R-squared is substantially higher with row-random splitting. Treating interpolated cells as dense truth yields much higher centered-spectrum R-squared than comparison with the hidden synthetic dense oracle; native-only evaluation is limited to measured anchors.",
        encoding="utf-8",
    )

    outputs = [
        replicate_path,
        summary_path,
        *figure_paths,
        report_path,
        alt_path,
    ]
    manifest = {
        "schema_version": 1,
        "status": "synthetic_contract_benchmark_completed_valid",
        "benchmark_id": config["benchmark_id"],
        "config_sha256": config_sha,
        "analysis_lock_sha256": config["analysis_lock_sha256"],
        "replicates": int(config["replicates"]["count"]),
        "outputs": {
            path.name: {
                "bytes": int(path.stat().st_size),
                "sha256": sha256_path(path),
            }
            for path in outputs
        },
        "declarations": {
            "real_data_read": False,
            "real_checkpoints_read": False,
            "formal_test_read_or_rerun": False,
            "real_model_training_or_selection": False,
            "e16_run": False,
            "e23_run": False,
            "internet_used": False,
            "synthetic_learners_only": True,
            "claim_scope": "controlled_mechanism_not_real_archive_bias_magnitude",
        },
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "output_root": str(output_root),
                "manifest_sha256": sha256_path(manifest_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
