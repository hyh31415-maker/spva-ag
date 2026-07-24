from __future__ import annotations

from pathlib import Path

import pandas as pd


def _read_csv(path: Path, *, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required normalized metric table is missing: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def _write_csv(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _split_compatible(split: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["model_name"] = split.get("model_name")
    out["split_name"] = split.get("split_name")
    out["n_samples"] = split.get("n_samples")
    out["n_observations"] = split.get("n_observed_cells")
    out["masked_rmse"] = split.get("rmse")
    out["masked_mae"] = split.get("mae")
    out["masked_bias"] = split.get("bias")
    out["masked_r2"] = split.get("r2")
    out["masked_r2_status"] = split.get("r2_status")
    out["skill_vs_train_mean"] = split.get("skill_vs_train_mean")
    out["skill_status"] = split.get("skill_status")
    out["notes"] = split.get("notes")
    return out


def _band_compatible(keyband: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["model_name"] = keyband.get("model_name")
    out["split_name"] = keyband.get("split_name")
    out["band"] = keyband.get("band_nm")
    out["start_nm"] = keyband.get("band_nm")
    out["end_nm"] = keyband.get("band_nm")
    out["rmse"] = keyband.get("rmse")
    out["mae"] = keyband.get("mae")
    out["bias"] = keyband.get("bias")
    out["r2"] = keyband.get("r2")
    out["r2_status"] = keyband.get("r2_status")
    out["skill_vs_train_mean"] = keyband.get("skill_vs_train_mean")
    out["skill_status"] = keyband.get("skill_status")
    out["n_observed"] = keyband.get("n_observed_cells")
    out["notes"] = keyband.get("notes")
    return out


def _slope_window_to_compatible(value: object) -> str:
    return str(value).replace("-", "_")


def _slope_start(value: object) -> int | str:
    text = str(value)
    if text == "S275-295":
        return 275
    if text == "S380-443":
        return 380
    return "unavailable"


def _slope_end(value: object) -> int | str:
    text = str(value)
    if text == "S275-295":
        return 295
    if text == "S380-443":
        return 443
    return "unavailable"


def _slope_compatible(slope: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    names = slope.get("slope_name", pd.Series(dtype=object))
    out["model_name"] = slope.get("model_name")
    out["split_name"] = slope.get("split_name")
    out["slope_window"] = names.map(_slope_window_to_compatible)
    out["start_nm"] = names.map(_slope_start)
    out["end_nm"] = names.map(_slope_end)
    out["rmse"] = slope.get("rmse")
    out["mae"] = slope.get("mae")
    out["bias"] = slope.get("bias")
    out["r2"] = slope.get("r2")
    out["r2_status"] = slope.get("r2_status")
    out["skill_vs_train_mean"] = slope.get("skill_vs_train_mean")
    out["skill_status"] = slope.get("skill_status")
    out["n_observed"] = slope.get("n_samples")
    out["notes"] = slope.get("notes")
    return out


def _wavelength_compatible(wavelength: pd.DataFrame) -> pd.DataFrame:
    if wavelength.empty:
        return pd.DataFrame()
    out = pd.DataFrame()
    out["model_name"] = wavelength.get("model_name")
    out["split_name"] = wavelength.get("split_name")
    out["wavelength_nm"] = wavelength.get("wavelength_nm")
    out["rmse"] = wavelength.get("rmse")
    out["mae"] = wavelength.get("mae")
    out["bias"] = wavelength.get("bias")
    out["r2"] = wavelength.get("r2")
    out["r2_status"] = wavelength.get("r2_status")
    out["skill_vs_train_mean"] = wavelength.get("skill_vs_train_mean")
    out["skill_status"] = wavelength.get("skill_status")
    out["n_observed"] = wavelength.get("n_observed_cells")
    out["notes"] = wavelength.get("notes")
    return out


def _depth_compatible(depth: pd.DataFrame) -> pd.DataFrame:
    if depth.empty:
        return pd.DataFrame()
    return depth.rename(
        columns={
            "depth_bin_m": "depth_bin",
            "n_observed_cells": "n_observations",
        }
    ).copy()


def _alignment_report(command: str, paths: dict[str, Path]) -> str:
    lines = [
        "# Schema-Aligned Metric Export Report",
        "",
        "This local ignored report documents compatibility exports built from clean normalized metrics.",
        "",
        f"- command: `{command}`",
        "- metric scale: original ag scale",
        "- mask rule: observed finite target cells only",
        "- split-level mapping: `rmse` to `masked_rmse`, `r2` to `masked_r2`, `n_observed_cells` to `n_observations`",
        "- key-band mapping: clean `band_nm` to `band` with `start_nm=end_nm=band`",
        "- slope mapping: clean `S275-295` / `S380-443` to `S275_295` / `S380_443`",
        "- slope availability policy: clean metric contract uses at least six observed wavelengths per row for slope windows",
        "",
        "## Files",
    ]
    for name, path in paths.items():
        lines.append(f"- {name}: `{path.as_posix()}`")
    return "\n".join(lines) + "\n"


def build_compatible_metric_exports(
    normalized_dir: str | Path,
    output_dir: str | Path,
    *,
    command: str,
) -> dict[str, Path]:
    normalized = Path(normalized_dir)
    output = Path(output_dir)
    split = _read_csv(normalized / "split_level_metrics.csv")
    keyband = _read_csv(normalized / "keyband_metrics.csv")
    slope = _read_csv(normalized / "slope_metrics.csv")
    wavelength = _read_csv(normalized / "wavelength_metrics.csv", required=False)
    depth = _read_csv(normalized / "depth_bin_metrics.csv", required=False)

    paths: dict[str, Path] = {}
    paths["metrics_by_split_compatible"] = _write_csv(
        output / "metrics_by_split_compatible.csv",
        _split_compatible(split),
    )
    paths["candidate_band_metrics_compatible"] = _write_csv(
        output / "candidate_band_metrics_compatible.csv",
        _band_compatible(keyband),
    )
    paths["candidate_slope_metrics_compatible"] = _write_csv(
        output / "candidate_slope_metrics_compatible.csv",
        _slope_compatible(slope),
    )
    if not wavelength.empty:
        paths["per_wavelength_metrics_compatible"] = _write_csv(
            output / "per_wavelength_metrics_compatible.csv",
            _wavelength_compatible(wavelength),
        )
    if not depth.empty:
        paths["depth_metrics_compatible"] = _write_csv(
            output / "depth_metrics_compatible.csv",
            _depth_compatible(depth),
        )
    report_path = output / "metric_alignment_report.md"
    report_path.write_text(_alignment_report(command, paths), encoding="utf-8")
    paths["metric_alignment_report"] = report_path
    return paths


__all__ = ["build_compatible_metric_exports"]
