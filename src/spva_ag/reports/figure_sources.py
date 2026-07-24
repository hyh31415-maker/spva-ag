from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

MANIFEST_COLUMNS: tuple[str, ...] = (
    "figure_id",
    "panel_id",
    "source_artifact_local_path_rule",
    "source_artifact_checksum",
    "script_or_notebook_command",
    "input_metric_schema",
    "date_created_utc",
    "version_stamp",
    "caption_draft_path",
    "privacy_review_status",
)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required normalized metric table is missing: {path}")
    return pd.read_csv(path)


def _test_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["split_name"].astype(str).str.endswith("/test")].copy()


def _write_csv(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _profile_error_summary(profile_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for split_name, group in profile_metrics.groupby("split_name", sort=True):
        rmse = pd.to_numeric(group["rmse"], errors="coerce")
        bias = pd.to_numeric(group["bias"], errors="coerce")
        observed = pd.to_numeric(group["n_observed_cells"], errors="coerce")
        rows.append(
            {
                "split_name": split_name,
                "n_profiles": int(len(group)),
                "n_profile_samples": int(pd.to_numeric(group["n_samples"], errors="coerce").sum()),
                "median_profile_rmse": float(rmse.median()),
                "p90_profile_rmse": float(rmse.quantile(0.90)),
                "p95_profile_rmse": float(rmse.quantile(0.95)),
                "median_profile_bias": float(bias.median()),
                "p10_profile_bias": float(bias.quantile(0.10)),
                "p90_profile_bias": float(bias.quantile(0.90)),
                "median_observed_cells": float(observed.median()),
            }
        )
    return pd.DataFrame(rows)


def _manifest_row(
    *,
    figure_id: str,
    panel_id: str,
    artifact: Path,
    command: str,
    input_metric_schema: str,
    date_created_utc: str,
    version_stamp: str,
    caption_draft_path: str,
) -> dict[str, str]:
    return {
        "figure_id": figure_id,
        "panel_id": panel_id,
        "source_artifact_local_path_rule": artifact.as_posix(),
        "source_artifact_checksum": _sha256(artifact),
        "script_or_notebook_command": command,
        "input_metric_schema": input_metric_schema,
        "date_created_utc": date_created_utc,
        "version_stamp": version_stamp,
        "caption_draft_path": caption_draft_path,
        "privacy_review_status": "aggregate_local_only_reviewed",
    }


def build_validation_figure_sources(
    normalized_dir: str | Path,
    output_dir: str | Path,
    *,
    command: str,
    version_stamp: str,
) -> dict[str, Path]:
    normalized = Path(normalized_dir)
    output = Path(output_dir)
    date_created = datetime.now(UTC).replace(microsecond=0).isoformat()
    paths: dict[str, Path] = {}

    split = _test_rows(_read_csv(normalized / "split_level_metrics.csv"))
    keyband = _test_rows(_read_csv(normalized / "keyband_metrics.csv"))
    wavelength = _test_rows(_read_csv(normalized / "wavelength_metrics.csv"))
    slope = _test_rows(_read_csv(normalized / "slope_metrics.csv"))
    depth = _test_rows(_read_csv(normalized / "depth_bin_metrics.csv"))
    profile = _test_rows(_read_csv(normalized / "profile_metrics.csv"))

    paths["figure_04_split_performance"] = _write_csv(
        output / "figure_04_split_performance.csv",
        split.sort_values("split_name"),
    )
    paths["figure_05_keyband_metrics"] = _write_csv(
        output / "figure_05_keyband_metrics.csv",
        keyband.sort_values(["split_name", "band_nm"]),
    )
    paths["figure_05_wavelength_metrics"] = _write_csv(
        output / "figure_05_wavelength_metrics.csv",
        wavelength.sort_values(["split_name", "wavelength_nm"]),
    )
    paths["figure_05_slope_metrics"] = _write_csv(
        output / "figure_05_slope_metrics.csv",
        slope.sort_values(["split_name", "slope_name"]),
    )
    paths["figure_06_depth_bin_metrics"] = _write_csv(
        output / "figure_06_depth_bin_metrics.csv",
        depth.sort_values(["split_name", "depth_bin_m"]),
    )
    paths["figure_06_profile_error_summary"] = _write_csv(
        output / "figure_06_profile_error_summary.csv",
        _profile_error_summary(profile),
    )

    manifest_rows = [
        _manifest_row(
            figure_id="Figure 4",
            panel_id="overall_split_performance",
            artifact=paths["figure_04_split_performance"],
            command=command,
            input_metric_schema="results/metrics/split_level_metrics.schema.csv",
            date_created_utc=date_created,
            version_stamp=version_stamp,
            caption_draft_path="manuscript/figures/figure_plan.md",
        ),
        _manifest_row(
            figure_id="Figure 5",
            panel_id="keyband_metrics",
            artifact=paths["figure_05_keyband_metrics"],
            command=command,
            input_metric_schema="results/metrics/keyband_metrics.schema.csv",
            date_created_utc=date_created,
            version_stamp=version_stamp,
            caption_draft_path="manuscript/figures/figure_plan.md",
        ),
        _manifest_row(
            figure_id="Figure 5",
            panel_id="wavelength_metrics",
            artifact=paths["figure_05_wavelength_metrics"],
            command=command,
            input_metric_schema="results/metrics/wavelength_metrics.schema.csv",
            date_created_utc=date_created,
            version_stamp=version_stamp,
            caption_draft_path="manuscript/figures/figure_plan.md",
        ),
        _manifest_row(
            figure_id="Figure 5",
            panel_id="slope_metrics",
            artifact=paths["figure_05_slope_metrics"],
            command=command,
            input_metric_schema="results/metrics/slope_metrics.schema.csv",
            date_created_utc=date_created,
            version_stamp=version_stamp,
            caption_draft_path="manuscript/figures/figure_plan.md",
        ),
        _manifest_row(
            figure_id="Figure 6",
            panel_id="depth_bin_metrics",
            artifact=paths["figure_06_depth_bin_metrics"],
            command=command,
            input_metric_schema="results/metrics/depth_bin_metrics.schema.csv",
            date_created_utc=date_created,
            version_stamp=version_stamp,
            caption_draft_path="manuscript/figures/figure_plan.md",
        ),
        _manifest_row(
            figure_id="Figure 6",
            panel_id="profile_error_summary",
            artifact=paths["figure_06_profile_error_summary"],
            command=command,
            input_metric_schema="local profile_metrics.csv aggregate summary",
            date_created_utc=date_created,
            version_stamp=version_stamp,
            caption_draft_path="manuscript/figures/figure_plan.md",
        ),
    ]
    manifest = pd.DataFrame(manifest_rows, columns=MANIFEST_COLUMNS)
    paths["figure_source_manifest"] = _write_csv(output / "figure_source_manifest.csv", manifest)
    return paths


__all__ = ["MANIFEST_COLUMNS", "build_validation_figure_sources"]
