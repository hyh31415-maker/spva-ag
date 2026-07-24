from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

KEYBAND_WAVELENGTHS: tuple[int, ...] = (275, 350, 380, 443)


@dataclass(frozen=True)
class RunRecord:
    split_column: str
    report_dir: Path
    model_dir: Path


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required validation output is missing: {path}")
    return pd.read_csv(path)


def _metric_status(row: pd.Series, column: str, default: str = "unavailable") -> str:
    value = row.get(column, default)
    if pd.isna(value):
        return default
    text = str(value)
    return text if text else default


def _notes(record: RunRecord, source_file: str) -> str:
    return f"split_column={record.split_column}; source={record.report_dir / source_file}"


def _split_sample_counts(split_metrics: pd.DataFrame) -> dict[str, int]:
    out: dict[str, int] = {}
    for _, row in split_metrics.iterrows():
        out[str(row["split"])] = int(row.get("n_samples", 0))
    return out


def _split_level_table(record: RunRecord, model_name: str, model_version: str) -> pd.DataFrame:
    frame = _read_csv(record.report_dir / "split_metrics.csv")
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "model_name": model_name,
                "model_version": model_version,
                "split_name": f"{record.split_column}/{row['split']}",
                "n_samples": int(row.get("n_samples", 0)),
                "n_observed_cells": int(row.get("n_observed_cells", 0)),
                "rmse": row.get("rmse"),
                "mae": row.get("mae"),
                "bias": row.get("bias"),
                "r2": row.get("r2"),
                "r2_status": _metric_status(row, "r2_status"),
                "skill_vs_train_mean": row.get("skill_vs_train_mean"),
                "skill_status": _metric_status(row, "skill_status"),
                "notes": _notes(record, "split_metrics.csv"),
            }
        )
    return pd.DataFrame(rows)


def _keyband_table(
    record: RunRecord,
    model_name: str,
    model_version: str,
    sample_counts: dict[str, int],
) -> pd.DataFrame:
    frame = _read_csv(record.report_dir / "band_metrics.csv")
    frame = frame[frame["wavelength_nm"].isin(KEYBAND_WAVELENGTHS)]
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        split = str(row["split"])
        rows.append(
            {
                "model_name": model_name,
                "model_version": model_version,
                "split_name": f"{record.split_column}/{split}",
                "band_nm": int(row["wavelength_nm"]),
                "n_samples": int(sample_counts.get(split, 0)),
                "n_observed_cells": int(row.get("n_observed_cells", 0)),
                "rmse": row.get("rmse"),
                "mae": row.get("mae"),
                "bias": row.get("bias"),
                "r2": row.get("r2"),
                "r2_status": _metric_status(row, "r2_status"),
                "skill_vs_train_mean": row.get("skill_vs_train_mean"),
                "skill_status": _metric_status(row, "skill_status"),
                "notes": _notes(record, "band_metrics.csv"),
            }
        )
    return pd.DataFrame(rows)


def _wavelength_table(
    record: RunRecord,
    model_name: str,
    model_version: str,
    sample_counts: dict[str, int],
) -> pd.DataFrame:
    frame = _read_csv(record.report_dir / "band_metrics.csv")
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        split = str(row["split"])
        rows.append(
            {
                "model_name": model_name,
                "model_version": model_version,
                "split_name": f"{record.split_column}/{split}",
                "wavelength_nm": int(row["wavelength_nm"]),
                "n_samples": int(sample_counts.get(split, 0)),
                "n_observed_cells": int(row.get("n_observed_cells", 0)),
                "rmse": row.get("rmse"),
                "mae": row.get("mae"),
                "bias": row.get("bias"),
                "r2": row.get("r2"),
                "r2_status": _metric_status(row, "r2_status"),
                "skill_vs_train_mean": row.get("skill_vs_train_mean"),
                "skill_status": _metric_status(row, "skill_status"),
                "notes": _notes(record, "band_metrics.csv"),
            }
        )
    return pd.DataFrame(rows)


def _slope_table(
    record: RunRecord,
    model_name: str,
    model_version: str,
    sample_counts: dict[str, int],
) -> pd.DataFrame:
    frame = _read_csv(record.report_dir / "slope_metrics.csv")
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        split = str(row["split"])
        rows.append(
            {
                "model_name": model_name,
                "model_version": model_version,
                "split_name": f"{record.split_column}/{split}",
                "slope_name": row.get("slope_window"),
                "n_samples": int(sample_counts.get(split, row.get("n_observed_cells", 0))),
                "rmse": row.get("rmse"),
                "mae": row.get("mae"),
                "bias": row.get("bias"),
                "r2": row.get("r2"),
                "r2_status": _metric_status(row, "r2_status"),
                "skill_vs_train_mean": row.get("skill_vs_train_mean"),
                "skill_status": _metric_status(row, "skill_status"),
                "notes": _notes(record, "slope_metrics.csv"),
            }
        )
    return pd.DataFrame(rows)


def _depth_table(record: RunRecord, model_name: str, model_version: str) -> pd.DataFrame:
    frame = _read_csv(record.report_dir / "depth_bin_metrics.csv")
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "model_name": model_name,
                "model_version": model_version,
                "split_name": f"{record.split_column}/{row['split']}",
                "depth_bin_m": row.get("depth_bin_m"),
                "n_samples": int(row.get("n_samples", 0)),
                "n_observed_cells": int(row.get("n_observed_cells", 0)),
                "target_variance": row.get("target_variance"),
                "rmse": row.get("rmse"),
                "mae": row.get("mae"),
                "bias": row.get("bias"),
                "r2": row.get("r2"),
                "r2_status": _metric_status(row, "r2_status"),
                "skill_vs_train_mean": row.get("skill_vs_train_mean"),
                "skill_status": _metric_status(row, "skill_status"),
                "notes": _notes(record, "depth_bin_metrics.csv"),
            }
        )
    return pd.DataFrame(rows)


def _profile_table(record: RunRecord, model_name: str, model_version: str) -> pd.DataFrame:
    frame = _read_csv(record.report_dir / "profile_metrics.csv")
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "model_name": model_name,
                "model_version": model_version,
                "split_name": f"{record.split_column}/{row['split']}",
                "profile_hash": row.get("profile_hash"),
                "n_samples": int(row.get("n_samples", 0)),
                "n_observed_cells": int(row.get("n_observed_cells", 0)),
                "depth_min_m": row.get("depth_min_m"),
                "depth_max_m": row.get("depth_max_m"),
                "depth_mean_m": row.get("depth_mean_m"),
                "rmse": row.get("rmse"),
                "mae": row.get("mae"),
                "bias": row.get("bias"),
                "r2": row.get("r2"),
                "r2_status": _metric_status(row, "r2_status"),
                "skill_vs_train_mean": row.get("skill_vs_train_mean"),
                "skill_status": _metric_status(row, "skill_status"),
                "notes": _notes(record, "profile_metrics.csv"),
            }
        )
    return pd.DataFrame(rows)


def collect_validation_tables(
    records: list[RunRecord],
    *,
    model_name: str,
    model_version: str,
) -> dict[str, pd.DataFrame]:
    tables: dict[str, list[pd.DataFrame]] = {
        "split_level_metrics": [],
        "keyband_metrics": [],
        "wavelength_metrics": [],
        "slope_metrics": [],
        "depth_bin_metrics": [],
        "profile_metrics": [],
    }
    for record in records:
        split_metrics = _read_csv(record.report_dir / "split_metrics.csv")
        sample_counts = _split_sample_counts(split_metrics)
        tables["split_level_metrics"].append(_split_level_table(record, model_name, model_version))
        tables["keyband_metrics"].append(
            _keyband_table(record, model_name, model_version, sample_counts)
        )
        tables["wavelength_metrics"].append(
            _wavelength_table(record, model_name, model_version, sample_counts)
        )
        tables["slope_metrics"].append(_slope_table(record, model_name, model_version, sample_counts))
        tables["depth_bin_metrics"].append(_depth_table(record, model_name, model_version))
        tables["profile_metrics"].append(_profile_table(record, model_name, model_version))
    return {
        name: pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        for name, frames in tables.items()
    }


def write_validation_tables(tables: dict[str, pd.DataFrame], output_dir: str | Path) -> dict[str, Path]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, frame in tables.items():
        path = root / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = path
    return paths


def write_run_manifest(
    path: str | Path,
    *,
    command: str,
    records: list[RunRecord],
    table_paths: dict[str, Path],
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "command": command,
        "records": [
            {
                "split_column": record.split_column,
                "report_dir": str(record.report_dir),
                "model_dir": str(record.model_dir),
            }
            for record in records
        ],
        "tables": {name: str(path) for name, path in table_paths.items()},
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


__all__ = [
    "KEYBAND_WAVELENGTHS",
    "RunRecord",
    "collect_validation_tables",
    "write_run_manifest",
    "write_validation_tables",
]
