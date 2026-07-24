from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spva_ag.models.spva_ag_v1 import (
    DEFAULT_BASE_DYNAMIC_FEATURES,
    DEFAULT_DYNAMIC_FEATURES,
    DEFAULT_GATE_QC_FEATURES,
    DEFAULT_OPTICAL_FEATURES,
    DEFAULT_STATIC_FEATURES,
)
from spva_ag.training.transforms import replace_sentinels_with_nan


TARGET_WAVELENGTHS = tuple(range(275, 501))
TARGET_COLUMNS = tuple(f"ag_{wavelength}" for wavelength in TARGET_WAVELENGTHS)
PREDICTION_FEATURES = (*DEFAULT_DYNAMIC_FEATURES, *DEFAULT_STATIC_FEATURES)
PROVENANCE_COLUMNS = (
    "source",
    "source_group",
    "source_file",
    "dataset_id",
    "cruise_id",
    "experiment_id",
    "station_id",
    "cast_id",
    "datetime_utc",
    "year",
    "month",
    "latitude",
    "longitude",
)
FORBIDDEN_SOURCE_FRAGMENTS = (
    "doc",
    "poc",
    "toc",
    "dic",
    "alkalinity",
    "pco2",
    "fco2",
    "ag_",
    "s275",
    "s380",
)


@dataclass(frozen=True)
class ModelViewBuildConfig:
    sample_table: str | Path
    target_table: str | Path
    output_dir: str | Path
    sample_id_column: str = "sample_id"
    wavelength_column: str = "wavelength_nm"
    target_value_column: str = "ag"
    optical_gate_policy: str = "full"


@dataclass(frozen=True)
class ModelViewBuildResult:
    samples_path: Path
    values_path: Path
    observed_mask_path: Path
    manifest_path: Path


def _read_table(path: str | Path) -> pd.DataFrame:
    table_path = Path(path)
    suffix = table_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(table_path)
    if suffix == ".csv":
        return pd.read_csv(table_path)
    raise ValueError(f"Unsupported table format: {table_path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _missing_columns(frame: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> list[str]:
    return [column for column in columns if column not in frame.columns]


def _numeric_frame(frame: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        out[column] = replace_sentinels_with_nan(values)
    return out


def _depth_gate(depth_m: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth_m, dtype=float)
    depth = np.clip(depth, 0.0, None)
    log_depth = np.log1p(depth)
    return 1.0 / (1.0 + np.exp((log_depth - np.log1p(40.0)) / 0.85))


def _reliability_gate(qc_values: np.ndarray) -> np.ndarray:
    qc = np.asarray(qc_values, dtype=float)
    if qc.ndim != 2:
        raise ValueError("gate QC values must be a two-dimensional array")
    reliability = np.ones(qc.shape[0], dtype=float)
    if qc.shape[1] >= 1:
        available = np.nan_to_num(qc[:, 0], nan=1.0) > 0
        reliability *= np.where(available, 1.0, 0.0)
    if qc.shape[1] >= 2:
        level = np.nan_to_num(qc[:, 1], nan=2.0)
        reliability *= np.where(level <= 0, 1.0, np.where(level <= 1, 0.72, 0.35))
    if qc.shape[1] >= 3:
        high_risk = np.nan_to_num(qc[:, 2], nan=0.0) > 0
        reliability *= np.where(high_risk, 0.45, 1.0)
    if qc.shape[1] >= 4:
        years = np.nan_to_num(qc[:, 3], nan=0.0)
        reliability *= np.clip(years / 10.0, 0.25, 1.0)
    return reliability


def _optical_gate(depth_m: np.ndarray, qc_values: np.ndarray, policy: str) -> np.ndarray:
    policy = str(policy).strip().lower()
    depth = _depth_gate(depth_m)
    reliability = _reliability_gate(qc_values)
    if policy == "full":
        gate = depth * reliability
    elif policy == "none":
        gate = np.ones_like(depth)
    elif policy == "depth_only":
        gate = depth
    elif policy == "reliability_only":
        gate = reliability
    else:
        raise ValueError(
            "Unsupported optical_gate_policy. Expected one of: "
            "full, none, depth_only, reliability_only"
        )
    return np.clip(gate, 0.0, 1.0)


def _forbidden_source_columns(columns: list[str]) -> list[str]:
    out = []
    for column in columns:
        lowered = column.lower()
        if any(fragment in lowered for fragment in FORBIDDEN_SOURCE_FRAGMENTS):
            out.append(column)
    return out


def _build_samples(frame: pd.DataFrame, config: ModelViewBuildConfig) -> tuple[pd.DataFrame, list[str]]:
    required = [
        config.sample_id_column,
        *DEFAULT_BASE_DYNAMIC_FEATURES,
        *DEFAULT_OPTICAL_FEATURES,
        *DEFAULT_STATIC_FEATURES,
        *DEFAULT_GATE_QC_FEATURES,
    ]
    missing = _missing_columns(frame, required)
    if missing:
        raise ValueError(f"Source sample table missing required column(s): {missing}")
    if frame[config.sample_id_column].duplicated().any():
        duplicates = sorted(
            frame.loc[frame[config.sample_id_column].duplicated(), config.sample_id_column]
            .astype(str)
            .unique()
        )
        raise ValueError(f"Duplicate sample id(s) in source sample table: {duplicates}")

    base = _numeric_frame(frame, DEFAULT_BASE_DYNAMIC_FEATURES)
    optical = _numeric_frame(frame, DEFAULT_OPTICAL_FEATURES)
    static = _numeric_frame(frame, DEFAULT_STATIC_FEATURES)
    qc = _numeric_frame(frame, DEFAULT_GATE_QC_FEATURES)
    depth = pd.to_numeric(base["depth_m"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    gate = _optical_gate(depth, qc.to_numpy(dtype=float), config.optical_gate_policy)
    gated_optical = optical.multiply(gate, axis=0)
    gated_optical.columns = [f"gated_{column}" for column in optical.columns]
    provenance_columns = [
        column
        for column in PROVENANCE_COLUMNS
        if column in frame.columns and column != config.sample_id_column
    ]

    samples = pd.concat(
        [
            frame[[config.sample_id_column]].reset_index(drop=True).astype({config.sample_id_column: str}),
            frame[provenance_columns].reset_index(drop=True),
            base.reset_index(drop=True),
            gated_optical.reset_index(drop=True),
            static.reset_index(drop=True),
            qc.reset_index(drop=True),
        ],
        axis=1,
    )
    source_extra = [
        column
        for column in frame.columns
        if column not in required
        and column != config.sample_id_column
        and column not in provenance_columns
    ]
    return samples, _forbidden_source_columns(source_extra)


def _build_targets(
    targets: pd.DataFrame,
    sample_ids: pd.Series,
    config: ModelViewBuildConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = [config.sample_id_column, config.wavelength_column, config.target_value_column]
    missing = _missing_columns(targets, required)
    if missing:
        raise ValueError(f"Source target table missing required column(s): {missing}")
    if targets.duplicated([config.sample_id_column, config.wavelength_column]).any():
        raise ValueError("Duplicate sample_id/wavelength target rows are not allowed")

    target = targets[required].copy()
    target[config.sample_id_column] = target[config.sample_id_column].astype(str)
    target[config.wavelength_column] = pd.to_numeric(target[config.wavelength_column], errors="coerce")
    target[config.target_value_column] = pd.to_numeric(target[config.target_value_column], errors="coerce")
    target = target[target[config.wavelength_column].isin(TARGET_WAVELENGTHS)]
    wide = target.pivot(
        index=config.sample_id_column,
        columns=config.wavelength_column,
        values=config.target_value_column,
    )
    wide = wide.reindex(index=sample_ids.astype(str), columns=list(TARGET_WAVELENGTHS))
    arr = wide.to_numpy(dtype=float)
    values = pd.DataFrame(arr, columns=list(TARGET_COLUMNS))
    values.insert(0, config.sample_id_column, sample_ids.astype(str).to_numpy())
    mask = pd.DataFrame(np.isfinite(arr) & (arr > 0), columns=list(TARGET_COLUMNS))
    mask.insert(0, config.sample_id_column, sample_ids.astype(str).to_numpy())
    return values, mask


def build_model_view(config: ModelViewBuildConfig) -> ModelViewBuildResult:
    sample_path = Path(config.sample_table)
    target_path = Path(config.target_table)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_samples = _read_table(sample_path)
    source_targets = _read_table(target_path)
    samples, ignored_forbidden = _build_samples(source_samples, config)
    values, mask = _build_targets(source_targets, samples[config.sample_id_column], config)

    samples_path = output_dir / "samples.parquet"
    values_path = output_dir / "values.parquet"
    observed_mask_path = output_dir / "observed_mask.parquet"
    manifest_path = output_dir / "model_view_manifest.json"
    samples.to_parquet(samples_path, index=False)
    values.to_parquet(values_path, index=False)
    mask.to_parquet(observed_mask_path, index=False)

    manifest: dict[str, Any] = {
        "model_name": "SPVA-Ag",
        "model_version": "v1.0",
        "architecture_id": "spva_ag_v1_surface_protected_vertical_adapter",
        "sample_table_sha256": _sha256(sample_path),
        "target_table_sha256": _sha256(target_path),
        "n_samples": int(len(samples)),
        "n_prediction_features": int(len(PREDICTION_FEATURES)),
        "n_gate_qc_features": int(len(DEFAULT_GATE_QC_FEATURES)),
        "n_target_wavelengths": int(len(TARGET_WAVELENGTHS)),
        "target_wavelength_min_nm": min(TARGET_WAVELENGTHS),
        "target_wavelength_max_nm": max(TARGET_WAVELENGTHS),
        "prediction_features": list(PREDICTION_FEATURES),
        "gate_qc_features": list(DEFAULT_GATE_QC_FEATURES),
        "target_columns": list(TARGET_COLUMNS),
        "observed_target_cells": int(mask[list(TARGET_COLUMNS)].to_numpy(dtype=bool).sum()),
        "optical_gate_policy": str(config.optical_gate_policy),
        "ignored_forbidden_source_columns": sorted(ignored_forbidden),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ModelViewBuildResult(
        samples_path=samples_path,
        values_path=values_path,
        observed_mask_path=observed_mask_path,
        manifest_path=manifest_path,
    )


__all__ = [
    "ModelViewBuildConfig",
    "ModelViewBuildResult",
    "PREDICTION_FEATURES",
    "PROVENANCE_COLUMNS",
    "TARGET_COLUMNS",
    "TARGET_WAVELENGTHS",
    "build_model_view",
]
