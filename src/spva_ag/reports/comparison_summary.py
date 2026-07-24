from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

COMPARISON_SUMMARY_COLUMNS: tuple[str, ...] = (
    "model_name",
    "model_role",
    "comparison_family",
    "split_name",
    "n_samples",
    "n_observed_cells",
    "rmse",
    "mae",
    "bias",
    "r2",
    "r2_status",
    "skill_vs_train_mean",
    "delta_r2_vs_c0",
    "delta_skill_vs_c0",
    "ag275_r2",
    "ag350_r2",
    "ag380_r2",
    "ag443_r2",
    "s275_295_r2",
    "s380_443_r2",
    "depth_summary",
    "map_qc_status",
    "notes",
)

KEYBAND_R2_COLUMNS: dict[int, str] = {
    275: "ag275_r2",
    350: "ag350_r2",
    380: "ag380_r2",
    443: "ag443_r2",
}

SLOPE_R2_COLUMNS: dict[str, str] = {
    "S275-295": "s275_295_r2",
    "S380-443": "s380_443_r2",
}


@dataclass(frozen=True)
class ComparisonRun:
    model_name: str
    model_role: str
    comparison_family: str
    normalized_dir: Path


def _read_csv(path: Path, *, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required normalized metric table is missing: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def _is_test_split(split_name: Any) -> bool:
    return str(split_name).endswith("/test")


def _safe_float(value: Any) -> float | None:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(parsed):
        return None
    return float(parsed)


def _round_metric(value: float | None) -> float | str:
    if value is None:
        return "unavailable"
    return round(value, 10)


def _lookup_r2(
    frame: pd.DataFrame,
    *,
    split_name: str,
    match_column: str,
    match_value: Any,
) -> float | str:
    if frame.empty or match_column not in frame.columns:
        return "unavailable"
    matched = frame[
        (frame["split_name"].astype(str) == split_name)
        & (frame[match_column].astype(str) == str(match_value))
    ]
    if matched.empty:
        return "unavailable"
    return _round_metric(_safe_float(matched.iloc[0].get("r2")))


def _depth_summary(depth: pd.DataFrame, *, split_name: str) -> str:
    if depth.empty:
        return "unavailable"
    group = depth[depth["split_name"].astype(str) == split_name].copy()
    if group.empty:
        return "unavailable"
    rmse = pd.to_numeric(group.get("rmse"), errors="coerce")
    r2 = pd.to_numeric(group.get("r2"), errors="coerce")
    return (
        f"depth_bins={len(group)}; "
        f"max_rmse={rmse.max():.6g}; "
        f"min_r2={r2.min():.6g}"
    )


def _map_qc_status(normalized_dir: Path, *, split_name: str) -> str:
    map_qc = _read_csv(normalized_dir / "map_qc_metrics.csv", required=False)
    if map_qc.empty:
        return "not_run"
    if "split_name" not in map_qc.columns:
        return "available"
    matched = map_qc[map_qc["split_name"].astype(str) == split_name]
    if matched.empty:
        return "not_run"
    if "map_qc_status" in matched.columns:
        value = matched.iloc[0].get("map_qc_status")
        return str(value) if pd.notna(value) and str(value) else "available"
    return "available"


def _c0_lookup(
    summaries: list[pd.DataFrame],
    *,
    c0_model_name: str,
) -> dict[str, tuple[float | None, float | None]]:
    lookup: dict[str, tuple[float | None, float | None]] = {}
    for frame in summaries:
        if frame.empty:
            continue
        c0_rows = frame[frame["model_name"].astype(str) == c0_model_name]
        for _, row in c0_rows.iterrows():
            lookup[str(row["split_name"])] = (
                _safe_float(row.get("r2")),
                _safe_float(row.get("skill_vs_train_mean")),
            )
    return lookup


def _apply_c0_deltas(
    frame: pd.DataFrame,
    *,
    c0: dict[str, tuple[float | None, float | None]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        payload = dict(row)
        base_r2, base_skill = c0.get(str(row["split_name"]), (None, None))
        r2 = _safe_float(row.get("r2"))
        skill = _safe_float(row.get("skill_vs_train_mean"))
        payload["delta_r2_vs_c0"] = _round_metric(
            None if base_r2 is None or r2 is None else r2 - base_r2
        )
        payload["delta_skill_vs_c0"] = _round_metric(
            None if base_skill is None or skill is None else skill - base_skill
        )
        rows.append(payload)
    return pd.DataFrame(rows, columns=COMPARISON_SUMMARY_COLUMNS)


def _summary_for_run(run: ComparisonRun) -> pd.DataFrame:
    normalized = Path(run.normalized_dir)
    split = _read_csv(normalized / "split_level_metrics.csv")
    keyband = _read_csv(normalized / "keyband_metrics.csv")
    slope = _read_csv(normalized / "slope_metrics.csv")
    depth = _read_csv(normalized / "depth_bin_metrics.csv", required=False)
    split = split[split["split_name"].map(_is_test_split)].copy()

    rows: list[dict[str, Any]] = []
    for _, row in split.iterrows():
        split_name = str(row["split_name"])
        payload: dict[str, Any] = {
            "model_name": run.model_name,
            "model_role": run.model_role,
            "comparison_family": run.comparison_family,
            "split_name": split_name,
            "n_samples": row.get("n_samples"),
            "n_observed_cells": row.get("n_observed_cells"),
            "rmse": row.get("rmse"),
            "mae": row.get("mae"),
            "bias": row.get("bias"),
            "r2": row.get("r2"),
            "r2_status": row.get("r2_status", "unavailable"),
            "skill_vs_train_mean": row.get("skill_vs_train_mean"),
            "delta_r2_vs_c0": "unavailable",
            "delta_skill_vs_c0": "unavailable",
            "depth_summary": _depth_summary(depth, split_name=split_name),
            "map_qc_status": _map_qc_status(normalized, split_name=split_name),
            "notes": row.get("notes", ""),
        }
        for band, column in KEYBAND_R2_COLUMNS.items():
            payload[column] = _lookup_r2(
                keyband,
                split_name=split_name,
                match_column="band_nm",
                match_value=band,
            )
        for slope_name, column in SLOPE_R2_COLUMNS.items():
            payload[column] = _lookup_r2(
                slope,
                split_name=split_name,
                match_column="slope_name",
                match_value=slope_name,
            )
        rows.append(payload)
    return pd.DataFrame(rows, columns=COMPARISON_SUMMARY_COLUMNS)


def build_comparison_summary(
    runs: list[ComparisonRun],
    *,
    c0_model_name: str,
) -> pd.DataFrame:
    summaries = [_summary_for_run(run) for run in runs]
    combined = (
        pd.concat(summaries, ignore_index=True)
        if summaries
        else pd.DataFrame(columns=COMPARISON_SUMMARY_COLUMNS)
    )
    c0 = _c0_lookup(summaries, c0_model_name=c0_model_name)
    combined = _apply_c0_deltas(combined, c0=c0)
    return combined.sort_values(["comparison_family", "model_name", "split_name"]).reset_index(
        drop=True
    )


def write_comparison_summary(frame: pd.DataFrame, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = frame.copy()
    for column in COMPARISON_SUMMARY_COLUMNS:
        if column not in payload.columns:
            payload[column] = "unavailable"
    payload = payload.loc[:, COMPARISON_SUMMARY_COLUMNS]
    payload.to_csv(out, index=False)
    return out


__all__ = [
    "COMPARISON_SUMMARY_COLUMNS",
    "ComparisonRun",
    "build_comparison_summary",
    "write_comparison_summary",
]
