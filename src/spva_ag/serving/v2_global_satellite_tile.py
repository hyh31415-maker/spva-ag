"""Reuse the frozen satellite selector for target-free serving tiles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from spva_ag.models.spva_ag_v1 import DEFAULT_OPTICAL_FEATURES


class GlobalSatelliteTileError(RuntimeError):
    """Raised when satellite source selection or sample identity drifts."""


@dataclass(frozen=True)
class SatelliteTileResult:
    """Target-free satellite features and aggregate source-read evidence."""

    frame: pd.DataFrame
    months: tuple[str, ...]
    verified_files: int
    verified_bytes: int
    bundle_count: int


def _validate_backend(backend: Any) -> None:
    if tuple(getattr(backend, "FINAL_OPTICAL_FEATURES", ())) != tuple(
        DEFAULT_OPTICAL_FEATURES
    ):
        raise GlobalSatelliteTileError("satellite final feature order drifted")
    safety = getattr(backend, "FROZEN_SAFETY", None)
    if not isinstance(safety, dict) or any(
        safety.get(name) is not False
        for name in (
            "target_values_may_be_read",
            "formal_test_values_may_be_read",
            "training_allowed",
            "e16_allowed",
            "e23_allowed",
            "internet_required",
            "proxy_endpoint_may_be_persisted",
        )
    ):
        raise GlobalSatelliteTileError("satellite backend safety contract drifted")
    for name in (
        "materialize_exact_month_state",
        "materialize_climatology_state",
        "finalize_climatology_state",
    ):
        if not callable(getattr(backend, name, None)):
            raise GlobalSatelliteTileError(f"satellite backend lacks {name}")


def sample_satellite_global_tile(
    samples: pd.DataFrame,
    *,
    backend: Any,
    bundles: Mapping[tuple[str, str], Any],
    calibration: Mapping[str, Any],
    materialization: Mapping[str, Any],
    public_root: Path,
    climatology_path: Path,
    coordinate_atol_degrees: float,
) -> SatelliteTileResult:
    """Run exact-month selection and only then the frozen MODIS climatology."""

    _validate_backend(backend)
    required = {
        "sample_index",
        "sample_id",
        "datetime_utc",
        "latitude",
        "longitude",
    }
    if not required.issubset(samples):
        raise GlobalSatelliteTileError("tile samples lack satellite fields")
    ordered = samples.sort_values("sample_index").reset_index(drop=True).copy()
    expected_index = np.arange(len(ordered), dtype=np.int64)
    if (
        ordered["sample_id"].astype(str).duplicated().any()
        or not np.array_equal(
            ordered["sample_index"].to_numpy(dtype=np.int64), expected_index
        )
    ):
        raise GlobalSatelliteTileError("tile satellite sample identity/order drifted")
    datetime = pd.to_datetime(ordered["datetime_utc"], utc=True, errors="coerce")
    if datetime.isna().any():
        raise GlobalSatelliteTileError("tile satellite datetime is missing")
    sample_month = datetime.dt.strftime("%Y-%m")
    if bool(((sample_month < "1993-01") | (sample_month > "2025-12")).any()):
        raise GlobalSatelliteTileError("tile satellite month is outside frozen scope")
    ordered["sample_month"] = sample_month
    months = tuple(sorted(sample_month.unique()))
    verified_parents: set[str] = set()
    coordinate_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    completed: list[pd.DataFrame] = []
    verified_files = 0
    verified_bytes = 0
    bundle_count = 0
    for month in months:
        positions = ordered["sample_month"] == month
        month_samples = ordered.loc[positions].copy()
        exact_state, verification = backend.materialize_exact_month_state(
            month_samples,
            month=month,
            bundles=bundles,
            calibration=calibration,
            materialization=materialization,
            public_root=public_root,
            verified_parents=verified_parents,
            coordinate_cache=coordinate_cache,
            coordinate_atol_degrees=float(coordinate_atol_degrees),
        )
        if set(verification) != {"verified_files", "verified_bytes", "bundles"}:
            raise GlobalSatelliteTileError("satellite verification evidence drifted")
        verified_files += int(verification["verified_files"])
        verified_bytes += int(verification["verified_bytes"])
        bundle_count += int(verification["bundles"])
        climate_state = backend.materialize_climatology_state(
            exact_state,
            calendar_month=int(month[-2:]),
            climatology_path=climatology_path,
            materialization=materialization,
            coordinate_atol_degrees=float(coordinate_atol_degrees),
        )
        completed.append(backend.finalize_climatology_state(climate_state))
    if not completed:
        raise GlobalSatelliteTileError("satellite tile has no completed month")
    frame = (
        pd.concat(completed, ignore_index=True)
        .sort_values("sample_index")
        .reset_index(drop=True)
    )
    if (
        not np.array_equal(frame["sample_index"].to_numpy(dtype=np.int64), expected_index)
        or not np.array_equal(
            frame["sample_id"].astype(str).to_numpy(),
            ordered["sample_id"].astype(str).to_numpy(),
        )
    ):
        raise GlobalSatelliteTileError("satellite final sample order drifted")
    required_output = {
        "sample_id",
        *DEFAULT_OPTICAL_FEATURES,
        "satellite_available",
        "satellite_gapfill_level",
        "satellite_high_risk_gapfill_flag",
        "satellite_source_year_count",
        "par_available",
        "par_gapfill_level",
        "par_high_risk_gapfill_flag",
        "par_source_year_count",
    }
    if not required_output.issubset(frame):
        raise GlobalSatelliteTileError("satellite final feature/QC set drifted")
    if any("target" in str(name).lower() for name in frame.columns):
        raise GlobalSatelliteTileError("target-like satellite output is forbidden")
    return SatelliteTileResult(
        frame=frame,
        months=months,
        verified_files=verified_files,
        verified_bytes=verified_bytes,
        bundle_count=bundle_count,
    )


__all__ = [
    "GlobalSatelliteTileError",
    "SatelliteTileResult",
    "sample_satellite_global_tile",
]
