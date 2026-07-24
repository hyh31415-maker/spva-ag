"""Lightweight loader for the compact, target-free global static authority."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from spva_ag.data.v2_complete_covariates import CompleteCovariateError
from spva_ag.data.v2_complete_static_covariates import (
    StaticGridAuthority,
    validate_static_grid_authority,
)


class GlobalStaticAuthorityError(RuntimeError):
    """Raised when the compact static authority structure drifts."""


def load_static_serving_authority(path: Path) -> StaticGridAuthority:
    """Load the compact exact authority derived from the frozen GEBCO stream."""

    with h5py.File(path, "r") as handle:
        expected = {
            "base_depth_weighted_sum",
            "base_ocean_weight",
            "coast_flat_indices",
        }
        if set(handle.keys()) != expected:
            raise GlobalStaticAuthorityError(
                "static serving authority dataset set drifted"
            )
        base_sum = np.asarray(handle["base_depth_weighted_sum"][:], dtype=np.float64)
        base_weight = np.asarray(handle["base_ocean_weight"][:], dtype=np.float64)
        coast = np.asarray(handle["coast_flat_indices"][:], dtype=np.int64)
        native_rows = int(handle.attrs.get("native_rows_read", -1))
        native_cells = int(handle.attrs.get("native_cells_read", -1))
    if (
        base_sum.shape != (180, 360)
        or base_weight.shape != (180, 360)
        or coast.ndim != 1
        or coast.size == 0
        or np.any(np.diff(coast) <= 0)
        or native_rows != 43_200
        or native_cells != 43_200 * 86_400
    ):
        raise GlobalStaticAuthorityError("static serving authority structure drifted")
    authority = StaticGridAuthority(
        base_depth_weighted_sum=base_sum,
        base_ocean_weight=base_weight,
        coast_flat_indices=coast,
        native_rows_read=native_rows,
        native_cells_read=native_cells,
    )
    try:
        validate_static_grid_authority(authority)
    except CompleteCovariateError as exc:
        raise GlobalStaticAuthorityError(
            "static serving authority failed physical plausibility validation"
        ) from exc
    return authority


__all__ = ["GlobalStaticAuthorityError", "load_static_serving_authority"]
