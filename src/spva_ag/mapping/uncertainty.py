"""Fail-closed boundary for the retired v1 aggregate-RMSE interval heuristic."""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn


E23_STATUS = "unavailable_no_independent_calibration_partition"


class ProductUncertaintyUnavailableError(RuntimeError):
    """Raised when retired v1 interval-generation code is invoked."""


def _raise_unavailable() -> NoReturn:
    raise ProductUncertaintyUnavailableError(
        "SPVA-Ag v1 calibrated prediction intervals are unavailable: "
        f"E23 status is {E23_STATUS}. The historical aggregate-RMSE-derived "
        "interval heuristic is invalid_for_confirmatory_coverage and cannot "
        "be built or written into a current product."
    )


def build_wavelength_uncertainty_lookup(
    operational_metrics_path: str | Path,
    strict_stress_metrics_path: str | Path,
    output_lookup_path: str | Path,
    report_dir: str | Path,
    *,
    command: str,
    lookup_name: str,
    split: str = "test",
    half_width_multiplier: float = 1.96,
) -> NoReturn:
    """Reject construction of the retired aggregate-RMSE interval lookup."""

    del (
        operational_metrics_path,
        strict_stress_metrics_path,
        output_lookup_path,
        report_dir,
        command,
        lookup_name,
        split,
        half_width_multiplier,
    )
    _raise_unavailable()


def apply_uncertainty_lookup_to_product(
    product_path: str | Path,
    lookup_path: str | Path,
    output_product_path: str | Path,
    report_dir: str | Path,
    *,
    command: str,
    product_candidate: str,
) -> NoReturn:
    """Reject writing retired interval variables into a current product."""

    del (
        product_path,
        lookup_path,
        output_product_path,
        report_dir,
        command,
        product_candidate,
    )
    _raise_unavailable()


__all__ = [
    "E23_STATUS",
    "ProductUncertaintyUnavailableError",
    "apply_uncertainty_lookup_to_product",
    "build_wavelength_uncertainty_lookup",
]
