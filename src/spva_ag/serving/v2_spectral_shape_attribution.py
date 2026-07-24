"""Target-free attribution of promoted-ensemble spectral-shape diagnostics.

The deployed SPVA-Ag v2 predictor takes the pointwise median across three
members at every wavelength.  This module separates spectral irregularity
already present in individual members from irregularity associated with a
change in the member supplying that pointwise median.  It consumes predictions
only, never observations or formal-test targets, and returns JSON-safe aggregate
statistics rather than row-level spectra.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


DEFAULT_THRESHOLDS: tuple[float, ...] = (0.12, 0.2, 0.5, 1.0, 1.5, 2.0)
QUANTILES: tuple[float, ...] = (0.0, 0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 1.0)
REPRESENTATIVE_SELECTION: tuple[tuple[str, int], ...] = (
    ("pointwise_median_max_adjacent_log_delta", 2),
    ("pointwise_median_max_abs_second_log_difference", 2),
    ("member_max_adjacent_log_delta", 3),
    ("ensemble_max_log_range", 1),
)


class SpectralShapeAttributionError(RuntimeError):
    """Raised when member predictions cannot support the attribution audit."""


def _quantile_key(value: float) -> str:
    return f"p{int(round(value * 1000)):04d}"


def _quantiles(values: np.ndarray) -> dict[str, float | None]:
    finite = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {_quantile_key(value): None for value in QUANTILES}
    observed = np.quantile(finite, QUANTILES)
    return {
        _quantile_key(quantile): float(value)
        for quantile, value in zip(QUANTILES, observed, strict=True)
    }


def _threshold_key(value: float) -> str:
    return f"gt_{value:g}".replace(".", "p")


def _fraction(numerator: np.ndarray, denominator: np.ndarray | None = None) -> float | None:
    selected = np.asarray(numerator, dtype=bool)
    if denominator is None:
        return float(np.mean(selected)) if selected.size else None
    eligible = np.asarray(denominator, dtype=bool)
    if eligible.shape != selected.shape:
        raise SpectralShapeAttributionError("fraction masks are misaligned")
    count = int(eligible.sum())
    return float((selected & eligible).sum() / count) if count else None


def _member_summary(
    adjacent: np.ndarray,
    labels: tuple[str, ...],
    thresholds: tuple[float, ...],
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for index, label in enumerate(labels):
        delta = adjacent[index]
        absolute = np.abs(delta)
        curvature = np.diff(delta, axis=1)
        summaries[label] = {
            "max_abs_adjacent_log_delta_quantiles": _quantiles(
                np.max(absolute, axis=1)
            ),
            "nondecreasing_pair_fraction_quantiles": _quantiles(
                np.mean(delta >= 0.0, axis=1)
            ),
            "max_abs_second_log_difference_quantiles": _quantiles(
                np.max(np.abs(curvature), axis=1)
            ),
            "first_difference_sign_reversal_fraction_quantiles": _quantiles(
                np.mean(delta[:, 1:] * delta[:, :-1] < 0.0, axis=1)
            ),
            "thresholds": {
                _threshold_key(threshold): {
                    "pair_fraction": _fraction(absolute > threshold),
                    "row_any_fraction": _fraction(
                        np.any(absolute > threshold, axis=1)
                    ),
                }
                for threshold in thresholds
            },
        }
    return summaries


def attribute_pointwise_median_spectral_shape(
    member_log: np.ndarray,
    wavelengths: np.ndarray,
    *,
    member_labels: Sequence[str] | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Return aggregate member-versus-pointwise-median shape attribution.

    ``member_log`` has axes ``member, row, wavelength``.  Exactly three members
    are required because that is the frozen promoted ensemble.  Selector-switch
    statistics exclude pairs touching an exact median tie in their tie-excluded
    variants.
    """

    values = np.asarray(member_log, dtype=np.float32)
    wave = np.asarray(wavelengths)
    if values.ndim != 3 or values.shape[0] != 3:
        raise SpectralShapeAttributionError(
            "member predictions require the frozen three-member ensemble"
        )
    if values.shape[1] < 1 or values.shape[2] < 3 or wave.ndim != 1:
        raise SpectralShapeAttributionError("member prediction shape is insufficient")
    if values.shape[2] != len(wave) or not np.all(np.diff(wave.astype(float)) > 0.0):
        raise SpectralShapeAttributionError("wavelength coordinates are misaligned")
    if not np.isfinite(values).all():
        raise SpectralShapeAttributionError("member predictions contain nonfinite values")

    threshold_values = tuple(float(value) for value in thresholds)
    if (
        not threshold_values
        or any(not np.isfinite(value) or value <= 0.0 for value in threshold_values)
        or tuple(sorted(set(threshold_values))) != threshold_values
    ):
        raise SpectralShapeAttributionError(
            "thresholds must be unique, finite, positive, and increasing"
        )
    labels = (
        tuple(str(value) for value in member_labels)
        if member_labels is not None
        else tuple(f"member_{index}" for index in range(values.shape[0]))
    )
    if len(labels) != values.shape[0] or len(set(labels)) != len(labels) or any(
        not value.strip() for value in labels
    ):
        raise SpectralShapeAttributionError("member labels are absent or non-unique")

    member_adjacent = np.diff(values, axis=2)
    median_log = np.median(values, axis=0).astype(np.float32)
    median_adjacent = np.diff(median_log, axis=1)
    median_absolute = np.abs(median_adjacent)
    max_member_absolute = np.max(np.abs(member_adjacent), axis=0)
    amplification = median_absolute - max_member_absolute
    member_second = np.diff(member_adjacent, axis=2)
    median_second = np.diff(median_adjacent, axis=1)
    median_second_absolute = np.abs(median_second)
    max_member_second_absolute = np.max(np.abs(member_second), axis=0)
    curvature_amplification = median_second_absolute - max_member_second_absolute

    # Avoid an int64 argsort cube: the largest pilot group contains about
    # 44 million row-wavelength cells.  Stable lowest-index selection among
    # exact ties reproduces the deployed three-member median with bounded RAM.
    selector = np.full(median_log.shape, 2, dtype=np.uint8)
    selector[values[1] == median_log] = 1
    selector[values[0] == median_log] = 0
    median_match_count = np.zeros(median_log.shape, dtype=np.uint8)
    for index in range(3):
        median_match_count += values[index] == median_log
    median_tie = median_match_count > 1
    selector_switch = selector[:, 1:] != selector[:, :-1]
    reliable_pair = ~median_tie[:, 1:] & ~median_tie[:, :-1]
    switch_adjacent_triplet = selector_switch[:, 1:] | selector_switch[:, :-1]
    reliable_triplet = (
        ~median_tie[:, 2:] & ~median_tie[:, 1:-1] & ~median_tie[:, :-2]
    )
    switch_row_fraction = np.mean(selector_switch, axis=1)
    reliable_switch_row_fraction = np.divide(
        np.sum(selector_switch & reliable_pair, axis=1),
        np.sum(reliable_pair, axis=1),
        out=np.full(values.shape[1], np.nan, dtype=np.float64),
        where=np.sum(reliable_pair, axis=1) > 0,
    )

    threshold_summary: dict[str, Any] = {}
    for threshold in threshold_values:
        exceed = median_absolute > threshold
        reliable_exceed = exceed & reliable_pair
        threshold_summary[_threshold_key(threshold)] = {
            "median_pair_fraction": _fraction(exceed),
            "median_row_any_fraction": _fraction(np.any(exceed, axis=1)),
            "switch_pair_fraction_among_exceedances": _fraction(
                selector_switch, exceed
            ),
            "tie_excluded_switch_pair_fraction_among_exceedances": _fraction(
                selector_switch, reliable_exceed
            ),
            "positive_amplification_pair_fraction_among_exceedances": _fraction(
                amplification > np.float32(1.0e-6), exceed
            ),
        }

    selector_counts = {
        labels[index]: int(np.sum(selector == index))
        for index in range(values.shape[0])
    }
    return {
        "status": "target_free_pointwise_median_spectral_shape_attribution_valid",
        "member_count": int(values.shape[0]),
        "row_count": int(values.shape[1]),
        "wavelength_count": int(values.shape[2]),
        "wavelength_start_nm": float(wave[0]),
        "wavelength_end_nm": float(wave[-1]),
        "member_labels": list(labels),
        "member_summaries": _member_summary(
            member_adjacent, labels, threshold_values
        ),
        "pointwise_median": {
            "max_abs_adjacent_log_delta_quantiles": _quantiles(
                np.max(median_absolute, axis=1)
            ),
            "nondecreasing_pair_fraction_quantiles": _quantiles(
                np.mean(median_adjacent >= 0.0, axis=1)
            ),
            "max_abs_second_log_difference_quantiles": _quantiles(
                np.max(median_second_absolute, axis=1)
            ),
            "first_difference_sign_reversal_fraction_quantiles": _quantiles(
                np.mean(
                    median_adjacent[:, 1:] * median_adjacent[:, :-1] < 0.0,
                    axis=1,
                )
            ),
            "thresholds": threshold_summary,
        },
        "selector": {
            "median_member_cell_counts": selector_counts,
            "median_tie_cell_fraction": _fraction(median_tie),
            "selector_switch_pair_fraction": _fraction(selector_switch),
            "tie_excluded_selector_switch_pair_fraction": _fraction(
                selector_switch, reliable_pair
            ),
            "row_switch_fraction_quantiles": _quantiles(switch_row_fraction),
            "tie_excluded_row_switch_fraction_quantiles": _quantiles(
                reliable_switch_row_fraction
            ),
            "switch_pair_abs_delta_quantiles": _quantiles(
                median_absolute[selector_switch]
            ),
            "tie_excluded_switch_pair_abs_delta_quantiles": _quantiles(
                median_absolute[selector_switch & reliable_pair]
            ),
            "non_switch_pair_abs_delta_quantiles": _quantiles(
                median_absolute[~selector_switch]
            ),
            "switch_adjacent_triplet_fraction": _fraction(switch_adjacent_triplet),
            "tie_excluded_switch_adjacent_triplet_fraction": _fraction(
                switch_adjacent_triplet, reliable_triplet
            ),
            "switch_adjacent_abs_second_difference_quantiles": _quantiles(
                median_second_absolute[switch_adjacent_triplet]
            ),
            "tie_excluded_switch_adjacent_abs_second_difference_quantiles": _quantiles(
                median_second_absolute[switch_adjacent_triplet & reliable_triplet]
            ),
            "non_switch_adjacent_abs_second_difference_quantiles": _quantiles(
                median_second_absolute[~switch_adjacent_triplet]
            ),
        },
        "amplification_over_largest_member_jump": {
            "quantiles": _quantiles(amplification),
            "positive_pair_fraction": _fraction(amplification > np.float32(1.0e-6)),
        },
        "curvature_amplification_over_largest_member_second_difference": {
            "quantiles": _quantiles(curvature_amplification),
            "positive_triplet_fraction": _fraction(
                curvature_amplification > np.float32(1.0e-6)
            ),
            "positive_triplet_fraction_at_selector_switch": _fraction(
                curvature_amplification > np.float32(1.0e-6),
                switch_adjacent_triplet,
            ),
        },
        "target_values_read": False,
        "formal_test_values_read": False,
        "training_performed": False,
        "e16_performed": False,
        "e23_performed": False,
        "full_prediction_spectrum_persisted": False,
        "scientific_diagnostics_are_release_gates": False,
    }


def select_spectral_shape_representatives(
    member_log: np.ndarray,
    wavelengths: np.ndarray,
    *,
    member_labels: Sequence[str] | None = None,
    maximum_rows: int = 8,
) -> list[dict[str, Any]]:
    """Select a bounded, deterministic set of target-free diagnostic spectra."""

    values = np.asarray(member_log, dtype=np.float32)
    wave = np.asarray(wavelengths)
    # Reuse the complete validation contract before any row-level values are
    # selected for the bounded private diagnostic artifact.
    attribution = attribute_pointwise_median_spectral_shape(
        values,
        wave,
        member_labels=member_labels,
    )
    labels = tuple(str(value) for value in attribution["member_labels"])
    if maximum_rows != sum(count for _, count in REPRESENTATIVE_SELECTION):
        raise SpectralShapeAttributionError(
            "representative maximum must equal the frozen eight-row selection"
        )

    median = np.median(values, axis=0).astype(np.float32)
    median_adjacent = np.diff(median, axis=1)
    member_adjacent = np.diff(values, axis=2)
    candidates: list[tuple[str, str | None, np.ndarray, int]] = [
        (
            "pointwise_median_max_adjacent_log_delta",
            None,
            np.max(np.abs(median_adjacent), axis=1),
            2,
        ),
        (
            "pointwise_median_max_abs_second_log_difference",
            None,
            np.max(np.abs(np.diff(median_adjacent, axis=1)), axis=1),
            2,
        ),
    ]
    for index, label in enumerate(labels):
        candidates.append(
            (
                "member_max_adjacent_log_delta",
                label,
                np.max(np.abs(member_adjacent[index]), axis=1),
                1,
            )
        )
    candidates.append(
        (
            "ensemble_max_log_range",
            None,
            np.max(np.max(values, axis=0) - np.min(values, axis=0), axis=1),
            1,
        )
    )

    selected: set[int] = set()
    output: list[dict[str, Any]] = []
    for criterion, member_label, score, count in candidates:
        order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
        accepted = 0
        for row_index in order:
            index = int(row_index)
            if index in selected:
                continue
            selected.add(index)
            output.append(
                {
                    "selection_rank": len(output) + 1,
                    "criterion": criterion,
                    "criterion_member": member_label,
                    "criterion_score": float(score[index]),
                    "serving_subset_row_index": index,
                    "wavelength_nm": wave.astype(float).tolist(),
                    "member_log_ag": {
                        label: values[member_index, index].astype(float).tolist()
                        for member_index, label in enumerate(labels)
                    },
                    "pointwise_median_log_ag": median[index].astype(float).tolist(),
                }
            )
            accepted += 1
            if accepted == count:
                break
        if accepted != count:
            raise SpectralShapeAttributionError(
                "insufficient unique rows for representative selection"
            )
    if len(output) != maximum_rows:
        raise SpectralShapeAttributionError("representative row count drifted")
    return output


__all__ = [
    "DEFAULT_THRESHOLDS",
    "QUANTILES",
    "REPRESENTATIVE_SELECTION",
    "SpectralShapeAttributionError",
    "attribute_pointwise_median_spectral_shape",
    "select_spectral_shape_representatives",
]
