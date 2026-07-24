"""Target-free dual-source diagnostics for the south-of-60 serving boundary."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from spva_ag.data.v2_complete_covariate_alignment import PHYSICAL_FEATURES
from spva_ag.data.v2_complete_covariates import derive_copernicus_thermodynamics


DUAL_SOURCE_LATITUDE_POLICY = "dual_source_transition_audit"


class South60TransitionAuditError(RuntimeError):
    """Raised when dual-source comparison evidence is incomplete or unsafe."""


def latitude_source_weight(
    latitude: Sequence[float] | np.ndarray,
    *,
    method: str,
    south_endpoint_degrees: float = -64.0,
    north_endpoint_degrees: float = -56.0,
) -> np.ndarray:
    """Return the Copernicus weight for a declared transition candidate.

    This helper only defines candidate weights for an audit.  It does not
    perform source blending or alter the frozen serving contract.
    """

    values = np.asarray(latitude, dtype=np.float64)
    if not np.isfinite(values).all():
        raise South60TransitionAuditError("candidate latitude is non-finite")
    if method == "current_hard_switch":
        return (values >= -60.0).astype(np.float64)
    if method != "cubic_smoothstep_candidate":
        raise South60TransitionAuditError("transition candidate is not recognized")
    if not (
        np.isfinite(south_endpoint_degrees)
        and np.isfinite(north_endpoint_degrees)
        and south_endpoint_degrees < -60.0 < north_endpoint_degrees
    ):
        raise South60TransitionAuditError("smoothstep endpoints do not straddle -60")
    unit = np.clip(
        (values - south_endpoint_degrees)
        / (north_endpoint_degrees - south_endpoint_degrees),
        0.0,
        1.0,
    )
    return unit * unit * (3.0 - 2.0 * unit)


def _assert_order(
    expected: np.ndarray,
    frame: pd.DataFrame,
    *,
    label: str,
) -> None:
    if "sample_id" not in frame:
        raise South60TransitionAuditError(f"{label} lacks sample_id")
    observed = frame["sample_id"].astype(str).to_numpy()
    if not np.array_equal(expected, observed):
        raise South60TransitionAuditError(f"{label} sample order drifted")


def _numeric(frame: pd.DataFrame, name: str) -> np.ndarray:
    if name not in frame:
        raise South60TransitionAuditError(f"comparison input lacks {name}")
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)


def build_dual_source_comparison(
    samples: pd.DataFrame,
    glorys: pd.DataFrame,
    aligned: pd.DataFrame,
    woa: pd.DataFrame,
) -> pd.DataFrame:
    """Build a pointwise Copernicus-minus-WOA comparison without blending."""

    required = {"sample_id", "datetime_utc", "latitude", "longitude", "depth_m"}
    if not required.issubset(samples) or samples["sample_id"].astype(str).duplicated().any():
        raise South60TransitionAuditError("audit samples are incomplete or duplicated")
    expected = samples["sample_id"].astype(str).to_numpy()
    for label, frame in (("GLORYS", glorys), ("aligned", aligned), ("WOA23", woa)):
        _assert_order(expected, frame, label=label)
    if "glorys_latitude_policy" not in glorys or not (
        glorys["glorys_latitude_policy"].astype(str) == DUAL_SOURCE_LATITUDE_POLICY
    ).all():
        raise South60TransitionAuditError("GLORYS dual-source audit policy is absent")
    latitude = _numeric(samples, "latitude")
    override = glorys.get("audit_south_of_60_override")
    if override is None or not np.array_equal(
        pd.Series(override).fillna(False).astype(bool).to_numpy(), latitude < -60.0
    ):
        raise South60TransitionAuditError("south-of-60 audit override evidence drifted")

    output = samples[
        ["sample_id", "datetime_utc", "latitude", "longitude", "depth_m"]
    ].copy()
    output["glorys_latitude_policy"] = DUAL_SOURCE_LATITUDE_POLICY
    for feature, column in PHYSICAL_FEATURES.items():
        source_column = f"{feature}_complete_source"
        if source_column not in aligned:
            raise South60TransitionAuditError(f"aligned input lacks {source_column}")
        source = aligned[source_column].astype(str).to_numpy()
        primary = _numeric(aligned, column)
        copernicus = np.where(
            np.char.startswith(source.astype(str), "copernicus_"),
            primary,
            np.nan,
        )
        woa23 = _numeric(woa, column)
        output[f"copernicus_{feature}"] = copernicus.astype(np.float32)
        output[f"woa23_{feature}"] = woa23.astype(np.float32)
        output[f"copernicus_minus_woa23_{feature}"] = (
            copernicus - woa23
        ).astype(np.float32)
        output[f"copernicus_{feature}_valid"] = np.isfinite(copernicus)
        output[f"woa23_{feature}_valid"] = np.isfinite(woa23)

    temperature = _numeric(output, "copernicus_temperature")
    salinity = _numeric(output, "copernicus_salinity")
    oxygen = _numeric(output, "copernicus_oxygen")
    thermodynamics = derive_copernicus_thermodynamics(
        practical_salinity=salinity,
        potential_temperature_c=temperature,
        depth_m=_numeric(samples, "depth_m"),
        latitude=latitude,
        longitude=_numeric(samples, "longitude"),
    )
    recomputed_aou = thermodynamics["oxygen_solubility_umol_kg"] - oxygen
    output["copernicus_aou_independently_recomputed"] = recomputed_aou.astype(
        np.float32
    )
    output["copernicus_aou_internal_residual"] = (
        _numeric(output, "copernicus_aou") - recomputed_aou
    ).astype(np.float32)
    output["copernicus_density_independently_recomputed_kg_m3"] = thermodynamics[
        "density_kg_m3"
    ].astype(np.float32)
    return output


def _distribution(values: np.ndarray) -> dict[str, Any]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {"count": 0}
    absolute = np.abs(finite)
    return {
        "count": int(len(finite)),
        "signed_p05": float(np.quantile(finite, 0.05)),
        "signed_p50": float(np.quantile(finite, 0.50)),
        "signed_p95": float(np.quantile(finite, 0.95)),
        "absolute_p50": float(np.quantile(absolute, 0.50)),
        "absolute_p95": float(np.quantile(absolute, 0.95)),
        "absolute_max": float(np.max(absolute)),
    }


def _latitude_records(frame: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    records = []
    latitude = _numeric(frame, "latitude")
    values = _numeric(frame, column)
    for value in sorted(set(latitude)):
        selected = np.isclose(latitude, value, rtol=0.0, atol=1.0e-9)
        records.append(
            {
                "latitude_degrees_north": float(value),
                **_distribution(values[selected]),
            }
        )
    return records


def _paired_boundary_distribution(
    frame: pd.DataFrame,
    column: str,
    *,
    south_latitude: float = -61.0,
    north_latitude: float = -59.0,
) -> dict[str, Any]:
    keys = ["datetime_utc", "depth_m", "longitude"]
    south = frame[np.isclose(_numeric(frame, "latitude"), south_latitude)].copy()
    north = frame[np.isclose(_numeric(frame, "latitude"), north_latitude)].copy()
    if south.empty or north.empty:
        return {"count": 0, "reason": "required_latitudes_absent"}
    merged = south[keys + [column]].merge(
        north[keys + [column]],
        on=keys,
        how="inner",
        suffixes=("_south", "_north"),
        validate="one_to_one",
    )
    difference = _numeric(merged, f"{column}_north") - _numeric(
        merged, f"{column}_south"
    )
    return {
        "south_latitude_degrees_north": south_latitude,
        "north_latitude_degrees_north": north_latitude,
        "definition": "north_minus_south_at_matched_month_depth_longitude",
        **_distribution(difference),
    }


def summarize_dual_source_comparison(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize source-family offsets and each family's -61/-59 gradient."""

    features: dict[str, Any] = {}
    for feature in PHYSICAL_FEATURES:
        difference = f"copernicus_minus_woa23_{feature}"
        features[feature] = {
            "copernicus_minus_woa23": _distribution(_numeric(frame, difference)),
            "offset_by_latitude": _latitude_records(frame, difference),
            "copernicus_boundary": _paired_boundary_distribution(
                frame, f"copernicus_{feature}"
            ),
            "woa23_boundary": _paired_boundary_distribution(
                frame, f"woa23_{feature}"
            ),
        }
    latitude = _numeric(frame, "latitude")
    candidate_weights = {
        "current_hard_switch": latitude_source_weight(
            latitude, method="current_hard_switch"
        ),
        "smoothstep_-64_-56": latitude_source_weight(
            latitude,
            method="cubic_smoothstep_candidate",
            south_endpoint_degrees=-64.0,
            north_endpoint_degrees=-56.0,
        ),
        "smoothstep_-62_-58": latitude_source_weight(
            latitude,
            method="cubic_smoothstep_candidate",
            south_endpoint_degrees=-62.0,
            north_endpoint_degrees=-58.0,
        ),
    }
    return {
        "rows": int(len(frame)),
        "features": features,
        "copernicus_aou_internal_residual": _distribution(
            _numeric(frame, "copernicus_aou_internal_residual")
        ),
        "candidate_weight_support": {
            name: {
                "minimum": float(np.min(weight)),
                "maximum": float(np.max(weight)),
                "interior_count": int(((weight > 0.0) & (weight < 1.0)).sum()),
            }
            for name, weight in candidate_weights.items()
        },
        "candidate_weights_are_diagnostic_only": True,
        "source_values_blended": False,
        "serving_contract_changed": False,
        "target_values_read": False,
        "formal_test_values_read": False,
        "training_performed": False,
        "e16_performed": False,
        "e23_performed": False,
    }


__all__ = [
    "DUAL_SOURCE_LATITUDE_POLICY",
    "South60TransitionAuditError",
    "build_dual_source_comparison",
    "latitude_source_weight",
    "summarize_dual_source_comparison",
]
