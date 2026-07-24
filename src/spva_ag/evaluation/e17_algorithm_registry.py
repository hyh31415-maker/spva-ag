"""Sanitized E17 published-algorithm eligibility registry.

This module deliberately contains no retrieval implementation and reads no data.
It freezes literature-derived eligibility decisions before any formal replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


EligibilityStatus = Literal[
    "preregistered_common_support",
    "blocked_missing_input",
    "blocked_upstream_chain",
    "blocked_primary_source_ambiguity",
]

FORMAL_REPLAY_LOCKED = True
TARGET_WAVELENGTH_RANGE_NM = (275, 500)

# Native, untransformed values must be recovered and checked before execution.
# These names describe the source quantities, not model-standardized features.
REGISTERED_NATIVE_INPUTS = frozenset(
    {
        "Rrs_412_sr-1",
        "Rrs_443_sr-1",
        "Rrs_488_sr-1",
        "Rrs_531_sr-1",
        "Rrs_547_sr-1",
        "Rrs_555_sr-1",
        "Rrs_667_sr-1",
        "Kd_490_m-1",
    }
)

FORBIDDEN_INPUT_TOKENS = frozenset(
    {
        "DOC",
        "POC",
        "TOC",
        "DIC",
        "TIC",
        "observed_ag",
        "observed_slope",
        "measured_CDOM",
    }
)


@dataclass(frozen=True)
class PublishedAlgorithmCandidate:
    candidate_id: str
    citation: str
    doi: str
    algorithm_name: str
    status: EligibilityStatus
    target_definition: str
    required_native_inputs: tuple[str, ...]
    output_wavelengths_nm: tuple[int, ...]
    output_units: str
    calibration_domain: str
    coefficient_authority: str
    license_status: str
    blockers: tuple[str, ...]


CANDIDATES = (
    PublishedAlgorithmCandidate(
        candidate_id="aurin2018_modis_mlr_ag",
        citation="Aurin, Mannino, and Lary (2018), Applied Sciences 8, 2687",
        doi="10.3390/app8122687",
        algorithm_name="GOCAD MODIS MLR ag(lambda)",
        status="preregistered_common_support",
        target_definition="CDOM absorption ag(lambda)",
        required_native_inputs=(
            "Rrs_443_sr-1",
            "Rrs_488_sr-1",
            "Rrs_531_sr-1",
            "Rrs_547_sr-1",
        ),
        output_wavelengths_nm=(275, 355, 380, 412, 443, 488),
        output_units="m-1",
        calibration_domain="global GOCAD; surface ocean; MODIS-specific MLR",
        coefficient_authority="paper Equation 8 and Table 3 (MODIS rows)",
        license_status="paper CC BY 4.0; no separate reference-code license located",
        blockers=(
            "native raw Rrs unit/parity check remains required",
            "paper 99th-percentile native thresholds must be frozen as native QC",
            "formal replay and target access remain locked",
        ),
    ),
    PublishedAlgorithmCandidate(
        candidate_id="cao2015_seacdom",
        citation="Cao and Miller (2015), JGR Oceans 120, 496-516",
        doi="10.1002/2014JC010241",
        algorithm_name="SeaCDOM",
        status="blocked_missing_input",
        target_definition="CDOM absorption spectrum ag(lambda)",
        required_native_inputs=(
            "Rrs_412_sr-1",
            "Rrs_443_sr-1",
            "Rrs_490_sr-1",
            "Rrs_510_sr-1",
            "Rrs_555_sr-1",
            "Rrs_670_sr-1",
        ),
        output_wavelengths_nm=tuple(range(275, 451)),
        output_units="m-1",
        calibration_domain="marine waters; SeaWiFS-band PCA/cluster/MLR",
        coefficient_authority="paper Appendix A and PCA/cluster/MLR tables",
        license_status="publisher terms; no reusable reference-code license located",
        blockers=(
            "native 490, 510, and 670 nm Rrs are absent from the feature registry",
            "nearest-band substitution is prohibited",
        ),
    ),
    PublishedAlgorithmCandidate(
        candidate_id="swan2013_uv_cdom",
        citation="Swan et al. (2013), Remote Sensing of Environment 136, 277-285",
        doi="10.1016/j.rse.2013.05.009",
        algorithm_name="global UV CDOM model",
        status="blocked_upstream_chain",
        target_definition="CDOM absorption ag(lambda) from GSM aCDM(443)",
        required_native_inputs=("GSM_aCDM_443_m-1",),
        output_wavelengths_nm=tuple(range(325, 413)),
        output_units="m-1",
        calibration_domain="global Case-I/open-ocean surface waters",
        coefficient_authority="paper Equations 5-6",
        license_status="publisher copyright; no reference-code license located",
        blockers=(
            "GSM aCDM(443) is not a registered predictor",
            "measured ag/adg cannot substitute for the missing upstream retrieval",
            "target is only 325-412 nm and assumes open-ocean applicability",
        ),
    ),
    PublishedAlgorithmCandidate(
        candidate_id="bonelli2021_cdom_kd2",
        citation="Bonelli et al. (2021), Remote Sensing of Environment 265, 112637",
        doi="10.1016/j.rse.2021.112637",
        algorithm_name="CDOM-KD2",
        status="blocked_upstream_chain",
        target_definition="CDOM absorption acdom(443)",
        required_native_inputs=("spectral_Kd_chain",),
        output_wavelengths_nm=(443,),
        output_units="m-1",
        calibration_domain="global ocean, including oligotrophic waters",
        coefficient_authority="paper model equations and native Kd inversion chain",
        license_status="open-access paper under publisher-listed CC terms; code license unresolved",
        blockers=(
            "registry provides Kd490 only, not the required spectral Kd inversion chain",
            "single-band output cannot support spectral-slope comparison",
        ),
    ),
    PublishedAlgorithmCandidate(
        candidate_id="dong2013_qaa_ag",
        citation="Dong, Shang, and Lee (2013), Remote Sensing of Environment 128, 259-267",
        doi="10.1016/j.rse.2012.10.013",
        algorithm_name="QAA-v5 CDOM partitioning extension",
        status="blocked_primary_source_ambiguity",
        target_definition="CDOM absorption ag(lambda)",
        required_native_inputs=("QAA_v5_native_Rrs_chain",),
        output_wavelengths_nm=tuple(range(300, 501)),
        output_units="m-1",
        calibration_domain="South China Sea/Taiwan Strait plus NOMAD assessment",
        coefficient_authority="paper Table 2 and Equations 7-12 plus QAA-v5 authority",
        license_status="publisher copyright; no reference-code license located",
        blockers=(
            "exact sensor-specific QAA-v5 upstream constants and band mapping must be frozen",
            "OCR is not authority for coefficient transcription",
            "no implementation is allowed until an independent paper/PDF equation audit passes",
        ),
    ),
    PublishedAlgorithmCandidate(
        candidate_id="liu2024_uvae",
        citation="Liu et al. (2024), ISPRS JPRS 214, 104-118",
        doi="10.1016/j.isprsjprs.2024.05.026",
        algorithm_name="UV absorption extrapolation (UVAE)",
        status="blocked_primary_source_ambiguity",
        target_definition="CDOM absorption anchors and UV-visible spectrum",
        required_native_inputs=("independently_retrieved_ag_443_chain",),
        output_wavelengths_nm=(275, 295, 330, 380, 443),
        output_units="m-1",
        calibration_domain="global surface observations (<30 m); MODIS-Aqua application",
        coefficient_authority="paper equations/tables for three-Gaussian extrapolation",
        license_status="publisher copyright; author reports software contribution, code license unresolved",
        blockers=(
            "the upstream ag(443) retrieval chain is not frozen",
            "all Gaussian coefficients, transforms, and native QC require primary-source audit",
            "measured ag(443) is prohibited as a substitute",
        ),
    ),
)


def validate_registry() -> None:
    """Fail closed if the preregistration violates scope or leakage boundaries."""

    if not FORMAL_REPLAY_LOCKED:
        raise ValueError("E17 formal replay must remain locked during eligibility work")
    ids = [candidate.candidate_id for candidate in CANDIDATES]
    dois = [candidate.doi.lower() for candidate in CANDIDATES]
    if len(ids) != len(set(ids)) or len(dois) != len(set(dois)):
        raise ValueError("candidate ids and DOIs must be unique")

    low, high = TARGET_WAVELENGTH_RANGE_NM
    for candidate in CANDIDATES:
        if not candidate.output_wavelengths_nm:
            raise ValueError(f"{candidate.candidate_id} has no registered output support")
        if any(not low <= wavelength <= high for wavelength in candidate.output_wavelengths_nm):
            raise ValueError(f"{candidate.candidate_id} has output outside the target window")
        joined_inputs = " ".join(candidate.required_native_inputs)
        if any(token.lower() in joined_inputs.lower() for token in FORBIDDEN_INPUT_TOKENS):
            raise ValueError(f"{candidate.candidate_id} registers a forbidden input")
        if candidate.status == "preregistered_common_support":
            missing = set(candidate.required_native_inputs) - REGISTERED_NATIVE_INPUTS
            if missing:
                raise ValueError(
                    f"{candidate.candidate_id} preregistered with unavailable inputs: {sorted(missing)}"
                )


validate_registry()
