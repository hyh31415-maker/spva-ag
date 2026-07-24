"""Metadata-only protocol primitives for E16 external blind discovery.

This module intentionally contains no target reader or evaluator. It makes the
current discovery boundary executable without acquiring or reading new target
values. BCO-DMO 927300 is permanently excluded from E16 external-blind or
independent-evidence use and is governed only as a quarantined v2 training
candidate. E16 remains open for a genuinely new external dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Iterable, Mapping


class E16ProtocolError(ValueError):
    """Raised when a discovery record crosses the E16 blind boundary."""


class E16FormalEvaluationLocked(RuntimeError):
    """Raised for every formal-evaluation request in the discovery package."""


PERMANENTLY_EXCLUDED_927300_DATASET_IDENTIFIERS = frozenset(
    {"927300", "927300-v1", "bco-dmo-927300", "bco-dmo-927300-v1"}
)
PERMANENTLY_EXCLUDED_927300_DOI = "10.26008/1912/bco-dmo.927300.1"


def _normalize_927300_identifier(value: Any) -> str:
    normalized = str(value).strip().casefold().replace("_", "-").rstrip("/")
    for prefix in ("doi:", "https://doi.org/", "http://doi.org/"):
        if normalized.startswith(prefix):
            normalized = normalized.removeprefix(prefix)
            break
    return normalized


def _is_permanently_excluded_927300_identity(
    *, dataset_identifier: Any = "", doi_or_accession: Any = ""
) -> bool:
    dataset = _normalize_927300_identifier(dataset_identifier)
    accession = _normalize_927300_identifier(doi_or_accession)
    return (
        dataset in PERMANENTLY_EXCLUDED_927300_DATASET_IDENTIFIERS
        or accession in PERMANENTLY_EXCLUDED_927300_DATASET_IDENTIFIERS
        or accession == PERMANENTLY_EXCLUDED_927300_DOI
    )


def _is_numeric_string(value: str) -> bool:
    try:
        float(value.strip())
    except ValueError:
        return False
    return True


METADATA_ONLY_FIELDS = frozenset(
    {
        "archive_provider",
        "dataset_identifier",
        "doi_or_accession",
        "version",
        "release_date",
        "file_checksum",
        "source_file_label",
        "contributors",
        "cruise_ids",
        "experiment_ids",
        "station_field_available",
        "cast_field_available",
        "datetime_field_available",
        "latitude_field_available",
        "longitude_field_available",
        "depth_field_available",
        "geographic_scope",
        "temporal_scope",
        "depth_scope",
        "measurement_method",
        "filtration_protocol",
        "blank_correction",
        "baseline_correction",
        "target_units_declared",
        "wavelength_scope",
        "wavelength_step_nm",
        "expected_sample_support",
        "expected_profile_support",
        "expected_cruise_support",
        "license_status",
        "terms_status",
        "citation_status",
        "product_domain_relevance",
        "predictor_reconstruction_status",
        "overlap_risk",
        "candidate_role",
        "eligibility_status",
        "eligible_for_primary_e16",
        "blocker_reason",
        "primary_metadata_url",
        "permanently_excluded_from_e16",
        "e16_evaluator_forbidden",
        "v2_training_candidate_disposition",
        "current_audit_target_values_read",
    }
)

REQUIRED_DISCOVERY_FIELDS = frozenset(
    {
        "archive_provider",
        "dataset_identifier",
        "doi_or_accession",
        "version",
        "measurement_method",
        "target_units_declared",
        "wavelength_scope",
        "license_status",
        "terms_status",
        "citation_status",
        "product_domain_relevance",
        "predictor_reconstruction_status",
        "overlap_risk",
        "candidate_role",
        "eligibility_status",
        "eligible_for_primary_e16",
        "current_audit_target_values_read",
        "primary_metadata_url",
    }
)

# These tokens are checked in keys, not descriptive metadata values.  Protocol
# notes must be able to say that a method measured absorption, while no column
# carrying those measurements may enter discovery.
FORBIDDEN_KEY_TOKENS = (
    "target",
    "absorbance",
    "absorption_value",
    "acdom_",
    "ag_",
    "observed_ag",
    "s275",
    "s380",
    "slope_value",
    "prediction",
    "residual",
    "doc_value",
    "carbon_value",
)

COUNT_METADATA_FIELDS = frozenset(
    {
        "expected_sample_support",
        "expected_profile_support",
        "expected_cruise_support",
    }
)
POSITIVE_NUMERIC_METADATA_FIELDS = frozenset({"wavelength_step_nm"})
BOOLEAN_METADATA_FIELDS = frozenset(
    {
        "station_field_available",
        "cast_field_available",
        "datetime_field_available",
        "latitude_field_available",
        "longitude_field_available",
        "depth_field_available",
        "permanently_excluded_from_e16",
        "e16_evaluator_forbidden",
        "current_audit_target_values_read",
        "eligible_for_primary_e16",
    }
)
STRING_SEQUENCE_METADATA_FIELDS = frozenset(
    {"contributors", "cruise_ids", "experiment_ids"}
)
ALPHABETIC_SEQUENCE_METADATA_FIELDS = frozenset({"contributors"})
IDENTIFIER_SEQUENCE_METADATA_FIELDS = frozenset({"cruise_ids", "experiment_ids"})

DUPLICATE_AUDIT_FIELDS = (
    "doi_or_accession",
    "dataset_identifier",
    "file_checksum",
    "source_file_label",
    "contributors",
    "cruise_ids",
    "experiment_ids",
    "station_id",
    "cast_id",
    "datetime_utc",
    "latitude",
    "longitude",
    "depth_m",
    "measurement_method",
    "filtration_protocol",
    "blank_correction",
    "baseline_correction",
    "wavelength_grid_signature",
)

DUPLICATE_TOLERANCES = MappingProxyType(
    {
        "datetime_seconds": 300,
        "horizontal_distance_km": 1.0,
        "depth_absolute_m": 1.0,
        "depth_relative_fraction": 0.01,
        "same_group_if_doi_or_checksum_matches": True,
        "same_group_if_cruise_and_contributor_match": True,
    }
)

TARGET_UNLOCK_GATES = (
    "candidate_status_eligible_primary",
    "license_terms_and_citation_resolved",
    "metadata_only_duplicate_audit_resolved",
    "provider_napierian_m_inverse_units_confirmed",
    "required_wavelength_and_slope_windows_supported",
    "exact_49_predictors_and_gate_qc_inputs_reconstructable",
    "frozen_checkpoint_transformer_feature_order_hashes_match",
    "metric_formulas_thresholds_grouping_and_schemas_committed",
    "transaction_no_cache_and_check_only_tests_pass",
    "experiment_owned_tracked_files_clean",
    "independent_protocol_review_approved",
    "target_controller_and_pre_access_checksum_recorded",
)


@dataclass(frozen=True)
class E16DiscoveryProtocol:
    candidates: tuple[Mapping[str, Any], ...]
    duplicate_audit_fields: tuple[str, ...]
    duplicate_tolerances: Mapping[str, Any]
    target_unlock_gates: tuple[str, ...]
    formal_evaluation_locked: bool = True
    target_access_authorized: bool = False
    once_only_evaluation_consumed: bool = False


def _validate_metadata_record(record: Mapping[str, Any]) -> Mapping[str, Any]:
    keys = set(record)
    forbidden = sorted(
        key
        for key in keys
        if any(token in key.casefold() for token in FORBIDDEN_KEY_TOKENS)
        and key not in METADATA_ONLY_FIELDS
    )
    unknown = sorted(keys - METADATA_ONLY_FIELDS)
    missing = sorted(REQUIRED_DISCOVERY_FIELDS - keys)
    if forbidden:
        raise E16ProtocolError(
            "Target, prediction, slope, carbon, or residual fields are forbidden "
            f"during E16 discovery: {forbidden}"
        )
    if unknown:
        raise E16ProtocolError(f"Unregistered E16 discovery fields: {unknown}")
    if missing:
        raise E16ProtocolError(f"Missing E16 discovery metadata fields: {missing}")
    invalid_values: list[str] = []
    for key, value in record.items():
        if value is None:
            continue
        if key in COUNT_METADATA_FIELDS:
            valid = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        elif key in POSITIVE_NUMERIC_METADATA_FIELDS:
            valid = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value == value
                and value not in (float("inf"), float("-inf"))
                and value > 0
            )
        elif key in BOOLEAN_METADATA_FIELDS:
            valid = isinstance(value, bool)
        elif key in STRING_SEQUENCE_METADATA_FIELDS:
            valid = isinstance(value, (list, tuple)) and all(
                isinstance(item, str) and bool(item.strip()) and len(item) <= 128
                for item in value
            )
            if valid and key in ALPHABETIC_SEQUENCE_METADATA_FIELDS:
                valid = all(
                    any(character.isalpha() for character in item)
                    and not _is_numeric_string(item)
                    for item in value
                )
            elif valid and key in IDENTIFIER_SEQUENCE_METADATA_FIELDS:
                valid = all(
                    item.isdigit() or not _is_numeric_string(item)
                    for item in value
                )
        else:
            valid = isinstance(value, str)
        if not valid:
            invalid_values.append(key)
    if invalid_values:
        raise E16ProtocolError(
            "E16 discovery accepts descriptive metadata, scalar support counts, "
            "and identifier strings only; measurement vectors or nested payloads "
            f"are forbidden: {sorted(invalid_values)}"
        )
    if record["current_audit_target_values_read"] is not False:
        raise E16ProtocolError(
            "E16 metadata-only discovery requires current_audit_target_values_read=false"
        )

    is_927300 = _is_permanently_excluded_927300_identity(
        dataset_identifier=record["dataset_identifier"],
        doi_or_accession=record["doi_or_accession"],
    )
    policy_fields = {
        "permanently_excluded_from_e16",
        "e16_evaluator_forbidden",
        "v2_training_candidate_disposition",
    }
    if is_927300:
        required_policy = {
            "candidate_role": "v2_training_candidate_permanently_excluded_from_e16",
            "eligibility_status": "permanently_excluded_from_e16",
            "eligible_for_primary_e16": False,
            "permanently_excluded_from_e16": True,
            "e16_evaluator_forbidden": True,
            "v2_training_candidate_disposition": (
                "quarantined_training_candidate_pending_sample_audit"
            ),
        }
        if any(record.get(key) != value for key, value in required_policy.items()):
            raise E16ProtocolError(
                "BCO-DMO 927300 is permanently excluded from E16 and its evaluator"
            )
    elif keys.intersection(policy_fields):
        raise E16ProtocolError(
            "BCO-DMO 927300 permanent-policy fields are reserved for that dataset"
        )
    return MappingProxyType(dict(record))


def build_discovery_protocol(
    records: Iterable[Mapping[str, Any]],
) -> E16DiscoveryProtocol:
    """Build a frozen, metadata-only discovery protocol.

    The result is always locked.  Unlock is deliberately outside this module
    and requires a later committed implementation and independent approval.
    """

    candidates = tuple(_validate_metadata_record(record) for record in records)
    if not candidates:
        raise E16ProtocolError("At least one metadata-only candidate is required")
    return E16DiscoveryProtocol(
        candidates=candidates,
        duplicate_audit_fields=DUPLICATE_AUDIT_FIELDS,
        duplicate_tolerances=DUPLICATE_TOLERANCES,
        target_unlock_gates=TARGET_UNLOCK_GATES,
    )


def run_formal_evaluation(*args: Any, **kwargs: Any) -> None:
    """Fail closed: Stage-03 discovery does not contain an evaluator."""

    identities: list[tuple[Any, Any]] = [
        (
            kwargs.get("dataset_identifier", kwargs.get("source_id", "")),
            kwargs.get("doi_or_accession", ""),
        )
    ]
    for value in args:
        if isinstance(value, Mapping):
            identities.append(
                (
                    value.get("dataset_identifier", value.get("source_id", "")),
                    value.get("doi_or_accession", ""),
                )
            )
        elif isinstance(value, str):
            identities.append((value, ""))
    if any(
        _is_permanently_excluded_927300_identity(
            dataset_identifier=dataset_identifier,
            doi_or_accession=doi_or_accession,
        )
        for dataset_identifier, doi_or_accession in identities
    ):
        raise E16FormalEvaluationLocked(
            "BCO-DMO 927300 is permanently excluded; an E16 evaluator may never "
            "be built or run for it"
        )

    raise E16FormalEvaluationLocked(
        "E16 formal evaluation is locked while the project waits for a genuinely "
        "new external dataset and a separately approved protocol"
    )
