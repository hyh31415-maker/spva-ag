"""Fail-closed scientific-fidelity preflight for formal SPVA-Ag v2 execution."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REPO_ROOT = Path(__file__).resolve().parents[3]
TRACKED_CONTRACT_PATH = REPO_ROOT / "configs" / "v2_execution_fidelity_contract.yaml"
TRACKED_AUTHORITY_REGISTRY_PATH = (
    REPO_ROOT / "configs" / "v2_fidelity_authority_registry.yaml"
)
EXPECTED_STAGE_SIGNATURES = {
    "training": (
        "longitude_coordinates",
        "latitude_coordinates",
        "depth_coordinates_and_support",
        "month_coordinates",
        "wavelength_coordinates",
        "ordered_sample_ids",
        "ordered_source_ids",
        "raw_file_set",
        "qc_rules",
        "accepted_sample_mask",
        "qc_reason_counts",
        "split_assignments",
        "validation_strata_membership",
        "predictor_schema_and_transforms",
        "model_input_tensors",
        "model_training_configuration",
        "metric_and_validation_configuration",
    ),
    "product": (
        "longitude_coordinates",
        "latitude_coordinates",
        "depth_coordinates_and_support",
        "month_coordinates",
        "wavelength_coordinates",
        "ordered_sample_ids",
        "ordered_source_ids",
        "raw_file_set",
        "qc_rules",
        "accepted_sample_mask",
        "qc_reason_counts",
        "split_assignments",
        "validation_strata_membership",
        "predictor_schema_and_transforms",
        "model_checkpoint_and_normalization",
        "product_input_tensors",
        "product_output_coordinates",
        "product_support_mask",
    ),
}
EXPECTED_INPUT_SIGNATURES = {
    "training": "model_input_tensors",
    "product": "product_input_tensors",
}
EXPECTED_SIGNATURE_SEMANTICS = {
    "longitude_coordinates": "longitude_coordinate_cells",
    "latitude_coordinates": "latitude_coordinate_cells",
    "depth_coordinates_and_support": "supported_depth_cells",
    "month_coordinates": "month_coordinate_cells",
    "wavelength_coordinates": "wavelength_coordinate_cells",
    "ordered_sample_ids": "accepted_model_view_rows",
    "ordered_source_ids": "source_identity_count",
    "raw_file_set": "raw_file_count",
    "qc_rules": "qc_rule_count",
    "accepted_sample_mask": "pre_qc_candidate_rows",
    "qc_reason_counts": "qc_reason_code_count",
    "split_assignments": "accepted_model_view_rows",
    "validation_strata_membership": "validation_membership_rows",
    "predictor_schema_and_transforms": "predictor_feature_count",
    "model_input_tensors": "accepted_model_view_rows",
    "model_training_configuration": "configuration_document_count",
    "metric_and_validation_configuration": "metric_and_stratum_definition_count",
    "model_checkpoint_and_normalization": "model_package_file_count",
    "product_input_tensors": "product_prediction_cells",
    "product_output_coordinates": "output_coordinate_cells",
    "product_support_mask": "product_prediction_cells",
}
ARRAY_CANONICALIZATION = "little_endian_c_contiguous_array_v1"
JSON_CANONICALIZATION = "utf8_json_sorted_keys_no_whitespace_v1"
EXPECTED_SIGNATURE_CANONICALIZATION = {
    "longitude_coordinates": ARRAY_CANONICALIZATION,
    "latitude_coordinates": ARRAY_CANONICALIZATION,
    "depth_coordinates_and_support": ARRAY_CANONICALIZATION,
    "month_coordinates": ARRAY_CANONICALIZATION,
    "wavelength_coordinates": ARRAY_CANONICALIZATION,
    "ordered_sample_ids": JSON_CANONICALIZATION,
    "ordered_source_ids": JSON_CANONICALIZATION,
    "raw_file_set": JSON_CANONICALIZATION,
    "qc_rules": JSON_CANONICALIZATION,
    "accepted_sample_mask": ARRAY_CANONICALIZATION,
    "qc_reason_counts": JSON_CANONICALIZATION,
    "split_assignments": JSON_CANONICALIZATION,
    "validation_strata_membership": JSON_CANONICALIZATION,
    "predictor_schema_and_transforms": JSON_CANONICALIZATION,
    "model_input_tensors": ARRAY_CANONICALIZATION,
    "model_training_configuration": JSON_CANONICALIZATION,
    "metric_and_validation_configuration": JSON_CANONICALIZATION,
    "model_checkpoint_and_normalization": JSON_CANONICALIZATION,
    "product_input_tensors": ARRAY_CANONICALIZATION,
    "product_output_coordinates": JSON_CANONICALIZATION,
    "product_support_mask": ARRAY_CANONICALIZATION,
}
EXPECTED_ALLOWED_TOP_LEVEL_FIELDS = {
    "schema_version",
    "candidate_id",
    "contract_sha256",
    "stage",
    "formal_run",
    "engineering_sensitivity",
    "reference_authority_sha256",
    "coordinate_declarations",
    "science_signatures",
    "optimization_type",
    "execution_overrides",
    "input_parity",
}
EXPECTED_OVERRIDE_SPECS = {
    "cache_chunk_shape": {"kind": "positive_integer_sequence"},
    "cache_mode": {
        "kind": "choice",
        "allowed": ["disabled", "read_only_verified", "write_through_verified"],
    },
    "cpu_threads": {"kind": "integer", "minimum": 1, "maximum": 1024},
    "device_id": {"kind": "integer", "minimum": 0, "maximum": 63},
    "io_chunk_bytes": {"kind": "integer", "minimum": 4096},
    "lossless_compression_level": {"kind": "integer", "minimum": 0, "maximum": 9},
    "nonblocking_device_copy": {"kind": "boolean"},
    "num_workers": {"kind": "integer", "minimum": 0, "maximum": 1024},
    "persistent_workers": {"kind": "boolean"},
    "pin_memory": {"kind": "boolean"},
    "prefetch_factor": {"kind": "integer", "minimum": 1, "maximum": 64},
    "product_inference_chunk_shape": {"kind": "positive_integer_sequence"},
}
EXPECTED_OPTIMIZATION_EXECUTION_MAP = {
    "projected_parquet_reads": {
        "allowed_override_keys": ["cpu_threads", "io_chunk_bytes"],
        "applicable_stages": ["training", "product"],
        "benchmark_components": ["data_loading"],
    },
    "lossless_local_feature_cache": {
        "allowed_override_keys": ["cache_chunk_shape", "cache_mode", "io_chunk_bytes"],
        "applicable_stages": ["training", "product"],
        "benchmark_components": ["data_loading", "feature_transform"],
    },
    "memory_mapping": {
        "allowed_override_keys": ["cache_mode"],
        "applicable_stages": ["training", "product"],
        "benchmark_components": ["data_loading"],
    },
    "chunk_layout": {
        "allowed_override_keys": ["cache_chunk_shape", "io_chunk_bytes"],
        "applicable_stages": ["training", "product"],
        "benchmark_components": ["data_loading", "feature_transform"],
    },
    "pinned_memory": {
        "allowed_override_keys": ["pin_memory"],
        "applicable_stages": ["training", "product"],
        "benchmark_components": ["data_loading"],
    },
    "persistent_workers": {
        "allowed_override_keys": ["num_workers", "persistent_workers"],
        "applicable_stages": ["training", "product"],
        "benchmark_components": ["data_loading"],
    },
    "bounded_prefetch": {
        "allowed_override_keys": ["num_workers", "prefetch_factor"],
        "applicable_stages": ["training", "product"],
        "benchmark_components": ["data_loading"],
    },
    "nonblocking_device_copy": {
        "allowed_override_keys": ["nonblocking_device_copy"],
        "applicable_stages": ["training", "product"],
        "benchmark_components": ["data_loading", "global_inference"],
    },
    "cpu_gpu_pipeline_overlap": {
        "allowed_override_keys": [
            "cpu_threads",
            "nonblocking_device_copy",
            "num_workers",
            "persistent_workers",
            "pin_memory",
            "prefetch_factor",
        ],
        "applicable_stages": ["training", "product"],
        "benchmark_components": [
            "data_loading",
            "forward_backward",
            "global_inference",
        ],
    },
    "device_assignment": {
        "allowed_override_keys": ["device_id"],
        "applicable_stages": ["training", "product"],
        "benchmark_components": ["forward_backward", "global_inference"],
    },
    "chunked_product_inference": {
        "allowed_override_keys": ["product_inference_chunk_shape"],
        "applicable_stages": ["product"],
        "benchmark_components": ["global_inference"],
    },
    "lossless_netcdf_compression": {
        "allowed_override_keys": ["lossless_compression_level"],
        "applicable_stages": ["product"],
        "benchmark_components": ["global_inference"],
    },
}
EXPECTED_FORBIDDEN_KEYS = {
    "amp",
    "automatic_mixed_precision",
    "batch_size",
    "compile",
    "compiled",
    "depth_stride",
    "fused",
    "gradient_accumulation",
    "gradient_accumulation_steps",
    "grid_stride",
    "mixed_precision",
    "month_subset",
    "precision",
    "qc_override",
    "sample_limit",
    "source_subset",
    "spatial_stride",
    "subsample",
    "validation_strata_subset",
    "wavelength_stride",
}
EXPECTED_FORMAL_PROMOTION = {
    "available": False,
    "status": (
        "blocked_pending_authoritative_reference_candidate_run_and_benchmark_manifests"
    ),
    "required_future_evidence": [
        "independently_generated_reference_run_manifest",
        "independently_generated_candidate_run_manifest",
        "hash_bound_actual_loss_update_prediction_metric_artifacts",
        "closed_required_validation_strata_mapping",
        "frozen_workload_and_environment_signatures",
        "raw_repeated_timing_samples",
        "preregistered_noise_robust_improvement_rule",
    ],
}
EXPECTED_CONTRACT_DECLARATIONS = {
    "performance_may_reduce_scientific_grid": False,
    "performance_may_remove_supported_depths": False,
    "performance_may_reduce_months_or_wavelengths": False,
    "performance_may_drop_samples_sources_or_files": False,
    "performance_may_change_qc_split_or_validation_strata": False,
    "formal_run_may_use_numerical_precision_or_optimizer_path_changes": False,
    "preflight_must_complete_before_model_view_or_gpu_access": True,
}
EXPECTED_REGISTRY_POLICY_DECLARATIONS = {
    "authority_must_be_generated_from_frozen_artifacts": True,
    "authority_must_have_zero_critical_or_important_review_findings": True,
    "candidate_self_selected_authority_is_valid": False,
}


class FidelityPreflightError(ValueError):
    """Raised when a formal v2 candidate fails scientific-fidelity preflight."""


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a small authority or configuration file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mapping(path: Path) -> dict[str, Any]:
    """Load a JSON or YAML object and reject non-mapping roots."""

    text = path.read_text(encoding="utf-8")
    payload = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(payload, dict):
        raise FidelityPreflightError(f"authority root must be a mapping: {path.name}")
    return payload


def _finding(kind: str, detail: str) -> dict[str, str]:
    return {"severity": "Critical", "kind": kind, "detail": detail}


def _contract_stages(contract: Mapping[str, Any]) -> dict[str, list[str]]:
    if contract.get("schema_version") != 1:
        raise FidelityPreflightError("unsupported fidelity-contract schema_version")
    if contract.get("contract_id") != "spva_ag_v2_execution_fidelity_preflight_v1":
        raise FidelityPreflightError("unexpected fidelity contract_id")
    reference_contract = contract.get("reference_authority")
    if not isinstance(reference_contract, Mapping):
        raise FidelityPreflightError("reference_authority contract is missing")
    raw_stages = reference_contract.get("required_signatures_by_stage")
    if not isinstance(raw_stages, Mapping) or set(raw_stages) != {"training", "product"}:
        raise FidelityPreflightError(
            "required_signatures_by_stage must define training and product"
        )
    stages: dict[str, list[str]] = {}
    for stage, names in raw_stages.items():
        if not isinstance(names, Sequence) or isinstance(names, (str, bytes)):
            raise FidelityPreflightError(f"signature list is invalid for stage={stage}")
        normalized = [str(name) for name in names]
        if not normalized or len(normalized) != len(set(normalized)):
            raise FidelityPreflightError(
                f"signature list must be nonempty and unique for stage={stage}"
            )
        stages[str(stage)] = normalized
    if stages != {
        stage: list(names) for stage, names in EXPECTED_STAGE_SIGNATURES.items()
    }:
        raise FidelityPreflightError("tracked stage signature contract was weakened")
    input_signatures = reference_contract.get("input_signature_by_stage")
    if not isinstance(input_signatures, Mapping) or set(input_signatures) != set(
        stages
    ):
        raise FidelityPreflightError(
            "input_signature_by_stage must define training and product"
        )
    if dict(input_signatures) != EXPECTED_INPUT_SIGNATURES:
        raise FidelityPreflightError("tracked stage input signatures were changed")
    if dict(reference_contract.get("signature_count_semantics") or {}) != (
        EXPECTED_SIGNATURE_SEMANTICS
    ):
        raise FidelityPreflightError("signature count semantics were changed")
    if dict(reference_contract.get("signature_canonicalization") or {}) != (
        EXPECTED_SIGNATURE_CANONICALIZATION
    ):
        raise FidelityPreflightError("signature canonicalization was changed")

    candidate_contract = contract.get("formal_candidate")
    if not isinstance(candidate_contract, Mapping):
        raise FidelityPreflightError("formal_candidate contract is missing")
    if candidate_contract.get("require_formal_run_true") is not True:
        raise FidelityPreflightError("formal_run=true requirement was weakened")
    if candidate_contract.get("require_engineering_sensitivity_false") is not True:
        raise FidelityPreflightError(
            "engineering_sensitivity=false requirement was weakened"
        )
    if candidate_contract.get("require_input_parity_status") != "passed":
        raise FidelityPreflightError("input parity requirement was weakened")
    if set(candidate_contract.get("allowed_top_level_fields") or []) != (
        EXPECTED_ALLOWED_TOP_LEVEL_FIELDS
    ):
        raise FidelityPreflightError("candidate top-level schema was changed")
    if dict(candidate_contract.get("execution_override_specs") or {}) != (
        EXPECTED_OVERRIDE_SPECS
    ):
        raise FidelityPreflightError("execution override value schema was changed")
    if set(candidate_contract.get("execution_override_whitelist") or []) != set(
        EXPECTED_OVERRIDE_SPECS
    ):
        raise FidelityPreflightError("execution override whitelist was changed")
    if dict(candidate_contract.get("optimization_execution_map") or {}) != (
        EXPECTED_OPTIMIZATION_EXECUTION_MAP
    ):
        raise FidelityPreflightError("optimization execution map was changed")
    if set(candidate_contract.get("forbidden_key_names") or []) != (
        EXPECTED_FORBIDDEN_KEYS
    ):
        raise FidelityPreflightError("forbidden formal execution keys were changed")

    formal_promotion = contract.get("formal_promotion")
    if not isinstance(formal_promotion, Mapping):
        raise FidelityPreflightError("formal_promotion contract is missing")
    if dict(formal_promotion) != EXPECTED_FORMAL_PROMOTION:
        raise FidelityPreflightError("formal optimization promotion blocker changed")
    if dict(contract.get("declarations") or {}) != EXPECTED_CONTRACT_DECLARATIONS:
        raise FidelityPreflightError("fidelity contract declarations were changed")
    return stages


def _validate_signature(
    *,
    owner: str,
    name: str,
    signature: object,
) -> list[dict[str, str]]:
    if not isinstance(signature, Mapping):
        return [_finding("invalid_science_signature", f"{owner}:{name}:not_mapping")]
    expected_fields = {
        "sha256",
        "count",
        "count_semantics",
        "canonicalization",
        "dtype",
        "shape",
        "artifact_id",
    }
    if set(signature) != expected_fields:
        return [_finding("invalid_science_signature", f"{owner}:{name}:schema")]
    digest = str(signature.get("sha256", "")).lower()
    count = signature.get("count")
    shape = signature.get("shape")
    findings: list[dict[str, str]] = []
    if not SHA256_RE.fullmatch(digest):
        findings.append(
            _finding("invalid_science_signature", f"{owner}:{name}:invalid_sha256")
        )
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        findings.append(
            _finding("invalid_science_signature", f"{owner}:{name}:invalid_count")
        )
    if signature.get("count_semantics") != EXPECTED_SIGNATURE_SEMANTICS.get(name):
        findings.append(
            _finding("invalid_science_signature", f"{owner}:{name}:count_semantics")
        )
    if signature.get("canonicalization") != (
        EXPECTED_SIGNATURE_CANONICALIZATION.get(name)
    ):
        findings.append(
            _finding("invalid_science_signature", f"{owner}:{name}:canonicalization")
        )
    dtype = signature.get("dtype")
    if not isinstance(dtype, str) or not dtype or any(char.isspace() for char in dtype):
        findings.append(
            _finding("invalid_science_signature", f"{owner}:{name}:dtype")
        )
    artifact_id = signature.get("artifact_id")
    if (
        not isinstance(artifact_id, str)
        or not artifact_id
        or any(char.isspace() for char in artifact_id)
    ):
        findings.append(
            _finding("invalid_science_signature", f"{owner}:{name}:artifact_id")
        )
    valid_shape = (
        isinstance(shape, Sequence)
        and not isinstance(shape, (str, bytes))
        and bool(shape)
        and all(
            isinstance(value, int) and not isinstance(value, bool) and value > 0
            for value in shape
        )
    )
    if not valid_shape or (isinstance(count, int) and shape[0] != count):
        findings.append(
            _finding("invalid_science_signature", f"{owner}:{name}:shape_or_count")
        )
    if name == "month_coordinates" and (
        count != 12 or shape != [12] or dtype != "int8"
    ):
        findings.append(
            _finding("invalid_science_signature", f"{owner}:{name}:must_be_12")
        )
    if name == "wavelength_coordinates" and (
        count != 226 or shape != [226] or dtype != "int16"
    ):
        findings.append(
            _finding("invalid_science_signature", f"{owner}:{name}:must_be_226")
        )
    return findings


def _expected_coordinates(contract: Mapping[str, Any]) -> dict[str, Any]:
    reference_contract = contract["reference_authority"]
    expected = reference_contract.get("required_coordinate_declarations")
    if not isinstance(expected, Mapping):
        raise FidelityPreflightError("required coordinate declarations are missing")
    expected_dict = dict(expected)
    canonical = {
        "months": list(range(1, 13)),
        "wavelength_min_nm": 275,
        "wavelength_max_nm": 500,
        "wavelength_step_nm": 1,
        "wavelength_count": 226,
    }
    if expected_dict != canonical:
        raise FidelityPreflightError(
            "tracked coordinate declarations do not match the formal v2 contract"
        )
    return canonical


def _validate_authority_registry(registry: Mapping[str, Any]) -> None:
    if set(registry) != {"schema_version", "registry_id", "authorities", "declarations"}:
        raise FidelityPreflightError("authority registry root schema is invalid")
    if registry.get("schema_version") != 1:
        raise FidelityPreflightError("unsupported authority-registry schema_version")
    if registry.get("registry_id") != "spva_ag_v2_fidelity_authority_registry_v1":
        raise FidelityPreflightError("unexpected authority registry_id")
    authorities = registry.get("authorities")
    if not isinstance(authorities, list):
        raise FidelityPreflightError("authority registry records must be a list")
    declarations = registry.get("declarations")
    if not isinstance(declarations, Mapping):
        raise FidelityPreflightError("authority registry declarations are missing")
    expected_declaration_keys = {
        "formal_training_authority_approved",
        "formal_product_authority_approved",
        *EXPECTED_REGISTRY_POLICY_DECLARATIONS,
    }
    if set(declarations) != expected_declaration_keys:
        raise FidelityPreflightError("authority registry declarations are invalid")
    for key, expected in EXPECTED_REGISTRY_POLICY_DECLARATIONS.items():
        if declarations.get(key) is not expected:
            raise FidelityPreflightError(f"authority registry policy weakened: {key}")

    approved_stages: set[str] = set()
    seen_ids: set[str] = set()
    record_fields = {
        "authority_id",
        "stage",
        "sha256",
        "approval_status",
        "generator",
        "parent_artifacts",
        "review",
    }
    for record in authorities:
        if not isinstance(record, Mapping) or set(record) != record_fields:
            raise FidelityPreflightError("authority registry record schema is invalid")
        authority_id = str(record["authority_id"])
        if not authority_id or authority_id in seen_ids:
            raise FidelityPreflightError("authority_id must be nonempty and unique")
        seen_ids.add(authority_id)
        stage = str(record["stage"])
        if stage not in EXPECTED_STAGE_SIGNATURES:
            raise FidelityPreflightError("authority registry stage is invalid")
        if not SHA256_RE.fullmatch(str(record["sha256"]).lower()):
            raise FidelityPreflightError("authority registry SHA-256 is invalid")
        if record["approval_status"] != "approved":
            raise FidelityPreflightError("registry may contain only approved authorities")
        generator = record["generator"]
        if not isinstance(generator, Mapping) or set(generator) != {
            "generator_id",
            "implementation_sha256",
        }:
            raise FidelityPreflightError("authority generator record is invalid")
        if not str(generator["generator_id"]) or not SHA256_RE.fullmatch(
            str(generator["implementation_sha256"]).lower()
        ):
            raise FidelityPreflightError("authority generator identity is invalid")
        parents = record["parent_artifacts"]
        if not isinstance(parents, list) or not parents:
            raise FidelityPreflightError("authority parent artifacts are required")
        for parent in parents:
            if not isinstance(parent, Mapping) or set(parent) != {
                "artifact_id",
                "sha256",
            }:
                raise FidelityPreflightError("authority parent artifact is invalid")
            if not str(parent["artifact_id"]) or not SHA256_RE.fullmatch(
                str(parent["sha256"]).lower()
            ):
                raise FidelityPreflightError("authority parent identity is invalid")
        review = record["review"]
        if not isinstance(review, Mapping) or set(review) != {
            "critical_findings",
            "important_findings",
            "reviewed_commit",
        }:
            raise FidelityPreflightError("authority review record is invalid")
        if review["critical_findings"] != 0 or review["important_findings"] != 0:
            raise FidelityPreflightError("approved authority review must have zero findings")
        if not re.fullmatch(r"[0-9a-f]{40}", str(review["reviewed_commit"]).lower()):
            raise FidelityPreflightError("authority reviewed commit is invalid")
        approved_stages.add(stage)

    for stage in EXPECTED_STAGE_SIGNATURES:
        declared = declarations[f"formal_{stage}_authority_approved"]
        if declared is not (stage in approved_stages):
            raise FidelityPreflightError(
                f"authority registry stage declaration disagrees: {stage}"
            )


def _find_approved_authority(
    *,
    registry: Mapping[str, Any],
    authority_id: str,
    stage: str,
    reference_sha256: str,
) -> dict[str, Any] | None:
    _validate_authority_registry(registry)
    matches = [
        record
        for record in registry["authorities"]
        if record["authority_id"] == authority_id
        and record["stage"] == stage
        and str(record["sha256"]).lower() == reference_sha256
    ]
    return dict(matches[0]) if len(matches) == 1 else None


def validate_reference_authority(
    *,
    contract: Mapping[str, Any],
    reference: Mapping[str, Any],
    stage: str,
) -> list[dict[str, str]]:
    """Validate the frozen reference authority required for one execution stage."""

    stages = _contract_stages(contract)
    if stage not in stages:
        return [_finding("unsupported_candidate_stage", stage)]
    findings: list[dict[str, str]] = []
    if set(reference) != {
        "schema_version",
        "authority_id",
        "coordinate_declarations",
        "science_signatures",
    }:
        findings.append(_finding("invalid_reference_schema", "root_fields"))
    if reference.get("schema_version") != 1:
        findings.append(_finding("invalid_reference_schema", "schema_version"))
    if not isinstance(reference.get("authority_id"), str) or not reference.get(
        "authority_id"
    ):
        findings.append(_finding("invalid_reference_schema", "authority_id"))
    coordinates = reference.get("coordinate_declarations")
    if coordinates != _expected_coordinates(contract):
        findings.append(
            _finding(
                "reference_coordinate_contract_mismatch",
                "months_or_wavelength_support",
            )
        )
    signatures = reference.get("science_signatures")
    if not isinstance(signatures, Mapping):
        return [*findings, _finding("reference_signatures_missing", stage)]
    for name in stages[stage]:
        if name not in signatures:
            findings.append(_finding("reference_signature_missing", name))
            continue
        findings.extend(
            _validate_signature(
                owner="reference",
                name=name,
                signature=signatures[name],
            )
        )
    return findings


def _walk_mapping_keys(payload: object, prefix: str = "") -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    if isinstance(payload, Mapping):
        for raw_key, value in payload.items():
            key = str(raw_key)
            path = f"{prefix}.{key}" if prefix else key
            keys.append((key.lower(), path))
            keys.extend(_walk_mapping_keys(value, path))
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        for index, value in enumerate(payload):
            keys.extend(_walk_mapping_keys(value, f"{prefix}[{index}]"))
    return keys


def _override_value_is_valid(value: object, spec: Mapping[str, Any]) -> bool:
    kind = spec["kind"]
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return False
        minimum = int(spec.get("minimum", value))
        maximum = int(spec.get("maximum", value))
        return minimum <= value <= maximum
    if kind == "choice":
        return isinstance(value, str) and value in spec["allowed"]
    if kind == "positive_integer_sequence":
        return (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes))
            and bool(value)
            and len(value) <= 8
            and all(
                isinstance(item, int) and not isinstance(item, bool) and item > 0
                for item in value
            )
        )
    raise FidelityPreflightError(f"unsupported execution override kind: {kind}")


def _validate_formal_candidate(
    *,
    contract: Mapping[str, Any],
    authority_registry: Mapping[str, Any],
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    contract_sha256: str,
    reference_sha256: str,
) -> list[dict[str, str]]:
    """Compare a formal run candidate with its frozen scientific authority."""

    stages = _contract_stages(contract)
    stage = str(candidate.get("stage", ""))
    findings = validate_reference_authority(
        contract=contract,
        reference=reference,
        stage=stage,
    )
    if stage not in stages:
        return findings

    if candidate.get("schema_version") != 1:
        findings.append(_finding("invalid_candidate_schema", "schema_version"))
    candidate_id = candidate.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        findings.append(_finding("invalid_candidate_id", "candidate_id"))
    if str(candidate.get("contract_sha256", "")).lower() != contract_sha256:
        findings.append(_finding("fidelity_contract_hash_mismatch", "contract_sha256"))
    if candidate.get("formal_run") is not True:
        findings.append(_finding("formal_run_declaration_missing", "formal_run"))
    if candidate.get("engineering_sensitivity") is not False:
        findings.append(
            _finding(
                "engineering_sensitivity_not_formal",
                "engineering_sensitivity",
            )
        )
    if str(candidate.get("reference_authority_sha256", "")).lower() != reference_sha256:
        findings.append(
            _finding("reference_authority_hash_mismatch", "reference_authority_sha256")
        )
    approved_authority = _find_approved_authority(
        registry=authority_registry,
        authority_id=str(reference.get("authority_id", "")),
        stage=stage,
        reference_sha256=reference_sha256,
    )
    if approved_authority is None:
        findings.append(
            _finding("reference_authority_not_approved", str(reference.get("authority_id", "")))
        )
    elif isinstance(reference.get("science_signatures"), Mapping):
        approved_parent_ids = {
            str(parent["artifact_id"])
            for parent in approved_authority["parent_artifacts"]
        }
        for name in stages[stage]:
            signature = reference["science_signatures"].get(name)
            if (
                isinstance(signature, Mapping)
                and str(signature.get("artifact_id", "")) not in approved_parent_ids
            ):
                findings.append(_finding("signature_parent_not_approved", name))

    if candidate.get("coordinate_declarations") != reference.get(
        "coordinate_declarations"
    ):
        findings.append(
            _finding("candidate_coordinate_contract_mismatch", "coordinates")
        )

    reference_signatures = reference.get("science_signatures")
    candidate_signatures = candidate.get("science_signatures")
    if not isinstance(reference_signatures, Mapping) or not isinstance(
        candidate_signatures, Mapping
    ):
        findings.append(_finding("candidate_signatures_missing", stage))
    else:
        for name in sorted(set(candidate_signatures) - set(stages[stage])):
            findings.append(_finding("candidate_signature_not_allowed", str(name)))
        for name in stages[stage]:
            if name not in candidate_signatures:
                findings.append(_finding("candidate_signature_missing", name))
                continue
            findings.extend(
                _validate_signature(
                    owner="candidate",
                    name=name,
                    signature=candidate_signatures[name],
                )
            )
            if candidate_signatures[name] != reference_signatures.get(name):
                findings.append(_finding("science_signature_mismatch", name))

    candidate_contract = contract.get("formal_candidate")
    if not isinstance(candidate_contract, Mapping):
        raise FidelityPreflightError("formal_candidate contract is missing")
    allowed_top_level = {
        str(name) for name in candidate_contract["allowed_top_level_fields"]
    }
    for key in sorted(set(str(name) for name in candidate) - allowed_top_level):
        findings.append(_finding("candidate_top_level_field_not_allowed", key))
    optimization_type = candidate.get("optimization_type")
    optimization_map = candidate_contract["optimization_execution_map"]
    optimization_spec = (
        optimization_map.get(optimization_type)
        if isinstance(optimization_type, str)
        else None
    )
    if not isinstance(optimization_spec, Mapping):
        findings.append(
            _finding("optimization_type_not_allowed", str(optimization_type))
        )
    elif stage not in optimization_spec["applicable_stages"]:
        findings.append(
            _finding(
                "optimization_stage_not_applicable",
                f"{optimization_type}:{stage}",
            )
        )
    overrides = candidate.get("execution_overrides")
    if not isinstance(overrides, Mapping):
        findings.append(_finding("execution_overrides_missing", "not_mapping"))
    else:
        whitelist = {
            str(name) for name in candidate_contract["execution_override_whitelist"]
        }
        for key in sorted(set(str(name) for name in overrides) - whitelist):
            findings.append(_finding("execution_override_not_allowed", key))
        if isinstance(optimization_spec, Mapping):
            optimization_keys = {
                str(name) for name in optimization_spec["allowed_override_keys"]
            }
            for key in sorted(set(str(name) for name in overrides) - optimization_keys):
                findings.append(
                    _finding(
                        "execution_override_not_allowed_for_optimization",
                        f"{optimization_type}:{key}",
                    )
                )
        override_specs = candidate_contract["execution_override_specs"]
        for key, value in overrides.items():
            if key in override_specs and not _override_value_is_valid(
                value,
                override_specs[key],
            ):
                findings.append(_finding("execution_override_value_invalid", str(key)))
        workers = overrides.get("num_workers")
        if overrides.get("persistent_workers") is True and (
            isinstance(workers, bool)
            or not isinstance(workers, int)
            or workers <= 0
        ):
            findings.append(
                _finding("persistent_workers_requires_workers", "num_workers")
            )
        if "prefetch_factor" in overrides and (
            isinstance(workers, bool)
            or not isinstance(workers, int)
            or workers <= 0
        ):
            findings.append(_finding("prefetch_requires_workers", "num_workers"))

    forbidden = {str(name).lower() for name in candidate_contract["forbidden_key_names"]}
    for key, path in _walk_mapping_keys(candidate):
        if key in forbidden:
            findings.append(_finding("forbidden_formal_execution_key", path))

    parity = candidate.get("input_parity")
    required_parity = str(candidate_contract["require_input_parity_status"])
    if not isinstance(parity, Mapping) or parity.get("status") != required_parity:
        findings.append(_finding("input_parity_not_passed", required_parity))
    else:
        allowed_parity_fields = {
            "status",
            "reference_input_sha256",
            "candidate_input_sha256",
        }
        for key in sorted(set(str(name) for name in parity) - allowed_parity_fields):
            findings.append(_finding("input_parity_field_not_allowed", key))
        input_signature_name = str(
            contract["reference_authority"]["input_signature_by_stage"][stage]
        )
        reference_input = (
            reference_signatures.get(input_signature_name)
            if isinstance(reference_signatures, Mapping)
            else None
        )
        expected_input_sha256 = (
            str(reference_input.get("sha256", ""))
            if isinstance(reference_input, Mapping)
            else ""
        )
        if (
            str(parity.get("reference_input_sha256", ""))
            != expected_input_sha256
            or str(parity.get("candidate_input_sha256", ""))
            != expected_input_sha256
        ):
            findings.append(
                _finding("input_parity_hash_mismatch", input_signature_name)
            )
    return findings


def _validate_preflight_files(
    *,
    contract_path: Path,
    authority_registry_path: Path,
    reference_path: Path,
    candidate_path: Path,
) -> list[dict[str, str]]:
    """Load and validate portable preflight manifests without opening model data."""

    contract = load_mapping(contract_path)
    authority_registry = load_mapping(authority_registry_path)
    reference = load_mapping(reference_path)
    candidate = load_mapping(candidate_path)
    return _validate_formal_candidate(
        contract=contract,
        authority_registry=authority_registry,
        reference=reference,
        candidate=candidate,
        contract_sha256=file_sha256(contract_path),
        reference_sha256=file_sha256(reference_path),
    )


def validate_tracked_v2_preflight(
    *,
    reference_path: Path,
    candidate_path: Path,
) -> list[dict[str, str]]:
    """Validate against the repository's non-overridable formal trust anchors."""

    return _validate_preflight_files(
        contract_path=TRACKED_CONTRACT_PATH,
        authority_registry_path=TRACKED_AUTHORITY_REGISTRY_PATH,
        reference_path=reference_path,
        candidate_path=candidate_path,
    )


def require_tracked_v2_preflight_passed(
    *,
    reference_path: Path,
    candidate_path: Path,
) -> None:
    """Raise before formal model-view or GPU access using tracked trust anchors."""

    findings = validate_tracked_v2_preflight(
        reference_path=reference_path,
        candidate_path=candidate_path,
    )
    if findings:
        kinds = ",".join(sorted({finding["kind"] for finding in findings}))
        raise FidelityPreflightError(
            f"formal v2 execution preflight blocked ({len(findings)}): {kinds}"
        )


def _require_preflight_passed_for_testing(
    *,
    contract_path: Path,
    authority_registry_path: Path,
    reference_path: Path,
    candidate_path: Path,
) -> None:
    """Exercise an injected trust anchor in tests; never use for a formal run."""

    findings = _validate_preflight_files(
        contract_path=contract_path,
        authority_registry_path=authority_registry_path,
        reference_path=reference_path,
        candidate_path=candidate_path,
    )
    if findings:
        kinds = ",".join(sorted({finding["kind"] for finding in findings}))
        raise FidelityPreflightError(
            f"formal v2 execution preflight blocked ({len(findings)}): {kinds}"
        )


__all__ = [
    "FidelityPreflightError",
    "file_sha256",
    "load_mapping",
    "require_tracked_v2_preflight_passed",
    "validate_tracked_v2_preflight",
    "validate_reference_authority",
]
