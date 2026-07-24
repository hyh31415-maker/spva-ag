"""Fail-closed helpers for the one-time corrective formal-test evaluation.

The formal test is retrospective because the same split was consumed by an
earlier project stage.  This module nevertheless enforces a strict boundary:
metadata-only materialization precedes any target read, an explicit user
authorization certificate is required, and a consumption marker must be
created before the target store is opened.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from spva_ag.evaluation.corrective_outer_validation import (
    load_corrective_outer_protocol,
)
from spva_ag.evaluation.method_paper import (
    MethodPaperOuterValidation,
    native_support_class_labels,
)
from spva_ag.training.dataset import load_fit_view, load_serving_view
from spva_ag.training.method_paper import (
    MethodPaperRuntimeError,
    load_yaml_mapping,
    profile_depth_bin_balanced_weights,
    sample_group_power_weights,
    sha256_file,
)


FORMAL_PROTOCOL_STATUS = (
    "method_paper_corrective_formal_test_frozen_pending_explicit_authorization"
)
FORMAL_SERVING_STATUS = "corrective_formal_test_metadata_authority_built_valid"
FORMAL_PREFLIGHT_STATUS = "corrective_formal_test_target_free_preflight_passed"
FORMAL_RESULT_STATUS = "corrective_formal_test_retrospective_result_completed"
FORMAL_VERIFICATION_STATUS = (
    "corrective_formal_test_retrospective_result_independently_verified"
)
AUTHORIZATION_STATUS = "explicit_user_authorization_for_one_retrospective_formal_test"
CONSUMPTION_STATUS = "corrective_formal_test_consumption_started"

SHA256 = re.compile(r"[0-9a-f]{64}")
GIT_COMMIT = re.compile(r"[0-9a-f]{40}")


def _hash(value: object, *, label: str) -> str:
    normalized = str(value).strip().lower()
    if SHA256.fullmatch(normalized) is None:
        raise MethodPaperRuntimeError(f"{label} is not a lowercase SHA-256")
    return normalized


def _commit(value: object, *, label: str) -> str:
    normalized = str(value).strip().lower()
    if GIT_COMMIT.fullmatch(normalized) is None:
        raise MethodPaperRuntimeError(f"{label} is not a lowercase Git commit")
    return normalized


def _repo_path(repo_root: Path, value: object) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or ".." in relative.parts:
        raise MethodPaperRuntimeError("formal-test tracked path is unsafe")
    return repo_root / relative


def read_json(path: str | Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MethodPaperRuntimeError(f"invalid {label}") from exc
    if not isinstance(payload, dict):
        raise MethodPaperRuntimeError(f"{label} is not a JSON object")
    return payload


def load_formal_test_protocol(
    path: str | Path,
    *,
    repo_root: str | Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Validate the compact formal-test overlay and effective model protocol."""

    root = Path(repo_root)
    overlay = load_yaml_mapping(path)
    if overlay.get("status") != FORMAL_PROTOCOL_STATUS:
        raise MethodPaperRuntimeError("formal-test protocol status drifted")
    if int(overlay.get("schema_version", -1)) != 1:
        raise MethodPaperRuntimeError("formal-test protocol schema drifted")

    source = dict(overlay.get("source_outer_protocol", {}))
    source_path = _repo_path(root, source.get("relative_path", ""))
    source_hash = _hash(source.get("sha256"), label="outer protocol hash")
    if not source_path.is_file() or sha256_file(source_path) != source_hash:
        raise MethodPaperRuntimeError("formal-test outer protocol drifted")
    outer_overlay, refit_overlay, effective = load_corrective_outer_protocol(
        source_path,
        repo_root=root,
    )

    full = dict(overlay.get("source_complete_model_view", {}))
    expected_layout = {
        "manifest_name": "internal_provisional_model_view_manifest.json",
        "split_name": "splits.parquet",
        "split_column": "internal_provisional_split",
        "test_label": "test",
    }
    if any(full.get(key) != value for key, value in expected_layout.items()):
        raise MethodPaperRuntimeError("formal-test source layout drifted")
    if int(full.get("expected_rows", -1)) != 346315 or int(
        full.get("expected_raw_test_rows", -1)
    ) != 79767:
        raise MethodPaperRuntimeError("formal-test source counts drifted")
    for key in ("manifest_sha256", "split_sha256"):
        _hash(full.get(key), label=f"source {key}")
    artifact_hashes = dict(full.get("artifact_sha256", {}))
    if set(artifact_hashes) != {
        "samples",
        "values",
        "observed_mask",
        "training_mask",
        "interpolated_mask",
        "splits",
    }:
        raise MethodPaperRuntimeError("formal-test source artifact set drifted")
    for key, value in artifact_hashes.items():
        _hash(value, label=f"source artifact {key}")

    qc = dict(overlay.get("target_independent_qc", {}))
    for prefix in ("domain", "arc_depth"):
        record = dict(qc.get(prefix, {}))
        tracked = _repo_path(root, record.get("config_relative_path", ""))
        expected = _hash(record.get("config_sha256"), label=f"{prefix} config")
        if not tracked.is_file() or sha256_file(tracked) != expected:
            raise MethodPaperRuntimeError(f"formal-test {prefix} config drifted")
    helper_records = (
        (qc["domain"], "helper_relative_path", "helper_sha256", "domain helper"),
        (qc["arc_depth"], "helper_relative_path", "helper_sha256", "Arc helper"),
        (
            qc["arc_depth"],
            "seabass_audit_relative_path",
            "seabass_audit_sha256",
            "SeaBASS helper",
        ),
        (
            qc["arc_depth"],
            "covariate_helper_relative_path",
            "covariate_helper_sha256",
            "covariate helper",
        ),
    )
    for record, path_key, hash_key, label in helper_records:
        tracked = _repo_path(root, record.get(path_key, ""))
        expected = _hash(record.get(hash_key), label=f"{label} hash")
        if not tracked.is_file() or sha256_file(tracked) != expected:
            raise MethodPaperRuntimeError(f"formal-test {label} drifted")
    for key in (
        "glorys_config_sha256",
        "glorys_manifest_sha256",
        "glorys_certificate_sha256",
        "bgc_manifest_sha256",
        "public_raw_manifest_sha256",
    ):
        _hash(qc.get(key), label=key)
    if qc.get("rules_may_use_targets_or_residuals") is not False:
        raise MethodPaperRuntimeError("formal-test QC is not target independent")
    if qc.get("arc_depth_policy") != "public_seabass_filename_depth":
        raise MethodPaperRuntimeError("formal-test Arc2004 policy drifted")

    baseline = dict(overlay.get("frozen_baseline", {}))
    for key in ("outer_result_manifest_sha256", "baseline_file_sha256"):
        _hash(baseline.get(key), label=key)
    if baseline.get("baseline_filename") != "full_fit_native_observed_mean_spectrum.csv":
        raise MethodPaperRuntimeError("formal-test baseline layout drifted")
    if (
        baseline.get("experiment_id") != "full_fit_native_observed_mean_spectrum"
        or baseline.get("source_result_status")
        != "method_paper_corrective_outer_validation_results_completed"
        or baseline.get("outer_result_manifest_filename") != "result_manifest.json"
        or int(baseline.get("baseline_file_bytes", -1)) != 8122
        or int(baseline.get("wavelengths", -1)) != 226
        or baseline.get("recomputation_during_formal_test_allowed") is not False
    ):
        raise MethodPaperRuntimeError("formal-test baseline contract drifted")

    estimand = dict(overlay.get("estimand", {}))
    if (
        estimand.get("truth_mask") != "native_observed_mask_only"
        or estimand.get("interpolated_targets_count_as_truth") is not False
        or estimand.get("representative_magnitudes")
        != ["ag275", "ag350", "ag380", "ag443"]
        or estimand.get("slope_outputs") != ["S275-295", "S380-443"]
        or int(estimand.get("slope_min_native_observed", -1)) != 6
        or float(estimand.get("slope_min_span_fraction", -1.0)) != 0.75
    ):
        raise MethodPaperRuntimeError("formal-test estimand drifted")
    uncertainty = dict(estimand.get("uncertainty", {}))
    if uncertainty != {
        "paired_cluster_bootstrap_unit": "quotient_leakage_component_id",
        "bootstrap_replicates": 1000,
        "bootstrap_seed": 20260720,
        "interval": "percentile_95",
    }:
        raise MethodPaperRuntimeError("formal-test uncertainty contract drifted")

    outputs = dict(overlay.get("outputs", {}))
    expected_files = {
        "overall_formal_test_metrics.csv",
        "wavelength_formal_test_metrics.csv",
        "representative_output_metrics.csv",
        "spectral_window_slope_metrics.csv",
        "residual_strata_metrics.csv",
        "paired_component_bootstrap_intervals.csv",
        "neural_member_spread.csv",
        "resource_cost_metrics.csv",
        "frozen_full_fit_native_observed_mean_spectrum.csv",
        "native_support_class_counts.csv",
        "representative_scatter_pairs.parquet",
        "result_manifest.json",
        "independent_verification_certificate.json",
    }
    if (
        outputs.get("evaluation_role")
        != "retrospective_nonindependent_formal_test"
        or outputs.get("experiment_ids")
        != [
            "corrective_moe_slope10_full_fit_ensemble",
            "full_fit_native_observed_mean_spectrum",
        ]
        or set(outputs.get("required_files", ())) != expected_files
        or outputs.get("full_226_prediction_array_persisted") is not False
        or outputs.get("sample_or_source_identity_persisted") is not False
        or outputs.get("figures_generated") is not False
    ):
        raise MethodPaperRuntimeError("formal-test output contract drifted")

    gate = dict(overlay.get("execution_gate", {}))
    expected_gate = {
        "explicit_user_authorization_required": True,
        "protocol_itself_authorizes_execution": False,
        "evaluations_allowed": 1,
        "metadata_phase_reads_targets": False,
        "consumption_marker_before_target_read": True,
        "no_overwrite": True,
        "training_allowed": False,
        "model_reselection_allowed": False,
        "e16_allowed": False,
        "e23_allowed": False,
        "push_allowed": False,
    }
    if any(gate.get(key) != value for key, value in expected_gate.items()):
        raise MethodPaperRuntimeError("formal-test execution gate drifted")

    effective["data_boundary"].update(
        {
            "formal_manifest_name": "corrective_formal_serving_manifest.json",
            "formal_split_name": "splits.parquet",
            "formal_split_column": "formal_test_role",
            "formal_role_label": "formal_test",
            "formal_source_manifest_sha256": str(full["manifest_sha256"]),
            "formal_source_split_sha256": str(full["split_sha256"]),
            "formal_source_rows": int(full["expected_rows"]),
            "formal_source_raw_test_rows": int(full["expected_raw_test_rows"]),
            "formal_source_artifact_sha256": artifact_hashes,
        }
    )
    return overlay, outer_overlay, refit_overlay, effective


def load_frozen_formal_baseline(
    result_root: str | Path,
    overlay: Mapping[str, Any],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Load the already-frozen full-fit mean without reopening fit targets."""

    root = Path(result_root)
    contract = dict(overlay["frozen_baseline"])
    manifest_path = root / str(contract["outer_result_manifest_filename"])
    baseline_path = root / str(contract["baseline_filename"])
    if (
        not manifest_path.is_file()
        or sha256_file(manifest_path) != contract["outer_result_manifest_sha256"]
    ):
        raise MethodPaperRuntimeError("formal-test baseline manifest drifted")
    manifest = read_json(manifest_path, label="frozen outer result manifest")
    if manifest.get("status") != contract["source_result_status"]:
        raise MethodPaperRuntimeError("formal-test baseline result status drifted")
    record = dict((manifest.get("files") or {}).get(contract["baseline_filename"], {}))
    if (
        not baseline_path.is_file()
        or baseline_path.stat().st_size != int(contract["baseline_file_bytes"])
        or sha256_file(baseline_path) != contract["baseline_file_sha256"]
        or record.get("sha256") != contract["baseline_file_sha256"]
        or int(record.get("bytes", -1)) != int(contract["baseline_file_bytes"])
    ):
        raise MethodPaperRuntimeError("formal-test frozen baseline drifted")
    frame = pd.read_csv(baseline_path)
    if list(frame.columns) != ["wavelength_nm", "mean_log_ag", "mean_ag"] or len(
        frame
    ) != int(contract["wavelengths"]):
        raise MethodPaperRuntimeError("formal-test baseline schema drifted")
    wavelengths = pd.to_numeric(frame["wavelength_nm"], errors="coerce").to_numpy(
        float
    )
    mean_log = pd.to_numeric(frame["mean_log_ag"], errors="coerce").to_numpy(float)
    mean_linear = pd.to_numeric(frame["mean_ag"], errors="coerce").to_numpy(float)
    if (
        not np.array_equal(wavelengths, np.arange(275.0, 501.0))
        or not np.all(np.isfinite(mean_log))
        or not np.all(np.isfinite(mean_linear) & (mean_linear > 0.0))
        or not np.allclose(np.exp(mean_log), mean_linear, rtol=2.0e-6, atol=1.0e-12)
    ):
        raise MethodPaperRuntimeError("formal-test baseline values drifted")
    return mean_log.astype(np.float32), frame


def validate_authorization_certificate(
    path: str | Path,
    *,
    protocol_sha256: str,
    runtime_code_commit: str,
) -> dict[str, Any]:
    """Validate a user-issued authorization without inferring permission."""

    payload = read_json(path, label="formal-test authorization certificate")
    expected = {
        "status": AUTHORIZATION_STATUS,
        "protocol_sha256": _hash(protocol_sha256, label="protocol hash"),
        "runtime_code_commit": _commit(runtime_code_commit, label="runtime commit"),
        "evaluation_role": "retrospective_nonindependent_formal_test",
        "evaluations_allowed": 1,
        "model_or_hyperparameter_changes_allowed": False,
        "formal_test_may_select_model": False,
        "e16_allowed": False,
        "e23_allowed": False,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise MethodPaperRuntimeError("formal-test authorization binding drifted")
    if payload.get("explicit_user_authorization_recorded") is not True:
        raise MethodPaperRuntimeError("explicit formal-test authorization is absent")
    message_sha = _hash(
        payload.get("authorization_message_sha256"),
        label="authorization message hash",
    )
    if message_sha == "0" * 64:
        raise MethodPaperRuntimeError("authorization message hash is invalid")
    return payload


@dataclass(frozen=True)
class CorrectiveFormalServing:
    samples: pd.DataFrame
    raw_dynamic: np.ndarray
    raw_static: np.ndarray
    wavelengths: np.ndarray
    sample_weights: np.ndarray
    component_ids: np.ndarray
    requested_ids: tuple[str, ...]
    manifest_sha256: str
    split_sha256: str
    source_manifest_sha256: str
    source_split_sha256: str


def validate_formal_preflight_certificate(
    path: str | Path,
    *,
    expected_sha256: str,
    protocol_sha256: str,
    authorization_sha256: str,
    runtime_code_commit: str,
    serving: CorrectiveFormalServing,
    outer_overlay: Mapping[str, Any],
    planned_output_id: str,
    planned_consumption_marker_id: str,
) -> dict[str, Any]:
    """Validate the target-free CUDA preflight and its execution binding."""

    certificate_path = Path(path)
    if sha256_file(certificate_path) != _hash(
        expected_sha256,
        label="formal-test preflight hash",
    ):
        raise MethodPaperRuntimeError("formal-test preflight hash mismatch")
    payload = read_json(certificate_path, label="formal-test preflight certificate")
    expected = {
        "status": FORMAL_PREFLIGHT_STATUS,
        "code_commit": _commit(runtime_code_commit, label="runtime commit"),
        "protocol_sha256": _hash(protocol_sha256, label="protocol hash"),
        "authorization_certificate_sha256": _hash(
            authorization_sha256,
            label="authorization hash",
        ),
        "refit_verification_certificate_sha256": str(
            outer_overlay["refit_authority"][
                "independent_verification_certificate_sha256"
            ]
        ),
        "ensemble_manifest_sha256": str(
            outer_overlay["refit_authority"]["ensemble_manifest_sha256"]
        ),
        "formal_serving_manifest_sha256": serving.manifest_sha256,
        "formal_serving_split_sha256": serving.split_sha256,
        "formal_test_metadata_rows": len(serving.samples),
        "planned_output_id": planned_output_id,
        "planned_consumption_marker_id": planned_consumption_marker_id,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise MethodPaperRuntimeError("formal-test preflight binding drifted")
    smoke = list(payload.get("checkpoint_smoke_records", ()))
    if len(smoke) != 3 or any(
        record.get("strict_state_load") is not True
        or record.get("finite_forward") is not True
        or record.get("forward_shape") != [record.get("forward_rows"), 226]
        for record in smoke
    ):
        raise MethodPaperRuntimeError("formal-test CUDA smoke records drifted")
    declarations = dict(payload.get("declarations", {}))
    expected_declarations = {
        "formal_test_metadata_rows_read": len(serving.samples),
        "formal_test_target_rows_read": 0,
        "formal_test_values_read": False,
        "formal_test_observed_mask_read": False,
        "consumption_marker_created": False,
        "training_started": False,
        "optimizer_created": False,
        "e16_run": False,
        "e23_run": False,
        "output_root_created": False,
        "main_model_reselected": False,
        "absolute_paths_persisted": False,
    }
    if declarations != expected_declarations:
        raise MethodPaperRuntimeError("formal-test preflight safety drifted")
    return payload


def load_corrective_formal_serving(
    serving_root: str | Path,
    protocol: Mapping[str, Any],
) -> CorrectiveFormalServing:
    """Load the authorized metadata-only formal-test authority."""

    root = Path(serving_root)
    boundary = dict(protocol["data_boundary"])
    manifest_path = root / str(boundary["formal_manifest_name"])
    split_path = root / str(boundary["formal_split_name"])
    manifest_hash = sha256_file(manifest_path)
    split_hash = sha256_file(split_path)
    manifest = read_json(manifest_path, label="formal serving manifest")
    if manifest.get("status") != FORMAL_SERVING_STATUS:
        raise MethodPaperRuntimeError("formal serving status drifted")
    if manifest.get("source_model_view_manifest_sha256") != boundary[
        "formal_source_manifest_sha256"
    ] or manifest.get("source_split_sha256") != boundary["formal_source_split_sha256"]:
        raise MethodPaperRuntimeError("formal serving source binding drifted")
    declarations = dict(manifest.get("declarations", {}))
    expected_declarations = {
        "formal_test_metadata_rows_materialized": int(manifest.get("raw_test_rows", -1)),
        "formal_test_target_rows_read": 0,
        "formal_test_values_read": False,
        "domain_rules_use_targets_or_residuals": False,
        "training_run": False,
        "e16_run": False,
        "e23_run": False,
        "absolute_paths_persisted": False,
    }
    if any(declarations.get(key) != value for key, value in expected_declarations.items()):
        raise MethodPaperRuntimeError("formal serving safety declaration drifted")
    artifact_names = {
        "samples": "samples.parquet",
        "splits": "splits.parquet",
        "domain_decisions": "domain_decisions.parquet",
        "arc2004_depth_decisions": "arc2004_depth_decisions.parquet",
    }
    artifacts = dict(manifest.get("artifacts", {}))
    if set(artifacts) != set(artifact_names):
        raise MethodPaperRuntimeError("formal serving artifact set drifted")
    for name, filename in artifact_names.items():
        record = dict(artifacts[name])
        path = root / filename
        if (
            record.get("path") != filename
            or not path.is_file()
            or int(record.get("bytes", -1)) != path.stat().st_size
            or _hash(record.get("sha256"), label=f"formal serving {name} hash")
            != sha256_file(path)
        ):
            raise MethodPaperRuntimeError(f"formal serving artifact drifted: {name}")
    serving = load_serving_view(root)
    splits = pd.read_parquet(split_path)
    required = {
        "sample_id",
        str(boundary["formal_split_column"]),
        "quotient_leakage_component_id",
        "sample_group_id",
    }
    if not required.issubset(splits.columns):
        raise MethodPaperRuntimeError("formal serving split schema drifted")
    sample_ids = serving.samples["sample_id"].astype(str)
    split_ids = splits["sample_id"].astype(str)
    if split_ids.duplicated().any() or split_ids.tolist() != sample_ids.tolist():
        raise MethodPaperRuntimeError("formal serving sample/split order drifted")
    roles = splits[str(boundary["formal_split_column"])].astype(str)
    if set(roles) != {str(boundary["formal_role_label"])}:
        raise MethodPaperRuntimeError("formal serving role drifted")
    if len(serving.samples) != int(manifest.get("retained_test_rows", -1)):
        raise MethodPaperRuntimeError("formal serving retained-row count drifted")

    component = splits["quotient_leakage_component_id"].astype("string").str.strip()
    groups = splits["sample_group_id"].astype("string").str.strip()
    for values, label in ((component, "component"), (groups, "sample group")):
        if values.isna().any() or values.str.lower().isin({"", "nan", "none", "null"}).any():
            raise MethodPaperRuntimeError(f"formal serving {label} IDs are invalid")

    loss = protocol["common_neural_training"]["loss"]["sample_group_weighting"]
    weights = sample_group_power_weights(
        serving.samples,
        power=float(loss["weight_power"]),
    )
    profile = dict(loss.get("profile_depth_bin_balance", {}))
    if bool(profile.get("enabled", False)):
        weights = profile_depth_bin_balanced_weights(
            serving.samples,
            weights,
            np.full(len(serving.samples), "formal_test", dtype=object),
            source_file_suffixes=tuple(profile["source_file_suffixes"]),
            source_file_contains=tuple(profile["source_file_contains"]),
            depth_bin_width_m=float(profile["depth_bin_width_m"]),
            require_single_datetime_and_location=bool(
                profile.get("require_single_datetime_and_location", True)
            ),
            invalid_depth_policy=str(
                profile.get("invalid_depth_policy", "retain_base_weight")
            ),
        )
    return CorrectiveFormalServing(
        samples=serving.samples,
        raw_dynamic=serving.dynamic,
        raw_static=serving.static,
        wavelengths=serving.wavelengths.astype(np.float32),
        sample_weights=np.asarray(weights, dtype=np.float32),
        component_ids=component.astype(str).to_numpy(),
        requested_ids=tuple(sample_ids.tolist()),
        manifest_sha256=manifest_hash,
        split_sha256=split_hash,
        source_manifest_sha256=str(manifest["source_model_view_manifest_sha256"]),
        source_split_sha256=str(manifest["source_split_sha256"]),
    )


def load_corrective_formal_targets(
    serving: CorrectiveFormalServing,
    *,
    source_model_view: str | Path,
    protocol: Mapping[str, Any],
    consumption_marker: str | Path,
) -> MethodPaperOuterValidation:
    """Open exactly the retained formal-test targets after consumption begins."""

    marker = read_json(consumption_marker, label="formal-test consumption marker")
    if marker.get("status") != CONSUMPTION_STATUS:
        raise MethodPaperRuntimeError("formal-test consumption has not started")
    source_root = Path(source_model_view)
    boundary = dict(protocol["data_boundary"])
    source_artifacts = dict(boundary["formal_source_artifact_sha256"])
    source_manifest = source_root / "internal_provisional_model_view_manifest.json"
    source_split = source_root / "splits.parquet"
    if (
        sha256_file(source_manifest) != boundary["formal_source_manifest_sha256"]
        or sha256_file(source_split) != boundary["formal_source_split_sha256"]
    ):
        raise MethodPaperRuntimeError("formal-test source authority drifted")
    for name, filename in (
        ("samples", "samples.parquet"),
        ("values", "values.parquet"),
        ("observed_mask", "observed_mask.parquet"),
        ("training_mask", "training_mask.parquet"),
        ("interpolated_mask", "interpolated_mask.parquet"),
        ("splits", "splits.parquet"),
    ):
        if sha256_file(source_root / filename) != source_artifacts[name]:
            raise MethodPaperRuntimeError(f"formal-test source artifact drifted: {name}")
    source = load_serving_view(source_root)
    targets = load_fit_view(source, serving.requested_ids)
    if tuple(targets.sample_ids) != serving.requested_ids:
        raise MethodPaperRuntimeError("formal-test target order drifted")
    if targets.values.shape != (len(serving.requested_ids), 226):
        raise MethodPaperRuntimeError("formal-test target shape drifted")
    return MethodPaperOuterValidation(
        samples=serving.samples,
        raw_dynamic=serving.raw_dynamic,
        raw_static=serving.raw_static,
        values=targets.values,
        observed_mask=targets.observed_mask,
        wavelengths=targets.wavelengths.astype(np.float32),
        sample_weights=serving.sample_weights,
        component_ids=serving.component_ids,
        native_support_classes=native_support_class_labels(
            targets.observed_mask,
            protocol["common_neural_training"]["loss"].get(
                "native_support_interpolation", {}
            ).get("classes"),
        ),
        manifest_sha256=serving.manifest_sha256,
        split_sha256=serving.split_sha256,
    )


__all__ = [
    "AUTHORIZATION_STATUS",
    "CONSUMPTION_STATUS",
    "FORMAL_PREFLIGHT_STATUS",
    "FORMAL_PROTOCOL_STATUS",
    "FORMAL_RESULT_STATUS",
    "FORMAL_SERVING_STATUS",
    "FORMAL_VERIFICATION_STATUS",
    "CorrectiveFormalServing",
    "load_corrective_formal_serving",
    "load_corrective_formal_targets",
    "load_formal_test_protocol",
    "load_frozen_formal_baseline",
    "read_json",
    "validate_authorization_certificate",
    "validate_formal_preflight_certificate",
]
