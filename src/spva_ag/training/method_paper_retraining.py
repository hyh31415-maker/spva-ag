"""Validation helpers for the frozen SPVA-Ag method-paper retraining protocol."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any, Mapping

import yaml


PROTOCOL_STATUS = "spva_ag_method_paper_retraining_protocol_frozen_nonexecuting"
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class RetrainingProtocolError(ValueError):
    """Raised when a retraining protocol or bound authority drifts."""


def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RetrainingProtocolError("retraining protocol is not a mapping")
    return payload


def _safe_source(repo_root: Path, record: Mapping[str, Any], label: str) -> Path:
    relative = Path(str(record.get("relative_path", "")))
    expected = str(record.get("sha256", "")).casefold()
    if relative.is_absolute() or ".." in relative.parts:
        raise RetrainingProtocolError(f"{label} path is unsafe")
    path = repo_root / relative
    if SHA256_PATTERN.fullmatch(expected) is None or not path.is_file():
        raise RetrainingProtocolError(f"{label} authority is absent")
    if sha256_path(path) != expected:
        raise RetrainingProtocolError(f"{label} authority hash drifted")
    return path


def _require_hashes(mapping: Mapping[str, Any], keys: tuple[str, ...], label: str) -> None:
    for key in keys:
        if SHA256_PATTERN.fullmatch(str(mapping.get(key, "")).casefold()) is None:
            raise RetrainingProtocolError(f"{label} hash is invalid: {key}")


def load_retraining_protocol(
    path: str | Path,
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    """Load and fail-closed validate the complete frozen retraining protocol."""

    protocol = _load_yaml(Path(path))
    if protocol.get("status") != PROTOCOL_STATUS:
        raise RetrainingProtocolError("retraining protocol status drifted")
    root = Path(repo_root)
    lineage = dict(protocol.get("lineage", {}))
    expected_lineage = {
        "base_protocol",
        "support_aware_selection_protocol",
        "prior_validation_evidence",
        "development_view_config",
    }
    if set(lineage) != expected_lineage:
        raise RetrainingProtocolError("retraining lineage set drifted")
    source_paths = {
        name: _safe_source(root, dict(record), name)
        for name, record in lineage.items()
    }
    base = _load_yaml(source_paths["base_protocol"])
    corrective = _load_yaml(source_paths["support_aware_selection_protocol"])
    evidence = _load_yaml(source_paths["prior_validation_evidence"])
    development_config = _load_yaml(source_paths["development_view_config"])
    if (
        evidence.get("status") != "method_paper_corrective_evidence_frozen_pretest"
        or (evidence.get("model") or {}).get("candidate_id") != "corrective_moe_slope10"
        or development_config.get("status")
        != "frozen_train_validation_only_development_view_nonexecuting"
    ):
        raise RetrainingProtocolError("selected-model or development lineage drifted")
    candidates = {
        str(item.get("candidate_id")): dict(item)
        for item in (corrective.get("candidate_screen") or {}).get("candidates", [])
    }
    selected = candidates.get("corrective_moe_slope10")
    if selected != {
        "candidate_id": "corrective_moe_slope10",
        "slope_loss_weight": 10.0,
        "spectral_output_rank": 0,
        "spectral_output_basis": "full",
    }:
        raise RetrainingProtocolError("support-aware selected candidate drifted")

    authority = dict(protocol.get("development_authority", {}))
    _require_hashes(
        authority,
        (
            "manifest_sha256",
            "validation_certificate_sha256",
            "samples_sha256",
            "split_sha256",
            "values_sha256",
            "observed_mask_sha256",
            "training_mask_sha256",
            "interpolated_mask_sha256",
        ),
        "development authority",
    )
    boundary = dict(protocol.get("data_boundary", {}))
    expected_boundary = {
        "fit": 218_865,
        "selection": 46_876,
        "formal_test_materialized": 0,
    }
    if (
        boundary.get("train_manifest_name") != "method_paper_development_view_manifest.json"
        or boundary.get("split_artifact_name") != "splits.parquet"
        or boundary.get("inner_split_column") != "internal_provisional_split"
        or boundary.get("inner_rows") != expected_boundary
        or int(boundary.get("development_rows", -1)) != 265_741
        or int(boundary.get("formal_test_target_rows_returned_to_python", -1)) != 0
        or boundary.get("quotient_components_cross_roles") is not False
        or boundary.get("sample_groups_cross_roles") is not False
    ):
        raise RetrainingProtocolError("retraining data boundary drifted")

    feature_contract = dict(protocol.get("feature_contract", {}))
    base_features = dict(base.get("feature_contract", {}))
    for key in (
        "dynamic_features",
        "derived_dynamic_features",
        "static_features",
        "dynamic_feature_count",
        "static_feature_count",
        "ordered_input_count",
    ):
        if feature_contract.get(key) != base_features.get(key):
            raise RetrainingProtocolError(f"retraining feature contract drifted: {key}")
    if (
        int(feature_contract.get("dynamic_feature_count", -1)) != 48
        or int(feature_contract.get("static_feature_count", -1)) != 8
        or int(feature_contract.get("ordered_input_count", -1)) != 56
    ):
        raise RetrainingProtocolError("retraining feature dimensions drifted")

    reporting = dict(protocol.get("main_model_reporting", {}))
    architecture = dict(reporting.get("architecture", {}))
    expected_architecture = dict((base.get("main_model_reporting") or {}).get("architecture", {}))
    expected_architecture.update(
        {"spectral_output_rank": 0, "spectral_output_basis": "full"}
    )
    if (
        reporting.get("candidate_id") != "spva_ag_main_model"
        or reporting.get("lineage_candidate_id") != "corrective_moe_slope10"
        or reporting.get("architecture_id") != "auxiliary_residual_moe"
        or reporting.get("seeds") != [0, 19, 42]
        or reporting.get("member_combination") != "median_log"
        or architecture != expected_architecture
    ):
        raise RetrainingProtocolError("retraining model architecture drifted")

    training = dict(protocol.get("common_neural_training", {}))
    expected_training = {
        "seeds": [0, 19, 42],
        "max_epochs": 35,
        "patience": 7,
        "batch_size": 4096,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "learning_rate_schedule": "constant",
        "optimizer": "adamw",
        "numerical_precision": "torch_float32_no_amp",
        "device": "cuda",
        "member_combination": "median_log",
        "prediction_log_clip": [-20.0, 9.0],
    }
    if any(training.get(key) != value for key, value in expected_training.items()):
        raise RetrainingProtocolError("retraining optimizer or schedule drifted")
    loss = dict(training.get("loss", {}))
    classes = list((loss.get("native_support_interpolation") or {}).get("classes", []))
    expected_classes = [
        ("unsupported", 0, 0, 0.0),
        ("few_band", 1, 5, 0.0),
        ("sparse_multiband", 6, 31, 0.25),
        ("dense_spectrum", 32, 226, 0.25),
    ]
    observed_classes = [
        (
            str(item.get("support_class_id")),
            int(item.get("min_observed", -1)),
            int(item.get("max_observed", -1)),
            float(item.get("interpolated_target_weight", -1.0)),
        )
        for item in classes
    ]
    profile = dict((loss.get("sample_group_weighting") or {}).get("profile_depth_bin_balance", {}))
    if (
        float(loss.get("slope_loss_weight", -1.0)) != 10.0
        or int(loss.get("slope_min_observed", -1)) != 6
        or float(loss.get("slope_min_span_fraction", -1.0)) != 0.75
        or observed_classes != expected_classes
        or profile.get("enabled") is not True
        or float(profile.get("depth_bin_width_m", -1.0)) != 0.25
    ):
        raise RetrainingProtocolError("retraining support-aware loss drifted")

    report = dict(protocol.get("reporting_contract", {}))
    if (
        report.get("representative_outputs", {}).get("magnitude")
        != ["ag275", "ag350", "ag380", "ag443"]
        or report.get("representative_outputs", {}).get("spectral_window_slopes")
        != ["S275-295", "S380-443"]
        or int(report.get("validation_rows", -1)) != 46_876
        or int(report.get("formal_test_rows", -1)) != 0
        or report.get("formal_test_may_reselect_or_retune") is not False
    ):
        raise RetrainingProtocolError("retraining reporting contract drifted")

    gate = dict(protocol.get("execution_gate", {}))
    required_true = (
        "preflight_required",
        "no_overwrite",
        "hidden_persistent_remote_process_required",
        "exact_code_commit_required",
        "exact_config_sha256_required",
        "exact_input_hashes_required",
    )
    required_false = (
        "protocol_itself_starts_training",
        "automatic_concurrency_change_allowed",
        "formal_test_access_allowed",
        "e16_allowed",
        "e23_allowed",
        "push_allowed",
        "private_absolute_paths_persisted_in_tracked_files",
    )
    if (
        any(gate.get(key) is not True for key in required_true)
        or any(gate.get(key) is not False for key in required_false)
        or int(gate.get("training_job_concurrency", -1)) != 1
    ):
        raise RetrainingProtocolError("retraining execution gate drifted")
    return protocol


__all__ = [
    "PROTOCOL_STATUS",
    "RetrainingProtocolError",
    "load_retraining_protocol",
    "sha256_path",
]
