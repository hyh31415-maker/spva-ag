"""Fail-closed boundaries for the one-time method-paper formal test."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from spva_ag.evaluation.method_paper import (
    MethodPaperOuterServing,
    MethodPaperOuterValidation,
    native_support_class_labels,
)
from spva_ag.training.dataset import load_fit_view, load_serving_view
from spva_ag.training.method_paper import (
    MethodPaperRuntimeError,
    profile_depth_bin_balanced_weights,
    sample_group_power_weights,
    sha256_file,
)


PRESTAGE_STATUS = "spva_ag_method_paper_formal_prestage_completed_valid"
SERVING_STATUS = "spva_ag_method_paper_formal_metadata_serving_built_valid"
BASELINE_STATUS = "spva_ag_method_paper_full_development_baseline_built_valid"
PREFLIGHT_STATUS = "spva_ag_method_paper_formal_test_target_free_preflight_passed"
AUTHORIZATION_STATUS = "spva_ag_method_paper_formal_test_explicit_authorization_valid"
CONSUMPTION_STATUS = "spva_ag_method_paper_formal_test_consumption_started"
RESULT_STATUS = "spva_ag_method_paper_formal_test_completed_valid"
VERIFICATION_STATUS = "spva_ag_method_paper_formal_test_verified_valid"
REFIT_STATUS = "spva_ag_method_paper_full_fit_refit_completed_valid"
REFIT_VERIFICATION_STATUS = "spva_ag_method_paper_full_fit_refit_verified_valid"
REFIT_MEMBER_STATUS = "method_paper_corrective_refit_member_completed_valid"
SHA256 = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class FormalTestAuthority:
    serving: MethodPaperOuterServing
    prestage_manifest_sha256: str
    baseline_manifest_sha256: str
    baseline_sha256: str
    baseline_mean_log: np.ndarray


def read_json(path: str | Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MethodPaperRuntimeError(f"invalid {label}") from exc
    if not isinstance(payload, dict):
        raise MethodPaperRuntimeError(f"{label} is not a JSON object")
    return payload


def require_hash(path: str | Path, expected: object, label: str) -> str:
    value = str(expected).strip().casefold()
    artifact = Path(path)
    if SHA256.fullmatch(value) is None or not artifact.is_file():
        raise MethodPaperRuntimeError(f"{label} is absent or its hash is invalid")
    if sha256_file(artifact) != value:
        raise MethodPaperRuntimeError(f"{label} hash drifted")
    return value


def require_commit(value: object, label: str) -> str:
    commit = str(value).strip().casefold()
    if COMMIT.fullmatch(commit) is None:
        raise MethodPaperRuntimeError(f"{label} is invalid")
    return commit


def _validate_zero_target_declarations(
    payload: Mapping[str, Any], label: str
) -> None:
    declarations = dict(payload.get("declarations", {}))
    if (
        int(declarations.get("formal_test_target_rows_read", -1)) != 0
        or declarations.get("formal_test_values_read") is not False
        or declarations.get("e16_run") is not False
        or declarations.get("e23_run") is not False
        or declarations.get("absolute_paths_persisted") is not False
    ):
        raise MethodPaperRuntimeError(f"{label} safety declarations drifted")


def load_formal_test_authority(
    prestage_root: str | Path,
    config: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> FormalTestAuthority:
    """Load formal-test metadata and baseline without opening target stores."""

    root = Path(prestage_root)
    prestage = dict(config["prestage_authority"])
    prestage_path = root / str(prestage["manifest_name"])
    prestage_sha = require_hash(
        prestage_path, prestage["manifest_sha256"], "formal prestage manifest"
    )
    prestage_payload = read_json(prestage_path, "formal prestage manifest")
    if (
        prestage_payload.get("status") != PRESTAGE_STATUS
        or int(prestage_payload.get("formal_test_metadata_rows", -1))
        != int(config["formal_test"]["rows"])
    ):
        raise MethodPaperRuntimeError("formal prestage manifest contract drifted")
    _validate_zero_target_declarations(prestage_payload, "formal prestage")

    serving_root = root / str(prestage["serving_directory"])
    serving_path = serving_root / str(prestage["serving_manifest_name"])
    serving_sha = require_hash(
        serving_path,
        prestage["serving_manifest_sha256"],
        "formal serving manifest",
    )
    serving_payload = read_json(serving_path, "formal serving manifest")
    if (
        serving_payload.get("status") != SERVING_STATUS
        or serving_payload.get("source_manifest_sha256")
        != config["source_complete_authority"]["manifest_sha256"]
        or serving_payload.get("source_split_sha256")
        != config["source_complete_authority"]["split_sha256"]
        or int(serving_payload.get("formal_test_metadata_rows", -1))
        != int(config["formal_test"]["rows"])
    ):
        raise MethodPaperRuntimeError("formal serving manifest contract drifted")
    _validate_zero_target_declarations(serving_payload, "formal serving")
    artifacts = dict(serving_payload.get("artifacts", {}))
    samples_path = serving_root / "samples.parquet"
    split_path = serving_root / "splits.parquet"
    for name, path, expected in (
        ("samples", samples_path, prestage["serving_samples_sha256"]),
        ("splits", split_path, prestage["serving_split_sha256"]),
    ):
        require_hash(path, expected, f"formal serving {name}")
        record = dict(artifacts.get(name, {}))
        if (
            record.get("path") != path.name
            or record.get("sha256") != str(expected)
            or int(record.get("rows", -1)) != int(config["formal_test"]["rows"])
        ):
            raise MethodPaperRuntimeError(f"formal serving {name} record drifted")
    if serving_sha != prestage_payload.get("formal_serving_manifest_sha256"):
        raise MethodPaperRuntimeError("prestage/serving manifest binding drifted")

    raw = load_serving_view(serving_root)
    splits = pd.read_parquet(split_path)
    required = {
        "sample_id",
        "formal_test_role",
        "sample_group_id",
        "sample_group_weight",
        "quotient_leakage_component_id",
    }
    if not required.issubset(splits.columns) or len(raw.samples) != int(
        config["formal_test"]["rows"]
    ):
        raise MethodPaperRuntimeError("formal serving split schema or rows drifted")
    sample_ids = raw.samples["sample_id"].astype(str)
    split_ids = splits["sample_id"].astype(str)
    if (
        sample_ids.duplicated().any()
        or split_ids.duplicated().any()
        or sample_ids.tolist() != split_ids.tolist()
        or set(splits["formal_test_role"].astype(str)) != {"formal_test"}
    ):
        raise MethodPaperRuntimeError("formal serving role or order drifted")

    weighting = dict(
        protocol["common_neural_training"]["loss"]["sample_group_weighting"]
    )
    weights = sample_group_power_weights(
        raw.samples, power=float(weighting["weight_power"])
    )
    profile = dict(weighting.get("profile_depth_bin_balance", {}))
    if bool(profile.get("enabled", False)):
        weights = profile_depth_bin_balanced_weights(
            raw.samples,
            weights,
            np.full(len(raw.samples), "formal_test", dtype=object),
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
    components = splits["quotient_leakage_component_id"].astype("string").str.strip()
    if components.isna().any() or components.str.lower().isin(
        {"", "nan", "none", "null"}
    ).any():
        raise MethodPaperRuntimeError("formal serving component IDs are invalid")
    serving = MethodPaperOuterServing(
        samples=raw.samples,
        raw_dynamic=raw.dynamic,
        raw_static=raw.static,
        wavelengths=raw.wavelengths.astype(np.float32),
        sample_weights=np.asarray(weights, dtype=np.float32),
        component_ids=components.astype(str).to_numpy(),
        requested_ids=tuple(sample_ids.tolist()),
        manifest_sha256=serving_sha,
        split_sha256=str(prestage["serving_split_sha256"]),
    )

    baseline_root = root / str(prestage["baseline_directory"])
    baseline_manifest_path = baseline_root / str(prestage["baseline_manifest_name"])
    baseline_manifest_sha = require_hash(
        baseline_manifest_path,
        prestage["baseline_manifest_sha256"],
        "formal baseline manifest",
    )
    baseline_payload = read_json(baseline_manifest_path, "formal baseline manifest")
    if (
        baseline_payload.get("status") != BASELINE_STATUS
        or int(baseline_payload.get("development_rows", -1)) != 265741
        or int(baseline_payload.get("native_observed_cells", -1)) != 7916273
    ):
        raise MethodPaperRuntimeError("formal baseline manifest contract drifted")
    _validate_zero_target_declarations(baseline_payload, "formal baseline")
    baseline_record = dict(baseline_payload.get("baseline", {}))
    baseline_path = baseline_root / str(baseline_record.get("path", ""))
    baseline_sha = require_hash(
        baseline_path, prestage["baseline_sha256"], "formal baseline"
    )
    if (
        baseline_record.get("sha256") != baseline_sha
        or int(baseline_record.get("rows", -1)) != 226
        or baseline_manifest_sha
        != prestage_payload.get("full_development_baseline_manifest_sha256")
        or baseline_sha != prestage_payload.get("full_development_baseline_sha256")
    ):
        raise MethodPaperRuntimeError("prestage/baseline binding drifted")
    baseline = pd.read_csv(baseline_path)
    expected_wavelengths = np.arange(275, 501, dtype=int)
    if (
        list(baseline.columns)
        != ["wavelength_nm", "mean_log_ag", "mean_ag_m_inverse"]
        or not np.array_equal(
            baseline["wavelength_nm"].to_numpy(dtype=int), expected_wavelengths
        )
    ):
        raise MethodPaperRuntimeError("formal baseline schema drifted")
    mean_log = baseline["mean_log_ag"].to_numpy(dtype=np.float32)
    if mean_log.shape != (226,) or not np.all(np.isfinite(mean_log)):
        raise MethodPaperRuntimeError("formal baseline values drifted")
    return FormalTestAuthority(
        serving=serving,
        prestage_manifest_sha256=prestage_sha,
        baseline_manifest_sha256=baseline_manifest_sha,
        baseline_sha256=baseline_sha,
        baseline_mean_log=mean_log,
    )


def validate_preflight_certificate(
    path: str | Path,
    expected_sha256: object,
    config: Mapping[str, Any],
    config_sha256: str,
    authority: FormalTestAuthority,
) -> dict[str, Any]:
    certificate_sha = require_hash(path, expected_sha256, "formal preflight")
    payload = read_json(path, "formal preflight certificate")
    expected = {
        "status": PREFLIGHT_STATUS,
        "config_sha256": config_sha256,
        "runtime_code_commit": config["runtime"]["code_commit"],
        "prestage_manifest_sha256": authority.prestage_manifest_sha256,
        "formal_serving_manifest_sha256": authority.serving.manifest_sha256,
        "formal_serving_split_sha256": authority.serving.split_sha256,
        "baseline_manifest_sha256": authority.baseline_manifest_sha256,
        "baseline_sha256": authority.baseline_sha256,
        "formal_test_metadata_rows": int(config["formal_test"]["rows"]),
        "planned_output_id": config["outputs"]["result_id"],
        "planned_consumption_marker_id": config["outputs"]["consumption_marker_id"],
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise MethodPaperRuntimeError("formal preflight binding drifted")
    smoke = list(payload.get("checkpoint_smoke_records", ()))
    if len(smoke) != 3 or any(
        record.get("strict_state_load") is not True
        or record.get("finite_cuda_forward") is not True
        or record.get("forward_shape") != [int(record.get("forward_rows", -1)), 226]
        for record in smoke
    ):
        raise MethodPaperRuntimeError("formal preflight CUDA smoke drifted")
    _validate_zero_target_declarations(payload, "formal preflight")
    return {**payload, "certificate_sha256": certificate_sha}


def validate_authorization_certificate(
    path: str | Path,
    expected_sha256: object,
    config: Mapping[str, Any],
    config_sha256: str,
    preflight_sha256: str,
) -> dict[str, Any]:
    certificate_sha = require_hash(path, expected_sha256, "formal authorization")
    payload = read_json(path, "formal authorization certificate")
    expected = {
        "status": AUTHORIZATION_STATUS,
        "config_sha256": config_sha256,
        "runtime_code_commit": config["runtime"]["code_commit"],
        "preflight_certificate_sha256": preflight_sha256,
        "evaluation_role": "retrospective_nonindependent_formal_test",
        "evaluations_allowed": 1,
        "model_or_hyperparameter_changes_allowed": False,
        "formal_test_may_select_model": False,
        "e16_allowed": False,
        "e23_allowed": False,
        "explicit_user_authorization_recorded": True,
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise MethodPaperRuntimeError("formal authorization binding drifted")
    if SHA256.fullmatch(str(payload.get("authorization_message_sha256", ""))) is None:
        raise MethodPaperRuntimeError("formal authorization message hash is invalid")
    return {**payload, "certificate_sha256": certificate_sha}


def validate_refit_authority(
    run_root: str | Path,
    verification_certificate: str | Path,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate every frozen refit artifact before formal-test inference."""

    root = Path(run_root)
    expected = dict(config["refit_authority"])
    if root.name != expected["run_id"]:
        raise MethodPaperRuntimeError("formal refit run ID drifted")
    manifest_path = root / str(expected["manifest_name"])
    manifest_sha = require_hash(
        manifest_path, expected["manifest_sha256"], "formal refit manifest"
    )
    verifier_sha = require_hash(
        verification_certificate,
        expected["verification_certificate_sha256"],
        "formal refit verification certificate",
    )
    manifest = read_json(manifest_path, "formal refit manifest")
    verifier = read_json(
        verification_certificate, "formal refit verification certificate"
    )
    declarations = dict(manifest.get("declarations", {}))
    members = [dict(item) for item in manifest.get("members", ())]
    expected_members = [dict(item) for item in expected["members"]]
    if (
        manifest.get("status") != REFIT_STATUS
        or manifest.get("code_commit") != expected["training_code_commit"]
        or manifest.get("config_sha256") != expected["training_config_sha256"]
        or manifest.get("preflight_certificate_sha256")
        != expected["training_preflight_sha256"]
        or manifest.get("model_id") != "spva_ag_main_model"
        or manifest.get("architecture_id") != "auxiliary_residual_moe"
        or manifest.get("member_combination") != "median_log"
        or int(manifest.get("counts", {}).get("full_fit_rows", -1)) != 265741
        or int(manifest.get("counts", {}).get("formal_test_rows", -1)) != 0
        or declarations.get("model_selection_frozen_before_refit") is not True
        or declarations.get("fixed_epochs_selected_only_from_validation") is not True
        or int(declarations.get("formal_test_target_rows_read", -1)) != 0
        or declarations.get("formal_test_values_read") is not False
        or declarations.get("e16_run") is not False
        or declarations.get("e23_run") is not False
        or len(members) != 3
    ):
        raise MethodPaperRuntimeError("formal refit manifest contract drifted")
    verifier_declarations = dict(verifier.get("declarations", {}))
    if (
        verifier.get("status") != REFIT_VERIFICATION_STATUS
        or verifier.get("refit_manifest_sha256") != manifest_sha
        or verifier.get("code_commit") != expected["training_code_commit"]
        or verifier.get("config_sha256") != expected["training_config_sha256"]
        or verifier.get("preflight_certificate_sha256")
        != expected["training_preflight_sha256"]
        or len(verifier.get("members", ())) != 3
        or int(verifier_declarations.get("formal_test_target_rows_read", -1)) != 0
        or verifier_declarations.get("formal_test_values_read") is not False
        or verifier_declarations.get("e16_run") is not False
        or verifier_declarations.get("e23_run") is not False
    ):
        raise MethodPaperRuntimeError("formal refit verification contract drifted")
    by_seed = {int(item["seed"]): item for item in members}
    output: list[dict[str, Any]] = []
    for frozen in expected_members:
        seed = int(frozen["seed"])
        record = dict(by_seed.get(seed, {}))
        for field in (
            "fixed_epochs",
            "completion_sha256",
            "checkpoint_sha256",
            "normalization_sha256",
        ):
            if record.get(field) != frozen[field]:
                raise MethodPaperRuntimeError(f"formal refit member {seed} {field} drifted")
        leaf = root / "spva_ag_main_model_full_fit" / f"seed-{seed}"
        completion_path = leaf / "completed.json"
        checkpoint_path = leaf / "final_checkpoint.pt"
        normalization_path = leaf / "normalization.json"
        require_hash(
            completion_path,
            frozen["completion_sha256"],
            f"formal refit member {seed} completion",
        )
        require_hash(
            checkpoint_path,
            frozen["checkpoint_sha256"],
            f"formal refit member {seed} checkpoint",
        )
        require_hash(
            normalization_path,
            frozen["normalization_sha256"],
            f"formal refit member {seed} normalization",
        )
        completion = read_json(
            completion_path, f"formal refit member {seed} completion"
        )
        if (
            completion.get("status") != REFIT_MEMBER_STATUS
            or completion.get("experiment_id") != "spva_ag_main_model_full_fit"
            or int(completion.get("seed", -1)) != seed
            or int(completion.get("selected_epoch", -1))
            != int(frozen["fixed_epochs"])
            or int(completion.get("formal_test_rows", -1)) != 0
            or completion.get("e16_run") is not False
            or completion.get("e23_run") is not False
        ):
            raise MethodPaperRuntimeError(f"formal refit member {seed} completion drifted")
        output.append(
            {
                **frozen,
                "member_directory": leaf,
                "checkpoint_path": checkpoint_path,
                "normalization_path": normalization_path,
            }
        )
    if len({str(item["normalization_sha256"]) for item in output}) != 1:
        raise MethodPaperRuntimeError("formal refit member normalizations differ")
    if str(output[0]["normalization_sha256"]) != expected["normalization_sha256"]:
        raise MethodPaperRuntimeError("formal refit normalization authority drifted")
    return (
        {
            **manifest,
            "manifest_sha256": manifest_sha,
            "verification_certificate_sha256": verifier_sha,
        },
        output,
    )


def load_formal_test_targets(
    authority: FormalTestAuthority,
    source_root: str | Path,
    config: Mapping[str, Any],
    config_sha256: str,
    consumption_marker: str | Path,
) -> MethodPaperOuterValidation:
    """Open exactly the frozen formal-test rows after the marker exists."""

    marker = read_json(consumption_marker, "formal-test consumption marker")
    if (
        marker.get("status") != CONSUMPTION_STATUS
        or marker.get("config_sha256") != config_sha256
        or int(marker.get("formal_test_rows", -1))
        != int(config["formal_test"]["rows"])
    ):
        raise MethodPaperRuntimeError("formal-test consumption has not started")
    root = Path(source_root)
    source = dict(config["source_complete_authority"])
    manifest_path = root / str(source["manifest_name"])
    split_path = root / str(source["split_name"])
    require_hash(manifest_path, source["manifest_sha256"], "formal source manifest")
    require_hash(split_path, source["split_sha256"], "formal source split")
    for name, filename in (
        ("samples", "samples.parquet"),
        ("values", "values.parquet"),
        ("observed_mask", "observed_mask.parquet"),
        ("training_mask", "training_mask.parquet"),
        ("interpolated_mask", "interpolated_mask.parquet"),
    ):
        require_hash(
            root / filename,
            source["artifact_sha256"][name],
            f"formal source {name}",
        )
    serving = load_serving_view(root)
    targets = load_fit_view(serving, authority.serving.requested_ids)
    if (
        tuple(targets.sample_ids) != authority.serving.requested_ids
        or targets.values.shape != (int(config["formal_test"]["rows"]), 226)
        or int(targets.observed_mask.sum())
        != int(config["formal_test"]["observed_cells"])
    ):
        raise MethodPaperRuntimeError("formal-test target query drifted")
    return MethodPaperOuterValidation(
        samples=authority.serving.samples,
        raw_dynamic=authority.serving.raw_dynamic,
        raw_static=authority.serving.raw_static,
        values=targets.values,
        observed_mask=targets.observed_mask,
        wavelengths=targets.wavelengths.astype(np.float32),
        sample_weights=authority.serving.sample_weights,
        component_ids=authority.serving.component_ids,
        native_support_classes=native_support_class_labels(
            targets.observed_mask,
            config["support_contract"]["native_support_classes"],
        ),
        manifest_sha256=authority.serving.manifest_sha256,
        split_sha256=authority.serving.split_sha256,
    )


__all__ = [
    "AUTHORIZATION_STATUS",
    "CONSUMPTION_STATUS",
    "PREFLIGHT_STATUS",
    "RESULT_STATUS",
    "VERIFICATION_STATUS",
    "FormalTestAuthority",
    "load_formal_test_authority",
    "load_formal_test_targets",
    "read_json",
    "require_commit",
    "require_hash",
    "validate_authorization_certificate",
    "validate_preflight_certificate",
    "validate_refit_authority",
]
