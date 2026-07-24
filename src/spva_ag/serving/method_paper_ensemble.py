"""Hash-bound loader for the frozen SPVA-Ag method-paper full-fit ensemble."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import torch
import yaml

from spva_ag.training.method_paper import (
    METHOD_PAPER_DERIVED_DYNAMIC_FEATURES,
    METHOD_PAPER_DYNAMIC_FEATURES,
    METHOD_PAPER_STATIC_FEATURES,
    build_method_paper_model,
)
from spva_ag.training.transforms import TrainFoldStandardizer
from spva_ag.serving.v2_promoted_ensemble import SPVAAgV2PromotedEnsemble


REGISTRY_STATUS = "frozen_method_paper_full_fit_serving_candidate"
REFIT_STATUS = "spva_ag_method_paper_full_fit_refit_completed_valid"
VERIFICATION_STATUS = "spva_ag_method_paper_full_fit_refit_verified_valid"
MEMBER_STATUS = "method_paper_corrective_refit_member_completed_valid"
SHA256 = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")


class MethodPaperEnsembleError(RuntimeError):
    """Raised when the frozen serving package or one artifact drifts."""


@dataclass(frozen=True)
class MethodPaperMember:
    seed: int
    model: torch.nn.Module
    checkpoint_sha256: str
    normalization_sha256: str


def sha256_path(path: Path, *, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _mapping(path: Path, *, yaml_file: bool, label: str) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8-sig")
        payload = yaml.safe_load(text) if yaml_file else json.loads(text)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise MethodPaperEnsembleError(f"invalid {label}: {path.name}") from exc
    if not isinstance(payload, dict):
        raise MethodPaperEnsembleError(f"{label} is not a mapping")
    return payload


def _sha(value: object, label: str) -> str:
    digest = str(value).strip().lower()
    if SHA256.fullmatch(digest) is None:
        raise MethodPaperEnsembleError(f"invalid {label} SHA-256")
    return digest


def _require_hash(path: Path, expected: object, label: str) -> str:
    digest = _sha(expected, label)
    if not path.is_file() or sha256_path(path) != digest:
        raise MethodPaperEnsembleError(f"{label} hash mismatch")
    return digest


def _standardizer(
    payload: Mapping[str, object], label: str, expected_count: int
) -> TrainFoldStandardizer:
    try:
        medians = np.asarray(payload["median"], dtype=np.float64)
        means = np.asarray(payload["mean"], dtype=np.float64)
        scales = np.asarray(payload["scale"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise MethodPaperEnsembleError(f"invalid {label} normalization") from exc
    expected_shape = (int(expected_count),)
    if (
        medians.shape != expected_shape
        or means.shape != expected_shape
        or scales.shape != expected_shape
        or not np.isfinite(medians).all()
        or not np.isfinite(means).all()
        or not np.isfinite(scales).all()
        or np.any(scales <= 0.0)
    ):
        raise MethodPaperEnsembleError(f"invalid {label} normalization statistics")
    return TrainFoldStandardizer(medians=medians, means=means, scales=scales)


def _device(name: str) -> torch.device:
    requested = str(name).strip().lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise MethodPaperEnsembleError("CUDA was requested but is unavailable")
    return device


def load_method_paper_registry(path: str | Path) -> dict[str, Any]:
    """Validate the path-independent frozen model registry."""

    registry = _mapping(Path(path), yaml_file=True, label="method-paper registry")
    if (
        registry.get("schema_version") != 1
        or registry.get("status") != REGISTRY_STATUS
        or registry.get("model_id") != "spva_ag_main_model"
        or registry.get("architecture_id") != "auxiliary_residual_moe"
    ):
        raise MethodPaperEnsembleError("method-paper registry identity drifted")
    protocol = registry.get("protocol")
    refit = registry.get("refit_authority")
    ensemble = registry.get("ensemble")
    inputs = registry.get("inputs")
    outputs = registry.get("outputs")
    architecture = registry.get("architecture")
    safety = registry.get("safety")
    if not all(
        isinstance(item, dict)
        for item in (
            protocol,
            refit,
            ensemble,
            inputs,
            outputs,
            architecture,
            safety,
        )
    ):
        raise MethodPaperEnsembleError("method-paper registry section is missing")
    expected_safety = {
        "target_values_read": False,
        "formal_test_values_read": False,
        "training_allowed": False,
        "model_selection_allowed": False,
        "e16_allowed": False,
        "e23_allowed": False,
        "internet_allowed": False,
        "private_absolute_paths_persisted": False,
    }
    if safety != expected_safety:
        raise MethodPaperEnsembleError("method-paper serving safety drifted")
    if (
        Path(str(protocol.get("filename", ""))).name != protocol.get("filename")
        or SHA256.fullmatch(str(protocol.get("sha256", ""))) is None
        or Path(str(refit.get("manifest_filename", ""))).name
        != refit.get("manifest_filename")
        or SHA256.fullmatch(str(refit.get("manifest_sha256", ""))) is None
        or SHA256.fullmatch(
            str(refit.get("verification_certificate_sha256", ""))
        )
        is None
        or COMMIT.fullmatch(str(refit.get("training_code_commit", ""))) is None
    ):
        raise MethodPaperEnsembleError("method-paper authority record drifted")
    base_dynamic = tuple(str(value) for value in inputs.get("base_dynamic_features", ()))
    derived = tuple(str(value) for value in inputs.get("derived_predictor_features", ()))
    dynamic = tuple(str(value) for value in inputs.get("dynamic_features", ()))
    static = tuple(str(value) for value in inputs.get("static_features", ()))
    if (
        dynamic != METHOD_PAPER_DYNAMIC_FEATURES
        or derived != METHOD_PAPER_DERIVED_DYNAMIC_FEATURES
        or dynamic != (*base_dynamic, *derived)
        or static != METHOD_PAPER_STATIC_FEATURES
        or int(inputs.get("dynamic_feature_count", -1)) != 48
        or int(inputs.get("static_feature_count", -1)) != 8
        or int(inputs.get("ordered_input_count", -1)) != 56
    ):
        raise MethodPaperEnsembleError("method-paper input contract drifted")
    if (
        architecture.get("model_kind") != "promoted_auxiliary_residual_moe"
        or int(architecture.get("trainable_parameters", -1)) != 1_562_428
        or ensemble.get("member_combination") != "median_log"
        or len(ensemble.get("members", ())) != 3
        or int(outputs.get("wavelength_count", -1)) != 226
        or int(outputs.get("wavelength_start_nm", -1)) != 275
        or int(outputs.get("wavelength_end_nm", -1)) != 500
        or int(outputs.get("wavelength_step_nm", -1)) != 1
        or outputs.get("prediction_scale") != "natural_log_ag_m_inverse"
        or outputs.get("prediction_log_clip") != [-20.0, 9.0]
    ):
        raise MethodPaperEnsembleError("method-paper model/output contract drifted")
    members = [dict(item) for item in ensemble["members"]]
    if [int(item.get("seed", -1)) for item in members] != [0, 19, 42]:
        raise MethodPaperEnsembleError("method-paper member order drifted")
    for member in members:
        if (
            Path(str(member.get("member_directory", ""))).is_absolute()
            or ".." in Path(str(member.get("member_directory", ""))).parts
            or int(member.get("fixed_epochs", 0)) <= 0
        ):
            raise MethodPaperEnsembleError("method-paper member layout drifted")
        for field in (
            "completion_sha256",
            "checkpoint_sha256",
            "normalization_sha256",
        ):
            _sha(member.get(field), f"member {field}")
    return registry


def load_spva_ag_method_paper_ensemble(
    run_root: str | Path,
    verification_certificate: str | Path,
    registry_path: str | Path,
    protocol_path: str | Path,
    *,
    device: str = "auto",
) -> SPVAAgV2PromotedEnsemble:
    """Load the exact three-member full-fit ensemble without reading targets."""

    root = Path(run_root).resolve()
    registry_file = Path(registry_path).resolve()
    protocol_file = Path(protocol_path).resolve()
    verification_file = Path(verification_certificate).resolve()
    if not root.is_dir():
        raise MethodPaperEnsembleError("method-paper refit root is absent")
    registry = load_method_paper_registry(registry_file)
    protocol_record = dict(registry["protocol"])
    if protocol_file.name != protocol_record["filename"]:
        raise MethodPaperEnsembleError("method-paper protocol filename drifted")
    _require_hash(protocol_file, protocol_record["sha256"], "method-paper protocol")
    protocol = _mapping(protocol_file, yaml_file=True, label="method-paper protocol")
    if (
        protocol.get("status")
        != "spva_ag_method_paper_retraining_protocol_frozen_nonexecuting"
        or tuple(protocol.get("feature_contract", {}).get("dynamic_features", ()))
        != METHOD_PAPER_DYNAMIC_FEATURES
        or tuple(protocol.get("feature_contract", {}).get("static_features", ()))
        != METHOD_PAPER_STATIC_FEATURES
        or protocol.get("common_neural_training", {}).get("prediction_log_clip")
        != [-20.0, 9.0]
    ):
        raise MethodPaperEnsembleError("method-paper protocol serving contract drifted")

    refit_record = dict(registry["refit_authority"])
    manifest_path = root / str(refit_record["manifest_filename"])
    manifest_sha = _require_hash(
        manifest_path, refit_record["manifest_sha256"], "refit manifest"
    )
    verification_sha = _require_hash(
        verification_file,
        refit_record["verification_certificate_sha256"],
        "refit verification certificate",
    )
    manifest = _mapping(manifest_path, yaml_file=False, label="refit manifest")
    verification = _mapping(
        verification_file, yaml_file=False, label="refit verification certificate"
    )
    declarations = dict(manifest.get("declarations", {}))
    verification_declarations = dict(verification.get("declarations", {}))
    if (
        manifest.get("status") != REFIT_STATUS
        or manifest.get("model_id") != "spva_ag_main_model"
        or manifest.get("architecture_id") != "auxiliary_residual_moe"
        or manifest.get("member_combination") != "median_log"
        or manifest.get("code_commit") != refit_record["training_code_commit"]
        or manifest.get("config_sha256") != refit_record["training_config_sha256"]
        or manifest.get("preflight_certificate_sha256")
        != refit_record["preflight_certificate_sha256"]
        or int(manifest.get("counts", {}).get("formal_test_rows", -1)) != 0
        or declarations.get("formal_test_values_read") is not False
        or int(declarations.get("formal_test_target_rows_read", -1)) != 0
        or declarations.get("e16_run") is not False
        or declarations.get("e23_run") is not False
        or verification.get("status") != VERIFICATION_STATUS
        or verification.get("refit_manifest_sha256") != manifest_sha
        or verification.get("code_commit") != refit_record["training_code_commit"]
        or verification_declarations.get("formal_test_values_read") is not False
        or int(verification_declarations.get("formal_test_target_rows_read", -1))
        != 0
        or verification_declarations.get("e16_run") is not False
        or verification_declarations.get("e23_run") is not False
    ):
        raise MethodPaperEnsembleError("method-paper refit evidence drifted")

    manifest_members = {
        int(item["seed"]): dict(item) for item in manifest.get("members", ())
    }
    registry_members = [dict(item) for item in registry["ensemble"]["members"]]
    target_device = _device(device)
    normalization_text: str | None = None
    normalization_payload: dict[str, Any] | None = None
    loaded: list[MethodPaperMember] = []
    expected_parameters = int(registry["architecture"]["trainable_parameters"])
    for frozen in registry_members:
        seed = int(frozen["seed"])
        record = manifest_members.get(seed)
        if record is None:
            raise MethodPaperEnsembleError(f"refit member {seed} is absent")
        for field in (
            "fixed_epochs",
            "completion_sha256",
            "checkpoint_sha256",
            "normalization_sha256",
        ):
            if record.get(field) != frozen[field]:
                raise MethodPaperEnsembleError(f"refit member {seed} {field} drifted")
        member_root = root / Path(str(frozen["member_directory"]))
        completion_path = member_root / "completed.json"
        checkpoint_path = member_root / "final_checkpoint.pt"
        normalization_path = member_root / "normalization.json"
        history_path = member_root / "history.csv"
        progress_path = member_root / "refit_progress.jsonl"
        _require_hash(
            completion_path, frozen["completion_sha256"], f"member {seed} completion"
        )
        checkpoint_sha = _require_hash(
            checkpoint_path, frozen["checkpoint_sha256"], f"member {seed} checkpoint"
        )
        normalization_sha = _require_hash(
            normalization_path,
            frozen["normalization_sha256"],
            f"member {seed} normalization",
        )
        _require_hash(history_path, record["history_sha256"], f"member {seed} history")
        _require_hash(
            progress_path, record["progress_sha256"], f"member {seed} progress"
        )
        completion = _mapping(
            completion_path, yaml_file=False, label=f"member {seed} completion"
        )
        if (
            completion.get("status") != MEMBER_STATUS
            or completion.get("experiment_id") != "spva_ag_main_model_full_fit"
            or int(completion.get("seed", -1)) != seed
            or int(completion.get("selected_epoch", -1))
            != int(frozen["fixed_epochs"])
            or int(completion.get("formal_test_rows", -1)) != 0
            or completion.get("e16_run") is not False
            or completion.get("e23_run") is not False
        ):
            raise MethodPaperEnsembleError(f"refit member {seed} completion drifted")
        current_normalization_text = normalization_path.read_text(encoding="utf-8-sig")
        if normalization_text is None:
            normalization_text = current_normalization_text
            normalization_payload = json.loads(current_normalization_text)
        elif current_normalization_text != normalization_text:
            raise MethodPaperEnsembleError("refit member normalizations differ")
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if (
            int(checkpoint.get("epoch", -1)) != int(frozen["fixed_epochs"])
            or int(checkpoint.get("seed", -1)) != seed
            or checkpoint.get("experiment_id") != "spva_ag_main_model_full_fit"
            or checkpoint.get("outer_validation_or_formal_test_used") is not False
            or not isinstance(checkpoint.get("model_state_dict"), dict)
        ):
            raise MethodPaperEnsembleError(f"refit member {seed} checkpoint drifted")
        model, metadata = build_method_paper_model(
            protocol, model_kind="promoted_auxiliary_residual_moe"
        )
        if (
            metadata.get("architecture_id") != "auxiliary_residual_moe"
            or int(metadata.get("trainable_parameters", -1)) != expected_parameters
        ):
            raise MethodPaperEnsembleError("method-paper architecture metadata drifted")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        loaded.append(
            MethodPaperMember(
                seed=seed,
                model=model.to(target_device).eval(),
                checkpoint_sha256=checkpoint_sha,
                normalization_sha256=normalization_sha,
            )
        )

    if normalization_payload is None or normalization_text is None:
        raise MethodPaperEnsembleError("method-paper normalization is absent")
    inputs = dict(registry["inputs"])
    if (
        tuple(normalization_payload.get("dynamic_features", ()))
        != METHOD_PAPER_DYNAMIC_FEATURES
        or tuple(normalization_payload.get("static_features", ()))
        != METHOD_PAPER_STATIC_FEATURES
        or normalization_payload.get("fit_roles") != ["full_train_fit_pool"]
        or normalization_payload.get("formal_validation_or_test_used") is not False
    ):
        raise MethodPaperEnsembleError("method-paper normalization contract drifted")
    outputs = dict(registry["outputs"])
    ensemble = SPVAAgV2PromotedEnsemble(
        members=tuple(loaded),
        dynamic_standardizer=_standardizer(
            normalization_payload["dynamic"], "dynamic", 48
        ),
        static_standardizer=_standardizer(
            normalization_payload["static"], "static", 8
        ),
        base_dynamic_features=tuple(inputs["base_dynamic_features"]),
        derived_predictor_features=tuple(inputs["derived_predictor_features"]),
        dynamic_features=tuple(inputs["dynamic_features"]),
        static_features=tuple(inputs["static_features"]),
        wavelengths=np.arange(275, 501, dtype=np.int16),
        prediction_log_clip=tuple(float(value) for value in outputs["prediction_log_clip"]),
        device=target_device,
        model_id=str(registry["model_id"]),
    )
    ensemble.registry_sha256 = sha256_path(registry_file)
    ensemble.protocol_sha256 = sha256_path(protocol_file)
    ensemble.refit_manifest_sha256 = manifest_sha
    ensemble.verification_certificate_sha256 = verification_sha
    return ensemble


__all__ = [
    "MethodPaperEnsembleError",
    "MethodPaperMember",
    "load_method_paper_registry",
    "load_spva_ag_method_paper_ensemble",
]
