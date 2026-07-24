from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from spva_ag.models.spva_ag_v1 import DEFAULT_DYNAMIC_FEATURES, DEFAULT_STATIC_FEATURES
from spva_ag.training.feature_ablation import MODIS26_DYNAMIC_FEATURES, WOA7_DYNAMIC_FEATURES


EXPERIMENT_ID = "E10_modis_incremental_value"
E00_FREEZE_MANIFEST_REL = (
    "outputs/supplementary_experiments/E00_reference_freeze/v1/reference_model_manifest.json"
)
E00_REPRODUCTION_MANIFEST_REL = (
    "outputs/supplementary_experiments/E00_reference_reproduction/v2/run_manifest.json"
)
E01_MANIFEST_REL = (
    "outputs/supplementary_experiments/E01_metric_support_audit/v1/e01_run_manifest.json"
)
FORMAL_SPLITS: tuple[str, ...] = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
RETRAINED_VARIANTS: tuple[str, ...] = (
    "season_depth_woa_static_no_modis_spva",
    "season_depth_static_modis_no_woa_spva",
)
ESTIMANDS: tuple[tuple[str, str, str], ...] = (
    ("primary", "full_spva_v1", "season_depth_woa_static_no_modis_spva"),
    ("secondary", "full_spva_v1", "season_depth_static_modis_no_woa_spva"),
    ("diagnostic", "full_spva_v1", "full_spva_modis_occluded"),
)
TRAINING_POLICY = "training_constant_before_fit"
REGISTRY_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "canonical_variant",
    "aliases",
    "split",
    "seed",
    "commit",
    "dirty_status",
    "data_hash",
    "config_hash",
    "environment",
    "status",
)
MODEL_VIEW_FILENAMES: dict[str, str] = {
    "samples": "samples.parquet",
    "values": "values.parquet",
    "observed_mask": "observed_mask.parquet",
    "manifest": "model_view_manifest.json",
}


class E10GateError(ValueError):
    """Raised when immutable inputs or the retry contract fail closed."""


class E10InfrastructureError(RuntimeError):
    """Raised only for explicitly classified, retryable infrastructure failures."""


@dataclass(frozen=True)
class E10Variant:
    canonical_name: str
    aliases: tuple[str, ...]
    display_label: str
    disabled_dynamic_features: tuple[str, ...]
    retained_dynamic_features: tuple[str, ...]
    retained_static_features: tuple[str, ...]


VARIANT_REGISTRY: dict[str, E10Variant] = {
    "season_depth_woa_static_no_modis_spva": E10Variant(
        canonical_name="season_depth_woa_static_no_modis_spva",
        aliases=("no_modis_spva", "woa_static_only_spva"),
        display_label="Season + depth + WOA + static / MODIS-disabled",
        disabled_dynamic_features=tuple(MODIS26_DYNAMIC_FEATURES),
        retained_dynamic_features=tuple(DEFAULT_DYNAMIC_FEATURES[:15]),
        retained_static_features=tuple(DEFAULT_STATIC_FEATURES),
    ),
    "season_depth_static_modis_no_woa_spva": E10Variant(
        canonical_name="season_depth_static_modis_no_woa_spva",
        aliases=(),
        display_label="MODIS-dominant / WOA-disabled",
        disabled_dynamic_features=tuple(WOA7_DYNAMIC_FEATURES),
        retained_dynamic_features=tuple(
            feature for feature in DEFAULT_DYNAMIC_FEATURES if feature not in WOA7_DYNAMIC_FEATURES
        ),
        retained_static_features=tuple(DEFAULT_STATIC_FEATURES),
    ),
}


def preregistration_contract() -> dict[str, object]:
    return {
        "canonical_retrained_variants": list(RETRAINED_VARIANTS),
        "alias_rows_are_independent": False,
        "formal_test_tuning_allowed": False,
        "product_map_execution_allowed": False,
        "seed_source": "E00-v2 split config",
        "initializer_allowed": False,
        "estimands": [list(item) for item in ESTIMANDS],
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _combined_hash(payload: Mapping[str, object]) -> str:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _load_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        raise E10GateError(f"Required {label} is missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise E10GateError(f"Required {label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise E10GateError(f"Required {label} must contain a JSON object")
    return payload


def _load_yaml(path: Path, *, label: str) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        raise E10GateError(f"Required {label} is missing")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise E10GateError(f"Required {label} is not valid YAML") from exc
    if not isinstance(payload, dict):
        raise E10GateError(f"Required {label} must contain a YAML mapping")
    return payload


def _relative_path(project_root: Path, path: Path) -> str:
    logical_root = Path(os.path.abspath(project_root))
    logical_path = Path(os.path.abspath(path))
    try:
        return logical_path.relative_to(logical_root).as_posix()
    except ValueError as exc:
        raise E10GateError("E10 paths must remain inside the project root") from exc


def _project_path(project_root: Path, path: Path | str) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    logical = Path(os.path.abspath(candidate))
    _relative_path(project_root, logical)
    return logical


def _record_path(project_root: Path, record: Mapping[str, object], *, label: str) -> Path:
    raw_path = record.get("display_path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise E10GateError(f"Missing display_path for {label}")
    candidate = Path(raw_path)
    if candidate.is_absolute():
        raise E10GateError(f"Absolute display_path is forbidden for {label}")
    return _project_path(project_root, candidate)


def _verify_hash(path: Path, expected: object, *, label: str) -> str:
    if not path.exists() or not path.is_file():
        raise E10GateError(f"Required {label} is missing")
    expected_text = str(expected or "")
    actual = sha256_file(path)
    if not expected_text or actual != expected_text:
        raise E10GateError(f"SHA-256 mismatch for {label}")
    return actual


def _verify_record(project_root: Path, record: Mapping[str, object], *, label: str) -> tuple[Path, str]:
    path = _record_path(project_root, record, label=label)
    return path, _verify_hash(path, record.get("sha256"), label=label)


def _require_mapping(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise E10GateError(f"Missing mapping for {label}")
    return value


def _reference_config_invariants(payload: Mapping[str, Any], *, split_name: str) -> str:
    split = _require_mapping(payload.get("split"), label=f"{split_name} split config")
    training = _require_mapping(payload.get("training"), label=f"{split_name} training config")
    initializer = _require_mapping(payload.get("initializer", {}), label=f"{split_name} initializer config")
    if split.get("column") != split_name:
        raise E10GateError(f"E00-v2 config split membership mismatch for {split_name}")
    if int(training.get("seed", -1)) != 0 or int(split.get("validation_seed", -1)) != 0:
        raise E10GateError(f"E00-v2 seed invariant failed for {split_name}")
    if initializer.get("path") is not None:
        raise E10GateError(f"E00-v2 initializer must be disabled for {split_name}")
    if payload.get("feature_ablation"):
        raise E10GateError(f"E00-v2 reference config must not contain an ablation for {split_name}")

    normalized = deepcopy(dict(payload))
    normalized_split = dict(_require_mapping(normalized.get("split"), label="normalized split"))
    normalized_split["column"] = "<formal-split>"
    normalized["split"] = normalized_split
    normalized_outputs = dict(_require_mapping(normalized.get("outputs"), label="normalized outputs"))
    normalized_outputs["reports"] = "<reference-report-root>"
    normalized_outputs["models"] = "<reference-model-root>"
    normalized["outputs"] = normalized_outputs
    return _combined_hash(normalized)


def validate_e10_prerequisites(
    *,
    project_root: Path | str,
    e00_freeze_manifest: Path | str,
    e00_reproduction_manifest: Path | str,
    e01_manifest: Path | str,
) -> dict[str, object]:
    root = Path(project_root).resolve()
    e00_path = _project_path(root, e00_freeze_manifest)
    reproduction_path = _project_path(root, e00_reproduction_manifest)
    e01_path = _project_path(root, e01_manifest)
    exact_manifest_paths = (
        (e00_path, E00_FREEZE_MANIFEST_REL, "E00 freeze"),
        (reproduction_path, E00_REPRODUCTION_MANIFEST_REL, "E00-v2 reproduction"),
        (e01_path, E01_MANIFEST_REL, "E01"),
    )
    for path, expected, label in exact_manifest_paths:
        if _relative_path(root, path) != expected:
            raise E10GateError(f"E10 requires the exact preregistered {label} manifest")

    e00 = _load_json(e00_path, label="E00 reference freeze manifest")
    reproduction = _load_json(reproduction_path, label="E00-v2 reproduction run manifest")
    e01 = _load_json(e01_path, label="E01 metric support audit manifest")
    if e01.get("overall_status") != "pass":
        raise E10GateError("E01 overall_status must be pass")

    records = reproduction.get("records")
    if not isinstance(records, list) or [record.get("split_column") for record in records] != list(FORMAL_SPLITS):
        raise E10GateError("E00-v2 run manifest must contain all six formal splits in fixed order")

    e01_inputs = _require_mapping(e01.get("inputs"), label="E01 inputs")
    report_root = _require_mapping(e01_inputs.get("report_root"), label="E01 report_root")
    expected_report_root = "outputs/supplementary_experiments/E00_reference_reproduction/v2"
    if _relative_path(root, _record_path(root, report_root, label="E01 report_root")) != expected_report_root:
        raise E10GateError("E01 report_root must identify the exact E00-v2 report root")
    config_records = _require_mapping(report_root.get("required_files"), label="E01 v2 split configs")
    if tuple(config_records) != FORMAL_SPLITS:
        raise E10GateError("E01 v2 split-config membership must match the fixed six-split order")

    artifact_hashes: dict[str, str] = {
        "manifest:E00-freeze": sha256_file(e00_path),
        "manifest:E00-v2": sha256_file(reproduction_path),
        "manifest:E01-v1": sha256_file(e01_path),
    }
    config_paths: dict[str, str] = {}
    config_hashes: dict[str, str] = {}
    invariant_hash: str | None = None
    reference_payloads: dict[str, dict[str, Any]] = {}
    for split_name in FORMAL_SPLITS:
        raw_record = _require_mapping(config_records.get(split_name), label=f"E01 config record {split_name}")
        expected_config_path = f"{expected_report_root}/configs/{split_name}.yaml"
        if str(raw_record.get("display_path", "")) != expected_config_path:
            raise E10GateError(f"E01 must record the exact E00-v2 config path for {split_name}")
        config_path, config_hash = _verify_record(root, raw_record, label=f"E00-v2 config {split_name}")
        payload = _load_yaml(config_path, label=f"E00-v2 config {split_name}")
        current_invariant = _reference_config_invariants(payload, split_name=split_name)
        if invariant_hash is None:
            invariant_hash = current_invariant
        elif current_invariant != invariant_hash:
            raise E10GateError("E00-v2 split configs differ outside split-specific paths")
        config_paths[split_name] = _relative_path(root, config_path)
        config_hashes[split_name] = config_hash
        artifact_hashes[f"config:{split_name}"] = config_hash
        reference_payloads[split_name] = payload

    first_payload = reference_payloads[FORMAL_SPLITS[0]]
    inputs = _require_mapping(first_payload.get("inputs"), label="E00-v2 config inputs")
    model_view_dir = _project_path(root, str(inputs.get("model_view_dir", "")))
    splits_table = _project_path(root, str(inputs.get("splits_table", "")))

    e00_model_hashes = _require_mapping(e00.get("model_view_hashes"), label="E00 model-view hashes")
    e01_model_view = _require_mapping(e01_inputs.get("model_view_dir"), label="E01 model_view_dir")
    e01_model_hashes = _require_mapping(e01_model_view.get("required_files"), label="E01 model-view files")
    for name, filename in MODEL_VIEW_FILENAMES.items():
        path = model_view_dir / filename
        e01_record = _require_mapping(e01_model_hashes.get(name), label=f"E01 model-view record {name}")
        e00_expected = str(e00_model_hashes.get(name, ""))
        e01_expected = str(e01_record.get("sha256", ""))
        if not e00_expected or e00_expected != e01_expected:
            raise E10GateError(f"E00/E01 model-view hash authorities disagree for {name}")
        artifact_hashes[f"model_view:{name}"] = _verify_hash(
            path,
            e01_expected,
            label=f"model-view file {name}",
        )

    split_record = _require_mapping(e01_inputs.get("splits_table"), label="E01 splits table")
    split_hash = _verify_hash(splits_table, split_record.get("sha256"), label="formal split table")
    artifact_hashes["formal_splits"] = split_hash

    feature_registry = root / "data_registry" / "feature_definitions.csv"
    tracked_hashes = _require_mapping(e00.get("tracked_hashes"), label="E00 tracked hashes")
    feature_hash = _verify_hash(
        feature_registry,
        tracked_hashes.get("feature_registry"),
        label="feature registry",
    )
    artifact_hashes["feature_registry"] = feature_hash

    model_root = _require_mapping(e01_inputs.get("model_root"), label="E01 model_root")
    model_records = _require_mapping(model_root.get("required_files"), label="E01 model files")
    if tuple(model_records) != FORMAL_SPLITS:
        raise E10GateError("E01 model membership must match the fixed six-split order")
    for split_name in FORMAL_SPLITS:
        split_records = _require_mapping(model_records.get(split_name), label=f"E01 model record {split_name}")
        for artifact_name in ("checkpoint", "normalization"):
            record = _require_mapping(
                split_records.get(artifact_name),
                label=f"{split_name} {artifact_name}",
            )
            _, digest = _verify_record(root, record, label=f"{split_name} {artifact_name}")
            artifact_hashes[f"model:{split_name}:{artifact_name}"] = digest

    reference_metrics = _require_mapping(
        e01_inputs.get("reference_metrics_root"),
        label="E01 reference metrics",
    )
    reference_records = _require_mapping(
        reference_metrics.get("required_files"),
        label="E01 normalized reference tables",
    )
    for name, raw_record in reference_records.items():
        record = _require_mapping(raw_record, label=f"reference metric record {name}")
        _, digest = _verify_record(root, record, label=f"normalized reference table {name}")
        artifact_hashes[f"reference_table:{name}"] = digest

    e01_outputs = _require_mapping(e01.get("outputs"), label="E01 outputs")
    for name, raw_record in e01_outputs.items():
        record = _require_mapping(raw_record, label=f"E01 output record {name}")
        expected = record.get("sha256")
        if expected == "excluded_self_reference":
            continue
        _, digest = _verify_record(root, record, label=f"E01 output {name}")
        artifact_hashes[f"e01_output:{name}"] = digest

    data_hash = _combined_hash(
        {
            "model_view": {key: value for key, value in artifact_hashes.items() if key.startswith("model_view:")},
            "formal_splits": split_hash,
            "feature_registry": feature_hash,
        }
    )
    fingerprint = _combined_hash(artifact_hashes)
    return {
        "formal_split_order": list(FORMAL_SPLITS),
        "config_hash_authority": "E01 inputs.report_root.required_files",
        "historical_split_config_hashes_used_for_v2": False,
        "v2_split_config_paths": config_paths,
        "v2_split_config_hashes": config_hashes,
        "artifact_hashes": artifact_hashes,
        "data_hash": data_hash,
        "fingerprint": fingerprint,
    }


def generate_split_config_payload(
    reference_payload: Mapping[str, Any],
    *,
    canonical_variant: str,
    reports_path: str,
    models_path: str,
) -> dict[str, Any]:
    if canonical_variant not in VARIANT_REGISTRY:
        raise E10GateError(f"Unknown E10 retrained variant: {canonical_variant}")
    variant = VARIANT_REGISTRY[canonical_variant]
    payload = deepcopy(dict(reference_payload))
    split = _require_mapping(payload.get("split"), label="reference split")
    training = _require_mapping(payload.get("training"), label="reference training")
    initializer = _require_mapping(payload.get("initializer", {}), label="reference initializer")
    if int(training.get("seed", -1)) != 0 or int(split.get("validation_seed", -1)) != 0:
        raise E10GateError("E10 must inherit seed=0 and validation_seed=0 from E00-v2")
    if initializer.get("path") is not None:
        raise E10GateError("E10 retraining cannot use an initializer")
    outputs = dict(_require_mapping(payload.get("outputs"), label="reference outputs"))
    outputs["reports"] = Path(reports_path).as_posix()
    outputs["models"] = Path(models_path).as_posix()
    payload["outputs"] = outputs
    disabled = tuple(variant.disabled_dynamic_features)
    payload["feature_ablation"] = {
        "policy": TRAINING_POLICY,
        "disabled_dynamic_features": list(disabled),
        "disabled_dynamic_fill_values": {name: 0.0 for name in disabled},
    }
    return payload


def _yaml_bytes(payload: Mapping[str, Any]) -> bytes:
    return yaml.safe_dump(dict(payload), sort_keys=False, allow_unicode=False).encode("utf-8")


def _git_value(project_root: Path, arguments: list[str], *, default: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return default
    if result.returncode != 0:
        return default
    return result.stdout.strip()


def collect_environment_record(project_root: Path | str) -> dict[str, object]:
    root = Path(project_root).resolve()
    pytorch_version = "unavailable"
    cuda_runtime_version = "unavailable"
    cuda_available = False
    gpu_name = "unavailable"
    try:
        import torch  # type: ignore

        pytorch_version = str(torch.__version__)
        cuda_runtime_version = str(torch.version.cuda or "unavailable")
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_name = str(torch.cuda.get_device_name(0))
    except (ImportError, RuntimeError):
        pass
    status = _git_value(root, ["status", "--porcelain"], default="unavailable")
    if status == "unavailable":
        dirty_status = "unavailable"
    else:
        dirty_status = "dirty" if status else "clean"
    return {
        "python_executable": Path(sys.executable).name,
        "python_version": platform.python_version(),
        "pytorch_version": pytorch_version,
        "cuda_runtime_version": cuda_runtime_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "git_commit": _git_value(root, ["rev-parse", "HEAD"], default="unavailable"),
        "dirty_status": dirty_status,
    }


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    temporary.write_text(rendered, encoding="utf-8")
    os.replace(temporary, path)
    return path


def _write_registry(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    frame.loc[:, list(REGISTRY_COLUMNS)].to_csv(temporary, index=False)
    os.replace(temporary, path)
    return path


def _validate_local_root(project_root: Path, target: Path, *, top_level: str, allow_existing: bool) -> Path:
    logical = _project_path(project_root, target)
    relative = Path(_relative_path(project_root, logical))
    if not relative.parts or relative.parts[0] != top_level:
        raise E10GateError(f"E10 {top_level} root must stay under {top_level}/")
    resolved = logical.resolve()
    allowed_root = (project_root / top_level).resolve()
    try:
        resolved.relative_to(allowed_root)
    except ValueError as exc:
        raise E10GateError(f"E10 {top_level} root resolves outside {top_level}/") from exc
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "--", relative.as_posix()],
        cwd=project_root,
        check=False,
    )
    if ignored.returncode != 0:
        raise E10GateError(f"E10 {top_level} root must be git-ignored")
    if resolved.exists() and not allow_existing:
        raise FileExistsError(f"Fresh E10 {top_level} root already exists")
    return resolved


def _cleanup_staging_siblings(final_root: Path) -> None:
    parent = final_root.parent
    if not parent.exists():
        return
    for candidate in parent.glob(f"{final_root.name}.staging-*"):
        if candidate.is_dir():
            shutil.rmtree(candidate)
        else:
            candidate.unlink()


def _sanitize_message(project_root: Path, message: object) -> str:
    if isinstance(message, subprocess.CalledProcessError):
        return f"Training command failed with return code {message.returncode}"
    text = str(message)
    sensitive_roots = {
        str(project_root.resolve()),
        project_root.resolve().as_posix(),
        str(Path.home().resolve()),
        Path.home().resolve().as_posix(),
        str(Path(sys.executable).resolve()),
        Path(sys.executable).resolve().as_posix(),
    }
    for value in sorted(sensitive_roots, key=len, reverse=True):
        text = text.replace(value, "<redacted-path>")
    text = re.sub(
        r"(?i)(?<![\\])\\\\[^\\/\s'\"<>|]+[\\/][^\s'\"<>|]+",
        "<redacted-path>",
        text,
    )
    text = re.sub(
        r"(?i)(?<![A-Za-z0-9_])(?:[A-Z]:[\\/][^\s'\"<>|]+)",
        "<redacted-path>",
        text,
    )
    text = re.sub(
        r"(?<![A-Za-z0-9_.])/(?:[^/\s'\"<>|]+/)*[^/\s'\"<>|]*",
        "<redacted-path>",
        text,
    )
    return text


def _blocker_payload(
    *,
    project_root: Path,
    status: str,
    stage: str,
    error: BaseException,
    job: Mapping[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "experiment_id": EXPERIMENT_ID,
        "status": status,
        "stage": stage,
        "error_type": type(error).__name__,
        "error": _sanitize_message(project_root, error),
    }
    if job is not None:
        payload["job"] = dict(job)
    return payload


def _write_blocker(
    output_root: Path,
    *,
    project_root: Path,
    status: str,
    stage: str,
    error: BaseException,
    job: Mapping[str, object] | None = None,
) -> Path:
    return _write_json_atomic(
        output_root / "e10_blocker_manifest.json",
        _blocker_payload(
            project_root=project_root,
            status=status,
            stage=stage,
            error=error,
            job=job,
        ),
    )


def _write_detached_blocker(
    output_root: Path,
    *,
    project_root: Path,
    status: str,
    stage: str,
    error: BaseException,
) -> Path:
    path = output_root.with_name(f"{output_root.name}.{stage}-blocker.json")
    return _write_json_atomic(
        path,
        _blocker_payload(
            project_root=project_root,
            status=status,
            stage=stage,
            error=error,
        ),
    )


def _config_paths(
    project_root: Path,
    output_root: Path,
    model_root: Path,
    *,
    variant: str,
    split_name: str,
) -> tuple[str, str]:
    report_path = output_root / "runs" / variant / split_name
    model_path = model_root / variant / split_name
    return _relative_path(project_root, report_path), _relative_path(project_root, model_path)


def _build_jobs(
    *,
    project_root: Path,
    output_root: Path,
    model_root: Path,
    config_root: Path,
    snapshot: Mapping[str, object],
    write_configs: bool,
) -> tuple[list[dict[str, str]], dict[str, str], dict[str, bytes]]:
    jobs: list[dict[str, str]] = []
    hashes: dict[str, str] = {}
    rendered_configs: dict[str, bytes] = {}
    source_paths = _require_mapping(snapshot.get("v2_split_config_paths"), label="v2 config paths")
    for variant in RETRAINED_VARIANTS:
        for split_name in FORMAL_SPLITS:
            source_path = project_root / str(source_paths[split_name])
            reference = _load_yaml(source_path, label=f"E00-v2 config {split_name}")
            reports_path, models_path = _config_paths(
                project_root,
                output_root,
                model_root,
                variant=variant,
                split_name=split_name,
            )
            payload = generate_split_config_payload(
                reference,
                canonical_variant=variant,
                reports_path=reports_path,
                models_path=models_path,
            )
            rendered = _yaml_bytes(payload)
            relative_key = f"{variant}/{split_name}.yaml"
            config_path = config_root / variant / f"{split_name}.yaml"
            if write_configs:
                config_path.parent.mkdir(parents=True, exist_ok=True)
                config_path.write_bytes(rendered)
            digest = hashlib.sha256(rendered).hexdigest()
            hashes[relative_key] = digest
            rendered_configs[relative_key] = rendered
            jobs.append(
                {
                    "canonical_variant": variant,
                    "split": split_name,
                    "config": _relative_path(
                        project_root,
                        output_root / "configs" / variant / f"{split_name}.yaml",
                    ),
                    "config_hash": digest,
                }
            )
    return jobs, hashes, rendered_configs


def _initial_registry(
    jobs: list[dict[str, str]],
    *,
    environment: Mapping[str, object],
    environment_hash: str,
    data_hash: str,
) -> pd.DataFrame:
    rows = []
    for job in jobs:
        variant = VARIANT_REGISTRY[job["canonical_variant"]]
        rows.append(
            {
                "experiment_id": EXPERIMENT_ID,
                "canonical_variant": variant.canonical_name,
                "aliases": ";".join(variant.aliases),
                "split": job["split"],
                "seed": "0",
                "commit": str(environment["git_commit"]),
                "dirty_status": str(environment["dirty_status"]),
                "data_hash": data_hash,
                "config_hash": job["config_hash"],
                "environment": environment_hash,
                "status": "planned",
            }
        )
    return pd.DataFrame(rows, columns=list(REGISTRY_COLUMNS))


def _artifact_tree(project_root: Path, directory: Path, *, label: str) -> dict[str, object]:
    if not directory.exists() or not directory.is_dir():
        raise RuntimeError(f"Trainer did not create required {label} directory")
    files = [path for path in sorted(directory.rglob("*")) if path.is_file()]
    if not files:
        raise RuntimeError(f"Trainer created an empty {label} directory")
    return {
        "root": _relative_path(project_root, directory),
        "files": [
            {"display_path": _relative_path(project_root, path), "sha256": sha256_file(path)}
            for path in files
        ],
    }


def _default_trainer(project_root: Path) -> Callable[[Path], None]:
    def run(config_path: Path) -> None:
        try:
            subprocess.run(
                [sys.executable, str(project_root / "scripts" / "train_spva_ag.py"), "--config", str(config_path)],
                cwd=project_root,
                check=True,
            )
        except OSError as exc:
            raise E10InfrastructureError(
                f"Could not launch training process ({type(exc).__name__})"
            ) from exc

    return run


def _failure_status(error: BaseException) -> str:
    return "infrastructure_failed" if isinstance(error, E10InfrastructureError) else "review_required"


def _remove_path(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def _update_registry_status(
    registry_path: Path,
    *,
    variant: str,
    split_name: str,
    status: str,
) -> None:
    frame = pd.read_csv(registry_path, dtype=str).fillna("")
    mask = (frame["canonical_variant"] == variant) & (frame["split"] == split_name)
    if int(mask.sum()) != 1:
        raise RuntimeError("E10 registry identity is not unique")
    frame.loc[mask, "status"] = status
    _write_registry(registry_path, frame)


def _prepare_new_run(
    *,
    project_root: Path,
    output_root: Path,
    model_root: Path,
    snapshot: Mapping[str, object],
) -> tuple[list[dict[str, str]], dict[str, str]]:
    output_staging = output_root.with_name(f"{output_root.name}.staging-{uuid.uuid4().hex}")
    model_staging = model_root.with_name(f"{model_root.name}.staging-{uuid.uuid4().hex}")
    output_staging.parent.mkdir(parents=True, exist_ok=True)
    model_staging.parent.mkdir(parents=True, exist_ok=True)
    output_staging.mkdir()
    model_staging.mkdir()
    output_promoted = False
    model_promoted = False
    try:
        jobs, config_hashes, _ = _build_jobs(
            project_root=project_root,
            output_root=output_root,
            model_root=model_root,
            config_root=output_staging / "configs",
            snapshot=snapshot,
            write_configs=True,
        )
        environment = collect_environment_record(project_root)
        environment_path = _write_json_atomic(output_staging / "environment.json", environment)
        environment_hash = sha256_file(environment_path)
        command_payload = {
            "program": "scripts/train_spva_ag.py",
            "arguments": {"config": "<generated-split-config>"},
            "formal_split_order": list(FORMAL_SPLITS),
            "jobs": jobs,
            "product_map_execution": False,
            "formal_test_tuning": False,
        }
        _write_json_atomic(output_staging / "command.json", command_payload)
        registry = _initial_registry(
            jobs,
            environment=environment,
            environment_hash=environment_hash,
            data_hash=str(snapshot["data_hash"]),
        )
        _write_registry(output_staging / "e10_run_registry.csv", registry)
        _write_json_atomic(
            output_staging / "e10_run_manifest.json",
            {
                "experiment_id": EXPERIMENT_ID,
                "status": "prepared",
                "preregistration": preregistration_contract(),
                "input_snapshot_before": dict(snapshot),
                "generated_config_hashes": config_hashes,
                "environment_sha256": environment_hash,
                "retry_policy": "documented infrastructure failures only; generated configs must be byte-identical",
            },
        )
        try:
            output_staging.replace(output_root)
            output_promoted = True
            model_staging.replace(model_root)
            model_promoted = True
        except OSError as exc:
            raise E10InfrastructureError("E10 run-root promotion failed") from exc
    except Exception:
        if output_promoted:
            _remove_path(output_root)
        if model_promoted:
            _remove_path(model_root)
        _remove_path(output_staging)
        _remove_path(model_staging)
        raise
    return jobs, config_hashes


def _load_retry_jobs(
    *,
    project_root: Path,
    output_root: Path,
    model_root: Path,
    snapshot: Mapping[str, object],
) -> list[dict[str, str]]:
    blocker = _load_json(output_root / "e10_blocker_manifest.json", label="E10 retry blocker")
    if blocker.get("status") != "infrastructure_failed":
        raise E10GateError("E10 retry requires a documented infrastructure failure")
    manifest = _load_json(output_root / "e10_run_manifest.json", label="E10 run manifest")
    recorded_snapshot = _require_mapping(
        manifest.get("input_snapshot_before"),
        label="recorded immutable input snapshot",
    )
    if dict(recorded_snapshot) != dict(snapshot):
        raise E10GateError("Retry requires the original immutable input snapshot")
    recorded_hashes = _require_mapping(
        manifest.get("generated_config_hashes"),
        label="recorded generated config hashes",
    )
    jobs, desired_hashes, desired_bytes = _build_jobs(
        project_root=project_root,
        output_root=output_root,
        model_root=model_root,
        config_root=output_root / "configs",
        snapshot=snapshot,
        write_configs=False,
    )
    if dict(recorded_hashes) != desired_hashes:
        raise E10GateError("Retry configs must remain byte-identical to the preregistered run")
    for relative_key, expected_bytes in desired_bytes.items():
        path = output_root / "configs" / relative_key
        if not path.exists() or path.read_bytes() != expected_bytes:
            raise E10GateError("Retry configs must remain byte-identical to the preregistered run")
    registry = pd.read_csv(output_root / "e10_run_registry.csv", dtype=str).fillna("")
    runnable: list[dict[str, str]] = []
    failed_roots: list[Path] = []
    for job in jobs:
        row = registry[
            (registry["canonical_variant"] == job["canonical_variant"])
            & (registry["split"] == job["split"])
        ]
        if len(row) != 1:
            raise E10GateError("Retry registry must contain exactly one row per canonical job")
        previous_status = str(row.iloc[0]["status"])
        if previous_status == "infrastructure_failed":
            reports_path, models_path = _config_paths(
                project_root,
                output_root,
                model_root,
                variant=job["canonical_variant"],
                split_name=job["split"],
            )
            failed_roots.extend((project_root / reports_path, project_root / models_path))
        elif previous_status == "success":
            artifact_manifest = _load_json(
                output_root / "artifact_manifests" / job["canonical_variant"] / f"{job['split']}.json",
                label=f"successful artifact manifest {job['canonical_variant']} {job['split']}",
            )
            if (
                artifact_manifest.get("experiment_id") != EXPERIMENT_ID
                or artifact_manifest.get("canonical_variant") != job["canonical_variant"]
                or artifact_manifest.get("split") != job["split"]
            ):
                raise E10GateError("Retry successful artifact identity mismatch")
            reports_path, models_path = _config_paths(
                project_root,
                output_root,
                model_root,
                variant=job["canonical_variant"],
                split_name=job["split"],
            )
            for key, directory, label in (
                ("report_artifacts", project_root / reports_path, "report"),
                ("model_artifacts", project_root / models_path, "model"),
            ):
                recorded_tree = _require_mapping(
                    artifact_manifest.get(key),
                    label=f"successful {label} artifact tree",
                )
                try:
                    current_tree = _artifact_tree(project_root, directory, label=label)
                except RuntimeError as exc:
                    raise E10GateError("Retry successful artifact verification failed") from exc
                if dict(recorded_tree) != current_tree:
                    raise E10GateError("Retry successful artifact verification failed")
        elif previous_status not in {"planned"}:
            raise E10GateError(f"Retry registry contains unsupported status: {previous_status}")
        if previous_status != "success":
            runnable.append(job)
    for failed_root in failed_roots:
        if failed_root.exists():
            shutil.rmtree(failed_root)
    return runnable


def run_e10_training(
    *,
    project_root: Path | str,
    e00_freeze_manifest: Path | str,
    e00_reproduction_manifest: Path | str,
    e01_manifest: Path | str,
    output_root: Path | str,
    model_root: Path | str,
    trainer: Callable[[Path], object] | None = None,
    retry: bool = False,
) -> dict[str, Path]:
    root = Path(project_root).resolve()
    final_output = _validate_local_root(
        root,
        Path(output_root),
        top_level="outputs",
        allow_existing=retry,
    )
    final_model = _validate_local_root(
        root,
        Path(model_root),
        top_level="models",
        allow_existing=retry,
    )
    if final_output == final_model:
        raise E10GateError("E10 output and model roots must be distinct")

    try:
        before = validate_e10_prerequisites(
            project_root=root,
            e00_freeze_manifest=e00_freeze_manifest,
            e00_reproduction_manifest=e00_reproduction_manifest,
            e01_manifest=e01_manifest,
        )
    except E10GateError as exc:
        if not retry:
            _write_detached_blocker(
                final_output,
                project_root=root,
                status="prerequisite_gate_failed",
                stage="preflight",
                error=exc,
            )
        raise

    if retry:
        if not final_output.is_dir() or not final_model.is_dir():
            raise E10GateError("Retry requires the existing documented E10 roots")
        jobs = _load_retry_jobs(
            project_root=root,
            output_root=final_output,
            model_root=final_model,
            snapshot=before,
        )
        _cleanup_staging_siblings(final_output)
        _cleanup_staging_siblings(final_model)
    else:
        _cleanup_staging_siblings(final_output)
        _cleanup_staging_siblings(final_model)
        try:
            jobs, _ = _prepare_new_run(
                project_root=root,
                output_root=final_output,
                model_root=final_model,
                snapshot=before,
            )
        except Exception as exc:
            _write_detached_blocker(
                final_output,
                project_root=root,
                status=_failure_status(exc),
                stage="preparation",
                error=exc,
            )
            raise

    execute = trainer or _default_trainer(root)
    registry_path = final_output / "e10_run_registry.csv"
    manifest_path = final_output / "e10_run_manifest.json"
    for job in jobs:
        variant = job["canonical_variant"]
        split_name = job["split"]
        config_path = root / job["config"]
        try:
            execute(config_path)
            reports_path, models_path = _config_paths(
                root,
                final_output,
                final_model,
                variant=variant,
                split_name=split_name,
            )
            artifact_payload = {
                "experiment_id": EXPERIMENT_ID,
                "canonical_variant": variant,
                "split": split_name,
                "report_artifacts": _artifact_tree(root, root / reports_path, label="report"),
                "model_artifacts": _artifact_tree(root, root / models_path, label="model"),
            }
            _write_json_atomic(
                final_output / "artifact_manifests" / variant / f"{split_name}.json",
                artifact_payload,
            )
            _update_registry_status(
                registry_path,
                variant=variant,
                split_name=split_name,
                status="success",
            )
        except Exception as exc:
            failure_status = _failure_status(exc)
            _update_registry_status(
                registry_path,
                variant=variant,
                split_name=split_name,
                status=failure_status,
            )
            _write_blocker(
                final_output,
                project_root=root,
                status=failure_status,
                stage="training",
                error=exc,
                job={"canonical_variant": variant, "split": split_name, "config": job["config"]},
            )
            manifest = _load_json(manifest_path, label="E10 run manifest")
            manifest["status"] = failure_status
            _write_json_atomic(manifest_path, manifest)
            raise

    try:
        after = validate_e10_prerequisites(
            project_root=root,
            e00_freeze_manifest=e00_freeze_manifest,
            e00_reproduction_manifest=e00_reproduction_manifest,
            e01_manifest=e01_manifest,
        )
    except E10GateError as exc:
        _write_blocker(
            final_output,
            project_root=root,
            status="postflight_gate_failed",
            stage="postflight",
            error=exc,
        )
        manifest = _load_json(manifest_path, label="E10 run manifest")
        manifest["status"] = "postflight_gate_failed"
        _write_json_atomic(manifest_path, manifest)
        raise
    if after.get("fingerprint") != before.get("fingerprint"):
        error = E10GateError("Immutable E00/E01 input fingerprint changed during E10 training")
        _write_blocker(
            final_output,
            project_root=root,
            status="postflight_gate_failed",
            stage="postflight",
            error=error,
        )
        manifest = _load_json(manifest_path, label="E10 run manifest")
        manifest["status"] = "postflight_gate_failed"
        _write_json_atomic(manifest_path, manifest)
        raise error

    manifest = _load_json(manifest_path, label="E10 run manifest")
    manifest["status"] = "training_complete_evaluation_pending"
    manifest["input_snapshot_after"] = after
    manifest["registry_sha256"] = sha256_file(registry_path)
    manifest["artifact_manifest_hashes"] = {
        _relative_path(final_output, path): sha256_file(path)
        for path in sorted((final_output / "artifact_manifests").rglob("*.json"))
    }
    _write_json_atomic(manifest_path, manifest)
    return {
        "registry": registry_path,
        "manifest": manifest_path,
        "environment": final_output / "environment.json",
        "command": final_output / "command.json",
    }


__all__ = [
    "ESTIMANDS",
    "E10GateError",
    "E10InfrastructureError",
    "EXPERIMENT_ID",
    "FORMAL_SPLITS",
    "RETRAINED_VARIANTS",
    "VARIANT_REGISTRY",
    "E10Variant",
    "collect_environment_record",
    "generate_split_config_payload",
    "preregistration_contract",
    "run_e10_training",
    "sha256_file",
    "validate_e10_prerequisites",
]
