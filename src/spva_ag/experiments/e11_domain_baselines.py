from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from spva_ag.experiments.e11_contract import (
    E11_BASELINE_ORDER,
    E11_BATCH_SIZE,
    E11_EARLY_STOPPING_MIN_DELTA,
    E11_EXPERIMENT_ID as EXPERIMENT_ID,
    E11_FORMAL_SPLIT_ORDER,
    E11_LEARNING_RATE,
    E11_LOG_CLIP,
    E11_MAX_EPOCHS,
    E11_N_DYNAMIC,
    E11_N_STATIC,
    E11_OPTIMIZER,
    E11_PATIENCE,
    E11_PREDICTION_CACHE_POLICY,
    E11_RETRY_POLICY,
    E11_SEED,
    E11_VALIDATION_FRACTION,
    E11_WEIGHT_DECAY,
    normalized_e11_contract,
    validate_e11_contract_payload,
)
from spva_ag.experiments.local_run_safety import (
    LocalRunSafetyError,
    cleanup_e11_staging_siblings,
    prepare_e11_run_root,
    resolve_existing_contained,
    resolve_project_root,
    resolve_readonly_data_input,
    safe_promote_e11_directory,
    safe_remove_e11_path,
    validate_e11_plain_tree,
)
from spva_ag.models.spva_ag_v1 import (
    DEFAULT_BASE_DYNAMIC_FEATURES,
    DEFAULT_DYNAMIC_FEATURES,
    DEFAULT_STATIC_FEATURES,
)

E00_FREEZE_MANIFEST_REL = "outputs/supplementary_experiments/E00_reference_freeze/v1/reference_model_manifest.json"
E00_REPRODUCTION_MANIFEST_REL = (
    "outputs/supplementary_experiments/E00_reference_reproduction/v2/run_manifest.json"
)
E01_MANIFEST_REL = "outputs/supplementary_experiments/E01_metric_support_audit/v1/e01_run_manifest.json"
MODEL_VIEW_FILENAMES: dict[str, str] = {
    "samples": "samples.parquet",
    "values": "values.parquet",
    "observed_mask": "observed_mask.parquet",
    "manifest": "model_view_manifest.json",
}
FORBIDDEN_PREDICTOR_TOKENS: tuple[str, ...] = (
    "ag",
    "doc",
    "poc",
    "toc",
    "don",
    "dop",
    "dic",
    "tic",
    "alkalinity",
    "pco2",
    "fco2",
    "cdom",
    "gelbstoff",
    "absorption",
    "target",
)
FORBIDDEN_PREDICTOR_PHRASES: tuple[str, ...] = (
    "spectral_slope",
    "cdom_slope",
    "gelbstoff_slope",
    "absorption_slope",
    "measured_slope",
    "target_slope",
)
REGISTRY_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "canonical_baseline",
    "split",
    "seed",
    "commit",
    "dirty_status",
    "data_hash",
    "config_hash",
    "artifact_manifest_hash",
    "start_time_utc",
    "end_time_utc",
    "status",
)


class E11GateError(ValueError):
    """Raised when immutable inputs or the E11 retry contract fail closed."""


class E11InfrastructureError(RuntimeError):
    """Raised only for explicitly classified, retryable infrastructure failures."""


@dataclass(frozen=True)
class E11ExperimentConfig:
    project_root: Path
    source_config_path: Path
    source_config_sha256: str
    e11_contract: dict[str, Any]
    e00_freeze_manifest: Path
    e00_reproduction_manifest: Path
    e01_manifest: Path
    output_root: Path
    model_root: Path
    formal_split_order: tuple[str, ...] = E11_FORMAL_SPLIT_ORDER
    baseline_order: tuple[str, ...] = E11_BASELINE_ORDER
    seed: int = E11_SEED
    max_epochs: int = E11_MAX_EPOCHS
    patience: int = E11_PATIENCE
    batch_size: int = E11_BATCH_SIZE
    learning_rate: float = E11_LEARNING_RATE
    weight_decay: float = E11_WEIGHT_DECAY
    early_stopping_min_delta: float = E11_EARLY_STOPPING_MIN_DELTA
    validation_fraction: float = E11_VALIDATION_FRACTION
    optimizer: str = E11_OPTIMIZER
    log_clip: tuple[float, float] = E11_LOG_CLIP
    prediction_cache: str = E11_PREDICTION_CACHE_POLICY


@dataclass(frozen=True)
class E11Job:
    baseline_id: str
    formal_split: str
    seed: int
    config_path: Path
    config_hash: str
    output_dir: Path
    model_dir: Path

    def as_print_record(self) -> dict[str, object]:
        return {
            "baseline_id": self.baseline_id,
            "formal_split": self.formal_split,
            "seed": self.seed,
            "config": self.config_path.as_posix(),
            "output_dir": self.output_dir.as_posix(),
            "model_dir": self.model_dir.as_posix(),
            "config_hash": self.config_hash,
        }


@dataclass(frozen=True)
class E11RunResult:
    status: str
    n_jobs: int
    jobs: tuple[E11Job, ...]
    registry_path: Path
    manifest_path: Path
    output_root: Path
    model_root: Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _combined_hash(payload: Mapping[str, object]) -> str:
    rendered = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _created_at_utc() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _load_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        raise E11GateError(f"Required {label} is missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise E11GateError(f"Required {label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise E11GateError(f"Required {label} must contain a JSON object")
    return payload


def _load_yaml(path: Path, *, label: str) -> dict[str, Any]:
    if not path.exists() or not path.is_file():
        raise E11GateError(f"Required {label} is missing")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise E11GateError(f"Required {label} is not valid YAML") from exc
    if not isinstance(payload, dict):
        raise E11GateError(f"Required {label} must contain a YAML mapping")
    return payload


def _relative_path(project_root: Path, path: Path) -> str:
    logical_root = resolve_project_root(project_root)
    logical_path = Path(os.path.abspath(path))
    try:
        return logical_path.relative_to(logical_root).as_posix()
    except ValueError as exc:
        raise E11GateError("E11 paths must remain inside the project root") from exc


def _project_path(project_root: Path, path: Path | str) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    logical = Path(os.path.abspath(candidate))
    _relative_path(project_root, logical)
    return logical


def _resolve_existing(
    project_root: Path,
    path: Path | str,
    *,
    label: str,
    require_file: bool | None = None,
) -> Path:
    try:
        return resolve_existing_contained(
            project_root,
            path,
            label=label,
            require_file=require_file,
        )
    except LocalRunSafetyError as exc:
        raise E11GateError(str(exc)) from exc


def _resolve_readonly_data_input(
    project_root: Path,
    path: Path | str,
    *,
    label: str,
    require_file: bool | None = None,
) -> Path:
    try:
        return resolve_readonly_data_input(
            project_root,
            path,
            label=label,
            require_file=require_file,
        )
    except LocalRunSafetyError as exc:
        raise E11GateError(str(exc)) from exc


def _record_path(
    project_root: Path, record: Mapping[str, object], *, label: str
) -> Path:
    raw_path = record.get("display_path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise E11GateError(f"Missing display_path for {label}")
    candidate = Path(raw_path)
    if candidate.is_absolute():
        raise E11GateError(f"Absolute display_path is forbidden for {label}")
    return _resolve_existing(project_root, candidate, label=label)


def _verify_hash(path: Path, expected: object, *, label: str) -> str:
    if not path.exists() or not path.is_file():
        raise E11GateError(f"Required {label} is missing")
    expected_text = str(expected or "")
    actual = sha256_file(path)
    if not expected_text or actual != expected_text:
        raise E11GateError(f"SHA-256 mismatch for {label}")
    return actual


def _verify_record(
    project_root: Path, record: Mapping[str, object], *, label: str
) -> tuple[Path, str]:
    path = _record_path(project_root, record, label=label)
    return path, _verify_hash(path, record.get("sha256"), label=label)


def _require_mapping(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise E11GateError(f"Missing mapping for {label}")
    return value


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
    root = resolve_project_root(project_root)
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
    return {
        "python_executable": Path(sys.executable).name,
        "python_version": platform.python_version(),
        "pytorch_version": pytorch_version,
        "cuda_runtime_version": cuda_runtime_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "git_commit": _git_value(root, ["rev-parse", "HEAD"], default="unavailable"),
        "dirty_status": "unavailable"
        if status == "unavailable"
        else "dirty"
        if status
        else "clean",
    }


def _validate_ignored_root(project_root: Path, path: Path, *, kind: str) -> None:
    relative = _relative_path(project_root, path)
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", "--", relative],
        cwd=project_root,
        check=False,
    )
    if ignored.returncode != 0:
        raise E11GateError(f"E11 {kind} root must be git-ignored")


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
        output_root / "e11_blocker_manifest.json",
        _blocker_payload(
            project_root=project_root, status=status, stage=stage, error=error, job=job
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
            project_root=project_root, status=status, stage=stage, error=error
        ),
    )


def _reference_config_invariants(payload: Mapping[str, Any], *, split_name: str) -> str:
    split = _require_mapping(payload.get("split"), label=f"{split_name} split config")
    training = _require_mapping(
        payload.get("training"), label=f"{split_name} training config"
    )
    initializer = _require_mapping(
        payload.get("initializer", {}), label=f"{split_name} initializer config"
    )
    if split.get("column") != split_name:
        raise E11GateError(f"E00-v2 config split membership mismatch for {split_name}")
    if (
        int(training.get("seed", -1)) != E11_SEED
        or int(split.get("validation_seed", -1)) != E11_SEED
    ):
        raise E11GateError(f"E00-v2 seed invariant failed for {split_name}")
    if split.get("validation_fraction") != E11_VALIDATION_FRACTION:
        raise E11GateError(
            f"E00-v2 split validation_fraction must be {E11_VALIDATION_FRACTION} for {split_name}"
        )
    if training.get("validation_fraction") != E11_VALIDATION_FRACTION:
        raise E11GateError(
            f"E00-v2 training validation_fraction must be {E11_VALIDATION_FRACTION} for {split_name}"
        )
    if initializer.get("path") is not None:
        raise E11GateError(f"E00-v2 initializer must be disabled for {split_name}")
    if payload.get("feature_ablation"):
        raise E11GateError(
            f"E00-v2 reference config must not contain an ablation for {split_name}"
        )
    normalized = json.loads(json.dumps(payload))
    normalized["split"] = dict(split)
    normalized["split"]["column"] = "<formal-split>"
    outputs = dict(
        _require_mapping(normalized.get("outputs"), label="normalized outputs")
    )
    outputs["reports"] = "<reference-report-root>"
    outputs["models"] = "<reference-model-root>"
    normalized["outputs"] = outputs
    return _combined_hash(normalized)


def _validate_predictor_registry() -> dict[str, object]:
    features = [*DEFAULT_DYNAMIC_FEATURES, *DEFAULT_STATIC_FEATURES]
    if (
        len(DEFAULT_DYNAMIC_FEATURES) != E11_N_DYNAMIC
        or len(DEFAULT_STATIC_FEATURES) != E11_N_STATIC
    ):
        raise E11GateError(
            f"E11 requires exactly {E11_N_DYNAMIC} dynamic and {E11_N_STATIC} static predictors"
        )
    eligibility = _predictor_eligibility_guard(features)
    if eligibility["status"] != "passed":
        raise E11GateError("E11 predictor leakage eligibility check failed")
    return eligibility


def _validate_feature_authority_parity(
    *,
    model_view_manifest: Mapping[str, Any],
    feature_registry: Path,
) -> None:
    expected = [*DEFAULT_DYNAMIC_FEATURES, *DEFAULT_STATIC_FEATURES]
    if model_view_manifest.get("prediction_features") != expected:
        raise E11GateError("E11 model-view manifest predictor registry parity failed")
    if int(model_view_manifest.get("n_prediction_features", -1)) != len(expected):
        raise E11GateError("E11 model-view manifest predictor count parity failed")
    try:
        registry = pd.read_csv(feature_registry, dtype=str).fillna("")
    except (OSError, pd.errors.ParserError) as exc:
        raise E11GateError("E11 feature registry is not readable") from exc
    required_columns = {"feature_name", "model_role"}
    if not required_columns.issubset(registry.columns):
        raise E11GateError(
            "E11 feature registry is missing predictor authority columns"
        )
    roles = {
        "dynamic_predictor",
        "modis_surface_optical_predictor",
        "static_film_modulator",
    }
    predictor_rows = registry.loc[registry["model_role"].isin(roles)]
    expected_rows = [
        *((feature, "dynamic_predictor") for feature in DEFAULT_BASE_DYNAMIC_FEATURES),
        *(
            (feature, "modis_surface_optical_predictor")
            for feature in DEFAULT_DYNAMIC_FEATURES[
                len(DEFAULT_BASE_DYNAMIC_FEATURES) :
            ]
        ),
        *((feature, "static_film_modulator") for feature in DEFAULT_STATIC_FEATURES),
    ]
    actual_rows = list(
        predictor_rows[["feature_name", "model_role"]].itertuples(
            index=False, name=None
        )
    )
    if actual_rows != expected_rows:
        raise E11GateError("E11 feature registry predictor parity failed")
    if "allowed_primary_predictor" in predictor_rows:
        allowed = predictor_rows["allowed_primary_predictor"].str.lower()
        if not bool((allowed == "true").all()):
            raise E11GateError(
                "E11 feature registry predictor eligibility parity failed"
            )


def _fallback_predictor_eligibility(feature_names: list[str]) -> dict[str, object]:
    forbidden = []
    for feature in feature_names:
        lower = feature.lower()
        tokens = [token for token in re.split(r"[^a-z0-9]+", lower) if token]
        normalized = "_".join(tokens)
        if any(token in FORBIDDEN_PREDICTOR_TOKENS for token in tokens) or any(
            phrase in normalized for phrase in FORBIDDEN_PREDICTOR_PHRASES
        ):
            forbidden.append(feature)
    return {
        "status": "passed" if not forbidden else "blocked",
        "forbidden_features": forbidden,
        "checked_feature_count": len(feature_names),
    }


def _predictor_eligibility_guard(feature_names: list[str]) -> dict[str, object]:
    try:
        from spva_ag.training.non_neural_smoke import _predictor_eligibility
    except ImportError:
        return _fallback_predictor_eligibility(feature_names)
    return _predictor_eligibility(feature_names)


def validate_e11_prerequisites(
    *,
    project_root: Path | str,
    e00_freeze_manifest: Path | str,
    e00_reproduction_manifest: Path | str,
    e01_manifest: Path | str,
) -> dict[str, object]:
    try:
        root = resolve_project_root(project_root)
    except LocalRunSafetyError as exc:
        raise E11GateError(str(exc)) from exc
    e00_path = _project_path(root, e00_freeze_manifest)
    reproduction_path = _project_path(root, e00_reproduction_manifest)
    e01_path = _project_path(root, e01_manifest)
    for path, expected, label in (
        (e00_path, E00_FREEZE_MANIFEST_REL, "E00 freeze"),
        (reproduction_path, E00_REPRODUCTION_MANIFEST_REL, "E00-v2 reproduction"),
        (e01_path, E01_MANIFEST_REL, "E01"),
    ):
        if _relative_path(root, path) != expected:
            raise E11GateError(f"E11 requires the exact preregistered {label} manifest")

    e00_path = _resolve_existing(
        root, e00_path, label="E00 freeze manifest", require_file=True
    )
    reproduction_path = _resolve_existing(
        root,
        reproduction_path,
        label="E00-v2 reproduction manifest",
        require_file=True,
    )
    e01_path = _resolve_existing(
        root, e01_path, label="E01 manifest", require_file=True
    )

    e00 = _load_json(e00_path, label="E00 reference freeze manifest")
    reproduction = _load_json(
        reproduction_path, label="E00-v2 reproduction run manifest"
    )
    e01 = _load_json(e01_path, label="E01 metric support audit manifest")
    if e01.get("overall_status") != "pass":
        raise E11GateError("E01 overall_status must be pass")
    records = reproduction.get("records")
    if not isinstance(records, list) or [
        record.get("split_column") for record in records
    ] != list(E11_FORMAL_SPLIT_ORDER):
        raise E11GateError(
            "E00-v2 run manifest must contain all six formal splits in fixed order"
        )

    e01_inputs = _require_mapping(e01.get("inputs"), label="E01 inputs")
    report_root = _require_mapping(
        e01_inputs.get("report_root"), label="E01 report_root"
    )
    expected_report_root = (
        "outputs/supplementary_experiments/E00_reference_reproduction/v2"
    )
    if (
        _relative_path(root, _record_path(root, report_root, label="E01 report_root"))
        != expected_report_root
    ):
        raise E11GateError("E01 report_root must identify the exact E00-v2 report root")
    config_records = _require_mapping(
        report_root.get("required_files"), label="E01 v2 split configs"
    )
    if tuple(config_records) != E11_FORMAL_SPLIT_ORDER:
        raise E11GateError(
            "E01 v2 split-config membership must match the fixed six-split order"
        )

    artifact_hashes: dict[str, str] = {
        "manifest:E00-freeze": sha256_file(e00_path),
        "manifest:E00-v2": sha256_file(reproduction_path),
        "manifest:E01-v1": sha256_file(e01_path),
    }
    config_paths: dict[str, str] = {}
    config_hashes: dict[str, str] = {}
    reference_payloads: dict[str, dict[str, Any]] = {}
    invariant_hash: str | None = None
    for split_name in E11_FORMAL_SPLIT_ORDER:
        raw_record = _require_mapping(
            config_records.get(split_name), label=f"E01 config record {split_name}"
        )
        expected_config_path = f"{expected_report_root}/configs/{split_name}.yaml"
        if str(raw_record.get("display_path", "")) != expected_config_path:
            raise E11GateError(
                f"E01 must record the exact E00-v2 config path for {split_name}"
            )
        config_path, config_hash = _verify_record(
            root, raw_record, label=f"E00-v2 config {split_name}"
        )
        payload = _load_yaml(config_path, label=f"E00-v2 config {split_name}")
        current_invariant = _reference_config_invariants(payload, split_name=split_name)
        if invariant_hash is None:
            invariant_hash = current_invariant
        elif current_invariant != invariant_hash:
            raise E11GateError(
                "E00-v2 split configs differ outside split-specific paths"
            )
        config_paths[split_name] = _relative_path(root, config_path)
        config_hashes[split_name] = config_hash
        artifact_hashes[f"config:{split_name}"] = config_hash
        reference_payloads[split_name] = payload

    first_payload = reference_payloads[E11_FORMAL_SPLIT_ORDER[0]]
    inputs = _require_mapping(first_payload.get("inputs"), label="E00-v2 config inputs")
    model_view_dir = _resolve_readonly_data_input(
        root,
        _project_path(root, str(inputs.get("model_view_dir", ""))),
        label="E00-v2 model-view directory",
        require_file=False,
    )
    splits_table = _resolve_readonly_data_input(
        root,
        _project_path(root, str(inputs.get("splits_table", ""))),
        label="formal split table",
        require_file=True,
    )
    e00_model_hashes = _require_mapping(
        e00.get("model_view_hashes"), label="E00 model-view hashes"
    )
    e01_model_view = _require_mapping(
        e01_inputs.get("model_view_dir"), label="E01 model_view_dir"
    )
    e01_model_hashes = _require_mapping(
        e01_model_view.get("required_files"), label="E01 model-view files"
    )
    for name, filename in MODEL_VIEW_FILENAMES.items():
        path = _resolve_readonly_data_input(
            root,
            model_view_dir / filename,
            label=f"model-view file {name}",
            require_file=True,
        )
        e01_record = _require_mapping(
            e01_model_hashes.get(name), label=f"E01 model-view record {name}"
        )
        e00_expected = str(e00_model_hashes.get(name, ""))
        e01_expected = str(e01_record.get("sha256", ""))
        if not e00_expected or e00_expected != e01_expected:
            raise E11GateError(
                f"E00/E01 model-view hash authorities disagree for {name}"
            )
        artifact_hashes[f"model_view:{name}"] = _verify_hash(
            path, e01_expected, label=f"model-view file {name}"
        )

    split_record = _require_mapping(
        e01_inputs.get("splits_table"), label="E01 splits table"
    )
    split_hash = _verify_hash(
        splits_table, split_record.get("sha256"), label="formal split table"
    )
    artifact_hashes["formal_splits"] = split_hash
    feature_registry = _resolve_existing(
        root,
        root / "data_registry" / "feature_definitions.csv",
        label="feature registry",
        require_file=True,
    )
    tracked_hashes = _require_mapping(
        e00.get("tracked_hashes"), label="E00 tracked hashes"
    )
    feature_hash = _verify_hash(
        feature_registry,
        tracked_hashes.get("feature_registry"),
        label="feature registry",
    )
    artifact_hashes["feature_registry"] = feature_hash

    model_root = _require_mapping(e01_inputs.get("model_root"), label="E01 model_root")
    model_records = _require_mapping(
        model_root.get("required_files"), label="E01 model files"
    )
    if tuple(model_records) != E11_FORMAL_SPLIT_ORDER:
        raise E11GateError("E01 model membership must match the fixed six-split order")
    for split_name in E11_FORMAL_SPLIT_ORDER:
        split_records = _require_mapping(
            model_records.get(split_name), label=f"E01 model record {split_name}"
        )
        for artifact_name in ("checkpoint", "normalization"):
            record = _require_mapping(
                split_records.get(artifact_name), label=f"{split_name} {artifact_name}"
            )
            _, digest = _verify_record(
                root, record, label=f"{split_name} {artifact_name}"
            )
            artifact_hashes[f"model:{split_name}:{artifact_name}"] = digest

    reference_metrics = _require_mapping(
        e01_inputs.get("reference_metrics_root"), label="E01 reference metrics"
    )
    reference_records = _require_mapping(
        reference_metrics.get("required_files"),
        label="E01 normalized reference tables",
    )
    for name, raw_record in reference_records.items():
        record = _require_mapping(raw_record, label=f"reference metric record {name}")
        _, digest = _verify_record(
            root, record, label=f"normalized reference table {name}"
        )
        artifact_hashes[f"reference_table:{name}"] = digest
    e01_outputs = _require_mapping(e01.get("outputs"), label="E01 outputs")
    for name, raw_record in e01_outputs.items():
        record = _require_mapping(raw_record, label=f"E01 output record {name}")
        if record.get("sha256") == "excluded_self_reference":
            continue
        _, digest = _verify_record(root, record, label=f"E01 output {name}")
        artifact_hashes[f"e01_output:{name}"] = digest

    model_view_manifest = _load_json(
        model_view_dir / MODEL_VIEW_FILENAMES["manifest"],
        label="model-view manifest",
    )
    _validate_feature_authority_parity(
        model_view_manifest=model_view_manifest,
        feature_registry=feature_registry,
    )
    predictor_eligibility = _validate_predictor_registry()
    data_hash = _combined_hash(
        {
            "model_view": {
                key: value
                for key, value in artifact_hashes.items()
                if key.startswith("model_view:")
            },
            "formal_splits": split_hash,
            "feature_registry": feature_hash,
            "predictor_eligibility": predictor_eligibility,
        }
    )
    return {
        "formal_split_order": list(E11_FORMAL_SPLIT_ORDER),
        "baseline_order": list(E11_BASELINE_ORDER),
        "config_hash_authority": "E01 inputs.report_root.required_files",
        "v2_split_config_paths": config_paths,
        "v2_split_config_hashes": config_hashes,
        "artifact_hashes": artifact_hashes,
        "data_hash": data_hash,
        "fingerprint": _combined_hash(artifact_hashes),
        "predictor_eligibility": predictor_eligibility,
        "model_view_dir": _relative_path(root, model_view_dir),
        "splits_table": _relative_path(root, splits_table),
    }


def _require_no_absolute_strings(value: object, *, label: str) -> None:
    if isinstance(value, str):
        if Path(value).is_absolute() or re.search(
            r"(?i)(?<![A-Za-z0-9_])[A-Z]:[\\/]", value
        ):
            raise E11GateError(f"Absolute path is forbidden in E11 config {label}")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _require_no_absolute_strings(item, label=f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _require_no_absolute_strings(item, label=f"{label}[{index}]")


def load_e11_config(
    path: Path | str, *, project_root: Path | str | None = None
) -> E11ExperimentConfig:
    config_path = Path(path)
    inferred_root = (
        Path(project_root)
        if project_root is not None
        else config_path.resolve(strict=True).parents[2]
    )
    try:
        root = resolve_project_root(inferred_root)
    except LocalRunSafetyError as exc:
        raise E11GateError(str(exc)) from exc
    if not config_path.is_absolute():
        config_path = root / config_path
    config_path = _resolve_existing(
        root,
        config_path,
        label="E11 orchestration config",
        require_file=True,
    )
    payload = _load_yaml(config_path, label="E11 orchestration config")
    _require_no_absolute_strings(payload, label="root")
    try:
        contract = validate_e11_contract_payload(payload)
    except ValueError as exc:
        raise E11GateError(str(exc)) from exc
    reference = _require_mapping(payload.get("reference"), label="reference")
    outputs = _require_mapping(payload.get("outputs"), label="outputs")
    execution = _require_mapping(payload.get("execution"), label="execution")
    training = _require_mapping(payload.get("training"), label="training")
    inference = _require_mapping(payload.get("inference"), label="inference")
    clip = tuple(float(value) for value in inference.get("log_clip", ()))
    expected_output = Path(
        "outputs/supplementary_experiments/E11_domain_spectral_baselines/v2"
    )
    expected_model = Path(
        "models/supplementary_experiments/E11_domain_spectral_baselines/v2"
    )
    if Path(str(outputs.get("reports", ""))) != expected_output:
        raise E11GateError("E11 outputs root must be the exact frozen relative path")
    if Path(str(outputs.get("models", ""))) != expected_model:
        raise E11GateError("E11 models root must be the exact frozen relative path")
    return E11ExperimentConfig(
        project_root=root,
        source_config_path=Path(_relative_path(root, config_path)),
        source_config_sha256=sha256_file(config_path),
        e11_contract=contract,
        e00_freeze_manifest=Path(str(reference["e00_freeze_manifest"])),
        e00_reproduction_manifest=Path(str(reference["e00_reproduction_manifest"])),
        e01_manifest=Path(str(reference["e01_manifest"])),
        output_root=Path(str(outputs["reports"])),
        model_root=Path(str(outputs["models"])),
        seed=int(execution["seed"]),
        max_epochs=int(training["max_epochs"]),
        patience=int(training["patience"]),
        batch_size=int(training["batch_size"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        early_stopping_min_delta=float(training["early_stopping_min_delta"]),
        validation_fraction=float(training["validation_fraction"]),
        optimizer=str(training["optimizer"]),
        log_clip=(float(clip[0]), float(clip[1])),
        prediction_cache=str(execution["prediction_cache"]),
    )


def _config_paths(
    project_root: Path,
    output_root: Path,
    model_root: Path,
    *,
    split_name: str,
    baseline_id: str,
) -> tuple[str, str]:
    report_path = output_root / "runs" / split_name / baseline_id
    model_path = model_root / split_name / baseline_id
    return _relative_path(project_root, report_path), _relative_path(
        project_root, model_path
    )


def _training_payload(
    config: E11ExperimentConfig,
    reference_payload: Mapping[str, Any],
    *,
    baseline_id: str,
    output_dir: str,
    model_dir: str,
) -> dict[str, object]:
    inputs = _require_mapping(reference_payload.get("inputs"), label="reference inputs")
    split = _require_mapping(reference_payload.get("split"), label="reference split")
    return {
        "baseline_id": baseline_id,
        "model_view_dir": str(inputs["model_view_dir"]),
        "splits_table": str(inputs["splits_table"]),
        "split_column": str(split["column"]),
        "output_dir": output_dir,
        "model_dir": model_dir,
        "seed": int(config.seed),
        "max_epochs": int(config.max_epochs),
        "patience": int(config.patience),
        "batch_size": int(config.batch_size),
        "learning_rate": float(config.learning_rate),
        "weight_decay": float(config.weight_decay),
        "early_stopping_min_delta": float(config.early_stopping_min_delta),
        "validation_fraction": float(config.validation_fraction),
        "optimizer": str(config.optimizer),
        "device": "auto",
        "train_label": str(split.get("train_label", "train")),
        "validation_label": str(split.get("validation_label", "validation")),
        "test_label": str(split.get("test_label", "test")),
        "validation_policy": str(split.get("validation_policy", "use_split_labels")),
        "production_mode": True,
        "source_config_sha256": config.source_config_sha256,
        "e11_contract": config.e11_contract,
    }


def _yaml_bytes(payload: Mapping[str, Any]) -> bytes:
    return yaml.safe_dump(dict(payload), sort_keys=False, allow_unicode=False).encode(
        "utf-8"
    )


def _build_job_records(
    config: E11ExperimentConfig,
    snapshot: Mapping[str, object],
    *,
    output_root: Path,
    model_root: Path,
    config_root: Path,
    write_configs: bool,
    device: str = "auto",
) -> tuple[list[E11Job], dict[str, str], dict[str, bytes]]:
    source_paths = _require_mapping(
        snapshot.get("v2_split_config_paths"), label="v2 config paths"
    )
    jobs: list[E11Job] = []
    hashes: dict[str, str] = {}
    rendered_configs: dict[str, bytes] = {}
    for split_name in E11_FORMAL_SPLIT_ORDER:
        source_path = config.project_root / str(source_paths[split_name])
        reference = _load_yaml(source_path, label=f"E00-v2 config {split_name}")
        for baseline_id in E11_BASELINE_ORDER:
            reports_path, models_path = _config_paths(
                config.project_root,
                output_root,
                model_root,
                split_name=split_name,
                baseline_id=baseline_id,
            )
            payload = _training_payload(
                config,
                reference,
                baseline_id=baseline_id,
                output_dir=reports_path,
                model_dir=models_path,
            )
            payload["device"] = device
            rendered = _yaml_bytes(payload)
            relative_key = f"{split_name}/{baseline_id}.yaml"
            config_path = config_root / split_name / f"{baseline_id}.yaml"
            if write_configs:
                config_path.parent.mkdir(parents=True, exist_ok=True)
                config_path.write_bytes(rendered)
            digest = hashlib.sha256(rendered).hexdigest()
            hashes[relative_key] = digest
            rendered_configs[relative_key] = rendered
            jobs.append(
                E11Job(
                    baseline_id=baseline_id,
                    formal_split=split_name,
                    seed=int(config.seed),
                    config_path=Path(
                        _relative_path(
                            config.project_root, output_root / "configs" / relative_key
                        )
                    ),
                    config_hash=digest,
                    output_dir=Path(reports_path),
                    model_dir=Path(models_path),
                )
            )
    return jobs, hashes, rendered_configs


def build_e11_jobs(
    config: E11ExperimentConfig, authority: Mapping[str, object]
) -> list[E11Job]:
    jobs, _, _ = _build_job_records(
        config,
        authority,
        output_root=_project_path(config.project_root, config.output_root),
        model_root=_project_path(config.project_root, config.model_root),
        config_root=_project_path(config.project_root, config.output_root) / "configs",
        write_configs=False,
    )
    return jobs


def _initial_registry(
    jobs: list[E11Job],
    *,
    environment: Mapping[str, object],
    data_hash: str,
) -> pd.DataFrame:
    rows = [
        {
            "experiment_id": EXPERIMENT_ID,
            "canonical_baseline": job.baseline_id,
            "split": job.formal_split,
            "seed": str(job.seed),
            "commit": str(environment["git_commit"]),
            "dirty_status": str(environment["dirty_status"]),
            "data_hash": data_hash,
            "config_hash": job.config_hash,
            "artifact_manifest_hash": "",
            "start_time_utc": "",
            "end_time_utc": "",
            "status": "planned",
        }
        for job in jobs
    ]
    return pd.DataFrame(rows, columns=list(REGISTRY_COLUMNS))


def _artifact_tree(
    project_root: Path, directory: Path, *, label: str
) -> dict[str, object]:
    try:
        resolved_directory = validate_e11_plain_tree(
            project_root,
            directory,
            kind="outputs" if label == "report" else "models",
        )
    except LocalRunSafetyError as exc:
        raise RuntimeError(
            f"Trainer did not create a contained {label} directory"
        ) from exc
    files = []
    for path in sorted(resolved_directory.rglob("*")):
        if not path.is_file():
            continue
        try:
            files.append(
                resolve_existing_contained(
                    project_root,
                    path,
                    label=f"E11 {label} artifact",
                    require_file=True,
                )
            )
        except LocalRunSafetyError as exc:
            raise RuntimeError(f"Trainer created an unsafe {label} artifact") from exc
    if not files:
        raise RuntimeError(f"Trainer created an empty {label} directory")
    return {
        "root": _relative_path(project_root, resolved_directory),
        "files": [
            {
                "display_path": _relative_path(project_root, path),
                "sha256": sha256_file(path),
            }
            for path in files
        ],
    }


def _require_generated_validation_fraction(payload: Mapping[str, Any]) -> None:
    if "validation_fraction" not in payload:
        raise E11GateError(
            "E11 generated training config validation_fraction is required"
        )
    raw = payload.get("validation_fraction")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise E11GateError(
            "E11 generated training config validation_fraction must be numeric"
        )
    if float(raw) != E11_VALIDATION_FRACTION:
        raise E11GateError(
            f"E11 generated training config validation_fraction must be {E11_VALIDATION_FRACTION}"
        )


def _default_trainer(project_root: Path) -> Callable[[Path], object]:
    def run(config_path: Path) -> object:
        try:
            payload = _load_yaml(config_path, label="E11 generated training config")
            _require_generated_validation_fraction(payload)
            from spva_ag.training.spectral_baseline import (
                SpectralBaselineTrainingConfig,
                train_spectral_baseline_split,
            )

            train_config = SpectralBaselineTrainingConfig(**payload)
            previous_cwd = Path.cwd()
            try:
                os.chdir(project_root)
                return train_spectral_baseline_split(train_config)
            finally:
                os.chdir(previous_cwd)
        except OSError as exc:
            raise E11InfrastructureError(
                f"Could not launch E11 training ({type(exc).__name__})"
            ) from exc

    return run


def _failure_status(error: BaseException) -> str:
    return (
        "infrastructure_failed"
        if isinstance(error, E11InfrastructureError)
        else "review_required"
    )


def _update_registry_row(
    registry_path: Path,
    *,
    job: E11Job,
    status: str,
    start_time: str | None = None,
    end_time: str | None = None,
    artifact_manifest_hash: str | None = None,
) -> None:
    frame = pd.read_csv(registry_path, dtype=str, keep_default_na=False)
    if tuple(frame.columns) != REGISTRY_COLUMNS:
        raise E11GateError("E11 registry columns do not match the frozen schema")
    mask = (frame["canonical_baseline"] == job.baseline_id) & (
        frame["split"] == job.formal_split
    )
    if int(mask.sum()) != 1:
        raise E11GateError("E11 registry identity is not unique")
    previous_status = str(frame.loc[mask, "status"].iloc[0])
    allowed_transitions = {
        "planned": {"running"},
        "infrastructure_failed": {"running"},
        "running": {"success", "infrastructure_failed", "review_required"},
    }
    if status not in allowed_transitions.get(previous_status, set()):
        raise E11GateError(
            f"Invalid E11 registry status transition: {previous_status} -> {status}"
        )
    frame.loc[mask, "status"] = status
    if start_time is not None:
        frame.loc[mask, "start_time_utc"] = start_time
    if end_time is not None:
        frame.loc[mask, "end_time_utc"] = end_time
    if artifact_manifest_hash is not None:
        frame.loc[mask, "artifact_manifest_hash"] = artifact_manifest_hash
    _write_registry(registry_path, frame)


def _artifact_manifest_path(output_root: Path, job: E11Job) -> Path:
    return (
        output_root
        / "artifact_manifests"
        / job.formal_split
        / f"{job.baseline_id}.json"
    )


def _validate_registry_and_artifacts(
    *,
    project_root: Path,
    output_root: Path,
    model_root: Path,
    jobs: list[E11Job],
    expected_data_hash: str,
    mode: str,
) -> tuple[pd.DataFrame, dict[str, str]]:
    registry_path = _resolve_existing(
        project_root,
        output_root / "e11_run_registry.csv",
        label="E11 run registry",
        require_file=True,
    )
    try:
        registry = pd.read_csv(registry_path, dtype=str, keep_default_na=False)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise E11GateError("E11 registry is unreadable") from exc
    if tuple(registry.columns) != REGISTRY_COLUMNS:
        raise E11GateError("E11 registry columns do not match the frozen schema")
    expected_job_count = len(E11_FORMAL_SPLIT_ORDER) * len(E11_BASELINE_ORDER)
    if len(registry) != len(jobs) or len(jobs) != expected_job_count:
        raise E11GateError(
            "E11 registry must contain exactly 18 rows and exactly one row per canonical job"
        )

    expected_identities = [
        (EXPERIMENT_ID, job.baseline_id, job.formal_split, str(E11_SEED))
        for job in jobs
    ]
    actual_identities = list(
        registry[["experiment_id", "canonical_baseline", "split", "seed"]].itertuples(
            index=False,
            name=None,
        )
    )
    if actual_identities != expected_identities:
        raise E11GateError(
            "E11 registry must contain exactly 18 canonical identities at seed 0"
        )
    if registry["config_hash"].tolist() != [job.config_hash for job in jobs]:
        raise E11GateError("E11 registry config hashes do not match the canonical jobs")
    if set(registry["data_hash"]) != {expected_data_hash}:
        raise E11GateError(
            "E11 registry data hash does not match the immutable snapshot"
        )
    if set(registry["dirty_status"]) != {"clean"}:
        raise E11GateError("E11 registry dirty status must remain clean")
    if len(set(registry["commit"])) != 1 or not registry["commit"].iloc[0]:
        raise E11GateError("E11 registry commit identity must be nonblank and constant")

    statuses = registry["status"].tolist()
    if mode == "final":
        if statuses.count("success") != 18 or set(statuses) != {"success"}:
            raise E11GateError(
                "E11 final gate requires exactly 18 successful canonical jobs"
            )
    elif mode == "retry":
        expected_retry = ["success"] * statuses.count("success")
        expected_retry += ["infrastructure_failed"]
        expected_retry += ["planned"] * (expected_job_count - len(expected_retry))
        if statuses != expected_retry:
            raise E11GateError(
                "E11 retry registry has invalid allowed status transitions"
            )
    else:
        raise E11GateError(f"Unsupported E11 registry validation mode: {mode}")

    success_jobs = [
        job for job, status in zip(jobs, statuses, strict=True) if status == "success"
    ]
    expected_paths = {_artifact_manifest_path(output_root, job) for job in success_jobs}
    artifact_root = output_root / "artifact_manifests"
    if artifact_root.exists():
        try:
            artifact_root = validate_e11_plain_tree(
                project_root,
                artifact_root,
                kind="outputs",
            )
        except LocalRunSafetyError as exc:
            raise E11GateError(
                "E11 artifact manifests contain an unsafe link or reparse point"
            ) from exc
        actual_paths = set(artifact_root.rglob("*.json"))
    else:
        actual_paths = set()
    if actual_paths != expected_paths:
        raise E11GateError(
            "E11 artifact manifests must match the exact expected canonical set"
        )

    hashes: dict[str, str] = {}
    for row_index, (job, status) in enumerate(zip(jobs, statuses, strict=True)):
        recorded_hash = str(registry.iloc[row_index]["artifact_manifest_hash"])
        if status != "success":
            if recorded_hash:
                raise E11GateError(
                    "Non-success E11 registry rows must have a blank artifact manifest hash"
                )
            continue
        if not re.fullmatch(r"[0-9a-f]{64}", recorded_hash):
            raise E11GateError(
                "Successful E11 rows require a nonblank current artifact manifest hash"
            )
        path = _resolve_existing(
            project_root,
            _artifact_manifest_path(output_root, job),
            label=f"E11 artifact manifest {job.formal_split} {job.baseline_id}",
            require_file=True,
        )
        actual_hash = sha256_file(path)
        if actual_hash != recorded_hash:
            raise E11GateError(
                "E11 registry artifact manifest hash does not match the current file"
            )
        artifact_manifest = _load_json(
            path,
            label=f"E11 artifact manifest {job.formal_split} {job.baseline_id}",
        )
        if (
            artifact_manifest.get("experiment_id") != EXPERIMENT_ID
            or artifact_manifest.get("canonical_baseline") != job.baseline_id
            or artifact_manifest.get("split") != job.formal_split
            or int(artifact_manifest.get("seed", -1)) != E11_SEED
            or artifact_manifest.get("config_hash") != job.config_hash
        ):
            raise E11GateError("E11 artifact manifest identity or config hash mismatch")
        try:
            current = _artifact_manifest_payload(
                project_root=project_root,
                output_root=output_root,
                model_root=model_root,
                job=job,
            )
        except RuntimeError as exc:
            raise E11GateError(
                "E11 artifact manifest file verification failed"
            ) from exc
        if artifact_manifest != current:
            raise E11GateError(
                "E11 successful artifact verification failed: artifact file hashes are stale or incomplete"
            )
        hashes[path.relative_to(output_root).as_posix()] = actual_hash
    return registry, hashes


def validate_completed_e11_training_package(
    *,
    project_root: Path | str,
    output_root: Path | str,
    model_root: Path | str,
    config: E11ExperimentConfig,
    snapshot: Mapping[str, object],
) -> tuple[pd.DataFrame, dict[str, str], list[E11Job]]:
    """Validate the exact frozen 18-job E11 training package for evaluation.

    This is the public Task 3 handoff used by Task 4. It preserves the final
    registry/artifact semantics enforced during training finalization while
    avoiding cross-module imports of private helpers from the evaluator.
    """

    root = resolve_project_root(project_root)
    final_output = _project_path(root, output_root)
    final_model = _project_path(root, model_root)
    jobs = build_e11_jobs(config, snapshot)
    registry, artifact_hashes = _validate_registry_and_artifacts(
        project_root=root,
        output_root=final_output,
        model_root=final_model,
        jobs=jobs,
        expected_data_hash=str(snapshot["data_hash"]),
        mode="final",
    )
    return registry, artifact_hashes, jobs


def sanitize_e11_message(project_root: Path | str, message: object) -> str:
    """Return an E11 blocker-safe message without private local paths."""

    return _sanitize_message(resolve_project_root(project_root), message)


def _prepare_new_run(
    config: E11ExperimentConfig,
    *,
    output_root: Path,
    model_root: Path,
    snapshot: Mapping[str, object],
    device: str,
) -> list[E11Job]:
    output_staging = output_root.with_name(
        f"{output_root.name}.staging-{uuid.uuid4().hex}"
    )
    model_staging = model_root.with_name(
        f"{model_root.name}.staging-{uuid.uuid4().hex}"
    )
    output_staging.mkdir()
    model_staging.mkdir()
    output_promoted = False
    model_promoted = False
    try:
        jobs, config_hashes, _ = _build_job_records(
            config,
            snapshot,
            output_root=output_root,
            model_root=model_root,
            config_root=output_staging / "configs",
            write_configs=True,
            device=device,
        )
        environment = collect_environment_record(config.project_root)
        if environment["dirty_status"] != "clean":
            raise E11GateError("E11 execute-training requires a clean worktree")
        environment_path = _write_json_atomic(
            output_staging / "environment.json", environment
        )
        command_payload = {
            "program": "scripts/run_e11_domain_spectral_baselines.py",
            "arguments": {
                "config": "<tracked-e11-config>",
                "action": "--execute-training",
            },
            "formal_split_order": list(E11_FORMAL_SPLIT_ORDER),
            "baseline_order": list(E11_BASELINE_ORDER),
            "jobs": [job.as_print_record() for job in jobs],
            "prediction_cache": E11_PREDICTION_CACHE_POLICY,
            "evaluation": "not_implemented_in_task_3",
        }
        _write_json_atomic(output_staging / "command.json", command_payload)
        _write_registry(
            output_staging / "e11_run_registry.csv",
            _initial_registry(
                jobs, environment=environment, data_hash=str(snapshot["data_hash"])
            ),
        )
        _write_json_atomic(
            output_staging / "e11_run_manifest.json",
            {
                "experiment_id": EXPERIMENT_ID,
                "status": "prepared",
                "input_snapshot_before": dict(snapshot),
                "source_config": {
                    "display_path": config.source_config_path.as_posix(),
                    "sha256": config.source_config_sha256,
                },
                "e11_contract": config.e11_contract,
                "generated_config_hashes": config_hashes,
                "environment_sha256": sha256_file(environment_path),
                "retry_policy": E11_RETRY_POLICY,
                "prediction_cache": E11_PREDICTION_CACHE_POLICY,
                "evaluation_outputs": "forbidden_in_task_3",
            },
        )
        try:
            safe_promote_e11_directory(
                config.project_root,
                output_staging,
                output_root,
                kind="outputs",
            )
            output_promoted = True
            safe_promote_e11_directory(
                config.project_root,
                model_staging,
                model_root,
                kind="models",
            )
            model_promoted = True
        except (OSError, LocalRunSafetyError, ValueError) as exc:
            raise E11InfrastructureError("E11 run-root promotion failed") from exc
    except Exception:
        if output_promoted:
            safe_remove_e11_path(config.project_root, output_root, kind="outputs")
        if model_promoted:
            safe_remove_e11_path(config.project_root, model_root, kind="models")
        safe_remove_e11_path(config.project_root, output_staging, kind="outputs")
        safe_remove_e11_path(config.project_root, model_staging, kind="models")
        raise
    return jobs


def _artifact_manifest_payload(
    *,
    project_root: Path,
    output_root: Path,
    model_root: Path,
    job: E11Job,
) -> dict[str, object]:
    report_dir = project_root / job.output_dir
    model_dir = project_root / job.model_dir
    return {
        "experiment_id": EXPERIMENT_ID,
        "canonical_baseline": job.baseline_id,
        "split": job.formal_split,
        "seed": int(job.seed),
        "config_hash": job.config_hash,
        "report_artifacts": _artifact_tree(project_root, report_dir, label="report"),
        "model_artifacts": _artifact_tree(project_root, model_dir, label="model"),
        "root_identity": {
            "output_root": _relative_path(project_root, output_root),
            "model_root": _relative_path(project_root, model_root),
        },
    }


def _load_retry_jobs(
    config: E11ExperimentConfig,
    *,
    output_root: Path,
    model_root: Path,
    snapshot: Mapping[str, object],
    device: str,
) -> list[E11Job]:
    blocker = _load_json(
        output_root / "e11_blocker_manifest.json", label="E11 retry blocker"
    )
    if blocker.get("status") != "infrastructure_failed":
        raise E11GateError("E11 retry requires a documented infrastructure failure")
    manifest = _load_json(
        output_root / "e11_run_manifest.json", label="E11 run manifest"
    )
    recorded_snapshot = _require_mapping(
        manifest.get("input_snapshot_before"), label="recorded immutable input snapshot"
    )
    if dict(recorded_snapshot) != dict(snapshot):
        raise E11GateError("Retry requires the original immutable input snapshot")
    if manifest.get("source_config") != {
        "display_path": config.source_config_path.as_posix(),
        "sha256": config.source_config_sha256,
    }:
        raise E11GateError("Retry requires the original tracked E11 source config")
    if manifest.get("e11_contract") != normalized_e11_contract():
        raise E11GateError("Retry requires the normalized frozen E11 contract")
    jobs, desired_hashes, desired_bytes = _build_job_records(
        config,
        snapshot,
        output_root=output_root,
        model_root=model_root,
        config_root=output_root / "configs",
        write_configs=False,
        device=device,
    )
    recorded_hashes = _require_mapping(
        manifest.get("generated_config_hashes"),
        label="recorded generated config hashes",
    )
    if dict(recorded_hashes) != desired_hashes:
        raise E11GateError(
            "Retry configs must remain byte-identical to the preregistered run"
        )
    for relative_key, expected_bytes in desired_bytes.items():
        path = _resolve_existing(
            config.project_root,
            output_root / "configs" / relative_key,
            label=f"E11 generated retry config {relative_key}",
            require_file=True,
        )
        if path.read_bytes() != expected_bytes:
            raise E11GateError(
                "Retry configs must remain byte-identical to the preregistered run"
            )
    registry, _ = _validate_registry_and_artifacts(
        project_root=config.project_root,
        output_root=output_root,
        model_root=model_root,
        jobs=jobs,
        expected_data_hash=str(snapshot["data_hash"]),
        mode="retry",
    )
    runnable: list[E11Job] = []
    failed_roots: list[tuple[Path, str]] = []
    for row_index, job in enumerate(jobs):
        previous_status = str(registry.iloc[row_index]["status"])
        if previous_status == "infrastructure_failed":
            failed_roots.extend(
                (
                    (config.project_root / job.output_dir, "outputs"),
                    (config.project_root / job.model_dir, "models"),
                )
            )
        if previous_status != "success":
            runnable.append(job)
    for failed_root, kind in failed_roots:
        safe_remove_e11_path(
            config.project_root,
            failed_root,
            kind=kind,  # type: ignore[arg-type]
        )
    return runnable


def execute_e11_training(
    config: E11ExperimentConfig,
    *,
    trainer: Callable[[Path], object] | None = None,
    retry: bool = False,
    device: str = "auto",
) -> E11RunResult:
    root = resolve_project_root(config.project_root)
    environment = collect_environment_record(root)
    if environment["dirty_status"] != "clean":
        raise E11GateError("E11 execute-training requires a clean worktree")
    try:
        final_output = prepare_e11_run_root(
            root,
            config.output_root,
            kind="outputs",
            allow_existing=retry,
        )
        final_model = prepare_e11_run_root(
            root,
            config.model_root,
            kind="models",
            allow_existing=retry,
        )
    except LocalRunSafetyError as exc:
        raise E11GateError(str(exc)) from exc
    _validate_ignored_root(root, final_output, kind="outputs")
    _validate_ignored_root(root, final_model, kind="models")

    try:
        before = validate_e11_prerequisites(
            project_root=root,
            e00_freeze_manifest=config.e00_freeze_manifest,
            e00_reproduction_manifest=config.e00_reproduction_manifest,
            e01_manifest=config.e01_manifest,
        )
    except E11GateError as exc:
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
            raise E11GateError("Retry requires the existing documented E11 roots")
        jobs = _load_retry_jobs(
            config,
            output_root=final_output,
            model_root=final_model,
            snapshot=before,
            device=device,
        )
        cleanup_e11_staging_siblings(root, final_output, kind="outputs")
        cleanup_e11_staging_siblings(root, final_model, kind="models")
    else:
        cleanup_e11_staging_siblings(root, final_output, kind="outputs")
        cleanup_e11_staging_siblings(root, final_model, kind="models")
        try:
            jobs = _prepare_new_run(
                config,
                output_root=final_output,
                model_root=final_model,
                snapshot=before,
                device=device,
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
    registry_path = final_output / "e11_run_registry.csv"
    manifest_path = final_output / "e11_run_manifest.json"
    for job in jobs:
        config_path = root / job.config_path
        started = _created_at_utc()
        _update_registry_row(
            registry_path, job=job, status="running", start_time=started
        )
        try:
            execute(config_path)
            artifact_payload = _artifact_manifest_payload(
                project_root=root,
                output_root=final_output,
                model_root=final_model,
                job=job,
            )
            artifact_path = _write_json_atomic(
                final_output
                / "artifact_manifests"
                / job.formal_split
                / f"{job.baseline_id}.json",
                artifact_payload,
            )
            _update_registry_row(
                registry_path,
                job=job,
                status="success",
                end_time=_created_at_utc(),
                artifact_manifest_hash=sha256_file(artifact_path),
            )
        except Exception as exc:
            failure_status = _failure_status(exc)
            _update_registry_row(
                registry_path,
                job=job,
                status=failure_status,
                end_time=_created_at_utc(),
            )
            _write_blocker(
                final_output,
                project_root=root,
                status=failure_status,
                stage="training",
                error=exc,
                job={
                    "baseline_id": job.baseline_id,
                    "split": job.formal_split,
                    "config": job.config_path.as_posix(),
                },
            )
            manifest = _load_json(manifest_path, label="E11 run manifest")
            manifest["status"] = failure_status
            _write_json_atomic(manifest_path, manifest)
            raise

    try:
        after = validate_e11_prerequisites(
            project_root=root,
            e00_freeze_manifest=config.e00_freeze_manifest,
            e00_reproduction_manifest=config.e00_reproduction_manifest,
            e01_manifest=config.e01_manifest,
        )
    except E11GateError as exc:
        _write_blocker(
            final_output,
            project_root=root,
            status="postflight_gate_failed",
            stage="postflight",
            error=exc,
        )
        manifest = _load_json(manifest_path, label="E11 run manifest")
        manifest["status"] = "postflight_gate_failed"
        _write_json_atomic(manifest_path, manifest)
        raise
    if after.get("fingerprint") != before.get("fingerprint"):
        error = E11GateError(
            "Immutable E00/E01 input fingerprint changed during E11 training"
        )
        _write_blocker(
            final_output,
            project_root=root,
            status="postflight_gate_failed",
            stage="postflight",
            error=error,
        )
        manifest = _load_json(manifest_path, label="E11 run manifest")
        manifest["status"] = "postflight_gate_failed"
        _write_json_atomic(manifest_path, manifest)
        raise error

    all_jobs = build_e11_jobs(config, before)
    try:
        source_config = _resolve_existing(
            root,
            config.source_config_path,
            label="tracked E11 source config",
            require_file=True,
        )
        if sha256_file(source_config) != config.source_config_sha256:
            raise E11GateError("Tracked E11 source config changed during training")
        _, artifact_manifest_hashes = _validate_registry_and_artifacts(
            project_root=root,
            output_root=final_output,
            model_root=final_model,
            jobs=all_jobs,
            expected_data_hash=str(before["data_hash"]),
            mode="final",
        )
    except E11GateError as exc:
        _write_blocker(
            final_output,
            project_root=root,
            status="review_required",
            stage="finalization",
            error=exc,
        )
        manifest = _load_json(manifest_path, label="E11 run manifest")
        manifest["status"] = "review_required"
        _write_json_atomic(manifest_path, manifest)
        raise

    manifest = _load_json(manifest_path, label="E11 run manifest")
    manifest["status"] = "training_complete_evaluation_pending"
    manifest["input_snapshot_after"] = after
    manifest["registry_sha256"] = sha256_file(registry_path)
    manifest["artifact_manifest_hashes"] = artifact_manifest_hashes
    manifest["formal_metric_tables"] = "not_written_task_3"
    manifest["prediction_cache"] = E11_PREDICTION_CACHE_POLICY
    _write_json_atomic(manifest_path, manifest)
    return E11RunResult(
        status="training_complete_evaluation_pending",
        n_jobs=len(all_jobs),
        jobs=tuple(all_jobs),
        registry_path=registry_path,
        manifest_path=manifest_path,
        output_root=final_output,
        model_root=final_model,
    )


def run_e11(
    config: E11ExperimentConfig,
    *,
    action: str,
    trainer: Callable[[Path], object] | None = None,
    retry: bool = False,
    device: str = "auto",
) -> E11RunResult:
    if action not in {"check_only", "print_only", "execute_training"}:
        raise E11GateError("action must be check_only, print_only, or execute_training")
    if action != "execute_training" and retry:
        raise E11GateError("--retry is valid only with execute_training")
    if action == "execute_training":
        return execute_e11_training(config, trainer=trainer, retry=retry, device=device)
    snapshot = validate_e11_prerequisites(
        project_root=config.project_root,
        e00_freeze_manifest=config.e00_freeze_manifest,
        e00_reproduction_manifest=config.e00_reproduction_manifest,
        e01_manifest=config.e01_manifest,
    )
    jobs = tuple(build_e11_jobs(config, snapshot))
    status = "check_passed" if action == "check_only" else "print_ready"
    return E11RunResult(
        status=status,
        n_jobs=len(jobs),
        jobs=jobs,
        registry_path=_project_path(config.project_root, config.output_root)
        / "e11_run_registry.csv",
        manifest_path=_project_path(config.project_root, config.output_root)
        / "e11_run_manifest.json",
        output_root=_project_path(config.project_root, config.output_root),
        model_root=_project_path(config.project_root, config.model_root),
    )


__all__ = [
    "E11_BASELINE_ORDER",
    "E11_FORMAL_SPLIT_ORDER",
    "E11ExperimentConfig",
    "E11GateError",
    "E11InfrastructureError",
    "E11Job",
    "E11RunResult",
    "build_e11_jobs",
    "collect_environment_record",
    "execute_e11_training",
    "load_e11_config",
    "run_e11",
    "sanitize_e11_message",
    "sha256_file",
    "validate_completed_e11_training_package",
    "validate_e11_prerequisites",
]
