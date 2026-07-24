from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import torch
import yaml

from spva_ag.experiments.e11_domain_baselines import (
    E11GateError,
    collect_environment_record,
    sha256_file,
    validate_e11_prerequisites,
)
from spva_ag.experiments.e12_contract import (
    E12_EXPERIMENT_ID,
    E12_FIT_MODEL_FILES,
    E12_FIT_REPORT_FILES,
    E12_FORMAL_SPLIT_ORDER,
    E12_PLAIN_HIDDEN_DIMS,
    E12_RUN_VERSION,
    E12_TRAINED_VARIANT_ORDER,
)
from spva_ag.experiments.local_run_safety import (
    cleanup_registered_staging_siblings,
    prepare_registered_run_root,
    prepare_registered_staging_directory,
    resolve_project_root,
    safe_promote_registered_roots,
)
from spva_ag.training.e12_fit import (
    E12FitTrainingResult,
    parse_e12_fit_config,
    train_plain_mlp_fit_only,
    train_spva_ag_fit_only,
)


E12_OUTPUT_ROOT = Path(
    "outputs/supplementary_experiments/E12_surface_protection_depth/v1"
)
E12_MODEL_ROOT = Path(
    "models/supplementary_experiments/E12_surface_protection_depth/v1"
)
E00_FREEZE_MANIFEST = Path(
    "outputs/supplementary_experiments/E00_reference_freeze/v1/reference_model_manifest.json"
)
E00_REPRODUCTION_MANIFEST = Path(
    "outputs/supplementary_experiments/E00_reference_reproduction/v2/run_manifest.json"
)
E01_MANIFEST = Path(
    "outputs/supplementary_experiments/E01_metric_support_audit/v1/e01_run_manifest.json"
)
REGISTRY_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "variant",
    "trainer_family",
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


class E12GateError(ValueError):
    pass


class E12InfrastructureError(RuntimeError):
    pass


@dataclass(frozen=True)
class E12ExperimentConfig:
    project_root: Path
    source_config_path: Path
    source_config_sha256: str
    e00_freeze_manifest: Path
    e00_reproduction_manifest: Path
    e01_manifest: Path
    output_root: Path
    model_root: Path
    seed: int = 0
    validation_seed: int = 0


@dataclass(frozen=True)
class E12Job:
    variant_id: str
    trainer_family: Literal["spva", "plain_mlp"]
    formal_split: str
    seed: int
    relative_config: Path
    config_hash: str
    logical_output_dir: Path
    logical_model_dir: Path

    def as_print_record(self) -> dict[str, object]:
        return {
            "variant_id": self.variant_id,
            "trainer_family": self.trainer_family,
            "formal_split": self.formal_split,
            "seed": self.seed,
            "config": self.relative_config.as_posix(),
            "output_dir": self.logical_output_dir.as_posix(),
            "model_dir": self.logical_model_dir.as_posix(),
            "config_hash": self.config_hash,
        }


@dataclass(frozen=True)
class E12RunResult:
    status: str
    n_jobs: int
    jobs: tuple[E12Job, ...]
    output_root: Path
    model_root: Path
    registry_path: Path
    manifest_path: Path


AuthorityValidator = Callable[[E12ExperimentConfig], Mapping[str, object]]
Trainer = Callable[[Path, Path, Path], E12FitTrainingResult]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _project_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _relative(root: Path, value: Path) -> str:
    return value.resolve().relative_to(root.resolve()).as_posix()


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
    return path


def _write_registry(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    frame.loc[:, list(REGISTRY_COLUMNS)].to_csv(temporary, index=False)
    os.replace(temporary, path)
    return path


def _combined_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _git_value(root: Path, args: list[str], default: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else default


def _require_clean_worktree(root: Path) -> None:
    status = _git_value(root, ["status", "--porcelain", "--untracked-files=all"], "")
    if status:
        raise E12GateError("E12 execution requires a clean tracked worktree")


def _contains_absolute_string(value: object) -> bool:
    if isinstance(value, str):
        return Path(value).is_absolute()
    if isinstance(value, Mapping):
        return any(_contains_absolute_string(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_absolute_string(item) for item in value)
    return False


def load_e12_config(
    path: str | Path, *, project_root: str | Path | None = None
) -> E12ExperimentConfig:
    source = Path(path)
    root = resolve_project_root(
        project_root if project_root is not None else source.resolve().parents[2]
    )
    source = _project_path(root, source)
    if not source.is_file():
        raise E12GateError("E12 orchestration config is missing")
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if _contains_absolute_string(payload):
        raise E12GateError("E12 orchestration config must not contain absolute paths")
    reference = payload.get("reference", {}) or {}
    outputs = payload.get("outputs", {}) or {}
    execution = payload.get("execution", {}) or {}
    plain = payload.get("plain_mlp", {}) or {}
    expected = {
        "experiment_id": E12_EXPERIMENT_ID,
        "reports": E12_OUTPUT_ROOT,
        "models": E12_MODEL_ROOT,
        "splits": E12_FORMAL_SPLIT_ORDER,
        "variants": E12_TRAINED_VARIANT_ORDER,
        "seed": 0,
        "validation_seed": 0,
        "plain_hidden": E12_PLAIN_HIDDEN_DIMS,
    }
    actual = {
        "experiment_id": payload.get("experiment_id"),
        "reports": Path(str(outputs.get("reports", ""))),
        "models": Path(str(outputs.get("models", ""))),
        "splits": tuple(execution.get("formal_split_order", ())),
        "variants": tuple(execution.get("trained_variant_order", ())),
        "seed": int(execution.get("seed", -1)),
        "validation_seed": int(execution.get("validation_seed", -1)),
        "plain_hidden": tuple(int(item) for item in plain.get("hidden_dims", ())),
    }
    if actual != expected:
        raise E12GateError("E12 orchestration config does not match the frozen contract")
    if execution.get("prediction_cache") != "forbidden":
        raise E12GateError("E12 prediction cache policy must be forbidden")
    if execution.get("formal_test_tuning_allowed") is not False:
        raise E12GateError("E12 formal-test tuning must be forbidden")
    if float(plain.get("vertical_pair_weight", -1.0)) != 0.0:
        raise E12GateError("E12 plain vertical-pair weight must be zero")
    return E12ExperimentConfig(
        project_root=root,
        source_config_path=Path(_relative(root, source)),
        source_config_sha256=sha256_file(source),
        e00_freeze_manifest=Path(str(reference.get("e00_freeze_manifest", ""))),
        e00_reproduction_manifest=Path(
            str(reference.get("e00_reproduction_manifest", ""))
        ),
        e01_manifest=Path(str(reference.get("e01_manifest", ""))),
        output_root=Path(str(outputs["reports"])),
        model_root=Path(str(outputs["models"])),
    )


def validate_e12_prerequisites(config: E12ExperimentConfig) -> dict[str, object]:
    try:
        authority = dict(
            validate_e11_prerequisites(
                project_root=config.project_root,
                e00_freeze_manifest=config.e00_freeze_manifest,
                e00_reproduction_manifest=config.e00_reproduction_manifest,
                e01_manifest=config.e01_manifest,
            )
        )
    except E11GateError as exc:
        raise E12GateError(str(exc)) from exc
    if tuple(authority.get("formal_split_order", ())) != E12_FORMAL_SPLIT_ORDER:
        raise E12GateError("E12 authority formal split order mismatch")
    source_paths = authority.get("v2_split_config_paths", {})
    if not isinstance(source_paths, Mapping):
        raise E12GateError("E12 authority split config paths are missing")
    for split_name in E12_FORMAL_SPLIT_ORDER:
        payload = yaml.safe_load(
            _project_path(config.project_root, str(source_paths[split_name])).read_text(
                encoding="utf-8"
            )
        )
        training = payload.get("training", {}) or {}
        split = payload.get("split", {}) or {}
        initializer = payload.get("initializer", {}) or {}
        if int(training.get("seed", -1)) != 0:
            raise E12GateError("E12 authority training seed must be zero")
        if int(split.get("validation_seed", -1)) != 0:
            raise E12GateError("E12 authority validation seed must be zero")
        if initializer.get("path") is not None:
            raise E12GateError("E12 authority initializer path must be null")
    e01 = json.loads(
        _project_path(config.project_root, config.e01_manifest).read_text(
            encoding="utf-8"
        )
    )
    model_records = (
        e01.get("inputs", {})
        .get("model_root", {})
        .get("required_files", {})
    )
    for split_name in E12_FORMAL_SPLIT_ORDER:
        record = model_records.get(split_name, {}).get("checkpoint", {})
        checkpoint_path = _project_path(
            config.project_root, str(record.get("display_path", ""))
        )
        if not checkpoint_path.is_file() or sha256_file(checkpoint_path) != str(
            record.get("sha256", "")
        ):
            raise E12GateError("E12 authority checkpoint identity mismatch")
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        checkpoint_config = checkpoint.get("config", {}) or {}
        initialization = checkpoint.get("initialization", {}) or {}
        if int(checkpoint_config.get("seed", -1)) != 0:
            raise E12GateError("E12 authority checkpoint seed must be zero")
        if initialization.get("requested") not in {False, None} or initialization.get(
            "status"
        ) not in {"not_requested", None}:
            raise E12GateError("E12 authority checkpoint initializer must be absent")
    authority.pop("baseline_order", None)
    authority["trained_variant_order"] = list(E12_TRAINED_VARIANT_ORDER)
    authority["fingerprint"] = _combined_hash(authority["artifact_hashes"])
    return authority


def _variant_family(variant: str) -> Literal["spva", "plain_mlp"]:
    return "plain_mlp" if variant.endswith("plain_mlp") else "spva"


def _job_payload(
    reference: Mapping[str, Any],
    *,
    variant: str,
    split_name: str,
    logical_output: Path,
    logical_model: Path,
    device: str,
) -> dict[str, Any]:
    payload = json.loads(json.dumps(reference))
    payload.setdefault("outputs", {})["reports"] = logical_output.as_posix()
    payload.setdefault("outputs", {})["models"] = logical_model.as_posix()
    payload.setdefault("training", {})["device"] = str(device)
    payload["training"]["seed"] = 0
    payload.setdefault("split", {})["validation_seed"] = 0
    payload.setdefault("initializer", {})["path"] = None
    family = _variant_family(variant)
    payload["e12_fit"] = {
        "experiment_id": E12_EXPERIMENT_ID,
        "variant_id": variant,
        "trainer_family": family,
    }
    model = payload.setdefault("model", {})
    if variant == "no_vertical_adapter_spva":
        model["residual_mode"] = "none"
        model["depth_gate_mode"] = "surface_protected"
    elif variant == "residual_without_surface_gate_spva":
        model["residual_mode"] = "bounded"
        model["depth_gate_mode"] = "all_depths"
    elif variant == "unbounded_vertical_residual_spva":
        model["residual_mode"] = "linear"
        model["depth_gate_mode"] = "surface_protected"
    elif family == "plain_mlp":
        payload["plain_mlp"] = {
            "hidden_dims": list(E12_PLAIN_HIDDEN_DIMS),
            "dropout": 0.10,
            "layer_norm": True,
            "fit_depth_scope": (
                "surface" if variant == "surface_only_plain_mlp" else "all_nonnegative"
            ),
        }
        vertical_pair = payload.setdefault("loss", {}).setdefault(
            "vertical_pair", {}
        )
        vertical_pair["enabled"] = False
        vertical_pair["weight"] = 0.0
    else:
        raise E12GateError(f"Unsupported E12 variant: {variant}")
    if str(payload.get("split", {}).get("column")) != split_name:
        raise E12GateError("E12 source config split identity mismatch")
    return payload


def _render_jobs(
    config: E12ExperimentConfig,
    authority: Mapping[str, object],
    *,
    config_root: Path | None,
    device: str,
) -> tuple[list[E12Job], dict[str, bytes]]:
    source_paths = authority.get("v2_split_config_paths", {})
    if not isinstance(source_paths, Mapping):
        raise E12GateError("E12 source config authority is missing")
    jobs: list[E12Job] = []
    rendered: dict[str, bytes] = {}
    for split_name in E12_FORMAL_SPLIT_ORDER:
        source = yaml.safe_load(
            _project_path(config.project_root, str(source_paths[split_name])).read_text(
                encoding="utf-8"
            )
        )
        for variant in E12_TRAINED_VARIANT_ORDER:
            relative_config = Path("training/generated_configs") / split_name / f"{variant}.yaml"
            logical_output = config.output_root / "training/runs" / split_name / variant
            logical_model = config.model_root / split_name / variant
            payload = _job_payload(
                source,
                variant=variant,
                split_name=split_name,
                logical_output=logical_output,
                logical_model=logical_model,
                device=device,
            )
            raw = yaml.safe_dump(
                payload, sort_keys=False, allow_unicode=False
            ).encode("utf-8")
            digest = hashlib.sha256(raw).hexdigest()
            if config_root is not None:
                destination = config_root / split_name / f"{variant}.yaml"
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(raw)
            rendered[relative_config.as_posix()] = raw
            jobs.append(
                E12Job(
                    variant_id=variant,
                    trainer_family=_variant_family(variant),
                    formal_split=split_name,
                    seed=0,
                    relative_config=relative_config,
                    config_hash=digest,
                    logical_output_dir=logical_output,
                    logical_model_dir=logical_model,
                )
            )
    if len(jobs) != 30 or len(
        {(job.formal_split, job.variant_id) for job in jobs}
    ) != 30:
        raise E12GateError("E12 job matrix must contain exactly 30 unique jobs")
    return jobs, rendered


def build_e12_jobs(
    config: E12ExperimentConfig, authority: Mapping[str, object], *, device: str = "auto"
) -> list[E12Job]:
    return _render_jobs(config, authority, config_root=None, device=device)[0]


def _initial_registry(
    jobs: list[E12Job], authority: Mapping[str, object], root: Path
) -> pd.DataFrame:
    commit = _git_value(root, ["rev-parse", "HEAD"], "unavailable")
    data_hash = str(authority.get("data_hash", ""))
    return pd.DataFrame(
        [
            {
                "experiment_id": E12_EXPERIMENT_ID,
                "variant": job.variant_id,
                "trainer_family": job.trainer_family,
                "split": job.formal_split,
                "seed": job.seed,
                "commit": commit,
                "dirty_status": "clean",
                "data_hash": data_hash,
                "config_hash": job.config_hash,
                "artifact_manifest_hash": "",
                "start_time_utc": "",
                "end_time_utc": "",
                "status": "planned",
            }
            for job in jobs
        ],
        columns=list(REGISTRY_COLUMNS),
    )


def _artifact_manifest(output_dir: Path) -> Path:
    return output_dir / "artifact_manifest.json"


def _validate_fit_artifacts(output_dir: Path, model_dir: Path) -> str:
    if not output_dir.is_dir() or not model_dir.is_dir():
        raise E12GateError("E12 successful job artifact roots are missing")
    if {path.name for path in output_dir.iterdir()} != E12_FIT_REPORT_FILES:
        raise E12GateError("E12 fit report artifact membership mismatch")
    if {path.name for path in model_dir.iterdir()} != E12_FIT_MODEL_FILES:
        raise E12GateError("E12 fit model artifact membership mismatch")
    manifest_path = _artifact_manifest(output_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("artifacts", {})
    if not isinstance(records, Mapping) or len(records) != 6:
        raise E12GateError("E12 fit artifact manifest membership mismatch")
    roots = {"output_dir": output_dir, "model_dir": model_dir}
    for record in records.values():
        if not isinstance(record, Mapping):
            raise E12GateError("E12 fit artifact record is invalid")
        root_name = str(record.get("root"))
        if root_name not in roots:
            raise E12GateError("E12 fit artifact root identity mismatch")
        path = roots[root_name] / str(record.get("relative_path"))
        if not path.is_file() or sha256_file(path) != str(record.get("sha256")):
            raise E12GateError("E12 fit artifact hash mismatch")
    return sha256_file(manifest_path)


def _default_trainer(
    config_path: Path, output_dir: Path, model_dir: Path
) -> E12FitTrainingResult:
    parsed = parse_e12_fit_config(config_path)
    runtime = replace(parsed, output_dir=output_dir, model_dir=model_dir)
    if runtime.trainer_family == "spva":
        return train_spva_ag_fit_only(runtime)
    return train_plain_mlp_fit_only(runtime)


def _status_for_error(error: BaseException) -> str:
    return (
        "infrastructure_failed"
        if isinstance(error, E12InfrastructureError)
        else "review_required"
    )


def _sanitize_message(root: Path, error: BaseException) -> str:
    message = str(error).replace(str(root), "<project_root>")
    return message[:2000]


def _write_detached_blocker(
    config: E12ExperimentConfig, *, status: str, error: BaseException
) -> Path:
    parent = config.project_root / config.output_root.parent / "blockers"
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / f"{E12_RUN_VERSION}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    return _write_json_atomic(
        path,
        {
            "experiment_id": E12_EXPERIMENT_ID,
            "status": status,
            "error_type": type(error).__name__,
            "message": _sanitize_message(config.project_root, error),
            "created_at_utc": _utc_now(),
        },
    )


def _manifest_payload(
    config: E12ExperimentConfig,
    *,
    status: str,
    authority: Mapping[str, object],
    registry: pd.DataFrame,
    jobs: list[E12Job],
    command: str,
) -> dict[str, object]:
    return {
        "experiment_id": E12_EXPERIMENT_ID,
        "status": status,
        "command": command,
        "source_config": {
            "path": config.source_config_path.as_posix(),
            "sha256": config.source_config_sha256,
        },
        "input_snapshot_before": dict(authority),
        "formal_split_order": list(E12_FORMAL_SPLIT_ORDER),
        "trained_variant_order": list(E12_TRAINED_VARIANT_ORDER),
        "job_count": len(jobs),
        "registry_status_counts": {
            str(key): int(value)
            for key, value in registry["status"].value_counts().to_dict().items()
        },
        "generated_config_hashes": {
            job.relative_config.as_posix(): job.config_hash for job in jobs
        },
        "prediction_cache": "forbidden",
        "formal_test_metrics_written": False,
        "created_at_utc": _utc_now(),
    }


def _run_jobs(
    *,
    config: E12ExperimentConfig,
    authority: Mapping[str, object],
    jobs: list[E12Job],
    config_root: Path,
    runtime_output_root: Path,
    runtime_model_root: Path,
    registry: pd.DataFrame,
    trainer: Trainer,
    registry_path: Path,
) -> tuple[pd.DataFrame, str]:
    status = "training_complete_evaluation_pending"
    for job in jobs:
        mask = (registry["variant"] == job.variant_id) & (
            registry["split"] == job.formal_split
        )
        if registry.loc[mask, "status"].iloc[0] == "success":
            continue
        config_path = config_root / job.formal_split / f"{job.variant_id}.yaml"
        output_dir = (
            runtime_output_root / "training/runs" / job.formal_split / job.variant_id
        )
        model_dir = runtime_model_root / job.formal_split / job.variant_id
        registry.loc[mask, ["status", "start_time_utc"]] = ["running", _utc_now()]
        _write_registry(registry_path, registry)
        try:
            trainer(config_path, output_dir, model_dir)
            artifact_hash = _validate_fit_artifacts(output_dir, model_dir)
        except Exception as exc:
            status = _status_for_error(exc)
            registry.loc[
                mask,
                ["status", "end_time_utc", "artifact_manifest_hash"],
            ] = [status, _utc_now(), ""]
            _write_registry(registry_path, registry)
            _write_detached_blocker(config, status=status, error=exc)
            return registry, status
        registry.loc[
            mask,
            ["status", "end_time_utc", "artifact_manifest_hash"],
        ] = ["success", _utc_now(), artifact_hash]
        _write_registry(registry_path, registry)
    return registry, status


def validate_completed_e12_training_package(
    output_root: Path, model_root: Path, jobs: list[E12Job]
) -> pd.DataFrame:
    registry_path = output_root / "training/e12_run_registry.csv"
    if not registry_path.is_file():
        raise E12GateError("E12 training registry is missing")
    registry = pd.read_csv(registry_path, dtype=str).fillna("")
    if list(registry.columns) != list(REGISTRY_COLUMNS) or len(registry) != 30:
        raise E12GateError("E12 training registry must contain exactly 30 rows")
    expected = [(job.formal_split, job.variant_id) for job in jobs]
    actual = list(zip(registry["split"], registry["variant"], strict=True))
    if actual != expected or set(registry["status"]) != {"success"}:
        raise E12GateError("E12 training registry identity or status mismatch")
    for job in jobs:
        output_dir = output_root / "training/runs" / job.formal_split / job.variant_id
        model_dir = model_root / job.formal_split / job.variant_id
        artifact_hash = _validate_fit_artifacts(output_dir, model_dir)
        row = registry[
            (registry["split"] == job.formal_split)
            & (registry["variant"] == job.variant_id)
        ].iloc[0]
        if row["config_hash"] != job.config_hash or row[
            "artifact_manifest_hash"
        ] != artifact_hash:
            raise E12GateError("E12 registry artifact identity mismatch")
    return registry


def execute_e12_training(
    config: E12ExperimentConfig,
    *,
    authority: Mapping[str, object],
    device: str = "auto",
    trainer: Trainer | None = None,
    retry: bool = False,
    authority_validator: AuthorityValidator = validate_e12_prerequisites,
) -> E12RunResult:
    root = config.project_root
    final_output = root / config.output_root
    final_model = root / config.model_root
    if retry:
        return _retry_e12_training(
            config,
            authority=authority,
            device=device,
            trainer=trainer or _default_trainer,
            authority_validator=authority_validator,
        )
    prepare_registered_run_root(
        root,
        final_output,
        kind="outputs",
        experiment_id=E12_EXPERIMENT_ID,
        version=E12_RUN_VERSION,
        allow_existing=False,
    )
    prepare_registered_run_root(
        root,
        final_model,
        kind="models",
        experiment_id=E12_EXPERIMENT_ID,
        version=E12_RUN_VERSION,
        allow_existing=False,
    )
    cleanup_registered_staging_siblings(
        root,
        kind="outputs",
        experiment_id=E12_EXPERIMENT_ID,
        version=E12_RUN_VERSION,
    )
    cleanup_registered_staging_siblings(
        root,
        kind="models",
        experiment_id=E12_EXPERIMENT_ID,
        version=E12_RUN_VERSION,
    )
    staged_output = prepare_registered_staging_directory(
        root,
        final_output,
        kind="outputs",
        experiment_id=E12_EXPERIMENT_ID,
        version=E12_RUN_VERSION,
    )
    staged_model = prepare_registered_staging_directory(
        root,
        final_model,
        kind="models",
        experiment_id=E12_EXPERIMENT_ID,
        version=E12_RUN_VERSION,
    )
    config_root = staged_output / "training/generated_configs"
    jobs, _ = _render_jobs(
        config, authority, config_root=config_root, device=device
    )
    registry = _initial_registry(jobs, authority, root)
    registry_path = staged_output / "training/e12_run_registry.csv"
    _write_registry(registry_path, registry)
    _write_json_atomic(
        staged_output / "training/e12_environment.json",
        collect_environment_record(root),
    )
    _write_json_atomic(
        staged_output / "training/e12_input_snapshot_before.json", dict(authority)
    )
    registry, status = _run_jobs(
        config=config,
        authority=authority,
        jobs=jobs,
        config_root=config_root,
        runtime_output_root=staged_output,
        runtime_model_root=staged_model,
        registry=registry,
        trainer=trainer or _default_trainer,
        registry_path=registry_path,
    )
    after = dict(authority_validator(config))
    _write_json_atomic(
        staged_output / "training/e12_input_snapshot_after.json", after
    )
    if str(after.get("fingerprint")) != str(authority.get("fingerprint")):
        status = "review_required"
    manifest = _manifest_payload(
        config,
        status=status,
        authority=authority,
        registry=registry,
        jobs=jobs,
        command="run_e12_surface_protection_depth --execute-training",
    )
    manifest["input_snapshot_after"] = after
    _write_json_atomic(staged_output / "e12_run_manifest.json", manifest)
    if status == "training_complete_evaluation_pending":
        validate_completed_e12_training_package(staged_output, staged_model, jobs)
    safe_promote_registered_roots(
        root,
        staged_output=staged_output,
        final_output=final_output,
        staged_model=staged_model,
        final_model=final_model,
        experiment_id=E12_EXPERIMENT_ID,
        version=E12_RUN_VERSION,
    )
    return E12RunResult(
        status=status,
        n_jobs=len(jobs),
        jobs=tuple(jobs),
        output_root=final_output,
        model_root=final_model,
        registry_path=final_output / "training/e12_run_registry.csv",
        manifest_path=final_output / "e12_run_manifest.json",
    )


def _retry_e12_training(
    config: E12ExperimentConfig,
    *,
    authority: Mapping[str, object],
    device: str,
    trainer: Trainer,
    authority_validator: AuthorityValidator,
) -> E12RunResult:
    root = config.project_root
    output_root = root / config.output_root
    model_root = root / config.model_root
    prepare_registered_run_root(
        root,
        output_root,
        kind="outputs",
        experiment_id=E12_EXPERIMENT_ID,
        version=E12_RUN_VERSION,
        allow_existing=True,
    )
    prepare_registered_run_root(
        root,
        model_root,
        kind="models",
        experiment_id=E12_EXPERIMENT_ID,
        version=E12_RUN_VERSION,
        allow_existing=True,
    )
    manifest_path = output_root / "e12_run_manifest.json"
    if not manifest_path.is_file():
        raise E12GateError("E12 retry requires an existing run manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "infrastructure_failed":
        raise E12GateError("E12 retry requires infrastructure_failed status")
    if str(manifest.get("input_snapshot_before", {}).get("fingerprint")) != str(
        authority.get("fingerprint")
    ):
        raise E12GateError("E12 retry immutable input fingerprint mismatch")

    jobs = build_e12_jobs(config, authority, device=device)
    registry_path = output_root / "training/e12_run_registry.csv"
    registry = pd.read_csv(registry_path, dtype=str).fillna("")
    if len(registry) != 30 or list(registry.columns) != list(REGISTRY_COLUMNS):
        raise E12GateError("E12 retry registry identity mismatch")
    for job in jobs:
        config_path = output_root / job.relative_config
        if not config_path.is_file() or sha256_file(config_path) != job.config_hash:
            raise E12GateError("E12 retry generated config hash mismatch")
        row = registry[
            (registry["split"] == job.formal_split)
            & (registry["variant"] == job.variant_id)
        ]
        if len(row) != 1:
            raise E12GateError("E12 retry registry job identity mismatch")
        if row.iloc[0]["status"] == "success":
            artifact_hash = _validate_fit_artifacts(
                output_root
                / "training/runs"
                / job.formal_split
                / job.variant_id,
                model_root / job.formal_split / job.variant_id,
            )
            if artifact_hash != row.iloc[0]["artifact_manifest_hash"]:
                raise E12GateError("E12 retry completed artifact hash mismatch")

    for job in jobs:
        mask = (registry["split"] == job.formal_split) & (
            registry["variant"] == job.variant_id
        )
        if registry.loc[mask, "status"].iloc[0] == "success":
            continue
        final_report = (
            output_root / "training/runs" / job.formal_split / job.variant_id
        )
        final_model = model_root / job.formal_split / job.variant_id
        if final_report.exists() or final_model.exists():
            raise E12GateError("E12 retry unfinished job artifact path must be absent")
        final_report.parent.mkdir(parents=True, exist_ok=True)
        final_model.parent.mkdir(parents=True, exist_ok=True)
        staged_report = Path(
            tempfile.mkdtemp(prefix=f".{job.variant_id}-", dir=final_report.parent)
        )
        staged_model = Path(
            tempfile.mkdtemp(prefix=f".{job.variant_id}-", dir=final_model.parent)
        )
        shutil.rmtree(staged_report)
        shutil.rmtree(staged_model)
        registry.loc[mask, ["status", "start_time_utc"]] = ["running", _utc_now()]
        _write_registry(registry_path, registry)
        try:
            trainer(
                output_root / job.relative_config,
                staged_report,
                staged_model,
            )
            artifact_hash = _validate_fit_artifacts(staged_report, staged_model)
            os.replace(staged_model, final_model)
            try:
                os.replace(staged_report, final_report)
            except Exception:
                shutil.rmtree(final_model, ignore_errors=True)
                raise
        except Exception as exc:
            shutil.rmtree(staged_report, ignore_errors=True)
            shutil.rmtree(staged_model, ignore_errors=True)
            status = _status_for_error(exc)
            registry.loc[mask, ["status", "end_time_utc"]] = [
                status,
                _utc_now(),
            ]
            _write_registry(registry_path, registry)
            _write_detached_blocker(config, status=status, error=exc)
            manifest["status"] = status
            _write_json_atomic(manifest_path, manifest)
            return E12RunResult(
                status=status,
                n_jobs=len(jobs),
                jobs=tuple(jobs),
                output_root=output_root,
                model_root=model_root,
                registry_path=registry_path,
                manifest_path=manifest_path,
            )
        registry.loc[
            mask,
            ["status", "end_time_utc", "artifact_manifest_hash"],
        ] = ["success", _utc_now(), artifact_hash]
        _write_registry(registry_path, registry)

    after = dict(authority_validator(config))
    if str(after.get("fingerprint")) != str(authority.get("fingerprint")):
        raise E12GateError("E12 retry immutable input changed after training")
    validate_completed_e12_training_package(output_root, model_root, jobs)
    manifest.update(
        {
            "status": "training_complete_evaluation_pending",
            "input_snapshot_after": after,
            "registry_status_counts": {"success": 30},
            "retry_completed_at_utc": _utc_now(),
        }
    )
    _write_json_atomic(manifest_path, manifest)
    return E12RunResult(
        status="training_complete_evaluation_pending",
        n_jobs=len(jobs),
        jobs=tuple(jobs),
        output_root=output_root,
        model_root=model_root,
        registry_path=registry_path,
        manifest_path=manifest_path,
    )


def run_e12(
    config: E12ExperimentConfig,
    *,
    action: Literal["check_only", "print_only", "execute_training"],
    device: str = "auto",
    trainer: Trainer | None = None,
    authority_validator: AuthorityValidator = validate_e12_prerequisites,
    require_clean: bool = True,
    retry: bool = False,
) -> E12RunResult:
    if require_clean:
        _require_clean_worktree(config.project_root)
    authority = authority_validator(config)
    jobs = build_e12_jobs(config, authority, device=device)
    final_output = config.project_root / config.output_root
    final_model = config.project_root / config.model_root
    if action in {"check_only", "print_only"}:
        return E12RunResult(
            status="pass" if action == "check_only" else "planned",
            n_jobs=len(jobs),
            jobs=tuple(jobs),
            output_root=final_output,
            model_root=final_model,
            registry_path=final_output / "training/e12_run_registry.csv",
            manifest_path=final_output / "e12_run_manifest.json",
        )
    if action != "execute_training":
        raise E12GateError(f"Unknown E12 action: {action}")
    return execute_e12_training(
        config,
        authority=authority,
        device=device,
        trainer=trainer,
        retry=retry,
        authority_validator=authority_validator,
    )


__all__ = [
    "E12ExperimentConfig",
    "E12GateError",
    "E12InfrastructureError",
    "E12Job",
    "E12RunResult",
    "build_e12_jobs",
    "execute_e12_training",
    "load_e12_config",
    "run_e12",
    "validate_completed_e12_training_package",
    "validate_e12_prerequisites",
]
