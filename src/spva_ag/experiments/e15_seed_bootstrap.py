"""Frozen E15 seed-matrix orchestration and grouped-bootstrap primitives.

This module deliberately contains no formal evaluator.  Fit execution remains
human-budget gated; the public helpers support preregistration checks, immutable
job rendering, transactional ledgers, and aggregate-only grouped bootstrap.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from spva_ag.models.spva_ag_v1 import SPVA_AG_V1_PREDICTION_LOG_CLIP
from spva_ag.training.config import config_from_yaml
from spva_ag.training.e12_fit import E12FitTrainingConfig


EXPERIMENT_ID = "E15_seed_group_uncertainty"
VERSION = "v2"
TRAINING_SEEDS = (0, 7, 19, 41, 73)
MODEL_ORDER = ("full_spva_v1", "plain_all_feature_mlp")
FORMAL_SPLIT_ORDER = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 151_500
MIN_GROUPS = 8
OUTPUT_ROOT = Path(
    "outputs/supplementary_experiments/E15_seed_group_uncertainty/v2"
)
MODEL_ROOT = Path(
    "models/supplementary_experiments/E15_seed_group_uncertainty/v2"
)
SELECTION_FIELD_FRAGMENTS = ("select_seed", "selected_seed", "best_seed", "seed_score")
E15_PLAIN_HIDDEN_DIMS = (512, 512, 384)
E15_PLAIN_PARAMETER_COUNT = 575_074


class E15GateError(ValueError):
    """Raised when a frozen E15 contract or artifact gate is violated."""


class E15InfrastructureError(RuntimeError):
    """A retryable infrastructure failure, never a scientific failure."""


@dataclass(frozen=True)
class E15FitTrainingConfig(E12FitTrainingConfig):
    """Fit-only E15 config with the preregistered formal-baseline MLP widths."""

    plain_hidden_dims: tuple[int, ...] = E15_PLAIN_HIDDEN_DIMS

    def __post_init__(self) -> None:
        if self.trainer_family not in {"spva", "plain_mlp"}:
            raise ValueError("E15 trainer family must be 'spva' or 'plain_mlp'")
        if self.plain_depth_scope not in {"surface", "all_nonnegative"}:
            raise ValueError("E15 plain depth scope must be surface or all_nonnegative")
        if self.experiment_id != "E12_surface_protection_depth":
            raise ValueError("E15 fit configs must retain the fit-only E12 boundary tag")
        if self.source_config_sha256 is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.source_config_sha256
        ):
            raise ValueError("E15 source config SHA-256 must be a lowercase digest")
        if self.trainer_family == "plain_mlp":
            if tuple(self.plain_hidden_dims) != E15_PLAIN_HIDDEN_DIMS:
                raise ValueError(
                    f"E15 plain hidden widths must be {E15_PLAIN_HIDDEN_DIMS}"
                )
            if float(self.vertical_pair_weight) != 0.0:
                raise ValueError("E15 plain vertical-pair weight must be zero")


@dataclass(frozen=True)
class E15Config:
    project_root: Path
    source_path: Path
    source_sha256: str
    e14_manifest: Path
    e14_decision_report: Path
    output_root: Path = OUTPUT_ROOT
    model_root: Path = MODEL_ROOT
    compute_budget_approved: bool = False


@dataclass(frozen=True)
class E15Job:
    split: str
    model: str
    seed: int
    config_path: Path
    output_dir: Path
    model_dir: Path
    scientific_config_sha256: str
    rendered_config_sha256: str
    status: str = "planned"

    @property
    def identity(self) -> tuple[str, str, int]:
        return self.split, self.model, self.seed

    def as_print_record(self) -> dict[str, object]:
        return {
            "split": self.split,
            "model": self.model,
            "seed": self.seed,
            "config": self.config_path.as_posix(),
            "output_dir": self.output_dir.as_posix(),
            "model_dir": self.model_dir.as_posix(),
            "scientific_config_sha256": self.scientific_config_sha256,
            "rendered_config_sha256": self.rendered_config_sha256,
        }


@dataclass(frozen=True)
class BootstrapSummary:
    status: str
    estimate: float | None
    median: float | None
    ci_low: float | None
    ci_high: float | None
    favorable_probability: float | None
    available_replicates: int
    effective_group_count: int

    def as_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _relative(root: Path, path: Path) -> Path:
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise E15GateError("E15 paths must remain inside the project root") from exc


def _has_absolute_path(value: object) -> bool:
    if isinstance(value, str):
        return Path(value).is_absolute()
    if isinstance(value, Mapping):
        return any(_has_absolute_path(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_has_absolute_path(item) for item in value)
    return False


def _find_selection_field(value: object, prefix: str = "") -> str | None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = str(key).lower()
            path = f"{prefix}.{name}" if prefix else name
            if any(fragment in name for fragment in SELECTION_FIELD_FRAGMENTS):
                return path
            found = _find_selection_field(item, path)
            if found:
                return found
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            found = _find_selection_field(item, f"{prefix}[{index}]")
            if found:
                return found
    return None


def load_e15_config(path: str | Path, *, project_root: str | Path) -> E15Config:
    root = Path(project_root).resolve()
    source = Path(path)
    source = source if source.is_absolute() else root / source
    if not source.is_file():
        raise E15GateError("E15 preregistration config is missing")
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if _has_absolute_path(payload):
        raise E15GateError("E15 config must not contain private absolute paths")
    selected = _find_selection_field(payload)
    if selected:
        raise E15GateError(f"Seed-selection field is forbidden: {selected}")
    execution = payload.get("execution", {}) or {}
    bootstrap = payload.get("bootstrap", {}) or {}
    outputs = payload.get("outputs", {}) or {}
    reference = payload.get("reference", {}) or {}
    expected = {
        "experiment": EXPERIMENT_ID,
        "version": VERSION,
        "seeds": TRAINING_SEEDS,
        "models": MODEL_ORDER,
        "splits": FORMAL_SPLIT_ORDER,
        "reps": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "min_groups": MIN_GROUPS,
        "output_root": OUTPUT_ROOT,
        "model_root": MODEL_ROOT,
    }
    actual = {
        "experiment": payload.get("experiment_id"),
        "version": payload.get("version"),
        "seeds": tuple(execution.get("training_seeds", ())),
        "models": tuple(execution.get("model_order", ())),
        "splits": tuple(execution.get("formal_split_order", ())),
        "reps": bootstrap.get("replicates"),
        "bootstrap_seed": bootstrap.get("seed"),
        "min_groups": bootstrap.get("minimum_groups"),
        "output_root": Path(str(outputs.get("reports", ""))),
        "model_root": Path(str(outputs.get("models", ""))),
    }
    if actual != expected:
        raise E15GateError("E15 config does not match the frozen matrix contract")
    required_flags = {
        "formal_test_fit_access": "forbidden",
        "formal_test_tuning_allowed": False,
        "seed_selection": "forbidden",
        "prediction_cache": "forbidden",
        "retry_policy": "documented_infrastructure_failure_byte_identical_only",
    }
    for key, expected_value in required_flags.items():
        if execution.get(key) != expected_value:
            raise E15GateError(f"E15 execution policy mismatch: {key}")
    approval = payload.get("compute_budget", {}) or {}
    if approval.get("approval_required") is not True:
        raise E15GateError("E15 compute-budget approval must remain an explicit gate")
    return E15Config(
        project_root=root,
        source_path=_relative(root, source),
        source_sha256=sha256_file(source),
        e14_manifest=Path(str(reference.get("e14_manifest", ""))),
        e14_decision_report=Path(str(reference.get("e14_decision_report", ""))),
        output_root=Path(str(outputs["reports"])),
        model_root=Path(str(outputs["models"])),
        compute_budget_approved=bool(approval.get("approved", False)),
    )


def validate_e14_authority(config: E15Config) -> dict[str, object]:
    manifest_path = config.project_root / config.e14_manifest
    decision_path = config.project_root / config.e14_decision_report
    if not manifest_path.is_file() or not decision_path.is_file():
        raise E15GateError("Completed E14-v2 authority is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("experiment_id") != "E14_metric_aggregation_sensitivity":
        raise E15GateError("E14 authority experiment identity mismatch")
    if manifest.get("version") != "v2" or manifest.get("status") != "evaluation_complete":
        raise E15GateError("E15 requires completed E14-v2")
    if tuple(manifest.get("formal_split_order", ())) != FORMAL_SPLIT_ORDER:
        raise E15GateError("E14 formal split order mismatch")
    outputs = manifest.get("outputs", {})
    record = outputs.get("e14_decision_report.md", {}) if isinstance(outputs, Mapping) else {}
    if record.get("sha256") != sha256_file(decision_path):
        raise E15GateError("E14 decision report hash mismatch")
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "decision_report_sha256": sha256_file(decision_path),
        "authority_fingerprint": manifest.get("authority_fingerprint"),
    }


def assert_fit_target_request_allowed(
    requested_sample_ids: Sequence[str], formal_test_sample_ids: Sequence[str]
) -> None:
    """Fail before a target-store query if any formal-test ID is requested."""

    overlap = set(map(str, requested_sample_ids)) & set(map(str, formal_test_sample_ids))
    if overlap:
        raise PermissionError("E15 fit target access denied for formal-test samples")


def _canonical_scientific_payload(payload: Mapping[str, Any]) -> bytes:
    clone = json.loads(json.dumps(payload))
    clone.get("training", {}).pop("seed", None)
    clone.pop("outputs", None)
    clone.pop("e15_job", None)
    return json.dumps(clone, sort_keys=True, separators=(",", ":")).encode("utf-8")


def render_e15_jobs(
    config: E15Config,
    split_reference_payloads: Mapping[str, Mapping[str, Any]],
    *,
    device: str = "cuda",
) -> tuple[list[E15Job], dict[Path, bytes]]:
    """Render the exact split-major/model/seed matrix without writing files."""

    if set(split_reference_payloads) != set(FORMAL_SPLIT_ORDER):
        raise E15GateError("Exactly six split reference payloads are required")
    jobs: list[E15Job] = []
    rendered: dict[Path, bytes] = {}
    scientific_hashes: dict[tuple[str, str], str] = {}
    for split_name in FORMAL_SPLIT_ORDER:
        reference = split_reference_payloads[split_name]
        for model_name in MODEL_ORDER:
            for seed in TRAINING_SEEDS:
                payload = json.loads(json.dumps(reference))
                payload.setdefault("training", {})["seed"] = seed
                payload["training"]["device"] = str(device)
                payload.setdefault("split", {})["validation_seed"] = 0
                payload.setdefault("initializer", {})["path"] = None
                if model_name == "plain_all_feature_mlp":
                    payload["e12_fit"] = {
                        "experiment_id": "E12_surface_protection_depth",
                        "variant_id": model_name,
                        "trainer_family": "plain_mlp",
                    }
                    payload["plain_mlp"] = {
                        "hidden_dims": [512, 512, 384],
                        "dropout": 0.10,
                        "layer_norm": True,
                        "fit_depth_scope": "all_nonnegative",
                    }
                    payload.setdefault("loss", {}).setdefault("vertical_pair", {}).update(
                        {"enabled": False, "weight": 0.0}
                    )
                else:
                    payload["e12_fit"] = {
                        "experiment_id": "E12_surface_protection_depth",
                        "variant_id": model_name,
                        "trainer_family": "spva",
                    }
                relative_config = (
                    Path("training/generated_configs") / split_name / model_name / f"seed_{seed}.yaml"
                )
                output_dir = config.output_root / "training/runs" / split_name / model_name / f"seed_{seed}"
                model_dir = config.model_root / split_name / model_name / f"seed_{seed}"
                payload["outputs"] = {
                    "reports": output_dir.as_posix(),
                    "models": model_dir.as_posix(),
                }
                payload["e15_job"] = {
                    "split": split_name,
                    "model": model_name,
                    "seed": seed,
                    "formal_test_fit_access": "forbidden",
                }
                scientific_hash = sha256_bytes(_canonical_scientific_payload(payload))
                key = (split_name, model_name)
                if key in scientific_hashes and scientific_hashes[key] != scientific_hash:
                    raise E15GateError("Scientific config changed across training seeds")
                scientific_hashes[key] = scientific_hash
                raw = yaml.safe_dump(payload, sort_keys=False, allow_unicode=False).encode("utf-8")
                rendered[relative_config] = raw
                jobs.append(
                    E15Job(
                        split=split_name,
                        model=model_name,
                        seed=seed,
                        config_path=relative_config,
                        output_dir=output_dir,
                        model_dir=model_dir,
                        scientific_config_sha256=scientific_hash,
                        rendered_config_sha256=sha256_bytes(raw),
                    )
                )
    identities = [job.identity for job in jobs]
    if len(jobs) != 60 or len(set(identities)) != 60:
        raise E15GateError("E15 matrix must contain exactly 60 unique jobs")
    return jobs, rendered


def validate_job_artifacts(
    jobs: Sequence[E15Job], artifact_records: Mapping[tuple[str, str, int], Mapping[str, str]]
) -> None:
    """Require exactly one hash-valid successful record for every frozen job."""

    expected = {job.identity: job for job in jobs}
    if set(artifact_records) != set(expected):
        raise E15GateError("E15 artifact membership is incomplete, stale, or contains extras")
    for identity, record in artifact_records.items():
        job = expected[identity]
        if not isinstance(record, Mapping):
            raise E15GateError("E15 artifact record is missing or invalid")
        if record.get("status") != "success":
            raise E15GateError("All 60 E15 jobs must succeed before promotion")
        if record.get("config_sha256") != job.rendered_config_sha256:
            raise E15GateError("E15 artifact config hash mismatch")
        if not record.get("artifact_manifest_sha256"):
            raise E15GateError("E15 artifact manifest hash is missing")


def retryable_jobs(
    jobs: Sequence[E15Job],
    recorded_config_bytes: Mapping[Path, bytes],
    current_config_bytes: Mapping[Path, bytes],
    statuses: Mapping[tuple[str, str, int], str],
) -> list[E15Job]:
    """Return only documented infrastructure failures under byte identity."""

    if set(recorded_config_bytes) != set(current_config_bytes):
        raise E15GateError("Retry config membership changed")
    if any(recorded_config_bytes[path] != current_config_bytes[path] for path in recorded_config_bytes):
        raise E15GateError("Infrastructure retry cannot change scientific config bytes")
    if set(statuses) != {job.identity for job in jobs}:
        raise E15GateError("Retry registry identity mismatch")
    forbidden = set(statuses.values()) - {"success", "infrastructure_failed"}
    if forbidden:
        raise E15GateError("Only documented infrastructure failures are retryable")
    return [job for job in jobs if statuses[job.identity] == "infrastructure_failed"]


def prepare_transaction(
    config: E15Config,
    jobs: Sequence[E15Job],
    rendered: Mapping[Path, bytes],
    destination: Path,
) -> Path:
    """Atomically prepare a local run ledger; this never launches training."""

    if not config.compute_budget_approved:
        raise E15GateError("Human compute-budget approval is required before preparation")
    if destination.exists():
        raise E15GateError("E15 transaction destination must be fresh")
    staging = destination.with_name(destination.name + ".staging")
    if staging.exists():
        raise E15GateError("Stale E15 staging transaction exists")
    staging.mkdir(parents=True)
    try:
        for relative, raw in rendered.items():
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        manifest = {
            "experiment_id": EXPERIMENT_ID,
            "version": VERSION,
            "status": "prepared_training_pending",
            "job_count": len(jobs),
            "jobs": [job.as_print_record() for job in jobs],
            "formal_test_fit_access": "forbidden",
            "seed_selection": "forbidden",
        }
        (staging / "e15_run_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(staging, destination)
    except Exception:
        # Leave staging as explicit transaction evidence; never partially promote.
        raise
    return destination / "e15_run_manifest.json"


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _fit_artifact_record(job: E15Job, project_root: Path) -> dict[str, str] | None:
    import torch
    output_dir = project_root / job.output_dir
    model_dir = project_root / job.model_dir
    manifest_path = output_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = payload.get("artifacts", {})
        if not isinstance(records, Mapping) or len(records) != 6:
            return None
        roots = {"output_dir": output_dir, "model_dir": model_dir}
        for record in records.values():
            root_name = str(record.get("root", ""))
            path = roots[root_name] / str(record.get("relative_path", ""))
            if not path.is_file() or sha256_file(path) != str(record.get("sha256", "")):
                return None
        checkpoint = torch.load(model_dir / "model_state.pt", map_location="cpu", weights_only=False)
        if int(checkpoint.get("seed", -1)) != job.seed:
            return None
        if str(checkpoint.get("config", {}).get("source_config_sha256", "")) != job.rendered_config_sha256:
            return None
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return None
    return {
        "status": "success",
        "config_sha256": job.rendered_config_sha256,
        "artifact_manifest_sha256": sha256_file(manifest_path),
    }


def parse_e15_fit_config(source: str | Path) -> E15FitTrainingConfig:
    """Parse an immutable rendered E15 job without loosening the E12 parser."""

    path = Path(source)
    raw = path.read_bytes()
    payload = yaml.safe_load(raw.decode("utf-8")) or {}
    base = config_from_yaml(payload)
    fit = payload.get("e12_fit", {}) or {}
    plain = payload.get("plain_mlp", {}) or {}
    return E15FitTrainingConfig(
        **asdict(base),
        trainer_family=str(fit.get("trainer_family", "spva")),
        variant_id=str(fit.get("variant_id", "fit_only")),
        plain_depth_scope=str(
            fit.get("plain_depth_scope", plain.get("fit_depth_scope", "all_nonnegative"))
        ),
        plain_hidden_dims=tuple(
            int(item) for item in plain.get("hidden_dims", E15_PLAIN_HIDDEN_DIMS)
        ),
        plain_dropout=float(plain.get("dropout", 0.10)),
        plain_layer_norm=bool(plain.get("layer_norm", True)),
        source_config_sha256=sha256_bytes(raw),
        experiment_id=str(fit.get("experiment_id", "")),
    )


def execute_e15_training(
    config: E15Config,
    split_reference_payloads: Mapping[str, Mapping[str, Any]],
    *,
    device: str = "cuda",
) -> tuple[list[E15Job], dict[tuple[str, str, int], dict[str, str]]]:
    """Execute or resume the approved matrix, stopping before evaluation on failure."""

    if not config.compute_budget_approved:
        raise E15GateError("Human compute-budget approval is required")
    jobs, rendered = render_e15_jobs(config, split_reference_payloads, device=device)
    output_root = config.project_root / config.output_root
    model_root = config.project_root / config.model_root
    if not output_root.exists():
        staging = output_root.with_name(output_root.name + ".staging")
        if staging.exists():
            raise E15GateError("Stale E15 preparation staging root blocks execution")
        staging.mkdir(parents=True)
        try:
            for relative, raw in rendered.items():
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(raw)
            _atomic_json(staging / "e15_run_manifest.json", {
                "experiment_id": EXPERIMENT_ID, "version": VERSION,
                "status": "prepared_training_pending", "job_count": 60,
                "source_config_sha256": config.source_sha256,
            })
            os.replace(staging, output_root)
        except Exception:
            # Preserve staging for forensic review; never expose a partial final root.
            raise
    model_root.mkdir(parents=True, exist_ok=True)
    for relative, raw in rendered.items():
        destination = output_root / relative
        if destination.exists() and destination.read_bytes() != raw:
            raise E15GateError("Resume generated config is not byte-identical")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            destination.write_bytes(raw)
    records: dict[tuple[str, str, int], dict[str, str]] = {}
    registry_path = output_root / "training/e15_training_registry.csv"
    blocker_path = output_root / "e15_blocker_manifest.json"
    from spva_ag.training.e12_fit import (
        train_plain_mlp_fit_only,
        train_spva_ag_fit_only,
    )
    for job in jobs:
        existing = _fit_artifact_record(job, config.project_root)
        if existing is not None:
            records[job.identity] = existing
            continue
        output_dir = config.project_root / job.output_dir
        job_model_dir = config.project_root / job.model_dir
        if output_dir.exists() or job_model_dir.exists():
            raise E15GateError("Non-hash-valid existing job blocks automatic resume")
        source = output_root / job.config_path
        try:
            parsed = parse_e15_fit_config(source)
            runtime = replace_dataclass_paths(parsed, output_dir, job_model_dir, device)
            if job.model == "full_spva_v1":
                train_spva_ag_fit_only(runtime)
            else:
                train_plain_mlp_fit_only(
                    runtime,
                    expected_parameter_count=E15_PLAIN_PARAMETER_COUNT,
                )
        except Exception as exc:
            retryable = isinstance(exc, (OSError, E15InfrastructureError))
            try:
                import torch
                retryable = retryable or isinstance(exc, torch.cuda.OutOfMemoryError)
            except ImportError:
                pass
            _atomic_json(blocker_path, {
                "experiment_id": EXPERIMENT_ID,
                "status": "infrastructure_failed" if retryable else "review_required",
                "job": list(job.identity),
                "config_sha256": job.rendered_config_sha256,
                "error_type": type(exc).__name__,
                "message": str(exc).replace(str(config.project_root), "<project_root>")[:2000],
                "created_at_utc": datetime.now(UTC).isoformat(),
            })
            raise
        record = _fit_artifact_record(job, config.project_root)
        if record is None:
            raise E15GateError("Completed trainer artifacts failed hash validation")
        records[job.identity] = record
        pd.DataFrame([
            {"split": item.split, "model": item.model, "seed": item.seed,
             **records.get(item.identity, {"status": "planned", "config_sha256": item.rendered_config_sha256})}
            for item in jobs
        ]).to_csv(registry_path, index=False)
    validate_job_artifacts(jobs, records)
    if blocker_path.exists():
        blocker_path.unlink()
    _atomic_json(output_root / "e15_training_manifest.json", {
        "experiment_id": EXPERIMENT_ID, "status": "training_complete_evaluation_pending",
        "job_count": 60, "successful_jobs": 60,
        "source_config_sha256": config.source_sha256,
        "completed_at_utc": datetime.now(UTC).isoformat(),
    })
    return jobs, records


def replace_dataclass_paths(parsed: object, output_dir: Path, model_dir: Path, device: str):
    """Late import friendly dataclass replacement used by the fit-only trainers."""
    from dataclasses import replace as dc_replace
    return dc_replace(parsed, output_dir=output_dir, model_dir=model_dir, device=device)


BOOTSTRAP_METRICS = (
    "rmse",
    "mae",
    "absolute_bias",
    "r2",
    "skill_vs_train_mean",
)


def _broadcast_baseline(baseline: object, shape: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(baseline, dtype=float)
    try:
        return np.broadcast_to(values, shape)
    except ValueError as exc:
        raise E15GateError("Bootstrap baseline is not broadcastable") from exc


def _group_metric_sufficient_statistics(
    observed: np.ndarray,
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    groups: np.ndarray,
    *,
    baseline_a: np.ndarray | None = None,
    baseline_b: np.ndarray | None = None,
) -> np.ndarray:
    """Return canonical per-group sufficient statistics for all E15 metrics."""

    try:
        missing_labels = np.asarray(pd.isna(groups), dtype=bool)
    except (TypeError, ValueError) as exc:
        raise E15GateError("Grouped bootstrap labels must be scalar values") from exc
    if missing_labels.any():
        raise E15GateError("Grouped bootstrap labels must be non-missing")
    codes, uniques = pd.factorize(groups, sort=False)
    if len(uniques) == 0 or np.any(codes < 0):
        raise E15GateError("Grouped bootstrap labels must be non-missing")
    residual_a = prediction_a - observed
    residual_b = prediction_b - observed
    n_groups = len(uniques)
    sort_base_a = (
        np.zeros_like(observed) if baseline_a is None else baseline_a
    )
    sort_base_b = (
        np.zeros_like(observed) if baseline_b is None else baseline_b
    )
    canonical_order = np.lexsort(
        (
            sort_base_b,
            sort_base_a,
            prediction_b,
            prediction_a,
            observed,
            codes,
        )
    )
    sorted_codes = codes[canonical_order]
    starts = np.concatenate(
        (
            np.asarray([0], dtype=np.intp),
            np.flatnonzero(np.diff(sorted_codes)) + 1,
        )
    )

    def aggregate(values: np.ndarray) -> np.ndarray:
        return np.add.reduceat(
            np.asarray(values, dtype=float)[canonical_order], starts
        ).astype(np.float64)

    counts = np.diff(np.append(starts, len(canonical_order))).astype(np.float64)
    columns = [
        counts,
        aggregate(residual_a),
        aggregate(residual_b),
        aggregate(np.abs(residual_a)),
        aggregate(np.abs(residual_b)),
        aggregate(residual_a * residual_a),
        aggregate(residual_b * residual_b),
        aggregate(observed),
        aggregate(observed * observed),
    ]
    if baseline_a is not None and baseline_b is not None:
        columns.extend(
            [
                aggregate((baseline_a - observed) ** 2),
                aggregate((baseline_b - observed) ** 2),
            ]
        )
    else:
        columns.extend(
            [
                np.full(n_groups, np.nan, dtype=float),
                np.full(n_groups, np.nan, dtype=float),
            ]
        )
    statistics = np.column_stack(columns)
    # Labels are deliberately excluded. Sorting by the sufficient statistics
    # makes a fixed RNG stream invariant to row order and label renaming;
    # tied rows are exchangeable for all registered estimands.
    order = np.lexsort(tuple(statistics[:, index] for index in range(10, -1, -1)))
    return statistics[order]


def _metric_delta_from_totals(
    totals: np.ndarray,
    *,
    metric: str,
) -> np.ndarray:
    counts = totals[..., 0]
    if metric == "rmse":
        return np.sqrt(totals[..., 5] / counts) - np.sqrt(
            totals[..., 6] / counts
        )
    if metric == "mae":
        return totals[..., 3] / counts - totals[..., 4] / counts
    if metric == "bias":
        return totals[..., 1] / counts - totals[..., 2] / counts
    if metric == "absolute_bias":
        return np.abs(totals[..., 1] / counts) - np.abs(
            totals[..., 2] / counts
        )
    if metric == "r2":
        denominator = totals[..., 8] - (totals[..., 7] ** 2 / counts)
        return np.where(
            denominator > 1.0e-12,
            (totals[..., 6] - totals[..., 5]) / denominator,
            np.nan,
        )
    if metric == "skill_vs_train_mean":
        return np.where(
            (totals[..., 9] > 1.0e-12) & (totals[..., 10] > 1.0e-12),
            totals[..., 6] / totals[..., 10]
            - totals[..., 5] / totals[..., 9],
            np.nan,
        )
    raise E15GateError(f"Unsupported bootstrap metric: {metric}")


def grouped_bootstrap_deltas(
    observed: Sequence[float],
    prediction_a: Sequence[float],
    prediction_b: Sequence[float],
    groups: Sequence[object],
    *,
    metrics: Sequence[str] = BOOTSTRAP_METRICS,
    baseline_a: object | None = None,
    baseline_b: object | None = None,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    minimum_groups: int = MIN_GROUPS,
    chunk_size: int | None = None,
) -> dict[str, BootstrapSummary]:
    """Vectorized whole-group bootstrap for all registered model deltas."""

    requested = tuple(str(metric) for metric in metrics)
    allowed = {*BOOTSTRAP_METRICS, "bias"}
    if not requested or any(metric not in allowed for metric in requested):
        raise E15GateError("Unsupported or empty grouped-bootstrap metric set")
    obs = np.asarray(observed, dtype=float)
    pred_a = np.asarray(prediction_a, dtype=float)
    pred_b = np.asarray(prediction_b, dtype=float)
    group_array = np.asarray(groups, dtype=object)
    if not (obs.ndim == pred_a.ndim == pred_b.ndim == group_array.ndim == 1):
        raise E15GateError("Grouped bootstrap inputs must be one-dimensional")
    if not (len(obs) == len(pred_a) == len(pred_b) == len(group_array)):
        raise E15GateError("Grouped bootstrap input lengths differ")
    if replicates <= 0:
        raise E15GateError("Bootstrap replicate count must be positive")
    base_a = None if baseline_a is None else _broadcast_baseline(baseline_a, obs.shape)
    base_b = None if baseline_b is None else _broadcast_baseline(baseline_b, obs.shape)
    finite = np.isfinite(obs) & np.isfinite(pred_a) & np.isfinite(pred_b)
    if base_a is not None and base_b is not None:
        finite &= np.isfinite(base_a) & np.isfinite(base_b)
    if not finite.any():
        return {
            metric: BootstrapSummary(
                "unavailable", None, None, None, None, None, 0, 0
            )
            for metric in requested
        }
    obs = obs[finite]
    pred_a = pred_a[finite]
    pred_b = pred_b[finite]
    group_array = group_array[finite]
    if base_a is not None and base_b is not None:
        base_a = base_a[finite]
        base_b = base_b[finite]
    statistics = _group_metric_sufficient_statistics(
        obs,
        pred_a,
        pred_b,
        group_array,
        baseline_a=base_a,
        baseline_b=base_b,
    )
    n_groups = len(statistics)
    if n_groups < minimum_groups:
        return {
            metric: BootstrapSummary(
                "unavailable", None, None, None, None, None, 0, n_groups
            )
            for metric in requested
        }
    point_totals = statistics.sum(axis=0, keepdims=True)
    estimates = {
        metric: float(_metric_delta_from_totals(point_totals, metric=metric)[0])
        for metric in requested
    }
    rng = np.random.default_rng(seed)
    values = {metric: np.empty(replicates, dtype=float) for metric in requested}
    resolved_chunk_size = (
        max(1, min(256, 2_000_000 // n_groups))
        if chunk_size is None
        else int(chunk_size)
    )
    if resolved_chunk_size <= 0:
        raise E15GateError("Bootstrap chunk size must be positive")
    for start in range(0, replicates, resolved_chunk_size):
        stop = min(start + resolved_chunk_size, replicates)
        sampled = rng.integers(
            0,
            n_groups,
            size=(stop - start, n_groups),
            dtype=np.intp,
        )
        sampled_totals = statistics[sampled].sum(axis=1)
        for metric in requested:
            values[metric][start:stop] = _metric_delta_from_totals(
                sampled_totals, metric=metric
            )
    favorable = {
        "rmse": "negative",
        "mae": "negative",
        "bias": "negative",
        "absolute_bias": "negative",
        "r2": "positive",
        "skill_vs_train_mean": "positive",
    }
    summaries: dict[str, BootstrapSummary] = {}
    for metric in requested:
        available = values[metric][np.isfinite(values[metric])]
        estimate = estimates[metric]
        if available.size == 0 or not np.isfinite(estimate):
            summaries[metric] = BootstrapSummary(
                "unavailable",
                estimate if np.isfinite(estimate) else None,
                None,
                None,
                None,
                None,
                0,
                n_groups,
            )
            continue
        is_favorable = (
            available < 0.0
            if favorable[metric] == "negative"
            else available > 0.0
        )
        summaries[metric] = BootstrapSummary(
            status="available",
            estimate=estimate,
            median=float(np.median(available)),
            ci_low=float(np.quantile(available, 0.025)),
            ci_high=float(np.quantile(available, 0.975)),
            favorable_probability=float(np.mean(is_favorable)),
            available_replicates=int(available.size),
            effective_group_count=n_groups,
        )
    return summaries


def grouped_bootstrap_delta(
    observed: Sequence[float],
    prediction_a: Sequence[float],
    prediction_b: Sequence[float],
    groups: Sequence[object],
    *,
    metric: str = "rmse",
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    minimum_groups: int = MIN_GROUPS,
    favorable: str = "negative",
) -> BootstrapSummary:
    if favorable not in {"negative", "positive"}:
        raise E15GateError("Favorable direction must be negative or positive")
    summary = grouped_bootstrap_deltas(
        observed,
        prediction_a,
        prediction_b,
        groups,
        metrics=(metric,),
        replicates=replicates,
        seed=seed,
        minimum_groups=minimum_groups,
    )
    result = summary[metric]
    if result.status != "available" or favorable == (
        "negative" if metric in {"rmse", "mae", "bias", "absolute_bias"} else "positive"
    ):
        return result
    assert result.favorable_probability is not None
    return BootstrapSummary(
        **{
            **result.as_dict(),
            "favorable_probability": 1.0 - result.favorable_probability,
        }
    )


def _normalization_standardizer(
    normalization: Mapping[str, object], name: str
):
    """Load either frozen singular or alternate plural normalization keys."""

    from spva_ag.training.transforms import TrainFoldStandardizer

    item = normalization.get(name)
    if not isinstance(item, Mapping):
        raise E15GateError(f"Normalization is missing {name} statistics")
    median_key = "medians" if "medians" in item else "median"
    mean_key = "means" if "means" in item else "mean"
    scale_key = "scales" if "scales" in item else "scale"
    try:
        return TrainFoldStandardizer(
            medians=np.asarray(item[median_key], dtype=float),
            means=np.asarray(item[mean_key], dtype=float),
            scales=np.asarray(item[scale_key], dtype=float),
        )
    except KeyError as exc:
        raise E15GateError(
            f"Normalization is missing {name}.{exc.args[0]}"
        ) from exc


def _predict_job_no_cache(
    job: E15Job,
    root: Path,
    view: object,
    positions: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from spva_ag.models.plain_mlp import build_plain_all_feature_mlp
    from spva_ag.models.spva_ag_v1 import build_spva_ag_v1
    from spva_ag.training.transforms import inverse_log_predictions

    model_dir = root / job.model_dir
    raw = torch.load(model_dir / "model_state.pt", map_location=device, weights_only=False)
    if int(raw.get("seed", -1)) != job.seed:
        raise E15GateError("Evaluation checkpoint seed mismatch")
    model_config = dict(raw.get("model_config", {}))
    model = (build_spva_ag_v1(model_config) if job.model == "full_spva_v1"
             else build_plain_all_feature_mlp(model_config))
    model.load_state_dict(raw["model_state_dict"])
    model.to(device).eval()
    normalization = json.loads((model_dir / "normalization.json").read_text(encoding="utf-8"))
    dynamic = _normalization_standardizer(normalization, "dynamic").transform(
        view.dynamic[positions]
    )
    static = _normalization_standardizer(normalization, "static").transform(
        view.static[positions]
    )
    batch_size = int(raw.get("config", {}).get("batch_size", 1024))
    out = np.empty((len(positions), len(view.wavelengths)), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(positions), batch_size):
            stop = min(start + batch_size, len(positions))
            components = model.forward_components(
                torch.from_numpy(dynamic[start:stop]).to(device),
                torch.from_numpy(static[start:stop]).to(device),
            )
            out[start:stop] = components["spectrum"].detach().cpu().numpy()
    clip_min = float(
        raw.get("config", {}).get(
            "prediction_log_clip_min", SPVA_AG_V1_PREDICTION_LOG_CLIP[0]
        )
    )
    clip_max = float(
        raw.get("config", {}).get(
            "prediction_log_clip_max", SPVA_AG_V1_PREDICTION_LOG_CLIP[1]
        )
    )
    out = np.minimum.accumulate(out, axis=1)
    prediction = inverse_log_predictions(np.clip(out, clip_min, clip_max))
    return prediction, np.asarray(raw["train_mean_ag"], dtype=float)


def _scaled_metric_arrays(
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    baseline: np.ndarray,
    scale: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    valid = (
        np.asarray(mask, dtype=bool)
        & np.isfinite(true)
        & np.isfinite(prediction)
    )
    if scale == "original_ag":
        return true, prediction, baseline, valid
    if scale != "natural_log_ag":
        raise E15GateError(f"Unsupported E15 metric scale: {scale}")
    valid &= (true > 0.0) & (prediction > 0.0)
    if np.any(np.asarray(baseline) <= 0.0):
        raise E15GateError("Natural-log evaluation requires positive train means")
    return (
        np.log(np.where(valid, true, 1.0)),
        np.log(np.where(valid, prediction, 1.0)),
        np.log(np.asarray(baseline, dtype=float)),
        valid,
    )


def _per_spectrum_median_metrics(
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
) -> dict[str, object]:
    valid = mask & np.isfinite(true) & np.isfinite(prediction)
    counts = valid.sum(axis=1).astype(float)
    residual = np.where(valid, prediction - true, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rmse = np.sqrt(np.sum(residual * residual, axis=1) / counts)
        mae = np.sum(np.abs(residual), axis=1) / counts
        bias = np.sum(residual, axis=1) / counts
        true_sum = np.sum(np.where(valid, true, 0.0), axis=1)
        true_sq_sum = np.sum(np.where(valid, true * true, 0.0), axis=1)
        denominator = true_sq_sum - true_sum * true_sum / counts
        r2 = 1.0 - np.sum(residual * residual, axis=1) / denominator
    rmse[counts == 0] = np.nan
    mae[counts == 0] = np.nan
    bias[counts == 0] = np.nan
    r2[(counts < 6) | (denominator <= 1.0e-12)] = np.nan

    def median(values: np.ndarray) -> float:
        available = values[np.isfinite(values)]
        return float(np.median(available)) if available.size else float("nan")

    return {
        "n_observed_cells": int(valid.sum()),
        "rmse": median(rmse),
        "mae": median(mae),
        "bias": median(bias),
        "r2": median(r2),
        "r2_status": "ok" if np.isfinite(r2).any() else "unavailable",
        "skill_vs_train_mean": float("nan"),
        "skill_status": "unavailable",
    }


def _group_macro_metrics(
    true: np.ndarray,
    prediction: np.ndarray,
    mask: np.ndarray,
    baseline: np.ndarray,
    sample_groups: Sequence[object],
) -> dict[str, object]:
    labels = np.asarray(sample_groups, dtype=object)
    if labels.shape != (true.shape[0],):
        raise E15GateError("Macro group labels must align with spectra")
    valid = mask & np.isfinite(true) & np.isfinite(prediction)
    codes, uniques = pd.factorize(labels, sort=False)
    if len(uniques) == 0 or np.any(codes < 0):
        raise E15GateError("Macro group labels must be complete")
    cell_codes = np.repeat(codes, valid.sum(axis=1))
    y = true[valid]
    pred = prediction[valid]
    base = np.broadcast_to(np.asarray(baseline, dtype=float), true.shape)[valid]
    n_groups = len(uniques)
    aggregate = lambda values: np.bincount(  # noqa: E731
        cell_codes, weights=np.asarray(values, dtype=float), minlength=n_groups
    ).astype(float)
    counts = np.bincount(cell_codes, minlength=n_groups).astype(float)
    residual = pred - y
    sse = aggregate(residual * residual)
    with np.errstate(divide="ignore", invalid="ignore"):
        rmse = np.sqrt(sse / counts)
        mae = aggregate(np.abs(residual)) / counts
        bias = aggregate(residual) / counts
        sum_y = aggregate(y)
        denominator = aggregate(y * y) - sum_y * sum_y / counts
        r2 = 1.0 - sse / denominator
        baseline_sse = aggregate((base - y) ** 2)
        skill = 1.0 - sse / baseline_sse
    r2[(counts < 2) | (denominator <= 1.0e-12)] = np.nan
    skill[baseline_sse <= 1.0e-12] = np.nan

    def mean(values: np.ndarray) -> float:
        available = values[np.isfinite(values)]
        return float(np.mean(available)) if available.size else float("nan")

    return {
        "n_observed_cells": int(valid.sum()),
        "n_groups": int(n_groups),
        "rmse": mean(rmse),
        "mae": mean(mae),
        "bias": mean(bias),
        "r2": mean(r2),
        "r2_status": "ok" if np.isfinite(r2).any() else "unavailable",
        "skill_vs_train_mean": mean(skill),
        "skill_status": "ok" if np.isfinite(skill).any() else "unavailable",
    }


def _bootstrap_units(
    split_name: str,
    samples: pd.DataFrame,
) -> dict[str, tuple[np.ndarray | None, str]]:
    from spva_ag.evaluation.e13_audit import cruise_labels, profile_labels

    source = samples["source_group"].fillna("NA").astype(str).to_numpy(object)
    cruise = cruise_labels(samples)
    profile = profile_labels(samples)
    if split_name in {"operational_pangaea", "seabass_internal"}:
        units = {
            "primary_cruise_experiment": (cruise, ""),
            "secondary_source_group": (source, ""),
        }
    elif split_name == "strict_pangaea":
        units = {"primary_source_group": (source, "")}
    elif split_name == "cruise_experiment":
        units = {"primary_cruise_experiment": (cruise, "")}
    elif split_name == "geographic_block":
        units = {
            "primary_geographic_block": (
                None,
                "geographic_block_identity_not_persisted",
            )
        }
    elif split_name == "coastal_open":
        units = {
            "primary_regime_aware_source_cruise": (
                None,
                "frozen_regime_aware_group_definition_absent",
            )
        }
    else:
        raise E15GateError(f"Unknown formal split: {split_name}")
    units["profile_diagnostic"] = (profile, "")
    return units


def _rank_stability_rows(metrics: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    group_columns = ["split", "seed", "scale", "aggregation"]
    for keys, frame in metrics.groupby(group_columns, sort=False):
        if set(frame["model"]) != set(MODEL_ORDER):
            continue
        for metric in ("rmse", "mae", "absolute_bias", "r2", "skill_vs_train_mean"):
            source_column = "bias" if metric == "absolute_bias" else metric
            values = pd.to_numeric(frame[source_column], errors="coerce")
            if metric == "absolute_bias":
                values = values.abs()
            ascending = metric in {"rmse", "mae", "absolute_bias"}
            ranks = values.rank(method="min", ascending=ascending)
            by_model = dict(zip(frame["model"], values, strict=True))
            if not all(np.isfinite(by_model.get(model, np.nan)) for model in MODEL_ORDER):
                delta = np.nan
                sign = "unavailable"
                comparison_status = "unavailable"
            else:
                delta = float(by_model["full_spva_v1"] - by_model["plain_all_feature_mlp"])
                sign = "negative" if delta < 0 else "positive" if delta > 0 else "zero"
                comparison_status = "available"
            for index, (_, record) in enumerate(frame.iterrows()):
                rows.append(
                    {
                        **dict(zip(group_columns, keys, strict=True)),
                        "metric": metric,
                        "model": record["model"],
                        "value": float(values.iloc[index]),
                        "rank": float(ranks.iloc[index]),
                        "spva_minus_plain_delta": delta,
                        "comparison_sign": sign,
                        "comparator_count": len(MODEL_ORDER),
                        "status": comparison_status,
                    }
                )
    return rows


def evaluate_e15_no_cache(
    config: E15Config,
    jobs: Sequence[E15Job],
    split_reference_payloads: Mapping[str, Mapping[str, Any]],
    *,
    device: str = "cuda",
) -> Path:
    """Replay checkpoints in seed pairs and publish aggregate-only outputs."""

    import platform
    import subprocess
    import sys

    import torch

    from spva_ag.evaluation.e13_audit import cruise_labels
    from spva_ag.evaluation.metric_audit import (
        independent_masked_metrics,
        independent_slope_metrics,
        window_slopes,
    )
    from spva_ag.training.config import config_from_yaml
    from spva_ag.training.dataset import load_model_view
    from spva_ag.training.runner import _split_positions

    e14_authority = validate_e14_authority(config)
    records = {
        job.identity: _fit_artifact_record(job, config.project_root) for job in jobs
    }
    validate_job_artifacts(jobs, records)  # type: ignore[arg-type]
    job_index = {job.identity: job for job in jobs}
    metric_rows: list[dict[str, object]] = []
    bootstrap_rows: list[dict[str, object]] = []

    for split_name in FORMAL_SPLIT_ORDER:
        base = config_from_yaml(split_reference_payloads[split_name])
        view = load_model_view(config.project_root / Path(base.model_view_dir))
        partitions = _split_positions(view.samples["sample_id"], base)
        test_positions = partitions["test"]
        true = np.asarray(view.values[test_positions], dtype=float)
        mask = np.asarray(view.observed_mask[test_positions], dtype=bool)
        samples = view.samples.iloc[test_positions].reset_index(drop=True)
        wavelengths = np.asarray(view.wavelengths, dtype=int)
        source_groups = (
            samples["source_group"].fillna("NA").astype(str).to_numpy(object)
        )
        cruise_groups = cruise_labels(samples)
        macro_groups = {
            "source_group_macro": source_groups,
            "cruise_experiment_macro": cruise_groups,
        }
        bootstrap_units = _bootstrap_units(split_name, samples)
        train_slope_baselines: dict[tuple[int, int], float] = {}
        for start_nm, end_nm in ((275, 295), (380, 443)):
            train_slopes = window_slopes(
                view.values[partitions["train"]],
                view.observed_mask[partitions["train"]],
                wavelengths,
                start_nm,
                end_nm,
                min_observed=6,
            )
            available = train_slopes[np.isfinite(train_slopes)]
            train_slope_baselines[(start_nm, end_nm)] = (
                float(np.mean(available)) if available.size else float("nan")
            )

        for seed in TRAINING_SEEDS:
            pair: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for model_name in MODEL_ORDER:
                job = job_index[(split_name, model_name, seed)]
                prediction, train_mean = _predict_job_no_cache(
                    job, config.project_root, view, test_positions, device
                )
                pair[model_name] = (prediction, train_mean)

                def add_row(
                    scale: str,
                    aggregation: str,
                    values: Mapping[str, object],
                ) -> None:
                    metric_rows.append(
                        {
                            "split": split_name,
                            "model": model_name,
                            "seed": seed,
                            "scale": scale,
                            "aggregation": aggregation,
                            **{
                                key: values[key]
                                for key in (
                                    "n_observed_cells",
                                    "rmse",
                                    "mae",
                                    "bias",
                                    "r2",
                                    "r2_status",
                                    "skill_vs_train_mean",
                                    "skill_status",
                                )
                            },
                        }
                    )

                for scale in ("original_ag", "natural_log_ag"):
                    scaled_true, scaled_pred, scaled_base, scaled_mask = (
                        _scaled_metric_arrays(
                            true, prediction, mask, train_mean, scale
                        )
                    )
                    add_row(
                        scale,
                        "pooled_observed_cell",
                        independent_masked_metrics(
                            scaled_true,
                            scaled_pred,
                            scaled_mask,
                            baseline=scaled_base,
                        ),
                    )
                    wavelength_metrics = [
                        independent_masked_metrics(
                            scaled_true[:, index : index + 1],
                            scaled_pred[:, index : index + 1],
                            scaled_mask[:, index : index + 1],
                            baseline=scaled_base[index : index + 1],
                        )
                        for index in range(true.shape[1])
                    ]
                    macro = {
                        key: float(
                            np.nanmean([float(item[key]) for item in wavelength_metrics])
                        )
                        for key in (
                            "rmse",
                            "mae",
                            "bias",
                            "r2",
                            "skill_vs_train_mean",
                        )
                    }
                    macro.update(
                        {
                            "n_observed_cells": int(
                                sum(
                                    int(item["n_observed_cells"])
                                    for item in wavelength_metrics
                                )
                            ),
                            "r2_status": (
                                "ok" if np.isfinite(macro["r2"]) else "unavailable"
                            ),
                            "skill_status": (
                                "ok"
                                if np.isfinite(macro["skill_vs_train_mean"])
                                else "unavailable"
                            ),
                        }
                    )
                    add_row(scale, "equal_wavelength_macro", macro)
                    add_row(
                        scale,
                        "per_spectrum_median",
                        _per_spectrum_median_metrics(
                            scaled_true, scaled_pred, scaled_mask
                        ),
                    )
                    for aggregation, labels in macro_groups.items():
                        add_row(
                            scale,
                            aggregation,
                            _group_macro_metrics(
                                scaled_true,
                                scaled_pred,
                                scaled_mask,
                                scaled_base,
                                labels,
                            ),
                        )
                    for band in (275, 350, 380, 443):
                        matches = np.flatnonzero(wavelengths == band)
                        if matches.size != 1:
                            raise E15GateError(f"Registered key band is missing: {band}")
                        index = int(matches[0])
                        add_row(
                            scale,
                            f"key_band_{band}",
                            independent_masked_metrics(
                                scaled_true[:, index : index + 1],
                                scaled_pred[:, index : index + 1],
                                scaled_mask[:, index : index + 1],
                                baseline=scaled_base[index : index + 1],
                            ),
                        )

                for start_nm, end_nm in ((275, 295), (380, 443)):
                    slope = independent_slope_metrics(
                        true,
                        prediction,
                        mask,
                        wavelengths,
                        start_nm,
                        end_nm,
                        baseline=train_slope_baselines[(start_nm, end_nm)],
                        min_observed=6,
                    )
                    add_row(
                        "derived_slope",
                        f"slopes_{start_nm}_{end_nm}",
                        slope,
                    )

            spva, spva_mean = pair["full_spva_v1"]
            plain, plain_mean = pair["plain_all_feature_mlp"]
            for scale in ("original_ag", "natural_log_ag"):
                y, spva_scaled, spva_base, valid_a = _scaled_metric_arrays(
                    true, spva, mask, spva_mean, scale
                )
                _, plain_scaled, plain_base, valid_b = _scaled_metric_arrays(
                    true, plain, mask, plain_mean, scale
                )
                valid = valid_a & valid_b
                observed_cells = y[valid]
                spva_cells = spva_scaled[valid]
                plain_cells = plain_scaled[valid]
                spva_baseline_cells = np.broadcast_to(spva_base, true.shape)[valid]
                plain_baseline_cells = np.broadcast_to(plain_base, true.shape)[valid]
                for unit_name, (sample_labels, reason) in bootstrap_units.items():
                    if sample_labels is None:
                        for metric in BOOTSTRAP_METRICS:
                            bootstrap_rows.append(
                                {
                                    "split": split_name,
                                    "seed": seed,
                                    "scale": scale,
                                    "aggregation": "pooled_observed_cell",
                                    "resampling_unit": unit_name,
                                    "comparison": "spva_minus_plain_mlp",
                                    "metric": metric,
                                    "reason": reason,
                                    **BootstrapSummary(
                                        "unavailable",
                                        None,
                                        None,
                                        None,
                                        None,
                                        None,
                                        0,
                                        0,
                                    ).as_dict(),
                                }
                            )
                        continue
                    cell_groups = np.repeat(sample_labels, valid.sum(axis=1))
                    summaries = grouped_bootstrap_deltas(
                        observed_cells,
                        spva_cells,
                        plain_cells,
                        cell_groups,
                        metrics=BOOTSTRAP_METRICS,
                        baseline_a=spva_baseline_cells,
                        baseline_b=plain_baseline_cells,
                        replicates=BOOTSTRAP_REPLICATES,
                        seed=BOOTSTRAP_SEED,
                        minimum_groups=MIN_GROUPS,
                    )
                    for metric, summary in summaries.items():
                        bootstrap_rows.append(
                            {
                                "split": split_name,
                                "seed": seed,
                                "scale": scale,
                                "aggregation": "pooled_observed_cell",
                                "resampling_unit": unit_name,
                                "comparison": "spva_minus_plain_mlp",
                                "metric": metric,
                                "reason": "",
                                **summary.as_dict(),
                            }
                        )

    metrics_frame = pd.DataFrame(metric_rows)
    bootstrap_frame = pd.DataFrame(bootstrap_rows)
    summary_rows: list[dict[str, object]] = []
    group_columns = ["split", "model", "scale", "aggregation"]
    for keys, frame in metrics_frame.groupby(group_columns, sort=False):
        row: dict[str, object] = dict(zip(group_columns, keys, strict=True))
        for metric_name in ("rmse", "mae", "bias", "r2", "skill_vs_train_mean"):
            values = (
                pd.to_numeric(frame[metric_name], errors="coerce")
                .dropna()
                .to_numpy(float)
            )
            row[f"{metric_name}_available_seeds"] = int(values.size)
            for statistic, value in (
                ("mean", np.mean(values) if values.size else np.nan),
                ("median", np.median(values) if values.size else np.nan),
                ("std", np.std(values, ddof=1) if values.size > 1 else np.nan),
                ("min", np.min(values) if values.size else np.nan),
                ("max", np.max(values) if values.size else np.nan),
                ("q10", np.quantile(values, 0.1) if values.size else np.nan),
                ("q90", np.quantile(values, 0.9) if values.size else np.nan),
            ):
                row[f"{metric_name}_{statistic}"] = float(value)
            metric_mean = float(np.mean(values)) if values.size else np.nan
            row[f"{metric_name}_coefficient_of_variation"] = (
                float(np.std(values, ddof=1) / abs(metric_mean))
                if metric_name in {"rmse", "mae"}
                and values.size > 1
                and abs(metric_mean) > 1.0e-12
                else np.nan
            )
        summary_rows.append(row)
    summaries_frame = pd.DataFrame(summary_rows)
    ranks_frame = pd.DataFrame(_rank_stability_rows(metrics_frame))

    support_rows: list[dict[str, object]] = []
    for record in metric_rows:
        for metric in ("rmse", "mae", "bias", "r2", "skill_vs_train_mean"):
            if metric == "r2":
                status = str(record["r2_status"])
            elif metric == "skill_vs_train_mean":
                status = str(record["skill_status"])
            else:
                status = "ok" if np.isfinite(float(record[metric])) else "unavailable"
            support_rows.append(
                {
                    "artifact_kind": "seed_metric",
                    "split": record["split"],
                    "model": record["model"],
                    "scale": record["scale"],
                    "aggregation": record["aggregation"],
                    "metric": metric,
                    "status": status,
                    "count": 1,
                }
            )
    metric_support = (
        pd.DataFrame(support_rows)
        .groupby(
            [
                "artifact_kind",
                "split",
                "model",
                "scale",
                "aggregation",
                "metric",
                "status",
            ],
            as_index=False,
            sort=False,
        )["count"]
        .sum()
    )
    bootstrap_support = (
        bootstrap_frame.assign(
            artifact_kind="group_bootstrap",
            model="spva_minus_plain_mlp",
            aggregation=bootstrap_frame["resampling_unit"],
            count=1,
        )[
            [
                "artifact_kind",
                "split",
                "model",
                "scale",
                "aggregation",
                "metric",
                "status",
                "count",
            ]
        ]
        .groupby(
            [
                "artifact_kind",
                "split",
                "model",
                "scale",
                "aggregation",
                "metric",
                "status",
            ],
            as_index=False,
            sort=False,
        )["count"]
        .sum()
    )
    support_frame = pd.concat([metric_support, bootstrap_support], ignore_index=True)

    central = metrics_frame.loc[
        (metrics_frame["scale"] == "original_ag")
        & (metrics_frame["aggregation"] == "pooled_observed_cell")
    ]
    e14_manifest_path = config.project_root / config.e14_manifest
    e14_manifest = json.loads(e14_manifest_path.read_text(encoding="utf-8"))
    e14_metrics_path = e14_manifest_path.parent / "e14_metrics.csv"
    expected_e14_metrics_hash = str(
        e14_manifest.get("outputs", {})
        .get("e14_metrics.csv", {})
        .get("sha256", "")
    )
    if (
        not e14_metrics_path.is_file()
        or sha256_file(e14_metrics_path) != expected_e14_metrics_hash
    ):
        raise E15GateError("E14 seed-0 reconciliation authority is not hash-valid")
    e14_metrics = pd.read_csv(e14_metrics_path)
    e14_central = e14_metrics.loc[
        (e14_metrics["model_id"] == "full_spva_v1")
        & (e14_metrics["scale"] == "original_ag")
        & (e14_metrics["aggregation"] == "pooled_observed_cell")
        & (e14_metrics["diagnostic_kind"] == "full_spectrum")
        & (e14_metrics["summary_statistic"] == "direct")
    ].set_index("formal_split")
    e15_seed0 = central.loc[
        (central["model"] == "full_spva_v1") & (central["seed"] == 0)
    ].set_index("split")
    reconciliation_splits: dict[str, dict[str, float]] = {}
    reconciliation: dict[str, object] = {
        "status": "available",
        "splits": reconciliation_splits,
    }
    reconciliation_differences: list[float] = []
    for split_name in FORMAL_SPLIT_ORDER:
        split_differences = {
            metric: float(e15_seed0.loc[split_name, metric])
            - float(e14_central.loc[split_name, metric])
            for metric in ("rmse", "mae", "bias", "r2", "skill_vs_train_mean")
        }
        reconciliation_differences.extend(abs(value) for value in split_differences.values())
        reconciliation_splits[split_name] = split_differences
    max_reconciliation_difference = max(reconciliation_differences, default=float("nan"))
    reconciliation["maximum_absolute_metric_difference"] = (
        max_reconciliation_difference
    )
    reconciliation["interpretation"] = (
        "exact_reproduction"
        if max_reconciliation_difference <= 1.0e-12
        else "new_fit_behavior_comparison_not_checkpoint_parity"
    )
    report_lines = [
        "# E15 decision report",
        "",
        "- status: `evaluation_complete_review_pending`",
        "- training jobs: `60/60 hash-valid`",
        "- seed selection: `forbidden`",
        "- prediction cache written: `false`",
        "- strict PANGAEA remains a stress test separate from operational validation.",
        "- formal seed-stable/group-robust labels: `unavailable_threshold_not_preregistered`",
        "",
        "## Seed-0 reference behavior",
        "",
        f"- maximum absolute difference from hash-pinned E14 full-SPVA pooled "
        f"metrics: `{max_reconciliation_difference:.6g}`.",
        f"- interpretation: `{reconciliation['interpretation']}`.",
        "",
        "## Original-scale pooled RMSE direction by split",
        "",
    ]
    for split_name in FORMAL_SPLIT_ORDER:
        frame = central.loc[central["split"] == split_name]
        pivot = frame.pivot(index="seed", columns="model", values="rmse")
        deltas = (
            pivot["full_spva_v1"] - pivot["plain_all_feature_mlp"]
        ).dropna()
        favorable = int((deltas < 0.0).sum())
        report_lines.append(
            f"- `{split_name}`: SPVA lower RMSE in {favorable}/{len(deltas)} seeds; "
            f"median SPVA-minus-plain RMSE = {float(np.median(deltas)):.6g}."
        )
    report_lines.extend(
        [
            "",
            "## Primary whole-group RMSE bootstrap",
            "",
        ]
    )
    primary_rmse = bootstrap_frame.loc[
        (bootstrap_frame["scale"] == "original_ag")
        & (bootstrap_frame["metric"] == "rmse")
        & bootstrap_frame["resampling_unit"].str.startswith("primary_")
    ]
    for split_name in FORMAL_SPLIT_ORDER:
        frame = primary_rmse.loc[primary_rmse["split"] == split_name]
        available = frame.loc[frame["status"] == "available"]
        if available.empty:
            reason = str(frame["reason"].dropna().iloc[0]) if not frame.empty else "missing"
            report_lines.append(f"- `{split_name}`: unavailable (`{reason}`).")
            continue
        favorable_estimates = int((pd.to_numeric(available["estimate"]) < 0.0).sum())
        favorable_intervals = int((pd.to_numeric(available["ci_high"]) < 0.0).sum())
        report_lines.append(
            f"- `{split_name}`: favorable point estimate in "
            f"{favorable_estimates}/{len(available)} seeds; 95% interval entirely "
            f"favorable in {favorable_intervals}/{len(available)} seeds."
        )
    report_lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "The tables quantify seed and whole-group uncertainty only. They do not "
            "select a seed, replace the frozen product checkpoint, retroactively "
            "complete E14 comparators, or combine strict-source stress with "
            "operational validation. Geographic-block primary bootstrap is unavailable "
            "because block identity was not persisted; coastal/open primary bootstrap "
            "is unavailable because the preregistered regime-aware grouping rule lacks "
            "a frozen definition. Profile diagnostics remain separately reported.",
            "",
        ]
    )

    output_root = config.project_root / config.output_root
    model_root = config.project_root / config.model_root
    try:
        driver = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError:
        driver = None
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config.project_root,
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError:
        git_commit = None
    model_storage_bytes = sum(
        path.stat().st_size for path in model_root.rglob("*") if path.is_file()
    )
    staging = output_root / "evaluation.staging"
    if staging.exists():
        raise E15GateError("Stale E15 evaluation staging directory blocks publication")
    staging.mkdir()
    output_files = [
        "e15_seed_metrics.csv",
        "e15_seed_summaries.csv",
        "e15_group_bootstrap_intervals.csv",
        "e15_rank_stability.csv",
        "e15_support_status.csv",
        "e15_decision_report.md",
    ]
    try:
        metrics_frame.to_csv(staging / output_files[0], index=False)
        summaries_frame.to_csv(staging / output_files[1], index=False)
        bootstrap_frame.to_csv(staging / output_files[2], index=False)
        ranks_frame.to_csv(staging / output_files[3], index=False)
        support_frame.to_csv(staging / output_files[4], index=False)
        (staging / output_files[5]).write_text(
            "\n".join(report_lines), encoding="utf-8"
        )
        manifest_payload = {
            "experiment_id": EXPERIMENT_ID,
            "version": VERSION,
            "status": "evaluation_complete_review_pending",
            "training_jobs": 60,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_algorithm": "group_sufficient_statistics_vectorized",
            "inference_batch_policy": "checkpoint_native",
            "prediction_cache": "forbidden",
            "runtime": {
                "python_path": str(Path(sys.executable).resolve()),
                "python_version": platform.python_version(),
                "torch_version": str(torch.__version__),
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_runtime": str(torch.version.cuda),
                "gpu_name": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else "unavailable"
                ),
                "gpu_driver": (
                    driver.stdout.strip().splitlines()[0]
                    if driver is not None
                    and driver.returncode == 0
                    and driver.stdout.strip()
                    else "unavailable"
                ),
                "torch_num_threads": int(torch.get_num_threads()),
                "torch_num_interop_threads": int(torch.get_num_interop_threads()),
                "thread_environment": {
                    name: os.environ.get(name, "unset")
                    for name in (
                        "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                    )
                },
                "approved_estimated_storage": "less_than_1_gb",
                "actual_model_storage_bytes": int(model_storage_bytes),
            },
            "evaluator_authority": {
                "path": "src/spva_ag/experiments/e15_seed_bootstrap.py",
                "sha256": sha256_file(Path(__file__)),
                "git_commit": (
                    git_commit.stdout.strip()
                    if git_commit is not None and git_commit.returncode == 0
                    else "unavailable"
                ),
            },
            "source_config": {
                "path": config.source_path.as_posix(),
                "sha256": config.source_sha256,
            },
            "e14_authority": e14_authority,
            "training_authority": {
                "manifest_sha256": sha256_file(
                    output_root / "e15_training_manifest.json"
                ),
                "registry_sha256": sha256_file(
                    output_root / "training/e15_training_registry.csv"
                ),
                "artifact_registry_fingerprint": sha256_bytes(
                    json.dumps(
                        [
                            {"identity": list(identity), **record}
                            for identity, record in sorted(records.items())
                        ],
                        sort_keys=True,
                    ).encode("utf-8")
                ),
            },
            "group_identity_authority": {
                "implementation_sha256": sha256_file(
                    config.project_root / "src/spva_ag/evaluation/e13_audit.py"
                ),
                "geographic_primary": "unavailable_identity_not_persisted",
                "coastal_primary": "unavailable_frozen_definition_absent",
            },
            "seed0_reference_reconciliation": reconciliation,
            "outputs": {
                name: {
                    "sha256": sha256_file(staging / name),
                    "bytes": (staging / name).stat().st_size,
                }
                for name in output_files
            },
            "completed_at_utc": datetime.now(UTC).isoformat(),
        }
        _atomic_json(staging / "e15_run_manifest.json", manifest_payload)
        for name in output_files:
            os.replace(staging / name, output_root / name)
        os.replace(
            staging / "e15_run_manifest.json",
            output_root / "e15_run_manifest.json",
        )
        staging.rmdir()
    except Exception:
        raise
    return output_root / "e15_run_manifest.json"


__all__ = [
    "BOOTSTRAP_REPLICATES", "BOOTSTRAP_SEED", "E15Config", "E15GateError",
    "E15InfrastructureError", "E15Job", "EXPERIMENT_ID", "FORMAL_SPLIT_ORDER",
    "MIN_GROUPS", "MODEL_ORDER", "TRAINING_SEEDS", "BootstrapSummary",
    "assert_fit_target_request_allowed", "evaluate_e15_no_cache", "execute_e15_training",
    "grouped_bootstrap_delta", "load_e15_config", "prepare_transaction", "render_e15_jobs", "retryable_jobs", "validate_e14_authority",
    "validate_job_artifacts",
]
