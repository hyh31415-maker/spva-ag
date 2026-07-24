from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import shutil
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import yaml

from spva_ag.experiments.run_registry import register_run


SPLIT_NAMES: tuple[str, ...] = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
NORMALIZED_TABLE_NAMES: tuple[str, ...] = (
    "split_level_metrics.csv",
    "keyband_metrics.csv",
    "wavelength_metrics.csv",
    "slope_metrics.csv",
    "depth_bin_metrics.csv",
)
REPORT_FILE_NAMES: tuple[str, ...] = (
    "split_metrics.csv",
    "band_metrics.csv",
    "slope_metrics.csv",
    "depth_bin_metrics.csv",
)
PROFILE_METRICS_FILE_NAME = "profile_metrics.csv"
PROFILE_METRICS_UNAVAILABLE_REASON = "historical reference package predates profile metric export"
MODEL_FILE_NAMES: tuple[str, ...] = ("spva_ag_v1_state.pt", "normalization.json")
MODEL_CONFIG_NAME = "model_spva_ag_v1.yaml"
TRAINING_CONFIG_NAME = "train_spva_ag_v1.yaml"
LOSS_CONFIG_NAME = "losses_v1.yaml"
SPLIT_CONFIG_NAME = "splits_v1.yaml"
FEATURE_REGISTRY_NAME = "feature_definitions.csv"
TARGET_GRID_NAME = "target_wavelengths_275_500.csv"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_scalar(value: object) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item") and callable(getattr(value, "item")):
        extracted = value.item()
        if extracted is not value:
            return _normalize_scalar(extracted)
    return str(value)


def _normalize_text(value: object) -> str:
    normalized = _normalize_scalar(value)
    return "NA" if normalized is None else str(normalized)


def _sort_token(value: object) -> str:
    normalized = _normalize_scalar(value)
    if normalized is None:
        return "0:null"
    if isinstance(normalized, bool):
        return f"1:{json.dumps(normalized)}"
    if isinstance(normalized, (int, float)):
        return f"2:{json.dumps(normalized)}"
    return f"3:{json.dumps(str(normalized), ensure_ascii=False)}"


def _sort_frame(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    sortable = frame.copy()
    sort_columns: list[str] = []
    for index, column in enumerate(columns):
        sort_column = f"__sort_{index}"
        sortable[sort_column] = sortable[column].map(_sort_token)
        sort_columns.append(sort_column)
    ordered = sortable.sort_values(sort_columns, kind="mergesort").drop(columns=sort_columns)
    return ordered.reset_index(drop=True)


def _normalized_records(frame: pd.DataFrame, columns: Sequence[str]) -> list[dict[str, Any]]:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")
    normalized = frame.loc[:, list(columns)].copy()
    for column in columns:
        normalized[column] = normalized[column].map(_normalize_scalar)
    ordered = _sort_frame(normalized, columns)
    return ordered.to_dict(orient="records")


def canonical_frame_hash(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    payload = {
        "columns": list(columns),
        "rows": _normalized_records(frame, columns),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assert_fresh_ignored_output_root(project_root: Path, output_root: Path) -> Path:
    resolved_project = project_root.resolve()
    allowed_root = (resolved_project / "outputs").resolve()
    resolved_output = output_root.resolve()
    try:
        resolved_output.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError(
            f"reference-freeze output must stay under ignored outputs/, got: {output_root}"
        ) from exc

    if resolved_output.exists():
        if not resolved_output.is_dir():
            raise FileExistsError(f"Output root is immutable once created: {resolved_output}")
        if any(resolved_output.iterdir()):
            raise FileExistsError(f"Output root is immutable once created: {resolved_output}")
    else:
        resolved_output.mkdir(parents=True, exist_ok=False)
    return resolved_output


def _write_parquet_manifest(
    frame: pd.DataFrame,
    path: Path,
    sort_columns: Sequence[str],
) -> dict[str, object]:
    ordered = _sort_frame(frame, sort_columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Manifest file already exists and is immutable: {path}")
    ordered.to_parquet(path, index=False)
    return {
        "path": path,
        "row_count": int(len(ordered)),
        "sha256": sha256_file(path),
    }


def _assignment_counts(series: pd.Series) -> dict[str, int]:
    counts = series.value_counts(dropna=False)
    items = [
        (_normalize_text(index), int(value))
        for index, value in counts.items()
    ]
    return dict(sorted(items, key=lambda item: item[0]))


def build_split_manifests(
    splits: pd.DataFrame,
    split_names: Sequence[str],
    output_root: Path,
) -> dict[str, dict[str, object]]:
    required = {"sample_id", "source_group", *split_names}
    missing = sorted(required.difference(splits.columns))
    if missing:
        raise ValueError(f"Missing required split column(s): {missing}")

    root = Path(output_root)
    summaries: dict[str, dict[str, object]] = {}
    for split_name in split_names:
        manifest = splits.loc[:, ["sample_id", split_name, "source_group"]].copy()
        path = root / f"split_manifest_{split_name}.parquet"
        summary = _write_parquet_manifest(manifest, path, ["sample_id", split_name, "source_group"])
        summary["assignment_counts"] = _assignment_counts(manifest[split_name])
        summaries[str(split_name)] = summary
    return summaries


def _profile_key(samples: pd.DataFrame) -> pd.Series:
    pieces = {
        "source": samples["source"] if "source" in samples.columns else pd.Series(pd.NA, index=samples.index),
        "cruise_id": samples["cruise_id"] if "cruise_id" in samples.columns else pd.Series(pd.NA, index=samples.index),
        "station_id": samples["station_id"] if "station_id" in samples.columns else pd.Series(pd.NA, index=samples.index),
        "cast_id": samples["cast_id"] if "cast_id" in samples.columns else pd.Series(pd.NA, index=samples.index),
    }
    return pd.DataFrame(pieces, index=samples.index).apply(
        lambda row: (
            f"source={_normalize_text(row['source'])}|"
            f"cruise_id={_normalize_text(row['cruise_id'])}|"
            f"station_id={_normalize_text(row['station_id'])}|"
            f"cast_id={_normalize_text(row['cast_id'])}"
        ),
        axis=1,
    )


def build_data_hash_manifests(
    samples: pd.DataFrame,
    output_root: Path,
) -> dict[str, dict[str, object]]:
    required = {"sample_id", "source_group", "cruise_id"}
    missing = sorted(required.difference(samples.columns))
    if missing:
        raise ValueError(f"Missing required data column(s): {missing}")

    root = Path(output_root)
    row_manifest = pd.DataFrame(
        {
            "sample_id": samples["sample_id"],
            "source_group": samples["source_group"],
            "cruise_id": samples["cruise_id"],
            "profile_key": _profile_key(samples),
        }
    )
    source_groups = (
        row_manifest.groupby("source_group", dropna=False)
        .size()
        .rename("sample_count")
        .reset_index()
    )
    cruises = (
        row_manifest.groupby(["source_group", "cruise_id"], dropna=False)
        .agg(
            sample_count=("sample_id", "size"),
            profile_count=("profile_key", "nunique"),
        )
        .reset_index()
    )
    profiles = (
        row_manifest.groupby(["source_group", "cruise_id", "profile_key"], dropna=False)
        .size()
        .rename("sample_count")
        .reset_index()
    )

    return {
        "rows": _write_parquet_manifest(
            row_manifest,
            root / "data_manifest_rows.parquet",
            ["sample_id", "source_group", "cruise_id", "profile_key"],
        ),
        "source_groups": _write_parquet_manifest(
            source_groups,
            root / "data_manifest_source_groups.parquet",
            ["source_group"],
        ),
        "cruises": _write_parquet_manifest(
            cruises,
            root / "data_manifest_cruises.parquet",
            ["source_group", "cruise_id"],
        ),
        "profiles": _write_parquet_manifest(
            profiles,
            root / "data_manifest_profiles.parquet",
            ["source_group", "cruise_id", "profile_key"],
        ),
    }


def _combined_hash(parts: Mapping[str, str]) -> str:
    encoded = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validated_output_root(project_root: Path, output_root: Path) -> Path:
    resolved_project = project_root.resolve()
    allowed_root = (resolved_project / "outputs").resolve()
    resolved_output = output_root.resolve()
    try:
        resolved_output.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError(
            f"reference-freeze output must stay under ignored outputs/, got: {output_root}"
        ) from exc
    if resolved_output.exists():
        raise FileExistsError(f"reference-freeze output root must be fresh and absent: {resolved_output}")
    return resolved_output


def _require_file(path: Path, *, label: str) -> Path:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Required {label} is missing: {path}")
    return path


def _optional_file(path: Path) -> Path | None:
    if not path.exists():
        return None
    if not path.is_file():
        raise FileNotFoundError(f"Optional artifact path is not a file: {path}")
    return path


def _require_directory(path: Path, *, label: str) -> Path:
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Required {label} is missing: {path}")
    return path


def _relative_posix(project_root: Path, path: Path) -> str:
    resolved_project = project_root.resolve()
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(resolved_project).as_posix()
    except ValueError as exc:
        raise ValueError(f"Cannot serialize private absolute path outside project root: {path}") from exc


def _json_ready(project_root: Path, value: object) -> object:
    if isinstance(value, Path):
        return _relative_posix(project_root, value)
    if isinstance(value, Mapping):
        return {str(key): _json_ready(project_root, item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(project_root, item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(project_root, item) for item in value]
    return _normalize_scalar(value)


def _rebase_output_paths(value: object, *, from_root: Path, to_root: Path) -> object:
    if isinstance(value, Path):
        try:
            relative = value.resolve().relative_to(from_root.resolve())
        except ValueError:
            return value
        return to_root / relative
    if isinstance(value, Mapping):
        return {str(key): _rebase_output_paths(item, from_root=from_root, to_root=to_root) for key, item in value.items()}
    if isinstance(value, list):
        return [_rebase_output_paths(item, from_root=from_root, to_root=to_root) for item in value]
    if isinstance(value, tuple):
        return [_rebase_output_paths(item, from_root=from_root, to_root=to_root) for item in value]
    return value


def _write_json(path: Path, payload: Mapping[str, object], *, project_root: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"Manifest file already exists and is immutable: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(_json_ready(project_root, payload), indent=2, ensure_ascii=False) + "\n"
    path.write_text(rendered, encoding="utf-8")
    return path


def _write_text(path: Path, text: str) -> Path:
    if path.exists():
        raise FileExistsError(f"Manifest file already exists and is immutable: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _copy_file(source: Path, destination: Path) -> Path:
    if destination.exists():
        raise FileExistsError(f"Manifest file already exists and is immutable: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return destination


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping payload in YAML file: {path}")
    return payload


def _sorted_distributions() -> list[tuple[str, str]]:
    versions: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        versions[name] = distribution.version
    return sorted(versions.items(), key=lambda item: item[0].lower())


def _cuda_details() -> tuple[bool, str]:
    try:
        import torch  # type: ignore
    except ImportError:
        return False, "unavailable"

    available = bool(torch.cuda.is_available())
    if not available:
        return False, "unavailable"
    try:
        return True, str(torch.cuda.get_device_name(0))
    except Exception:
        return True, "unavailable"


def _build_environment_lock() -> str:
    cuda_available, gpu_name = _cuda_details()
    lines = [
        f"python_version: {platform.python_version()}",
        f"platform: {platform.platform()}",
        f"python_executable_basename: {Path(sys.executable).name}",
        f"cuda_available: {'true' if cuda_available else 'false'}",
        f"gpu_name: {gpu_name}",
        "packages:",
    ]
    for name, version in _sorted_distributions():
        lines.append(f"  - {name}=={version}")
    return "\n".join(lines) + "\n"


def _historical_commit_status(project_root: Path, commit: str | None) -> dict[str, str | None]:
    if commit is None or not str(commit).strip():
        return {"status": "unavailable"}

    requested = str(commit).strip()
    result = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "--verify", f"{requested}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        return {"commit": result.stdout.strip(), "status": "verified"}
    return {"requested_commit": requested, "status": "unavailable"}


def _validate_split_artifacts(
    reference_report_root: Path,
    reference_model_root: Path,
) -> dict[str, dict[str, object]]:
    normalized_dir = _require_directory(reference_report_root / "normalized", label="normalized metrics directory")
    normalized_tables = {
        filename: _require_file(normalized_dir / filename, label=f"normalized metric table {filename}")
        for filename in NORMALIZED_TABLE_NAMES
    }
    normalized_profile_metrics = _optional_file(normalized_dir / PROFILE_METRICS_FILE_NAME)

    config_dir = _require_directory(reference_report_root / "configs", label="split config directory")
    report_runs_dir = _require_directory(reference_report_root / "runs", label="split report directory")
    split_artifacts: dict[str, dict[str, object]] = {}
    for split_name in SPLIT_NAMES:
        report_dir = _require_directory(report_runs_dir / split_name, label=f"split report directory {split_name}")
        report_files = {
            filename: _require_file(report_dir / filename, label=f"{split_name} report file {filename}")
            for filename in REPORT_FILE_NAMES
        }
        profile_report_file = _optional_file(report_dir / PROFILE_METRICS_FILE_NAME)

        model_dir = _require_directory(reference_model_root / split_name, label=f"split model directory {split_name}")
        split_config = _require_file(
            config_dir / f"{split_name}.yaml",
            label=f"shared split config file {split_name}",
        )
        split_artifacts[split_name] = {
            "report_dir": report_dir,
            "report_files": report_files,
            "model_dir": model_dir,
            "split_config": split_config,
            "profile_report_file": profile_report_file,
        }
        for filename in MODEL_FILE_NAMES:
            _require_file(model_dir / filename, label=f"{split_name} model file {filename}")
    split_artifacts["_normalized"] = {
        "required": normalized_tables,
        "profile_metrics": normalized_profile_metrics,
    }
    return split_artifacts


def _profile_metrics_status(path: Path | None) -> dict[str, str]:
    if path is None:
        return {
            "status": "unavailable",
            "reason": PROFILE_METRICS_UNAVAILABLE_REASON,
        }
    return {
        "status": "available",
        "sha256": sha256_file(path),
    }


def _tracked_contract_files(project_root: Path) -> dict[str, Path]:
    configs_root = _require_directory(project_root / "configs", label="tracked config directory")
    data_registry_root = _require_directory(project_root / "data_registry", label="tracked data registry directory")
    return {
        "model_config": _require_file(configs_root / MODEL_CONFIG_NAME, label=MODEL_CONFIG_NAME),
        "training_config": _require_file(configs_root / TRAINING_CONFIG_NAME, label=TRAINING_CONFIG_NAME),
        "loss_config": _require_file(configs_root / LOSS_CONFIG_NAME, label=LOSS_CONFIG_NAME),
        "split_config": _require_file(configs_root / SPLIT_CONFIG_NAME, label=SPLIT_CONFIG_NAME),
        "feature_registry": _require_file(data_registry_root / FEATURE_REGISTRY_NAME, label=FEATURE_REGISTRY_NAME),
        "target_grid": _require_file(data_registry_root / TARGET_GRID_NAME, label=TARGET_GRID_NAME),
    }


def _model_view_files(model_view_dir: Path) -> dict[str, Path]:
    root = _require_directory(model_view_dir, label="model view directory")
    return {
        "samples": _require_file(root / "samples.parquet", label="model view samples"),
        "values": _require_file(root / "values.parquet", label="model view values"),
        "observed_mask": _require_file(root / "observed_mask.parquet", label="model view observed mask"),
        "manifest": _require_file(root / "model_view_manifest.json", label="model view manifest"),
    }


def _hash_files(paths: Mapping[str, Path]) -> dict[str, str]:
    return {name: sha256_file(path) for name, path in paths.items()}


def _run_variant(split_config: Mapping[str, Any]) -> str:
    explicit = split_config.get("variant")
    if explicit:
        return str(explicit)
    model_name = split_config.get("model_name", "unknown-model")
    model_version = split_config.get("model_version", "unknown-version")
    return f"{model_name}:{model_version}"


def _run_seed(split_config: Mapping[str, Any], training_config: Mapping[str, Any]) -> str:
    split_training = split_config.get("training")
    if isinstance(split_training, Mapping) and "seed" in split_training:
        return str(split_training["seed"])
    tracked_training = training_config.get("training")
    if isinstance(tracked_training, Mapping) and "seed" in tracked_training:
        return str(tracked_training["seed"])
    return ""


def _derive_experiment_id(output_root: Path, experiment_id: str | None) -> str:
    if experiment_id:
        return str(experiment_id)
    parent = output_root.parent.name
    if parent:
        return parent
    return output_root.name


def _created_at_utc() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _run_record(
    *,
    experiment_id: str,
    split_name: str,
    split_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    historical_commit: str | None,
    data_hash: str,
    config_hash: str,
    created_at_utc: str,
) -> dict[str, object]:
    return {
        "experiment_id": experiment_id,
        "variant": _run_variant(split_config),
        "split": split_name,
        "seed": _run_seed(split_config, training_config),
        "commit": historical_commit or "",
        "data_hash": data_hash,
        "config_hash": config_hash,
        "status": "reference_frozen",
        "created_at_utc": created_at_utc,
    }


def _staging_root(final_output_root: Path) -> Path:
    return final_output_root.parent / f".{final_output_root.name}.staging-{uuid.uuid4().hex}"


def _prune_empty_parents(root: Path, stop_at: Path) -> None:
    current = root
    resolved_stop = stop_at.resolve()
    while current.exists():
        try:
            current.resolve().relative_to(resolved_stop)
        except ValueError:
            break
        if any(current.iterdir()):
            break
        current.rmdir()
        if current.resolve() == resolved_stop:
            break
        current = current.parent


def _cleanup_staging(staging_root: Path, outputs_root: Path) -> None:
    if staging_root.exists():
        shutil.rmtree(staging_root)
    parent = staging_root.parent
    if parent.exists():
        _prune_empty_parents(parent, outputs_root)


def freeze_reference_package(
    *,
    project_root: Path,
    reference_report_root: Path,
    reference_model_root: Path,
    model_view_dir: Path,
    splits_table: Path,
    output_root: Path,
    historical_code_commit: str | None,
    experiment_id: str | None,
    numerical_tolerance: float,
) -> dict[str, Path]:
    project_root = Path(project_root).resolve()
    outputs_root = (project_root / "outputs").resolve()
    reference_report_root = Path(reference_report_root).resolve()
    reference_model_root = Path(reference_model_root).resolve()
    model_view_dir = Path(model_view_dir).resolve()
    splits_table = Path(splits_table).resolve()
    final_output_root = _validated_output_root(project_root, Path(output_root))

    split_artifacts = _validate_split_artifacts(reference_report_root, reference_model_root)
    tracked = _tracked_contract_files(project_root)
    model_view = _model_view_files(model_view_dir)
    _require_file(splits_table, label="splits table")
    historical_commit = _historical_commit_status(project_root, historical_code_commit)
    tracked_hashes = _hash_files(tracked)
    model_view_hashes = _hash_files(model_view)
    normalized_artifacts = split_artifacts.pop("_normalized")
    normalized_hashes = _hash_files(normalized_artifacts["required"])
    training_config = _load_yaml(tracked["training_config"])
    samples = pd.read_parquet(model_view["samples"])
    splits = pd.read_parquet(splits_table)
    experiment = _derive_experiment_id(final_output_root, experiment_id)
    created_at = _created_at_utc()
    staging_root = _staging_root(final_output_root)
    staging_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=False, exist_ok=False)
    try:
        split_manifests = build_split_manifests(splits, SPLIT_NAMES, staging_root)
        data_manifests = build_data_hash_manifests(samples, staging_root)

        feature_registry_out = _copy_file(tracked["feature_registry"], staging_root / "feature_registry.csv")
        environment_lock_out = _write_text(staging_root / "environment_lock.txt", _build_environment_lock())

        manifest_hashes_path = staging_root / "data_manifest_hashes.json"
        data_manifest_hashes_payload = {
            "split_manifests": split_manifests,
            "data_manifests": data_manifests,
        }
        _write_json(
            manifest_hashes_path,
            _rebase_output_paths(
                data_manifest_hashes_payload,
                from_root=staging_root,
                to_root=final_output_root,
            ),
            project_root=project_root,
        )

        run_registry_path = staging_root / "run_registry.csv"
        split_hash_payload: dict[str, object] = {}
        profile_metrics_payload: dict[str, object] = {
            "normalized_table": _profile_metrics_status(normalized_artifacts["profile_metrics"]),
            "split_report_files": {},
        }
        historical_verified_commit = historical_commit.get("commit")
        for split_name in SPLIT_NAMES:
            split_config_path = split_artifacts[split_name]["split_config"]
            split_config = _load_yaml(split_config_path)
            model_dir = split_artifacts[split_name]["model_dir"]
            model_files = {
                filename: model_dir / filename for filename in MODEL_FILE_NAMES
            }
            report_files = split_artifacts[split_name]["report_files"]
            model_hashes = _hash_files(model_files)
            report_hashes = _hash_files(report_files)
            profile_metrics_payload["split_report_files"][split_name] = _profile_metrics_status(
                split_artifacts[split_name]["profile_report_file"]
            )
            data_hash = _combined_hash(
                {
                    "split_manifest": str(split_manifests[split_name]["sha256"]),
                    "data_rows": str(data_manifests["rows"]["sha256"]),
                    "data_source_groups": str(data_manifests["source_groups"]["sha256"]),
                    "data_cruises": str(data_manifests["cruises"]["sha256"]),
                    "data_profiles": str(data_manifests["profiles"]["sha256"]),
                    "samples": model_view_hashes["samples"],
                    "observed_mask": model_view_hashes["observed_mask"],
                    "target_grid": tracked_hashes["target_grid"],
                }
            )
            config_hash = _combined_hash(
                {
                    "model_config": tracked_hashes["model_config"],
                    "training_config": tracked_hashes["training_config"],
                    "loss_config": tracked_hashes["loss_config"],
                    "split_config": sha256_file(split_config_path),
                    "split_registry": tracked_hashes["split_config"],
                    "checkpoint": model_hashes["spva_ag_v1_state.pt"],
                    "normalization": model_hashes["normalization.json"],
                }
            )
            register_run(
                run_registry_path,
                _run_record(
                    experiment_id=experiment,
                    split_name=split_name,
                    split_config=split_config,
                    training_config=training_config,
                    historical_commit=str(historical_verified_commit or ""),
                    data_hash=data_hash,
                    config_hash=config_hash,
                    created_at_utc=created_at,
                ),
            )
            split_hash_payload[split_name] = {
                "split_config_sha256": sha256_file(split_config_path),
                "checkpoint_sha256": sha256_file(model_dir / "spva_ag_v1_state.pt"),
                "normalization_sha256": sha256_file(model_dir / "normalization.json"),
                "report_files_sha256": report_hashes,
            }

        manifest_payload: dict[str, object] = {
            "experiment_id": experiment,
            "created_at_utc": created_at,
            "numerical_tolerance": float(numerical_tolerance),
            "historical_code_commit": historical_commit,
            "registry_path": run_registry_path,
            "copied_artifacts": {
                "feature_registry": feature_registry_out,
                "environment_lock": environment_lock_out,
                "data_manifest_hashes": manifest_hashes_path,
            },
            "tracked_hashes": tracked_hashes,
            "model_view_hashes": model_view_hashes,
            "normalized_metrics_hashes": normalized_hashes,
            "profile_metrics": profile_metrics_payload,
            "split_hashes": split_hash_payload,
        }

        manifest_path = staging_root / "reference_model_manifest.json"
        _write_json(
            manifest_path,
            _rebase_output_paths(
                manifest_payload,
                from_root=staging_root,
                to_root=final_output_root,
            ),
            project_root=project_root,
        )
        staging_root.replace(final_output_root)
    except Exception:
        _cleanup_staging(staging_root, outputs_root)
        raise

    generated: dict[str, Path] = {
        "reference_model_manifest": final_output_root / "reference_model_manifest.json",
        "feature_registry": final_output_root / "feature_registry.csv",
        "environment_lock": final_output_root / "environment_lock.txt",
        "data_manifest_hashes": final_output_root / "data_manifest_hashes.json",
        "run_registry": final_output_root / "run_registry.csv",
    }
    for split_name in SPLIT_NAMES:
        generated[f"split_manifest_{split_name}"] = final_output_root / f"split_manifest_{split_name}.parquet"
    generated["data_manifest_rows"] = final_output_root / "data_manifest_rows.parquet"
    generated["data_manifest_source_groups"] = final_output_root / "data_manifest_source_groups.parquet"
    generated["data_manifest_cruises"] = final_output_root / "data_manifest_cruises.parquet"
    generated["data_manifest_profiles"] = final_output_root / "data_manifest_profiles.parquet"
    return generated
