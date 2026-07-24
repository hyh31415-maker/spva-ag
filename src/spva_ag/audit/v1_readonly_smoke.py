"""Predictor-only smoke replay for hash-pinned SPVA-Ag v1 checkpoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from spva_ag.evaluation.frozen_checkpoint import FrozenCheckpoint, load_frozen_checkpoint


class V1ReadonlySmokeError(ValueError):
    """Raised when the frozen v1 predictor-only smoke cannot be trusted."""


@dataclass(frozen=True)
class CheckpointAuthority:
    authority_id: str
    checkpoint_path: Path
    checkpoint_sha256: str
    normalization_path: Path
    normalization_sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_authority(path: Path, expected: str, label: str) -> str:
    if not path.is_file() or path.is_symlink():
        raise V1ReadonlySmokeError(f"{label} is missing or linked")
    actual = sha256_file(path)
    if actual != expected:
        raise V1ReadonlySmokeError(f"{label} SHA-256 mismatch")
    return actual


def verify_ledger_authority(
    *,
    ledger_path: Path,
    authority_id: str,
    artifact_path: Path,
    repo_root: Path,
) -> str:
    """Verify a local artifact against a path/hash authority in a tracked ledger."""

    ledger = yaml.safe_load(ledger_path.read_text(encoding="utf-8")) or {}
    authorities = ledger.get("authorities") or {}
    authority = authorities.get(authority_id) or {}
    expected_path = (repo_root / str(authority.get("path", ""))).resolve()
    if expected_path != artifact_path.resolve():
        raise V1ReadonlySmokeError("artifact path disagrees with the evidence ledger")
    expected_sha = str(authority.get("sha256", ""))
    actual_sha = sha256_file(artifact_path)
    if len(expected_sha) != 64 or actual_sha != expected_sha:
        raise V1ReadonlySmokeError("artifact SHA-256 disagrees with the evidence ledger")
    return actual_sha


def _require_matching_features(checkpoints: Sequence[FrozenCheckpoint]) -> tuple[list[str], list[str]]:
    if not checkpoints:
        raise V1ReadonlySmokeError("at least one checkpoint authority is required")
    dynamic = list(checkpoints[0].dynamic_features)
    static = list(checkpoints[0].static_features)
    for checkpoint in checkpoints[1:]:
        if list(checkpoint.dynamic_features) != dynamic:
            raise V1ReadonlySmokeError("frozen checkpoints disagree on dynamic feature order")
        if list(checkpoint.static_features) != static:
            raise V1ReadonlySmokeError("frozen checkpoints disagree on static feature order")
    return dynamic, static


def _selected_positions(n_rows: int, sample_count: int) -> np.ndarray:
    if sample_count <= 0:
        raise V1ReadonlySmokeError("sample_count must be positive")
    if n_rows < sample_count:
        raise V1ReadonlySmokeError("sample_count exceeds serving predictor rows")
    return np.linspace(0, n_rows - 1, num=sample_count, dtype=np.int64)


def _replay(
    checkpoint: FrozenCheckpoint,
    dynamic: np.ndarray,
    static: np.ndarray,
) -> np.ndarray:
    dynamic_input = np.asarray(dynamic, dtype=np.float32).copy()
    if checkpoint.disabled_dynamic_fill_values:
        feature_index = {name: index for index, name in enumerate(checkpoint.dynamic_features)}
        for name, value in checkpoint.disabled_dynamic_fill_values.items():
            dynamic_input[:, feature_index[name]] = float(value)
    dynamic_scaled = checkpoint.dynamic_standardizer.transform(dynamic_input)
    static_scaled = checkpoint.static_standardizer.transform(static)
    with torch.no_grad():
        prediction_log = (
            checkpoint.model(
                torch.from_numpy(dynamic_scaled).to(checkpoint.device),
                torch.from_numpy(static_scaled).to(checkpoint.device),
            )
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
    if checkpoint.enforce_monotonic_log_spectrum:
        prediction_log = np.minimum.accumulate(prediction_log, axis=1)
    prediction_log = np.clip(
        prediction_log,
        checkpoint.prediction_log_clip_min,
        checkpoint.prediction_log_clip_max,
    )
    return np.exp(prediction_log).astype(np.float32, copy=False)


def _prediction_digest(positions: np.ndarray, prediction: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(positions, dtype="<i8").tobytes(order="C"))
    digest.update(np.asarray(prediction, dtype="<f4").tobytes(order="C"))
    return digest.hexdigest()


def run_v1_readonly_smoke(
    *,
    model_view_dir: Path,
    samples_sha256: str,
    authorities: Sequence[CheckpointAuthority],
    output_dir: Path,
    sample_count: int = 64,
    device: str = "cpu",
    audit_id: str = "v1_readonly_predictor_smoke",
    parent_inventory_fingerprint: str | None = None,
    checkpoint_authority_manifest_sha256: str | None = None,
) -> dict[str, object]:
    """Replay frozen v1 checkpoints without opening either target store."""

    resolved_output = output_dir.resolve()
    protected_dirs = {model_view_dir.resolve()}
    protected_dirs.update(authority.checkpoint_path.parent.resolve() for authority in authorities)
    protected_dirs.update(authority.normalization_path.parent.resolve() for authority in authorities)
    for protected in protected_dirs:
        if resolved_output == protected or resolved_output.is_relative_to(protected):
            raise V1ReadonlySmokeError(
                "output_dir must be outside model-view and checkpoint authority roots"
            )
    samples_path = model_view_dir / "samples.parquet"
    actual_samples_sha = _verify_authority(
        samples_path,
        samples_sha256,
        "serving samples",
    )

    loaded: list[tuple[CheckpointAuthority, FrozenCheckpoint]] = []
    for authority in authorities:
        _verify_authority(
            authority.checkpoint_path,
            authority.checkpoint_sha256,
            f"{authority.authority_id} checkpoint",
        )
        _verify_authority(
            authority.normalization_path,
            authority.normalization_sha256,
            f"{authority.authority_id} normalization",
        )
        loaded.append(
            (
                authority,
                load_frozen_checkpoint(
                    authority.checkpoint_path,
                    authority.normalization_path,
                    device=device,
                ),
            )
        )

    dynamic_features, static_features = _require_matching_features(
        [checkpoint for _, checkpoint in loaded]
    )
    projected_columns = ["sample_id", *dynamic_features, *static_features]
    samples = pd.read_parquet(samples_path, columns=projected_columns)
    missing = [name for name in projected_columns if name not in samples]
    if missing:
        raise V1ReadonlySmokeError(f"serving samples lack predictor columns: {missing}")
    sample_ids = samples["sample_id"].astype(str)
    if sample_ids.duplicated().any():
        raise V1ReadonlySmokeError("serving sample IDs are not unique")
    positions = _selected_positions(len(samples), sample_count)
    dynamic = samples.iloc[positions][dynamic_features].to_numpy(dtype=np.float32)
    static = samples.iloc[positions][static_features].to_numpy(dtype=np.float32)

    checkpoint_results: list[dict[str, object]] = []
    for authority, checkpoint in loaded:
        first = _replay(checkpoint, dynamic, static)
        second = _replay(checkpoint, dynamic, static)
        if first.shape != (sample_count, len(checkpoint.wavelengths)):
            raise V1ReadonlySmokeError(
                f"{authority.authority_id} produced an unexpected prediction shape"
            )
        if not np.isfinite(first).all():
            raise V1ReadonlySmokeError(
                f"{authority.authority_id} produced non-finite predictions"
            )
        if not np.array_equal(first, second):
            raise V1ReadonlySmokeError(
                f"{authority.authority_id} predictor-only replay is not deterministic"
            )
        checkpoint_results.append(
            {
                "authority_id": authority.authority_id,
                "split_column": checkpoint.split_column,
                "checkpoint_sha256": authority.checkpoint_sha256,
                "normalization_sha256": authority.normalization_sha256,
                "prediction_shape": [int(value) for value in first.shape],
                "prediction_sha256": _prediction_digest(positions, first),
                "repeat_max_abs_difference": 0.0,
                "finite_prediction_count": int(first.size),
                "status": "pass",
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "audit_id": audit_id,
        "status": "pass",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "frozen_v1_predictor_only_checkpoint_smoke",
        "parent_inventory_fingerprint": parent_inventory_fingerprint,
        "checkpoint_authority_manifest_sha256": checkpoint_authority_manifest_sha256,
        "serving_samples": {
            "root_alias": "repo_data",
            "relative_path": "local_model_views/window_275_500/samples.parquet",
            "sha256": actual_samples_sha,
            "row_count": int(len(samples)),
            "projected_column_count": len(projected_columns),
        },
        "sample_selection": {
            "method": "deterministic_evenly_spaced_row_positions",
            "sample_count": sample_count,
            "position_sha256": hashlib.sha256(
                np.asarray(positions, dtype="<i8").tobytes(order="C")
            ).hexdigest(),
        },
        "device": str(device),
        "checkpoint_results": checkpoint_results,
        "declarations": {
            "read_only": True,
            "predictor_columns_only": True,
            "values_parquet_opened": False,
            "observed_mask_parquet_opened": False,
            "split_assignments_opened": False,
            "target_values_read": False,
            "formal_test_targets_read": False,
            "training_performed": False,
            "input_files_modified": False,
            "files_moved_or_deleted": False,
        },
    }
    manifest_path = output_dir / "v1_readonly_smoke_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_path = output_dir / "v1_readonly_smoke_report.md"
    report_path.write_text(
        "\n".join(
            [
                "# Frozen v1 Predictor-Only Smoke",
                "",
                f"- Status: `{manifest['status']}`",
                f"- Serving rows: `{len(samples)}`",
                f"- Selected positions: `{sample_count}`",
                f"- Checkpoints replayed: `{len(checkpoint_results)}`",
                f"- Device: `{device}`",
                "- Target stores opened: `false`",
                "- Training performed: `false`",
                "",
                "This smoke verifies hash-pinned checkpoint loading and deterministic",
                "predictor-only inference. It does not re-evaluate v1 metrics and does not",
                "establish raw-source harmonization reproducibility.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {"manifest": manifest, "manifest_path": manifest_path, "report_path": report_path}


def authorities_from_e01_manifest(
    *,
    manifest: Mapping[str, object],
    repo_root: Path,
) -> list[CheckpointAuthority]:
    try:
        required = manifest["inputs"]["model_root"]["required_files"]  # type: ignore[index]
    except (KeyError, TypeError) as exc:
        raise V1ReadonlySmokeError("E01 manifest lacks frozen model authorities") from exc
    if not isinstance(required, Mapping) or not required:
        raise V1ReadonlySmokeError("E01 manifest has no frozen model authorities")
    authorities: list[CheckpointAuthority] = []
    for authority_id, raw in sorted(required.items()):
        if not isinstance(raw, Mapping):
            raise V1ReadonlySmokeError(f"invalid authority record: {authority_id}")
        checkpoint = raw.get("checkpoint")
        normalization = raw.get("normalization")
        if not isinstance(checkpoint, Mapping) or not isinstance(normalization, Mapping):
            raise V1ReadonlySmokeError(f"incomplete authority record: {authority_id}")
        authorities.append(
            CheckpointAuthority(
                authority_id=str(authority_id),
                checkpoint_path=repo_root / str(checkpoint["display_path"]),
                checkpoint_sha256=str(checkpoint["sha256"]),
                normalization_path=repo_root / str(normalization["display_path"]),
                normalization_sha256=str(normalization["sha256"]),
            )
        )
    return authorities


__all__ = [
    "CheckpointAuthority",
    "V1ReadonlySmokeError",
    "authorities_from_e01_manifest",
    "run_v1_readonly_smoke",
    "sha256_file",
    "verify_ledger_authority",
]
