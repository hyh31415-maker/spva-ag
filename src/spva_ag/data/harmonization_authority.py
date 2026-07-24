from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from spva_ag.data.split_authority import sha256_file


def _repo_path(project_root: Path, value: str) -> Path:
    relative = Path(value)
    if (
        relative.is_absolute()
        or bool(relative.anchor)
        or bool(relative.drive)
        or bool(relative.root)
        or ".." in relative.parts
        or not relative.parts
    ):
        raise ValueError(f"authority path escapes project root: {value}")
    return project_root / relative


def _load_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"manifest must contain a JSON object: {path.name}")
    return payload


def _validate_expected(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    label: str,
) -> None:
    for key, expected_value in expected.items():
        if actual.get(key) != expected_value:
            raise ValueError(f"{label} field mismatch: {key}")


def validate_harmonization_authority(
    project_root: str | Path,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    status = contract.get("status", {})
    if status.get("target_values_accessed") is not False:
        raise ValueError("harmonization authority must declare target_values_accessed=false")

    wide = contract.get("recorded_wide_source", {})
    wide_manifest = _load_json(_repo_path(root, str(wide.get("manifest_path", ""))))
    _validate_expected(
        wide_manifest,
        wide.get("expected", {}),
        label="recorded wide-source manifest",
    )

    validated_artifacts: dict[str, str] = {}
    for name, record in contract.get("local_artifacts", {}).items():
        path = _repo_path(root, str(record.get("path", "")))
        actual = sha256_file(path)
        if actual != record.get("sha256"):
            raise ValueError(f"local artifact SHA256 mismatch: {name}")
        validated_artifacts[str(name)] = actual

    model_manifest_record = contract["local_artifacts"]["model_view_manifest"]
    model_manifest = _load_json(_repo_path(root, str(model_manifest_record["path"])))
    _validate_expected(
        model_manifest,
        contract.get("model_view_manifest_expected", {}),
        label="model-view manifest",
    )

    validated_pipeline: dict[str, str] = {}
    for name, record in contract.get("tracked_pipeline_authorities", {}).items():
        path = _repo_path(root, str(record.get("path", "")))
        actual = sha256_file(path)
        if actual != record.get("sha256"):
            raise ValueError(f"tracked pipeline authority SHA256 mismatch: {name}")
        validated_pipeline[str(name)] = actual

    unresolved = contract.get("unresolved_raw_harmonization", {})
    if not unresolved or any(value != "unavailable" for value in unresolved.values()):
        raise ValueError("all unresolved raw harmonization fields must remain unavailable")

    return {
        "status": "pass",
        "validation_mode": status.get("validation_mode"),
        "target_values_accessed": False,
        "final_boundary_status": status.get("final_boundary_status"),
        "raw_source_reconstruction_status": status.get("raw_source_reconstruction_status"),
        "recorded_wide_source": dict(wide.get("expected", {})),
        "validated_local_artifact_sha256": validated_artifacts,
        "validated_pipeline_authority_sha256": validated_pipeline,
        "unresolved_raw_harmonization": dict(unresolved),
    }


__all__ = ["validate_harmonization_authority"]
