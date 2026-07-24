"""Support-aware inner-selection evidence for corrective paper comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spva_ag.evaluation.method_paper import (
    MethodPaperOuterValidation,
    native_support_class_labels,
)
from spva_ag.training.method_paper import (
    MethodPaperRuntimeError,
    PreparedMethodPaperData,
    sha256_file,
)


CORRECTIVE_INNER_RESULT_STATUS = (
    "method_paper_corrective_inner_comparison_evidence_completed_valid"
)


def build_inner_selection_authority(
    data: PreparedMethodPaperData,
    *,
    split_path: str | Path,
    manifest_sha256: str,
    split_sha256: str,
) -> MethodPaperOuterValidation:
    """Project prepared train-only data to the frozen inner-selection role."""

    split_file = Path(split_path)
    if sha256_file(split_file) != str(split_sha256):
        raise MethodPaperRuntimeError("inner comparison split hash mismatch")
    split = pd.read_parquet(
        split_file,
        columns=["sample_id", "quotient_leakage_component_id"],
    )
    split_ids = split["sample_id"].astype(str)
    sample_ids = data.samples["sample_id"].astype(str)
    if split_ids.duplicated().any() or set(split_ids) != set(sample_ids):
        raise MethodPaperRuntimeError("inner comparison split IDs drifted")
    aligned = split.assign(sample_id=split_ids).set_index("sample_id").loc[sample_ids]
    positions = np.asarray(data.split.selection_positions, dtype=np.int64)
    observed = np.asarray(data.observed_mask[positions], dtype=bool)
    if len(positions) == 0 or int(observed.sum()) == 0:
        raise MethodPaperRuntimeError("inner comparison selection support is empty")
    return MethodPaperOuterValidation(
        samples=data.samples.iloc[positions].reset_index(drop=True),
        raw_dynamic=np.asarray(data.dynamic[positions], dtype=np.float32),
        raw_static=np.asarray(data.static[positions], dtype=np.float32),
        values=np.asarray(data.values[positions], dtype=np.float32),
        observed_mask=observed,
        wavelengths=np.asarray(data.wavelengths, dtype=np.float32),
        sample_weights=np.asarray(data.sample_weights[positions], dtype=np.float64),
        component_ids=aligned["quotient_leakage_component_id"]
        .astype(str)
        .to_numpy()[positions],
        native_support_classes=native_support_class_labels(observed),
        manifest_sha256=str(manifest_sha256),
        split_sha256=str(split_sha256),
    )


def load_native_mean_prediction(
    artifact_path: str | Path,
    *,
    expected_sha256: str,
    wavelengths: np.ndarray,
    rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and broadcast the native-observed fit-fold mean spectrum."""

    path = Path(artifact_path)
    if sha256_file(path) != str(expected_sha256):
        raise MethodPaperRuntimeError("native mean artifact hash mismatch")
    with np.load(path, allow_pickle=False) as artifact:
        mean_log = np.asarray(artifact["mean_log"], dtype=np.float32)
        artifact_wavelengths = np.asarray(
            artifact["wavelengths_nm"], dtype=np.float32
        )
    expected_wavelengths = np.asarray(wavelengths, dtype=np.float32)
    if mean_log.shape != expected_wavelengths.shape or not np.array_equal(
        artifact_wavelengths, expected_wavelengths
    ):
        raise MethodPaperRuntimeError("native mean wavelength contract drifted")
    if not np.all(np.isfinite(mean_log)):
        raise MethodPaperRuntimeError("native mean contains nonfinite values")
    prediction = np.broadcast_to(mean_log.reshape(1, -1), (int(rows), len(mean_log)))
    return mean_log, np.asarray(prediction, dtype=np.float32).copy()


def reconstruct_native_pca_ridge_prediction(
    artifact_path: str | Path,
    *,
    expected_sha256: str,
    data: PreparedMethodPaperData,
    clip: tuple[float, float],
) -> np.ndarray:
    """Reconstruct inner-selection log spectra from the path-free PCA artifact."""

    path = Path(artifact_path)
    if sha256_file(path) != str(expected_sha256):
        raise MethodPaperRuntimeError("native PCA--Ridge artifact hash mismatch")
    with np.load(path, allow_pickle=False) as artifact:
        coefficient = np.asarray(artifact["ridge_coef"], dtype=np.float32)
        intercept = np.asarray(artifact["ridge_intercept"], dtype=np.float32)
        mean_log = np.asarray(artifact["pca_mean_log"], dtype=np.float32)
        components = np.asarray(artifact["pca_components"], dtype=np.float32)
        artifact_wavelengths = np.asarray(
            artifact["wavelengths_nm"], dtype=np.float32
        )
    predictors = np.concatenate([data.dynamic, data.static], axis=1)
    rank = components.shape[0]
    if (
        components.shape != (24, 226)
        or coefficient.shape != (rank, predictors.shape[1])
        or intercept.shape != (rank,)
        or mean_log.shape != (226,)
        or not np.array_equal(artifact_wavelengths, data.wavelengths)
    ):
        raise MethodPaperRuntimeError("native PCA--Ridge artifact shape drifted")
    arrays = (coefficient, intercept, mean_log, components)
    if any(not np.all(np.isfinite(value)) for value in arrays):
        raise MethodPaperRuntimeError("native PCA--Ridge artifact is nonfinite")
    selection = np.asarray(data.split.selection_positions, dtype=np.int64)
    scores = predictors[selection] @ coefficient.T + intercept.reshape(1, -1)
    prediction = mean_log.reshape(1, -1) + scores @ components
    prediction = np.clip(prediction, float(clip[0]), float(clip[1]))
    if prediction.shape != (len(selection), 226) or not np.all(
        np.isfinite(prediction)
    ):
        raise MethodPaperRuntimeError("native PCA--Ridge prediction is invalid")
    return np.asarray(prediction, dtype=np.float32)


def validate_comparison_completion(
    path: str | Path,
    *,
    expected_status: str,
    expected_experiment: str,
    expected_protocol_sha256: str,
    expected_code_commit: str,
    expected_seed: int | None,
) -> dict[str, Any]:
    """Validate one private completion record without retaining its path."""

    completion_path = Path(path)
    payload = json.loads(completion_path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise MethodPaperRuntimeError("comparison completion is not a JSON object")
    if (
        payload.get("status") != expected_status
        or payload.get("experiment_id") != expected_experiment
        or payload.get("protocol_sha256") != expected_protocol_sha256
    ):
        raise MethodPaperRuntimeError("comparison completion binding drifted")
    provenance = dict(payload.get("provenance", {}))
    if provenance.get("code_commit") != expected_code_commit:
        raise MethodPaperRuntimeError("comparison completion code commit drifted")
    if expected_seed is not None and int(payload.get("seed", -1)) != int(
        expected_seed
    ):
        raise MethodPaperRuntimeError("comparison completion seed drifted")
    forbidden = {
        "outer_validation_rows": 0,
        "formal_test_rows": 0,
        "e16_run": False,
        "e23_run": False,
    }
    if any(payload.get(key) != value for key, value in forbidden.items()):
        raise MethodPaperRuntimeError("comparison completion safety drifted")
    return payload


__all__ = [
    "CORRECTIVE_INNER_RESULT_STATUS",
    "build_inner_selection_authority",
    "load_native_mean_prediction",
    "reconstruct_native_pca_ridge_prediction",
    "validate_comparison_completion",
]
