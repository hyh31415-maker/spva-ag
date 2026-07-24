"""Aggregate-only prediction gates for target-free global serving tiles."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spva_ag.serving.v2_global_tile_contract import GlobalServingTile
from spva_ag.training.dataset import SPVAAgServingView


class GlobalServingPreflightError(RuntimeError):
    """Raised when a target-free prediction or determinism gate fails."""


@dataclass(frozen=True)
class PredictionGateResult:
    """Aggregate forward evidence with no persisted prediction rows."""

    evidence: dict[str, Any]
    serving_positions: np.ndarray


def array_sha256(name: str, values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(str(name).encode("utf-8"))
    digest.update(json.dumps(list(array.shape)).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _subset_view(view: SPVAAgServingView, positions: np.ndarray) -> SPVAAgServingView:
    index = np.asarray(positions, dtype=np.int64)
    if index.ndim != 1 or len(index) == 0 or np.any(np.diff(index) <= 0):
        raise GlobalServingPreflightError("serving positions are empty or unordered")
    return SPVAAgServingView(
        samples=view.samples.iloc[index].reset_index(drop=True),
        dynamic=np.asarray(view.dynamic[index], dtype=np.float32),
        static=np.asarray(view.static[index], dtype=np.float32),
        wavelengths=np.asarray(view.wavelengths).copy(),
        dynamic_features=list(view.dynamic_features),
        static_features=list(view.static_features),
        model_view_dir=Path("target_free_global_preflight"),
    )


def run_prediction_gate(
    tile: GlobalServingTile,
    ensemble: Any,
    *,
    batch_size: int,
    require_cuda: bool = True,
) -> PredictionGateResult:
    """Run two byte-identical forwards only on serving-valid target-free rows."""

    if batch_size <= 0:
        raise GlobalServingPreflightError("preflight batch size must be positive")
    if "serving_valid" not in tile.masks:
        raise GlobalServingPreflightError("tile lacks serving-valid mask")
    serving = np.asarray(tile.masks["serving_valid"], dtype=bool)
    if serving.shape != (len(tile.view.samples),):
        raise GlobalServingPreflightError("serving-valid mask shape drifted")
    positions = np.flatnonzero(serving).astype(np.int64)
    subset = _subset_view(tile.view, positions)
    device = torch.device(getattr(ensemble, "device", "cpu"))
    if require_cuda and device.type != "cuda":
        raise GlobalServingPreflightError("real-source preflight requires CUDA")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    first = np.asarray(
        ensemble.predict_linear(subset, batch_size=int(batch_size)), dtype=np.float32
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    second = np.asarray(
        ensemble.predict_linear(subset, batch_size=int(batch_size)), dtype=np.float32
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    expected_shape = (len(positions), len(subset.wavelengths))
    if first.shape != expected_shape or second.shape != expected_shape:
        raise GlobalServingPreflightError("prediction shape drifted")
    if not np.isfinite(first).all() or np.any(first <= 0.0):
        raise GlobalServingPreflightError("prediction is nonfinite or nonpositive")
    first_sha256 = array_sha256("prediction_linear", first)
    second_sha256 = array_sha256("prediction_linear", second)
    if first_sha256 != second_sha256 or not np.array_equal(first, second):
        raise GlobalServingPreflightError("repeat prediction is not byte deterministic")
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    device_name = (
        str(torch.cuda.get_device_name(device)) if device.type == "cuda" else "cpu-test-only"
    )
    evidence = {
        "tile_id": tile.tile_id,
        "grid_shape": list(tile.grid_shape),
        "total_rows": len(tile.view.samples),
        "serving_valid_rows": len(positions),
        "prediction_rows": len(first),
        "wavelength_count": first.shape[1],
        "prediction_sha256": first_sha256,
        "repeat_prediction_sha256": second_sha256,
        "repeat_byte_identical": True,
        "prediction_min": float(np.min(first)),
        "prediction_median": float(np.median(first)),
        "prediction_max": float(np.max(first)),
        "dynamic_sha256": array_sha256("dynamic", subset.dynamic),
        "static_sha256": array_sha256("static", subset.static),
        "sample_id_sha256": array_sha256(
            "sample_id_utf8",
            np.asarray(subset.samples["sample_id"].astype(str), dtype="S"),
        ),
        "device_type": device.type,
        "device_name": device_name,
        "cuda_peak_memory_allocated_bytes": peak_memory,
        "predictions_persisted": False,
        "target_values_read": False,
        "formal_test_values_read": False,
    }
    return PredictionGateResult(evidence=evidence, serving_positions=positions)


__all__ = [
    "GlobalServingPreflightError",
    "PredictionGateResult",
    "array_sha256",
    "run_prediction_gate",
]
