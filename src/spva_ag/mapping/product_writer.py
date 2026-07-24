from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray as xr

from spva_ag.models.spva_ag_v1 import (
    DEFAULT_GATE_QC_FEATURES,
    SPVA_AG_V1_PREDICTION_LOG_CLIP,
    apply_modis_reliability_gate,
    build_spva_ag_v1,
)
from spva_ag.training.transforms import inverse_log_predictions

GRID_DIMS: tuple[str, ...] = ("month", "depth_m", "lat", "lon")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _open_dataset(path: Path) -> xr.Dataset:
    errors = []
    for engine in ("h5netcdf", None, "netcdf4", "scipy"):
        try:
            if engine:
                return xr.open_dataset(path, engine=engine, decode_times=False).load()
            return xr.open_dataset(path, decode_times=False).load()
        except Exception as exc:  # noqa: BLE001 - report all backend attempts together.
            errors.append(f"{engine or 'default'}={type(exc).__name__}: {exc}")
    raise OSError(f"Could not open NetCDF {path}: {' | '.join(errors)}")


def _missing_package(
    *,
    report_dir: Path,
    product_candidate: str,
    command: str,
    blockers: list[str],
    paths: dict[str, Path],
) -> dict[str, Path]:
    lines = [
        "# SPVA-Ag Product Candidate Blocker Report",
        "",
        f"- product_candidate: {product_candidate}",
        f"- command: `{command}`",
    ]
    for name, path in paths.items():
        lines.append(f"- {name}: `{path.as_posix()}`")
    for blocker in blockers:
        lines.append(f"- blocker: {blocker}")
    lines.extend(["", "Product NetCDF generation cannot proceed until blockers are resolved.", ""])
    return {
        "blocker_report": _write_text(
            report_dir / "spva_ag_product_candidate_blocker_report.md",
            "\n".join(lines),
        )
    }


def _grid_shape(ds: xr.Dataset) -> tuple[int, ...]:
    return tuple(int(ds.sizes[dim]) for dim in GRID_DIMS)


def _feature_array(ds: xr.Dataset, feature: str) -> np.ndarray | None:
    if feature in ds.data_vars:
        return np.asarray(ds[feature].values, dtype=np.float32)
    if feature in ds.coords and feature in GRID_DIMS:
        axis = GRID_DIMS.index(feature)
        shape = [1] * len(GRID_DIMS)
        shape[axis] = int(ds.sizes[feature])
        values = np.asarray(ds[feature].values, dtype=np.float32).reshape(shape)
        return np.broadcast_to(values, _grid_shape(ds)).copy()
    return None


def _feature_stack(ds: xr.Dataset, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    arrays = []
    missing = []
    for feature in features:
        array = _feature_array(ds, feature)
        if array is None:
            missing.append(feature)
        else:
            arrays.append(array)
    if missing:
        raise ValueError(f"Feature cube missing required variable(s): {missing}")
    reference_shape = arrays[0].shape
    if any(array.shape != reference_shape for array in arrays):
        raise ValueError("All feature variables must share the same grid dimensions")
    grid = np.stack(arrays, axis=-1)
    finite = np.isfinite(grid).all(axis=-1)
    return grid.reshape(-1, len(features)), finite.reshape(-1)


def _standardize(values: np.ndarray, norm: dict[str, Any], key: str) -> np.ndarray:
    block = norm[key]
    medians = np.asarray(block["median"], dtype=np.float32).reshape(1, -1)
    means = np.asarray(block["mean"], dtype=np.float32).reshape(1, -1)
    scales = np.asarray(block["scale"], dtype=np.float32).reshape(1, -1)
    safe_scales = np.where(np.isfinite(scales) & (scales > 1.0e-6), scales, 1.0)
    filled = np.where(np.isfinite(values), values, medians)
    return np.nan_to_num((filled - means) / safe_scales, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32
    )


def _predict_product(
    model: torch.nn.Module,
    dynamic: np.ndarray,
    static: np.ndarray,
    valid: np.ndarray,
    *,
    batch_size: int,
    enforce_monotonic: bool,
    clip_min: float,
    clip_max: float,
) -> np.ndarray:
    n_rows = dynamic.shape[0]
    n_wavelengths = int(model.config.n_wavelengths)  # type: ignore[attr-defined]
    out = np.full((n_rows, n_wavelengths), np.nan, dtype=np.float32)
    positions = np.flatnonzero(valid)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(positions), int(batch_size)):
            idx = positions[start : start + int(batch_size)]
            pred = model(
                torch.from_numpy(dynamic[idx]),
                torch.from_numpy(static[idx]),
            ).detach().cpu().numpy()
            if bool(enforce_monotonic):
                pred = np.minimum.accumulate(pred, axis=1)
            pred = np.clip(pred, float(clip_min), float(clip_max))
            out[idx] = inverse_log_predictions(pred).astype(np.float32)
    return out


def _grid_coords(ds: xr.Dataset) -> dict[str, Any]:
    return {dim: ds[dim].values for dim in GRID_DIMS}


def _qc_variable(ds: xr.Dataset, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name in ds.data_vars:
        return np.asarray(ds[name].values)
    return np.full(shape, np.nan, dtype=np.float32)


def _modis_reliability(ds: xr.Dataset, shape: tuple[int, ...]) -> np.ndarray:
    if "modis_reliability" in ds.data_vars:
        return np.asarray(ds["modis_reliability"].values, dtype=np.float32)
    if "depth_m" not in ds.coords or not all(feature in ds.data_vars for feature in DEFAULT_GATE_QC_FEATURES):
        return np.full(shape, np.nan, dtype=np.float32)
    depth = np.broadcast_to(np.asarray(ds["depth_m"].values, dtype=np.float32).reshape(1, -1, 1, 1), shape)
    qc = np.stack([np.asarray(ds[feature].values, dtype=np.float32) for feature in DEFAULT_GATE_QC_FEATURES], axis=-1)
    gate = apply_modis_reliability_gate(
        torch.from_numpy(depth.reshape(-1).astype(np.float32)),
        torch.from_numpy(qc.reshape(-1, len(DEFAULT_GATE_QC_FEATURES)).astype(np.float32)),
    )
    return gate.detach().cpu().numpy().reshape(shape).astype(np.float32)


def _write_manifest(
    path: Path,
    *,
    product_candidate: str,
    command: str,
    feature_cube: Path,
    checkpoint: Path,
    normalization: Path,
    product_path: Path,
    n_valid: int,
    n_total: int,
    prediction_log_clip: tuple[float, float],
) -> Path:
    payload = {
        "product_candidate": product_candidate,
        "created_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "command": command,
        "feature_cube": feature_cube.as_posix(),
        "feature_cube_sha256": _sha256(feature_cube),
        "checkpoint": checkpoint.as_posix(),
        "checkpoint_sha256": _sha256(checkpoint),
        "normalization": normalization.as_posix(),
        "normalization_sha256": _sha256(normalization),
        "output_product": product_path.as_posix(),
        "output_product_sha256": _sha256(product_path),
        "n_valid_cells": int(n_valid),
        "n_total_cells": int(n_total),
        "postprocessing_order": ["monotonic_projection", "log_clip"],
        "prediction_log_clip": list(prediction_log_clip),
        "storage_rule": "Generated product artifacts remain under ignored local storage.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def build_spva_ag_product_candidate(
    feature_cube_path: str | Path,
    checkpoint_path: str | Path,
    normalization_path: str | Path,
    product_path: str | Path,
    report_dir: str | Path,
    *,
    command: str,
    product_candidate: str,
    batch_size: int = 4096,
    enforce_monotonic: bool = True,
    prediction_log_clip_min: float = SPVA_AG_V1_PREDICTION_LOG_CLIP[0],
    prediction_log_clip_max: float = SPVA_AG_V1_PREDICTION_LOG_CLIP[1],
) -> dict[str, Path]:
    feature_cube = Path(feature_cube_path)
    checkpoint = Path(checkpoint_path)
    normalization = Path(normalization_path)
    product = Path(product_path)
    reports = Path(report_dir)
    requested_clip = (float(prediction_log_clip_min), float(prediction_log_clip_max))
    if not bool(enforce_monotonic):
        raise ValueError(
            "SPVA-Ag v1 product writer requires frozen monotonic_projection before log_clip"
        )
    if requested_clip != SPVA_AG_V1_PREDICTION_LOG_CLIP:
        raise ValueError(
            "SPVA-Ag v1 product writer requires frozen prediction_log_clip "
            f"{SPVA_AG_V1_PREDICTION_LOG_CLIP}, got {requested_clip}"
        )
    missing = []
    path_map = {
        "feature_cube": feature_cube,
        "checkpoint": checkpoint,
        "normalization": normalization,
    }
    if not feature_cube.exists():
        missing.append("feature_cube_missing")
    if not checkpoint.exists():
        missing.append("checkpoint_missing")
    if not normalization.exists():
        missing.append("normalization_missing")
    if missing:
        return _missing_package(
            report_dir=reports,
            product_candidate=product_candidate,
            command=command,
            blockers=missing,
            paths=path_map,
        )

    norm = _load_json(normalization)
    dynamic_features = list(norm["dynamic_features"])
    static_features = list(norm["static_features"])
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    checkpoint_config = ck.get("config")
    if not isinstance(checkpoint_config, dict):
        raise ValueError(
            "SPVA-Ag v1 product writer requires checkpoint-native postprocessing metadata"
        )
    checkpoint_clip = (
        float(checkpoint_config.get("prediction_log_clip_min", float("nan"))),
        float(checkpoint_config.get("prediction_log_clip_max", float("nan"))),
    )
    if (
        not bool(checkpoint_config.get("enforce_monotonic_log_spectrum", False))
        or checkpoint_clip != SPVA_AG_V1_PREDICTION_LOG_CLIP
    ):
        raise ValueError(
            "SPVA-Ag v1 checkpoint postprocessing metadata does not match frozen "
            f"monotonic_projection then prediction_log_clip {SPVA_AG_V1_PREDICTION_LOG_CLIP}; "
            f"got monotonic={checkpoint_config.get('enforce_monotonic_log_spectrum')!r}, "
            f"clip={checkpoint_clip}"
        )
    model = build_spva_ag_v1(ck.get("model_config", {}))
    model.load_state_dict(ck["model_state_dict"])
    ds = _open_dataset(feature_cube)
    missing_dims = [dim for dim in GRID_DIMS if dim not in ds.dims]
    if missing_dims:
        return _missing_package(
            report_dir=reports,
            product_candidate=product_candidate,
            command=command,
            blockers=[f"feature_cube_missing_dimension_{dim}" for dim in missing_dims],
            paths=path_map,
        )

    dynamic_raw, dynamic_valid = _feature_stack(ds, dynamic_features)
    static_raw, static_valid = _feature_stack(ds, static_features)
    valid = dynamic_valid & static_valid
    dynamic = _standardize(dynamic_raw, norm, "dynamic")
    static = _standardize(static_raw, norm, "static")
    pred = _predict_product(
        model,
        dynamic,
        static,
        valid,
        batch_size=int(batch_size),
        enforce_monotonic=True,
        clip_min=float(prediction_log_clip_min),
        clip_max=float(prediction_log_clip_max),
    )
    grid_shape = _grid_shape(ds)
    wavelengths = np.asarray(ck.get("wavelengths", list(range(275, 501))), dtype=np.int32)
    ag = pred.reshape(grid_shape + (len(wavelengths),))
    coords = {**_grid_coords(ds), "wavelength_nm": wavelengths}
    product_ds = xr.Dataset(
        data_vars={
            "ag_mean": (GRID_DIMS + ("wavelength_nm",), ag),
            "valid_prediction_mask": (GRID_DIMS, valid.reshape(grid_shape)),
            "modis_reliability": (GRID_DIMS, _modis_reliability(ds, grid_shape)),
            "gapfill_level": (GRID_DIMS, _qc_variable(ds, "satellite_gapfill_level", grid_shape)),
            "high_risk_gapfill": (
                GRID_DIMS,
                _qc_variable(ds, "satellite_high_risk_gapfill_flag", grid_shape),
            ),
            "domain_class": (GRID_DIMS, _qc_variable(ds, "domain_class", grid_shape)),
        },
        coords=coords,
        attrs={
            "product_candidate": product_candidate,
            "model_name": "SPVA-Ag",
            "model_version": "v1.0",
            "architecture_id": "spva_ag_v1_surface_protected_vertical_adapter",
            "target_window_nm": "275-500",
            "postprocessing_order": "monotonic_projection_then_log_clip",
            "prediction_log_clip": json.dumps(list(requested_clip)),
            "storage_rule": "Generated local product; do not commit.",
        },
    )
    if "domain_class" in ds.data_vars:
        product_ds["domain_class"].attrs.update(dict(ds["domain_class"].attrs))
    product.parent.mkdir(parents=True, exist_ok=True)
    product_ds.to_netcdf(product, engine="h5netcdf")
    product_ds.close()
    ds.close()
    reports.mkdir(parents=True, exist_ok=True)
    manifest = _write_manifest(
        reports / "spva_ag_product_candidate_manifest.json",
        product_candidate=product_candidate,
        command=command,
        feature_cube=feature_cube,
        checkpoint=checkpoint,
        normalization=normalization,
        product_path=product,
        n_valid=int(valid.sum()),
        n_total=int(valid.size),
        prediction_log_clip=requested_clip,
    )
    report = _write_text(
        reports / "spva_ag_product_candidate_report.md",
        "\n".join(
            [
                "# SPVA-Ag Product Candidate Report",
                "",
                f"- product_candidate: {product_candidate}",
                f"- output_product: `{product.as_posix()}`",
                f"- n_valid_cells: {int(valid.sum())}",
                f"- n_total_cells: {int(valid.size)}",
                "- postprocessing_order: monotonic_projection_then_log_clip",
                f"- prediction_log_clip: {list(requested_clip)}",
                "- status: success",
                "",
            ]
        ),
    )
    return {"product": product, "manifest": manifest, "run_report": report}


__all__ = ["build_spva_ag_product_candidate"]
