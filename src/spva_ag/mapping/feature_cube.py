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
    DEFAULT_DYNAMIC_FEATURES,
    DEFAULT_GATE_QC_FEATURES,
    DEFAULT_OPTICAL_FEATURES,
    DEFAULT_STATIC_FEATURES,
    apply_modis_reliability_gate,
)

GRID_DIMS: tuple[str, ...] = ("month", "depth_m", "lat", "lon")
SEASON_FEATURES: tuple[str, ...] = (
    "season_sin",
    "season_cos",
    "season2_sin",
    "season2_cos",
    "season3_sin",
    "season3_cos",
)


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


def _write_blocker_report(
    *,
    report_dir: Path,
    cube_name: str,
    command: str,
    serving_covariates: Path,
    output_cube: Path,
    blockers: list[str],
) -> dict[str, Path]:
    lines = [
        "# Global Feature Cube Blocker Report",
        "",
        f"- cube_name: {cube_name}",
        f"- command: `{command}`",
        f"- serving_covariates: `{serving_covariates.as_posix()}`",
        f"- output_cube: `{output_cube.as_posix()}`",
    ]
    for blocker in blockers:
        lines.append(f"- blocker: {blocker}")
    lines.extend(["", "Feature cube generation cannot proceed until blockers are resolved.", ""])
    return {
        "blocker_report": _write_text(
            report_dir / "global_feature_cube_blocker_report.md",
            "\n".join(lines),
        )
    }


def _open_serving_covariates(path: Path) -> xr.Dataset:
    errors = []
    for engine in ("h5netcdf", None, "netcdf4", "scipy"):
        try:
            if engine:
                return xr.open_dataset(path, engine=engine, decode_times=False).load()
            return xr.open_dataset(path, decode_times=False).load()
        except Exception as exc:  # noqa: BLE001 - all attempts are summarized for the blocker report.
            errors.append(f"{engine or 'default'}={type(exc).__name__}: {exc}")
    raise OSError(" | ".join(errors))


def _normalize_grid_dims(ds: xr.Dataset) -> xr.Dataset:
    if "depth_m" not in ds.dims and "depth" in ds.dims:
        out = ds.drop_vars("depth_m") if "depth_m" in ds.variables else ds
        return out.rename({"depth": "depth_m"})
    return ds


def _reference_grid(ds: xr.Dataset) -> xr.DataArray:
    coords = {dim: ds.coords[dim] for dim in GRID_DIMS}
    shape = tuple(int(ds.sizes[dim]) for dim in GRID_DIMS)
    return xr.DataArray(np.zeros(shape, dtype=np.float32), coords=coords, dims=GRID_DIMS)


def _as_grid(ds: xr.Dataset, name: str, blockers: list[str]) -> xr.DataArray | None:
    if name not in ds:
        blockers.append(f"serving_covariates_missing_variable_{name}")
        return None
    return _to_grid(ds[name], ds).astype("float32")


def _to_grid(values: xr.DataArray, ds: xr.Dataset) -> xr.DataArray:
    unknown_dims = [dim for dim in values.dims if dim not in GRID_DIMS]
    if unknown_dims:
        raise ValueError(f"Variable {values.name or '<unnamed>'} has unsupported dimension(s): {unknown_dims}")
    return values.broadcast_like(_reference_grid(ds)).transpose(*GRID_DIMS)


def _grid_from_1d(ds: xr.Dataset, dim: str, values: np.ndarray) -> xr.DataArray:
    base = xr.DataArray(
        np.asarray(values, dtype=np.float32).reshape(int(ds.sizes[dim])),
        coords={dim: ds.coords[dim]},
        dims=(dim,),
    )
    return base.broadcast_like(_reference_grid(ds)).transpose(*GRID_DIMS).astype("float32")


def _season_feature(ds: xr.Dataset, name: str) -> xr.DataArray:
    month = np.asarray(ds.coords["month"].values, dtype=np.float32)
    phase = 2.0 * np.pi * (np.clip(month, 1.0, 12.0) - 1.0) / 12.0
    if name == "season_sin":
        values = np.sin(phase)
    elif name == "season_cos":
        values = np.cos(phase)
    elif name == "season2_sin":
        values = np.sin(2.0 * phase)
    elif name == "season2_cos":
        values = np.cos(2.0 * phase)
    elif name == "season3_sin":
        values = np.sin(3.0 * phase)
    elif name == "season3_cos":
        values = np.cos(3.0 * phase)
    else:
        raise KeyError(name)
    return _grid_from_1d(ds, "month", values)


def _depth_grid(ds: xr.Dataset) -> xr.DataArray:
    depth = np.asarray(ds.coords["depth_m"].values, dtype=np.float32)
    return _grid_from_1d(ds, "depth_m", depth)


def _log1p_depth_grid(ds: xr.Dataset) -> xr.DataArray:
    return xr.apply_ufunc(np.log1p, _depth_grid(ds).clip(min=0.0)).astype("float32")


def _gapfill_flag(ds: xr.Dataset, blockers: list[str]) -> xr.DataArray | None:
    if "satellite_high_risk_gapfill_flag" in ds:
        return _to_grid(ds["satellite_high_risk_gapfill_flag"], ds).astype("float32")
    level = _as_grid(ds, "satellite_gapfill_level", blockers)
    if level is None:
        return None
    return xr.where(level >= 2.0, 1.0, 0.0).astype("float32")


def _qc_grid(ds: xr.Dataset, name: str, blockers: list[str]) -> xr.DataArray | None:
    if name == "satellite_high_risk_gapfill_flag":
        return _gapfill_flag(ds, blockers)
    return _as_grid(ds, name, blockers)


def _optical_grid(ds: xr.Dataset, name: str, blockers: list[str]) -> xr.DataArray | None:
    if name in ds:
        return _to_grid(ds[name], ds).astype("float32")
    if name == "log_kd490_surface" and "kd490_surface" in ds:
        raw = _to_grid(ds["kd490_surface"], ds).clip(min=1.0e-8)
        return xr.apply_ufunc(np.log, raw).astype("float32")
    if name == "log1p_par_surface" and "par_surface" in ds:
        raw = _to_grid(ds["par_surface"], ds).clip(min=0.0)
        return xr.apply_ufunc(np.log1p, raw).astype("float32")
    blockers.append(f"serving_covariates_missing_variable_{name}")
    return None


def _modis_reliability(ds: xr.Dataset, blockers: list[str]) -> xr.DataArray | None:
    qc_arrays = []
    for name in DEFAULT_GATE_QC_FEATURES:
        value = _qc_grid(ds, name, blockers)
        if value is None:
            return None
        qc_arrays.append(np.asarray(value.values, dtype=np.float32))
    depth = np.asarray(_depth_grid(ds).values, dtype=np.float32)
    qc = np.stack(qc_arrays, axis=-1)
    gate = apply_modis_reliability_gate(
        torch.from_numpy(depth.reshape(-1).astype(np.float32)),
        torch.from_numpy(qc.reshape(-1, len(DEFAULT_GATE_QC_FEATURES)).astype(np.float32)),
    )
    values = gate.detach().cpu().numpy().reshape(depth.shape).astype(np.float32)
    return xr.DataArray(values, coords=_reference_grid(ds).coords, dims=GRID_DIMS)


def _base_dynamic_feature(ds: xr.Dataset, name: str, blockers: list[str]) -> xr.DataArray | None:
    if name in SEASON_FEATURES:
        return _season_feature(ds, name)
    if name == "depth_m":
        return _depth_grid(ds)
    if name == "log1p_depth":
        return _log1p_depth_grid(ds)
    return _as_grid(ds, name, blockers)


def _static_feature(ds: xr.Dataset, name: str, blockers: list[str]) -> xr.DataArray | None:
    if name == "log1p_bottom_depth":
        bottom = _as_grid(ds, "bottom_depth", blockers)
        if bottom is None:
            return None
        return xr.apply_ufunc(np.log1p, bottom.clip(min=0.0)).astype("float32")
    if name in {"bottom_depth_smooth_5deg", "bottom_depth_smooth_10deg"}:
        if name in ds:
            return _to_grid(ds[name], ds).astype("float32")
        bottom = _as_grid(ds, "bottom_depth", blockers)
        return None if bottom is None else bottom.astype("float32")
    if name == "log1p_distance_to_coast_clipped":
        distance = _as_grid(ds, "distance_to_coast_km", blockers)
        if distance is None:
            return None
        return xr.apply_ufunc(np.log1p, distance.clip(min=0.0, max=3000.0)).astype("float32")
    if name.startswith("coastalness_"):
        distance = _as_grid(ds, "distance_to_coast_km", blockers)
        if distance is None:
            return None
        scale = float(name.split("_")[1].replace("km", ""))
        return xr.apply_ufunc(np.exp, -distance.clip(min=0.0) / scale).astype("float32")
    if name == "shelfness_continuous":
        bottom = _as_grid(ds, "bottom_depth", blockers)
        if bottom is None:
            return None
        log_bottom = xr.apply_ufunc(np.log1p, bottom.clip(min=0.0))
        value = 1.0 / (1.0 + xr.apply_ufunc(np.exp, (log_bottom - np.log(500.0)) / 0.55))
        return value.astype("float32")
    return _as_grid(ds, name, blockers)


def _feature_dataset(ds: xr.Dataset) -> tuple[xr.Dataset | None, list[str]]:
    blockers: list[str] = []
    missing_dims = [dim for dim in GRID_DIMS if dim not in ds.dims or dim not in ds.coords]
    if missing_dims:
        return None, [f"serving_covariates_missing_dimension_{dim}" for dim in missing_dims]

    variables: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    gate = _modis_reliability(ds, blockers)
    if gate is None:
        return None, sorted(set(blockers))

    for name in DEFAULT_DYNAMIC_FEATURES:
        if name == "depth_m":
            continue
        if name.startswith("gated_"):
            if name in ds:
                value = _to_grid(ds[name], ds).astype("float32")
            else:
                optical_name = name.removeprefix("gated_")
                optical = _optical_grid(ds, optical_name, blockers)
                if optical is None:
                    continue
                optical = optical.where(np.isfinite(optical) | (gate > 0.0), 0.0)
                value = (optical * gate).astype("float32")
        else:
            value = _base_dynamic_feature(ds, name, blockers)
            if value is None:
                continue
        variables[name] = (GRID_DIMS, np.asarray(value.values, dtype=np.float32))

    for name in DEFAULT_STATIC_FEATURES:
        value = _static_feature(ds, name, blockers)
        if value is not None:
            variables[name] = (GRID_DIMS, np.asarray(value.values, dtype=np.float32))

    for name in DEFAULT_GATE_QC_FEATURES:
        value = _qc_grid(ds, name, blockers)
        if value is not None:
            variables[name] = (GRID_DIMS, np.asarray(value.values, dtype=np.float32))

    variables["modis_reliability"] = (GRID_DIMS, np.asarray(gate.values, dtype=np.float32))
    if "domain_class" in ds:
        variables["domain_class"] = (
            GRID_DIMS,
            np.asarray(_to_grid(ds["domain_class"], ds).values, dtype=np.float32),
        )

    if blockers:
        return None, sorted(set(blockers))
    return xr.Dataset(data_vars=variables, coords={dim: ds.coords[dim] for dim in GRID_DIMS}), []


def _write_manifest(
    path: Path,
    *,
    cube_name: str,
    command: str,
    serving_covariates: Path,
    feature_cube: Path,
    n_cells: int,
    variable_count: int,
) -> Path:
    payload = {
        "cube_name": cube_name,
        "created_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "command": command,
        "serving_covariates": serving_covariates.as_posix(),
        "serving_covariates_sha256": _sha256(serving_covariates),
        "feature_cube": feature_cube.as_posix(),
        "feature_cube_sha256": _sha256(feature_cube),
        "grid_dims": list(GRID_DIMS),
        "n_cells": int(n_cells),
        "variable_count": int(variable_count),
        "storage_rule": "Generated feature cube remains under ignored local storage.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def build_global_feature_cube(
    serving_covariates_path: str | Path,
    output_cube_path: str | Path,
    report_dir: str | Path,
    *,
    command: str,
    cube_name: str,
) -> dict[str, Path]:
    serving_covariates = Path(serving_covariates_path)
    output_cube = Path(output_cube_path)
    reports = Path(report_dir)
    if not serving_covariates.exists():
        return _write_blocker_report(
            report_dir=reports,
            cube_name=cube_name,
            command=command,
            serving_covariates=serving_covariates,
            output_cube=output_cube,
            blockers=["serving_covariates_missing"],
        )

    try:
        source = _normalize_grid_dims(_open_serving_covariates(serving_covariates))
    except Exception as exc:  # noqa: BLE001 - make local blocker report instead of crashing the chain.
        return _write_blocker_report(
            report_dir=reports,
            cube_name=cube_name,
            command=command,
            serving_covariates=serving_covariates,
            output_cube=output_cube,
            blockers=[f"serving_covariates_open_failed: {type(exc).__name__}: {exc}"],
        )

    try:
        feature_ds, blockers = _feature_dataset(source)
        if feature_ds is None:
            return _write_blocker_report(
                report_dir=reports,
                cube_name=cube_name,
                command=command,
                serving_covariates=serving_covariates,
                output_cube=output_cube,
                blockers=blockers,
            )
        feature_ds.attrs.update(
            {
                "cube_name": cube_name,
                "source_serving_covariates": serving_covariates.as_posix(),
                "model_name": "SPVA-Ag",
                "model_version": "v1.0",
                "target_window_nm": "275-500",
                "storage_rule": "Generated local feature cube; do not commit.",
            }
        )
        output_cube.parent.mkdir(parents=True, exist_ok=True)
        feature_ds.to_netcdf(output_cube, engine="h5netcdf")
        n_cells = int(np.prod([feature_ds.sizes[dim] for dim in GRID_DIMS]))
        reports.mkdir(parents=True, exist_ok=True)
        manifest = _write_manifest(
            reports / "global_feature_cube_manifest.json",
            cube_name=cube_name,
            command=command,
            serving_covariates=serving_covariates,
            feature_cube=output_cube,
            n_cells=n_cells,
            variable_count=len(feature_ds.data_vars),
        )
        run_report = _write_text(
            reports / "global_feature_cube_report.md",
            "\n".join(
                [
                    "# Global Feature Cube Report",
                    "",
                    f"- cube_name: {cube_name}",
                    f"- output_cube: `{output_cube.as_posix()}`",
                    f"- n_cells: {n_cells}",
                    f"- variable_count: {len(feature_ds.data_vars)}",
                    "- status: success",
                    "",
                ]
            ),
        )
    finally:
        source.close()

    return {"feature_cube": output_cube, "manifest": manifest, "run_report": run_report}


__all__ = ["build_global_feature_cube"]
