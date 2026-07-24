from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from spva_ag.training.c0_baseline import C0BaselineConfig
from spva_ag.training.dataset import load_model_view
from spva_ag.training.runner import _split_positions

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
    paths: dict[str, Path],
    blockers: list[str],
) -> dict[str, Path]:
    lines = [
        "# C0 Product Candidate Blocker Report",
        "",
        f"- product_candidate: {product_candidate}",
        f"- command: `{command}`",
    ]
    for name, path in paths.items():
        lines.append(f"- {name}: `{path.as_posix()}`")
    for blocker in blockers:
        lines.append(f"- blocker: {blocker}")
    lines.extend(["", "C0 product generation cannot proceed until blockers are resolved.", ""])
    return {
        "blocker_report": _write_text(
            report_dir / "c0_product_candidate_blocker_report.md",
            "\n".join(lines),
        )
    }


def _grid_shape(ds: xr.Dataset) -> tuple[int, ...]:
    return tuple(int(ds.sizes[dim]) for dim in GRID_DIMS)


def _grid_coords(ds: xr.Dataset) -> dict[str, Any]:
    return {dim: ds[dim].values for dim in GRID_DIMS}


def _qc_variable(ds: xr.Dataset, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name in ds.data_vars:
        return np.asarray(ds[name].values)
    return np.full(shape, np.nan, dtype=np.float32)


def _valid_mask_from_reference(reference_product: Path | None, shape: tuple[int, ...]) -> np.ndarray:
    if reference_product is None:
        return np.ones(shape, dtype=bool)
    ds = _open_dataset(reference_product)
    try:
        if "valid_prediction_mask" not in ds.data_vars:
            return np.ones(shape, dtype=bool)
        mask = np.asarray(ds["valid_prediction_mask"].values, dtype=bool)
        if mask.shape != shape:
            raise ValueError(
                f"reference_product_valid_mask_shape_mismatch: expected {shape}, got {mask.shape}"
            )
        return mask
    finally:
        ds.close()


def _train_mean_spectrum(
    *,
    model_view_dir: Path,
    splits_table: Path,
    split_column: str,
    train_label: str,
    validation_label: str,
    test_label: str,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    view = load_model_view(model_view_dir)
    config = C0BaselineConfig(
        model_view_dir=model_view_dir,
        splits_table=splits_table,
        split_column=split_column,
        train_label=train_label,
        validation_label=validation_label,
        test_label=test_label,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    splits = _split_positions(view.samples["sample_id"], config)  # type: ignore[arg-type]
    train_positions = np.asarray(splits["train"], dtype=int)
    train_values = np.where(view.observed_mask[train_positions], view.values[train_positions], np.nan)
    mean = np.nanmean(train_values, axis=0)
    return np.where(np.isfinite(mean), mean, np.nan).astype(np.float32), view.wavelengths, int(
        len(train_positions)
    )


def _write_manifest(
    path: Path,
    *,
    product_candidate: str,
    command: str,
    feature_cube: Path,
    model_view_dir: Path,
    splits_table: Path,
    split_column: str,
    reference_product: Path | None,
    product_path: Path,
    train_rows: int,
    n_valid: int,
    n_total: int,
) -> Path:
    payload: dict[str, Any] = {
        "product_candidate": product_candidate,
        "created_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "command": command,
        "feature_cube": feature_cube.as_posix(),
        "feature_cube_sha256": _sha256(feature_cube),
        "model_view_dir": model_view_dir.as_posix(),
        "splits_table": splits_table.as_posix(),
        "splits_table_sha256": _sha256(splits_table),
        "split_column": split_column,
        "reference_product": reference_product.as_posix() if reference_product else "none",
        "reference_product_sha256": _sha256(reference_product) if reference_product else "none",
        "output_product": product_path.as_posix(),
        "output_product_sha256": _sha256(product_path),
        "train_rows": int(train_rows),
        "n_valid_cells": int(n_valid),
        "n_total_cells": int(n_total),
        "baseline_definition": "train-fold mean spectrum evaluated per split",
        "predictor_use": "none",
        "storage_rule": "Generated C0 product remains under ignored local storage.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def build_c0_product_candidate(
    feature_cube_path: str | Path,
    model_view_dir: str | Path,
    splits_table_path: str | Path,
    product_path: str | Path,
    report_dir: str | Path,
    *,
    command: str,
    product_candidate: str,
    split_column: str,
    reference_product_path: str | Path | None = None,
    train_label: str = "train",
    validation_label: str = "validation",
    test_label: str = "test",
    validation_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, Path]:
    feature_cube = Path(feature_cube_path)
    model_view = Path(model_view_dir)
    splits_table = Path(splits_table_path)
    product = Path(product_path)
    reports = Path(report_dir)
    reference = Path(reference_product_path) if reference_product_path is not None else None
    path_map = {
        "feature_cube": feature_cube,
        "model_view_dir": model_view,
        "splits_table": splits_table,
    }
    if reference is not None:
        path_map["reference_product"] = reference
    blockers = []
    if not feature_cube.exists():
        blockers.append("feature_cube_missing")
    if not model_view.exists():
        blockers.append("model_view_missing")
    if not splits_table.exists():
        blockers.append("splits_table_missing")
    if reference is not None and not reference.exists():
        blockers.append("reference_product_missing")
    if blockers:
        return _missing_package(
            report_dir=reports,
            product_candidate=product_candidate,
            command=command,
            paths=path_map,
            blockers=blockers,
        )

    ds = _open_dataset(feature_cube)
    try:
        missing_dims = sorted(set(GRID_DIMS).difference(ds.dims))
        if missing_dims:
            return _missing_package(
                report_dir=reports,
                product_candidate=product_candidate,
                command=command,
                paths=path_map,
                blockers=[f"feature_cube_missing_dimension_{dim}" for dim in missing_dims],
            )
        grid_shape = _grid_shape(ds)
        train_mean, wavelengths, train_rows = _train_mean_spectrum(
            model_view_dir=model_view,
            splits_table=splits_table,
            split_column=split_column,
            train_label=train_label,
            validation_label=validation_label,
            test_label=test_label,
            validation_fraction=validation_fraction,
            seed=seed,
        )
        valid = _valid_mask_from_reference(reference, grid_shape)
        ag = np.broadcast_to(train_mean.reshape((1,) * len(GRID_DIMS) + (-1,)), grid_shape + (len(wavelengths),))
        ag = ag.astype(np.float32).copy()
        ag[~valid] = np.nan
        coords = {**_grid_coords(ds), "wavelength_nm": wavelengths.astype(np.int32)}
        product_ds = xr.Dataset(
            data_vars={
                "ag_mean": (GRID_DIMS + ("wavelength_nm",), ag),
                "valid_prediction_mask": (GRID_DIMS, valid),
                "modis_reliability": (GRID_DIMS, _qc_variable(ds, "modis_reliability", grid_shape)),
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
                "model_name": "C0",
                "model_version": "split-clean-naive-augmented",
                "baseline_definition": "train-fold mean spectrum evaluated per split",
                "split_column": split_column,
                "target_window_nm": "275-500",
                "predictor_use": "none",
                "storage_rule": "Generated local product; do not commit.",
            },
        )
        product.parent.mkdir(parents=True, exist_ok=True)
        product_ds.to_netcdf(product, engine="h5netcdf")
        product_ds.close()
    finally:
        ds.close()

    reports.mkdir(parents=True, exist_ok=True)
    manifest = _write_manifest(
        reports / "c0_product_candidate_manifest.json",
        product_candidate=product_candidate,
        command=command,
        feature_cube=feature_cube,
        model_view_dir=model_view,
        splits_table=splits_table,
        split_column=split_column,
        reference_product=reference,
        product_path=product,
        train_rows=train_rows,
        n_valid=int(valid.sum()),
        n_total=int(valid.size),
    )
    report = _write_text(
        reports / "c0_product_candidate_report.md",
        "\n".join(
            [
                "# C0 Product Candidate Report",
                "",
                f"- product_candidate: {product_candidate}",
                "- baseline_definition: train-fold mean spectrum evaluated per split",
                f"- split_column: {split_column}",
                f"- output_product: `{product.as_posix()}`",
                f"- n_valid_cells: {int(valid.sum())}",
                f"- n_total_cells: {int(valid.size)}",
                "- status: success",
                "",
            ]
        ),
    )
    return {"product": product, "manifest": manifest, "run_report": report}


__all__ = ["build_c0_product_candidate"]
