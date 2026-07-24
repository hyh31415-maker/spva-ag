"""Build the optional exact-sample aggregate sensitivity view from a frozen model view."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from spva_ag.audit.v2_sample_audit_core import sha256_path
from spva_ag.data.build_model_view import TARGET_COLUMNS


class ExactSampleSensitivityError(RuntimeError):
    """Raised when the secondary exact-sample view cannot preserve its contract."""


def aggregate_exact_sample_groups(
    samples: pd.DataFrame,
    values: np.ndarray,
    observed_mask: np.ndarray,
    training_mask: np.ndarray,
    interpolated_mask: np.ndarray,
    *,
    aggregation: Literal["mean", "median"],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate rows within sample groups without crossing leakage components."""

    required = {
        "sample_id",
        "sample_group_id",
        "quotient_leakage_component_id",
        "internal_provisional_split",
    }
    if missing := sorted(required - set(samples.columns)):
        raise ExactSampleSensitivityError(f"sample fields absent: {missing}")
    if aggregation not in {"mean", "median"}:
        raise ExactSampleSensitivityError("aggregation must be mean or median")
    arrays = tuple(
        np.asarray(array)
        for array in (values, observed_mask, training_mask, interpolated_mask)
    )
    if any(array.shape != arrays[0].shape for array in arrays[1:]) or arrays[0].shape != (
        len(samples),
        len(TARGET_COLUMNS),
    ):
        raise ExactSampleSensitivityError("target arrays are misaligned")
    values_array = arrays[0].astype(np.float32, copy=False)
    observed = arrays[1].astype(bool, copy=False)
    training = arrays[2].astype(bool, copy=False)
    interpolated = arrays[3].astype(bool, copy=False)
    if not np.array_equal(training, observed | interpolated) or np.any(
        observed & interpolated
    ):
        raise ExactSampleSensitivityError("input three-mask invariant failed")
    group_columns = [
        "quotient_leakage_component_id",
        "internal_provisional_split",
    ]
    group_nunique = samples.groupby("sample_group_id")[group_columns].nunique()
    if not bool((group_nunique == 1).all().all()):
        raise ExactSampleSensitivityError("sample group crosses component or split")

    groups = sorted(samples["sample_group_id"].astype(str).unique())
    n_groups = len(groups)
    output_values = np.full((n_groups, len(TARGET_COLUMNS)), np.nan, dtype=np.float32)
    output_observed = np.zeros(output_values.shape, dtype=bool)
    output_training = np.zeros(output_values.shape, dtype=bool)
    output_interpolated = np.zeros(output_values.shape, dtype=bool)
    output_rows: list[pd.Series] = []
    reducer = np.mean if aggregation == "mean" else np.median
    group_series = samples["sample_group_id"].astype(str)
    for output_index, group_id in enumerate(groups):
        positions = np.flatnonzero(group_series.eq(group_id).to_numpy())
        ordered_positions = sorted(
            positions,
            key=lambda position: str(samples.iloc[int(position)]["sample_id"]),
        )
        member_values = values_array[positions]
        member_observed = observed[positions]
        member_training = training[positions]
        for column in range(len(TARGET_COLUMNS)):
            native = member_observed[:, column] & np.isfinite(member_values[:, column])
            fit = member_training[:, column] & np.isfinite(member_values[:, column])
            if native.any():
                output_values[output_index, column] = np.float32(
                    reducer(member_values[native, column])
                )
                output_observed[output_index, column] = True
                output_training[output_index, column] = True
            elif fit.any():
                output_values[output_index, column] = np.float32(
                    reducer(member_values[fit, column])
                )
                output_training[output_index, column] = True
                output_interpolated[output_index, column] = True
        row = samples.iloc[ordered_positions[0]].copy()
        row["sample_id"] = hashlib.sha256(
            f"v2_exact_sample_sensitivity_v1|{aggregation}|{group_id}".encode("utf-8")
        ).hexdigest()
        row["record_id"] = row["sample_id"]
        row["sample_group_weight"] = 1.0
        row["sensitivity_member_spectra"] = len(positions)
        row["sensitivity_aggregation"] = aggregation
        output_rows.append(row)
    output_samples = pd.DataFrame(output_rows).reset_index(drop=True)
    if not np.array_equal(output_training, output_observed | output_interpolated):
        raise ExactSampleSensitivityError("output three-mask invariant failed")
    return (
        output_samples,
        output_values,
        output_observed,
        output_training,
        output_interpolated,
    )


def run_exact_sample_sensitivity(
    *,
    model_view_root: Path,
    output_root: Path,
    aggregation: Literal["mean", "median"],
) -> dict[str, Any]:
    if output_root.exists():
        raise ExactSampleSensitivityError("output exists; overwrite refused")
    paths = {
        "samples": model_view_root / "samples.parquet",
        "values": model_view_root / "values.parquet",
        "observed_mask": model_view_root / "observed_mask.parquet",
        "training_mask": model_view_root / "training_mask.parquet",
        "interpolated_mask": model_view_root / "interpolated_mask.parquet",
    }
    if any(not path.is_file() for path in paths.values()):
        raise ExactSampleSensitivityError("primary model-view artifact is absent")
    samples = pd.read_parquet(paths["samples"])

    def target_array(name: str, dtype: Any) -> np.ndarray:
        frame = pd.read_parquet(paths[name])
        if frame["sample_id"].astype(str).tolist() != samples["sample_id"].astype(str).tolist():
            raise ExactSampleSensitivityError(f"{name} sample order drifted")
        return frame[list(TARGET_COLUMNS)].to_numpy(dtype=dtype)

    result = aggregate_exact_sample_groups(
        samples,
        target_array("values", np.float32),
        target_array("observed_mask", bool),
        target_array("training_mask", bool),
        target_array("interpolated_mask", bool),
        aggregation=aggregation,
    )
    output_samples, output_values, output_observed, output_training, output_interpolated = result
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.", dir=output_root.parent))
    try:
        output_paths = {
            "samples": staging / "samples.parquet",
            "values": staging / "values.parquet",
            "observed_mask": staging / "observed_mask.parquet",
            "training_mask": staging / "training_mask.parquet",
            "interpolated_mask": staging / "interpolated_mask.parquet",
        }
        output_samples.to_parquet(output_paths["samples"], index=False, compression="zstd")
        for name, array in (
            ("values", output_values),
            ("observed_mask", output_observed),
            ("training_mask", output_training),
            ("interpolated_mask", output_interpolated),
        ):
            pd.DataFrame(array, columns=TARGET_COLUMNS).assign(
                sample_id=output_samples["sample_id"].to_numpy()
            ).loc[:, ["sample_id", *TARGET_COLUMNS]].to_parquet(
                output_paths[name], index=False, compression="zstd"
            )
        manifest = {
            "schema_version": 1,
            "status": "completed_secondary_exact_sample_sensitivity_view",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "aggregation": aggregation,
            "primary_model_view_artifacts": {
                name: sha256_path(path) for name, path in paths.items()
            },
            "counts": {
                "primary_distinct_spectra": len(samples),
                "sensitivity_sample_groups": len(output_samples),
                "observed_target_cells": int(output_observed.sum()),
                "training_target_cells": int(output_training.sum()),
                "interpolated_training_cells": int(output_interpolated.sum()),
            },
            "checks": {
                "sample_groups_do_not_cross_quotient_component": True,
                "sample_groups_do_not_cross_split": True,
                "metrics_use_observed_mask_only": True,
                "raw_target_parents_opened": False,
                "formal_publication_release": False,
            },
            "artifacts": {
                name: {
                    "path": path.name,
                    "sha256": sha256_path(path),
                    "bytes": path.stat().st_size,
                    "row_count": len(output_samples),
                }
                for name, path in output_paths.items()
            },
        }
        manifest_path = staging / "exact_sample_sensitivity_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(staging, output_root)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


__all__ = [
    "ExactSampleSensitivityError",
    "aggregate_exact_sample_groups",
    "run_exact_sample_sensitivity",
]
