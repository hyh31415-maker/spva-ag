from __future__ import annotations

import json
import math
import shutil
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import yaml

from spva_ag.evaluation.frozen_checkpoint import (
    evaluate_frozen_checkpoint,
    load_frozen_checkpoint,
    load_frozen_checkpoint_metadata,
)
from spva_ag.evaluation.support_audit import build_support_audit_tables
from spva_ag.experiments.reference_reconciliation import assert_fresh_ignored_output_root, build_display_path_record, sha256_file
from spva_ag.training.dataset import load_model_view
from spva_ag.training.runner import _split_positions


E01_FORMAL_SPLIT_COLUMNS: tuple[str, ...] = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
E01_METRIC_TOLERANCE = 5.0e-8
_REQUIRED_REFERENCE_TABLES: tuple[str, ...] = (
    "split_level_metrics",
    "keyband_metrics",
    "wavelength_metrics",
    "slope_metrics",
    "depth_bin_metrics",
)
_TABLE_CONTRACT: dict[str, dict[str, tuple[str, ...]]] = {
    "split_level_metrics": {
        "keys": ("split_name",),
        "counts": ("n_samples", "n_observed_cells"),
        "continuous": ("rmse", "mae", "bias", "r2", "skill_vs_train_mean"),
        "status": ("r2_status", "skill_status"),
    },
    "keyband_metrics": {
        "keys": ("split_name", "band_nm"),
        "counts": ("n_samples", "n_observed_cells"),
        "continuous": ("rmse", "mae", "bias", "r2", "skill_vs_train_mean"),
        "status": ("r2_status", "skill_status"),
    },
    "wavelength_metrics": {
        "keys": ("split_name", "wavelength_nm"),
        "counts": ("n_samples", "n_observed_cells"),
        "continuous": ("rmse", "mae", "bias", "r2", "skill_vs_train_mean"),
        "status": ("r2_status", "skill_status"),
    },
    "slope_metrics": {
        "keys": ("split_name", "slope_name"),
        "counts": ("n_samples",),
        "continuous": ("rmse", "mae", "bias", "r2", "skill_vs_train_mean"),
        "status": ("r2_status", "skill_status"),
    },
    "depth_bin_metrics": {
        "keys": ("split_name", "depth_bin_m"),
        "counts": ("n_samples", "n_observed_cells"),
        "continuous": ("target_variance", "rmse", "mae", "bias", "r2", "skill_vs_train_mean"),
        "status": ("r2_status", "skill_status"),
    },
}


def _staging_root(final_output_root: Path) -> Path:
    return final_output_root.parent / f".{final_output_root.name}.staging-{uuid.uuid4().hex}"


def _cleanup_staging(staging_root: Path) -> None:
    if staging_root.exists():
        shutil.rmtree(staging_root)


def _require_file(path: Path, *, label: str) -> Path:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Required {label} is missing: {path}")
    return path.resolve()


def _require_directory(path: Path, *, label: str) -> Path:
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Required {label} is missing: {path}")
    return path.resolve()


def _display_path(project_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return f"external/{path.name}"


def _yaml_payload(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected mapping YAML payload: {path}")
    return payload


def _validated_tolerance(tolerance: float) -> float:
    value = float(tolerance)
    if not math.isfinite(value):
        raise ValueError("tolerance must be finite")
    if value < 0.0:
        raise ValueError("tolerance must be nonnegative")
    return value


def _split_config(payload: Mapping[str, Any], *, splits_table: Path) -> SimpleNamespace:
    inputs = payload.get("inputs", {}) if isinstance(payload.get("inputs"), Mapping) else {}
    split = payload.get("split", {}) if isinstance(payload.get("split"), Mapping) else {}
    training = payload.get("training", {}) if isinstance(payload.get("training"), Mapping) else {}
    validation_policy = split.get("validation_policy", training.get("validation_policy", "use_split_labels"))
    validation_fraction = split.get("validation_fraction", training.get("validation_fraction", 0.15))
    validation_seed = split.get("validation_seed", training.get("validation_seed", 0))
    seed = training.get("seed", 42)
    return SimpleNamespace(
        splits_table=str(splits_table),
        split_column=str(split.get("column", "random")),
        train_label=str(split.get("train_label", "train")),
        validation_label=str(split.get("validation_label", "validation")),
        test_label=str(split.get("test_label", "test")),
        validation_policy=str(validation_policy),
        validation_fraction=float(validation_fraction),
        validation_seed=int(validation_seed),
        seed=int(seed),
        model_view_dir=inputs.get("model_view_dir"),
    )


def _validate_inputs(
    *,
    project_root: Path,
    model_root: Path,
    report_root: Path,
    model_view_dir: Path,
    splits_table: Path,
    reference_metrics_root: Path,
    output_root: Path,
) -> dict[str, object]:
    validated_model_root = _require_directory(model_root, label="model root")
    validated_report_root = _require_directory(report_root, label="report root")
    validated_model_view_dir = _require_directory(model_view_dir, label="model view directory")
    validated_reference_root = _require_directory(reference_metrics_root, label="reference metrics root")
    validated_splits_table = _require_file(splits_table, label="formal split table")
    final_output_root = assert_fresh_ignored_output_root(project_root.resolve(), output_root)

    config_root = _require_directory(validated_report_root / "configs", label="report config directory")
    model_view_files = {
        "samples": _require_file(validated_model_view_dir / "samples.parquet", label="model-view samples"),
        "values": _require_file(validated_model_view_dir / "values.parquet", label="model-view values"),
        "observed_mask": _require_file(
            validated_model_view_dir / "observed_mask.parquet",
            label="model-view observed mask",
        ),
        "manifest": _require_file(
            validated_model_view_dir / "model_view_manifest.json",
            label="model-view manifest",
        ),
    }
    reference_tables = {
        table_name: _require_file(
            validated_reference_root / f"{table_name}.csv",
            label=f"reference normalized metric table {table_name}.csv",
        )
        for table_name in _REQUIRED_REFERENCE_TABLES
    }
    split_artifacts: dict[str, dict[str, Path]] = {}
    for split_name in E01_FORMAL_SPLIT_COLUMNS:
        split_artifacts[split_name] = {
            "config": _require_file(config_root / f"{split_name}.yaml", label=f"{split_name} config"),
            "checkpoint": _require_file(
                validated_model_root / split_name / "spva_ag_v1_state.pt",
                label=f"{split_name} checkpoint",
            ),
            "normalization": _require_file(
                validated_model_root / split_name / "normalization.json",
                label=f"{split_name} normalization",
            ),
        }

    return {
        "project_root": project_root.resolve(),
        "model_root": validated_model_root,
        "report_root": validated_report_root,
        "model_view_dir": validated_model_view_dir,
        "model_view_files": model_view_files,
        "splits_table": validated_splits_table,
        "reference_metrics_root": validated_reference_root,
        "reference_tables": reference_tables,
        "split_artifacts": split_artifacts,
        "output_root": final_output_root,
    }


def _duplicate_key_rows(frame: pd.DataFrame, *, key_columns: Sequence[str]) -> list[str]:
    duplicate_mask = frame.duplicated(subset=list(key_columns), keep=False)
    if not bool(duplicate_mask.any()):
        return []
    duplicate_rows = frame.loc[duplicate_mask, list(key_columns)].drop_duplicates().sort_values(list(key_columns))
    return [_row_key(row, key_columns) for _, row in duplicate_rows.iterrows()]


def _validate_split_artifact_identity(
    *,
    split_artifacts: Mapping[str, Mapping[str, Path]],
    splits_table: Path,
) -> dict[str, dict[str, object]]:
    records = {
        split_name: {}
        for split_name in E01_FORMAL_SPLIT_COLUMNS
    }
    for artifact_name in ("config", "checkpoint", "normalization"):
        seen_paths: dict[Path, str] = {}
        seen_hashes: dict[str, str] = {}
        for split_name in E01_FORMAL_SPLIT_COLUMNS:
            path = split_artifacts[split_name][artifact_name].resolve()
            artifact_sha256 = sha256_file(path)
            if path in seen_paths:
                prior_split = seen_paths[path]
                raise ValueError(
                    f"duplicate {artifact_name} artifact path across splits: {prior_split} and {split_name}: {path}"
                )
            if artifact_sha256 in seen_hashes:
                prior_split = seen_hashes[artifact_sha256]
                raise ValueError(
                    f"duplicate {artifact_name} artifact sha256 across splits: {prior_split} and {split_name}"
                )
            seen_paths[path] = split_name
            seen_hashes[artifact_sha256] = split_name
            records[split_name][artifact_name] = {
                "path": path,
                "sha256": artifact_sha256,
            }

    for split_name in E01_FORMAL_SPLIT_COLUMNS:
        config_path = Path(records[split_name]["config"]["path"])
        checkpoint_path = Path(records[split_name]["checkpoint"]["path"])
        payload = _yaml_payload(config_path)
        split_config = _split_config(payload, splits_table=splits_table)
        if split_config.split_column != split_name:
            raise ValueError(
                f"{split_name} config split.column must equal {split_name}, found {split_config.split_column}"
            )
        checkpoint_metadata = load_frozen_checkpoint_metadata(checkpoint_path)
        if checkpoint_metadata.split_column != split_name:
            raise ValueError(
                f"{split_name} checkpoint split_column must equal {split_name}, found {checkpoint_metadata.split_column}"
            )
        records[split_name]["config_payload"] = payload
        records[split_name]["split_config"] = split_config
    return records


def _final_output_record(
    *,
    project_root: Path,
    final_output_root: Path,
    staging_root: Path,
    staged_path: Path,
    sha256: str | None = None,
) -> dict[str, str]:
    final_path = final_output_root / staged_path.relative_to(staging_root)
    return build_display_path_record(project_root, final_path, sha256=sha256 or sha256_file(staged_path))


def _evaluate_split_checkpoint(
    checkpoint: object,
    view: Any,
    split_positions: dict[str, np.ndarray],
    *,
    split_column: str,
) -> dict[str, pd.DataFrame]:
    del split_column
    return evaluate_frozen_checkpoint(checkpoint, view, split_positions)


def _normalize_split_tables(
    split_column: str,
    split_tables: Mapping[str, pd.DataFrame],
    *,
    model_name: str,
    model_version: str,
) -> dict[str, pd.DataFrame]:
    split_metrics = split_tables["split_metrics"].copy()
    sample_counts = {
        str(row["split"]): int(row["n_samples"])
        for _, row in split_metrics.iterrows()
    }
    normalized = {
        "split_level_metrics": pd.DataFrame(
            [
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "split_name": f"{split_column}/{row['split']}",
                    "n_samples": int(row["n_samples"]),
                    "n_observed_cells": int(row["n_observed_cells"]),
                    "rmse": row["rmse"],
                    "mae": row["mae"],
                    "bias": row["bias"],
                    "r2": row["r2"],
                    "r2_status": row["r2_status"],
                    "skill_vs_train_mean": row["skill_vs_train_mean"],
                    "skill_status": row["skill_status"],
                    "notes": "independent_e01_metric_support_audit",
                }
                for _, row in split_metrics.iterrows()
            ]
        ),
        "wavelength_metrics": pd.DataFrame(
            [
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "split_name": f"{split_column}/{row['split']}",
                    "wavelength_nm": int(row["wavelength_nm"]),
                    "n_samples": int(sample_counts.get(str(row["split"]), 0)),
                    "n_observed_cells": int(row["n_observed_cells"]),
                    "rmse": row["rmse"],
                    "mae": row["mae"],
                    "bias": row["bias"],
                    "r2": row["r2"],
                    "r2_status": row["r2_status"],
                    "skill_vs_train_mean": row["skill_vs_train_mean"],
                    "skill_status": row["skill_status"],
                    "notes": "independent_e01_metric_support_audit",
                }
                for _, row in split_tables["wavelength_metrics"].iterrows()
            ]
        ),
        "keyband_metrics": pd.DataFrame(
            [
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "split_name": f"{split_column}/{row['split']}",
                    "band_nm": int(row["wavelength_nm"]),
                    "n_samples": int(sample_counts.get(str(row["split"]), 0)),
                    "n_observed_cells": int(row["n_observed_cells"]),
                    "rmse": row["rmse"],
                    "mae": row["mae"],
                    "bias": row["bias"],
                    "r2": row["r2"],
                    "r2_status": row["r2_status"],
                    "skill_vs_train_mean": row["skill_vs_train_mean"],
                    "skill_status": row["skill_status"],
                    "notes": "independent_e01_metric_support_audit",
                }
                for _, row in split_tables["keyband_metrics"].iterrows()
            ]
        ),
        "slope_metrics": pd.DataFrame(
            [
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "split_name": f"{split_column}/{row['split']}",
                    "slope_name": row["slope_window"],
                    "n_samples": int(sample_counts.get(str(row["split"]), 0)),
                    "rmse": row["rmse"],
                    "mae": row["mae"],
                    "bias": row["bias"],
                    "r2": row["r2"],
                    "r2_status": row["r2_status"],
                    "skill_vs_train_mean": row["skill_vs_train_mean"],
                    "skill_status": row["skill_status"],
                    "notes": "independent_e01_metric_support_audit",
                }
                for _, row in split_tables["slope_metrics"].iterrows()
            ]
        ),
        "depth_bin_metrics": pd.DataFrame(
            [
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "split_name": f"{split_column}/{row['split']}",
                    "depth_bin_m": row["depth_bin_m"],
                    "n_samples": int(row["n_samples"]),
                    "n_observed_cells": int(row["n_observed_cells"]),
                    "target_variance": row["target_variance"],
                    "rmse": row["rmse"],
                    "mae": row["mae"],
                    "bias": row["bias"],
                    "r2": row["r2"],
                    "r2_status": row["r2_status"],
                    "skill_vs_train_mean": row["skill_vs_train_mean"],
                    "skill_status": row["skill_status"],
                    "notes": "independent_e01_metric_support_audit",
                }
                for _, row in split_tables["depth_bin_metrics"].iterrows()
            ]
        ),
    }
    return normalized


def _row_key(row: pd.Series, key_columns: Sequence[str]) -> str:
    return "|".join(str(row[column]) for column in key_columns)


def _normalized_scalar(value: object) -> object:
    if pd.isna(value):
        return None
    if hasattr(value, "item") and callable(getattr(value, "item")):
        extracted = value.item()
        if extracted is not value:
            return _normalized_scalar(extracted)
    return value


def reconcile_metric_tables(
    *,
    reference_tables: Mapping[str, pd.DataFrame],
    candidate_tables: Mapping[str, pd.DataFrame],
    tolerance: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    tolerance = _validated_tolerance(float(tolerance))
    rows: list[dict[str, object]] = []
    max_abs_difference = 0.0
    overall_status = "pass"

    for table_name, contract in _TABLE_CONTRACT.items():
        reference = reference_tables[table_name].copy()
        candidate = candidate_tables[table_name].copy()
        key_columns = list(contract["keys"])
        metrics = list(contract["counts"]) + list(contract["continuous"]) + list(contract["status"])

        for frame in (reference, candidate):
            missing = [column for column in key_columns + metrics if column not in frame.columns]
            if missing:
                raise ValueError(f"{table_name} is missing required column(s): {missing}")
        duplicate_reference_keys = _duplicate_key_rows(reference, key_columns=key_columns)
        if duplicate_reference_keys:
            raise ValueError(
                f"duplicate reference row key(s) in {table_name}: {', '.join(duplicate_reference_keys)}"
            )
        duplicate_candidate_keys = _duplicate_key_rows(candidate, key_columns=key_columns)
        if duplicate_candidate_keys:
            raise ValueError(
                f"duplicate candidate row key(s) in {table_name}: {', '.join(duplicate_candidate_keys)}"
            )

        reference_index = {
            _row_key(row, key_columns): row
            for _, row in reference.sort_values(key_columns).iterrows()
        }
        candidate_index = {
            _row_key(row, key_columns): row
            for _, row in candidate.sort_values(key_columns).iterrows()
        }
        all_row_keys = sorted(set(reference_index) | set(candidate_index))

        for row_key in all_row_keys:
            reference_row = reference_index.get(row_key)
            candidate_row = candidate_index.get(row_key)
            if reference_row is None or candidate_row is None:
                missing_side = "candidate" if candidate_row is None else "reference"
                for metric_name in metrics:
                    rows.append(
                        {
                            "table_name": table_name,
                            "row_key": row_key,
                            "metric_name": metric_name,
                            "comparison_rule": "exact_row_key_match",
                            "tolerance": tolerance if metric_name in contract["continuous"] else None,
                            "reference_value": None if reference_row is None else _normalized_scalar(reference_row[metric_name]),
                            "candidate_value": None if candidate_row is None else _normalized_scalar(candidate_row[metric_name]),
                            "difference_abs": None,
                            "status": "fail",
                            "issue": f"missing_{missing_side}_row",
                        }
                    )
                overall_status = "fail"
                continue

            for metric_name in contract["counts"]:
                reference_value = int(reference_row[metric_name])
                candidate_value = int(candidate_row[metric_name])
                difference_abs = abs(reference_value - candidate_value)
                max_abs_difference = max(max_abs_difference, float(difference_abs))
                status = "pass" if difference_abs == 0 else "fail"
                if status == "fail":
                    overall_status = "fail"
                rows.append(
                    {
                        "table_name": table_name,
                        "row_key": row_key,
                        "metric_name": metric_name,
                        "comparison_rule": "exact_equality",
                        "tolerance": None,
                        "reference_value": reference_value,
                        "candidate_value": candidate_value,
                        "difference_abs": difference_abs,
                        "status": status,
                        "issue": "exact_match" if status == "pass" else "exact_mismatch",
                    }
                )

            for metric_name in contract["continuous"]:
                reference_value = pd.to_numeric(pd.Series([reference_row[metric_name]]), errors="coerce").iloc[0]
                candidate_value = pd.to_numeric(pd.Series([candidate_row[metric_name]]), errors="coerce").iloc[0]
                if pd.isna(reference_value) and pd.isna(candidate_value):
                    difference_abs = 0.0
                    status = "pass"
                    issue = "both_nonfinite"
                elif pd.isna(reference_value) or pd.isna(candidate_value):
                    difference_abs = None
                    status = "fail"
                    issue = "nonfinite_mismatch"
                    overall_status = "fail"
                else:
                    difference_abs = abs(float(reference_value) - float(candidate_value))
                    max_abs_difference = max(max_abs_difference, float(difference_abs))
                    status = "pass" if difference_abs <= float(tolerance) else "fail"
                    issue = "within_tolerance" if status == "pass" else "difference_exceeds_tolerance"
                    if status == "fail":
                        overall_status = "fail"
                rows.append(
                    {
                        "table_name": table_name,
                        "row_key": row_key,
                        "metric_name": metric_name,
                        "comparison_rule": "abs_diff_le_tolerance",
                        "tolerance": tolerance,
                        "reference_value": None if pd.isna(reference_value) else float(reference_value),
                        "candidate_value": None if pd.isna(candidate_value) else float(candidate_value),
                        "difference_abs": difference_abs,
                        "status": status,
                        "issue": issue,
                    }
                )

            for metric_name in contract["status"]:
                reference_value = str(reference_row[metric_name])
                candidate_value = str(candidate_row[metric_name])
                status = "pass" if reference_value == candidate_value else "fail"
                if status == "fail":
                    overall_status = "fail"
                rows.append(
                    {
                        "table_name": table_name,
                        "row_key": row_key,
                        "metric_name": metric_name,
                        "comparison_rule": "exact_equality",
                        "tolerance": None,
                        "reference_value": reference_value,
                        "candidate_value": candidate_value,
                        "difference_abs": 0.0 if status == "pass" else None,
                        "status": status,
                        "issue": "exact_match" if status == "pass" else "exact_mismatch",
                    }
                )

    reconciliation = pd.DataFrame(rows)
    summary = {
        "overall_status": overall_status,
        "pass_rows": int((reconciliation["status"] == "pass").sum()),
        "fail_rows": int((reconciliation["status"] == "fail").sum()),
        "max_abs_difference": float(max_abs_difference),
    }
    return reconciliation, summary


def _write_metric_unit_tests(path: Path) -> Path:
    text = "\n".join(
        [
            "# E01 Metric Unit Tests",
            "",
            "- observed support uses the observed target mask with finite prediction and observation values only",
            "- metrics are reported on the original ag scale after inverse log transformation",
            "- bias uses prediction minus observation",
            "- fixed-window slopes use the negative OLS coefficient of ln(ag) versus wavelength in nm",
            "- frozen inference applies monotonic non-increasing accumulation in log space before clip bounds and inverse transform",
            "- evidence sources: `tests/test_metric_audit.py`, `tests/test_frozen_checkpoint_evaluation.py`, `tests/test_support_audit.py`, `tests/test_e01_audit.py`",
            "",
        ]
    )
    path.write_text(text, encoding="utf-8")
    return path


def _write_markdown_report(path: Path, manifest: Mapping[str, object]) -> Path:
    reconciliation = manifest["reconciliation_summary"]
    inputs = manifest["inputs"]
    lines = [
        "# E01 Metric And Support Audit Report",
        "",
        f"- overall_status: `{manifest['overall_status']}`",
        f"- tolerance: `{manifest['tolerance']}`",
        f"- model_root: `{inputs['model_root']['display_path']}`",
        f"- report_root: `{inputs['report_root']['display_path']}`",
        f"- model_view_dir: `{inputs['model_view_dir']['display_path']}`",
        f"- splits_table: `{inputs['splits_table']['display_path']}`",
        f"- reference_metrics_root: `{inputs['reference_metrics_root']['display_path']}`",
        f"- pass_rows: `{reconciliation['pass_rows']}`",
        f"- fail_rows: `{reconciliation['fail_rows']}`",
        f"- max_abs_difference: `{reconciliation['max_abs_difference']}`",
        "",
        "## Hard Invariants",
        "",
        "- formal split keys, count metrics, and status metrics require exact agreement",
        "- finite continuous metrics require absolute difference less than or equal to the preregistered tolerance",
        "- support outputs never emit raw sample, profile, cruise, or station identifiers",
        "",
        "## Empirical QA",
        "",
        "- support matrices and normalized tables were regenerated from the frozen checkpoints and formal split table",
        "- report and manifest paths are serialized as project-relative or redacted display paths only",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_e01_metric_support_audit(
    *,
    project_root: str | Path,
    model_root: str | Path,
    report_root: str | Path,
    model_view_dir: str | Path,
    splits_table: str | Path,
    reference_metrics_root: str | Path,
    output_root: str | Path,
    device: str = "cpu",
    tolerance: float = E01_METRIC_TOLERANCE,
    command_program: str = "run_e01_metric_support_audit",
) -> dict[str, object]:
    validated_tolerance = _validated_tolerance(float(tolerance))
    validated = _validate_inputs(
        project_root=Path(project_root),
        model_root=Path(model_root),
        report_root=Path(report_root),
        model_view_dir=Path(model_view_dir),
        splits_table=Path(splits_table),
        reference_metrics_root=Path(reference_metrics_root),
        output_root=Path(output_root),
    )

    project_root_path = validated["project_root"]
    final_output_root = validated["output_root"]
    split_artifact_records = _validate_split_artifact_identity(
        split_artifacts=validated["split_artifacts"],
        splits_table=validated["splits_table"],
    )
    staging_root = _staging_root(final_output_root)
    staging_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=False, exist_ok=False)

    try:
        view = load_model_view(validated["model_view_dir"])
        combined_support_tables = {
            "support_matrix_by_split_wavelength": [],
            "support_matrix_by_split_depth": [],
            "support_matrix_by_source_group": [],
            "support_matrix_by_split_diagnostic": [],
        }
        combined_normalized_tables = {
            table_name: []
            for table_name in _REQUIRED_REFERENCE_TABLES
        }

        for split_name in E01_FORMAL_SPLIT_COLUMNS:
            artifacts = validated["split_artifacts"][split_name]
            payload = split_artifact_records[split_name]["config_payload"]
            split_config = split_artifact_records[split_name]["split_config"]
            split_positions = _split_positions(view.samples["sample_id"], split_config)
            support_tables = build_support_audit_tables(
                view,
                split_column=split_name,
                split_positions=split_positions,
            )
            for table_name, frame in support_tables.items():
                combined_support_tables[table_name].append(frame)

            checkpoint = load_frozen_checkpoint(
                artifacts["checkpoint"],
                artifacts["normalization"],
                device=device,
            )
            split_tables = _evaluate_split_checkpoint(
                checkpoint,
                view,
                split_positions,
                split_column=split_name,
            )
            normalized = _normalize_split_tables(
                split_name,
                split_tables,
                model_name=str(payload.get("model_name", "SPVA-Ag")),
                model_version=str(payload.get("model_version", "v1.0")),
            )
            for table_name, frame in normalized.items():
                combined_normalized_tables[table_name].append(frame)

        normalized_root = staging_root / "normalized"
        normalized_root.mkdir(parents=True, exist_ok=False)
        normalized_paths: dict[str, Path] = {}
        candidate_tables: dict[str, pd.DataFrame] = {}
        for table_name, frames in combined_normalized_tables.items():
            frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            candidate_tables[table_name] = frame
            path = normalized_root / f"{table_name}.csv"
            frame.to_csv(path, index=False)
            normalized_paths[table_name] = path

        support_paths: dict[str, Path] = {}
        for table_name, frames in combined_support_tables.items():
            frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            path = staging_root / f"{table_name}.csv"
            frame.to_csv(path, index=False)
            support_paths[table_name] = path

        reference_tables = {
            table_name: pd.read_csv(validated["reference_tables"][table_name])
            for table_name in _REQUIRED_REFERENCE_TABLES
        }
        reconciliation, reconciliation_summary = reconcile_metric_tables(
            reference_tables=reference_tables,
            candidate_tables=candidate_tables,
            tolerance=validated_tolerance,
        )
        reconciliation_path = staging_root / "metric_reconciliation.csv"
        reconciliation.to_csv(reconciliation_path, index=False)
        metric_unit_tests_path = _write_metric_unit_tests(staging_root / "metric_unit_tests.md")

        inputs_manifest = {
            "model_root": {
                "display_path": _display_path(project_root_path, validated["model_root"]),
                "required_files": {
                    split_name: {
                        name: build_display_path_record(
                            project_root_path,
                            Path(split_artifact_records[split_name][name]["path"]),
                            sha256=str(split_artifact_records[split_name][name]["sha256"]),
                        )
                        for name in ("checkpoint", "normalization")
                    }
                    for split_name in validated["split_artifacts"]
                },
            },
            "report_root": {
                "display_path": _display_path(project_root_path, validated["report_root"]),
                "required_files": {
                    split_name: build_display_path_record(
                        project_root_path,
                        Path(split_artifact_records[split_name]["config"]["path"]),
                        sha256=str(split_artifact_records[split_name]["config"]["sha256"]),
                    )
                    for split_name in validated["split_artifacts"]
                },
            },
            "model_view_dir": {
                "display_path": _display_path(project_root_path, validated["model_view_dir"]),
                "required_files": {
                    name: build_display_path_record(project_root_path, path)
                    for name, path in validated["model_view_files"].items()
                },
            },
            "splits_table": build_display_path_record(project_root_path, validated["splits_table"]),
            "reference_metrics_root": {
                "display_path": _display_path(project_root_path, validated["reference_metrics_root"]),
                "required_files": {
                    table_name: build_display_path_record(project_root_path, path)
                    for table_name, path in validated["reference_tables"].items()
                },
            },
        }

        command_manifest = {
            "program": str(command_program),
            "arguments": {
                "project_root": build_display_path_record(project_root_path, project_root_path, sha256="unavailable"),
                "model_root": build_display_path_record(project_root_path, validated["model_root"], sha256="unavailable"),
                "report_root": build_display_path_record(project_root_path, validated["report_root"], sha256="unavailable"),
                "model_view_dir": build_display_path_record(
                    project_root_path,
                    validated["model_view_dir"],
                    sha256="unavailable",
                ),
                "splits_table": build_display_path_record(
                    project_root_path,
                    validated["splits_table"],
                    sha256=inputs_manifest["splits_table"]["sha256"],
                ),
                "reference_metrics_root": build_display_path_record(
                    project_root_path,
                    validated["reference_metrics_root"],
                    sha256="unavailable",
                ),
                "output_root": build_display_path_record(project_root_path, final_output_root, sha256="unavailable"),
                "device": str(device),
                "tolerance": validated_tolerance,
            },
        }

        report_manifest = {
            "overall_status": str(reconciliation_summary["overall_status"]),
            "tolerance": validated_tolerance,
            "inputs": inputs_manifest,
            "reconciliation_summary": reconciliation_summary,
        }
        report_path = _write_markdown_report(staging_root / "e01_audit_report.md", report_manifest)
        output_records = {
            "metric_unit_tests": _final_output_record(
                project_root=project_root_path,
                final_output_root=final_output_root,
                staging_root=staging_root,
                staged_path=metric_unit_tests_path,
            ),
            "metric_reconciliation": _final_output_record(
                project_root=project_root_path,
                final_output_root=final_output_root,
                staging_root=staging_root,
                staged_path=reconciliation_path,
            ),
            "report": _final_output_record(
                project_root=project_root_path,
                final_output_root=final_output_root,
                staging_root=staging_root,
                staged_path=report_path,
            ),
            **{
                name: _final_output_record(
                    project_root=project_root_path,
                    final_output_root=final_output_root,
                    staging_root=staging_root,
                    staged_path=path,
                )
                for name, path in normalized_paths.items()
            },
            **{
                name: _final_output_record(
                    project_root=project_root_path,
                    final_output_root=final_output_root,
                    staging_root=staging_root,
                    staged_path=path,
                )
                for name, path in support_paths.items()
            },
            "manifest": build_display_path_record(
                project_root_path,
                final_output_root / "e01_run_manifest.json",
                sha256="excluded_self_reference",
            ),
        }

        manifest = {
            **report_manifest,
            "command": command_manifest,
            "outputs": output_records,
        }
        manifest_path = staging_root / "e01_run_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        staging_root.replace(final_output_root)
    except Exception:
        _cleanup_staging(staging_root)
        raise

    return {
        "overall_status": manifest["overall_status"],
        "metric_unit_tests": final_output_root / "metric_unit_tests.md",
        "support_matrix_by_split_wavelength": final_output_root / "support_matrix_by_split_wavelength.csv",
        "support_matrix_by_split_depth": final_output_root / "support_matrix_by_split_depth.csv",
        "support_matrix_by_source_group": final_output_root / "support_matrix_by_source_group.csv",
        "support_matrix_by_split_diagnostic": final_output_root / "support_matrix_by_split_diagnostic.csv",
        "metric_reconciliation": final_output_root / "metric_reconciliation.csv",
        "manifest": final_output_root / "e01_run_manifest.json",
        "report": final_output_root / "e01_audit_report.md",
        **{table_name: final_output_root / "normalized" / f"{table_name}.csv" for table_name in _REQUIRED_REFERENCE_TABLES},
    }


__all__ = [
    "E01_FORMAL_SPLIT_COLUMNS",
    "E01_METRIC_TOLERANCE",
    "reconcile_metric_tables",
    "run_e01_metric_support_audit",
]
