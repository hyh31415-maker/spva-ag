"""E11 aggregate output schemas, transactions, and decision report."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from spva_ag.evaluation.e11_artifacts import (
    E11AuditError,
    E11_MODEL_ORDER,
    E11_MODEL_REGISTRY,
    EVALUATION_SPLITS,
    REFERENCE_MODEL_ID,
    project_relative,
)
from spva_ag.evaluation.e11_metrics import METRIC_TABLE_KEYS, build_e11_deltas
from spva_ag.experiments.e11_contract import (
    E11_BASELINE_ORDER,
    E11_FORMAL_SPLIT_ORDER,
    E11_LOG_CLIP,
)
from spva_ag.experiments.e11_domain_baselines import sha256_file


OUTPUT_TABLE_FILENAMES: dict[str, str] = {
    "split_metrics": "domain_baseline_split_metrics.csv",
    "keyband_metrics": "domain_baseline_keybands.csv",
    "wavelength_metrics": "domain_baseline_wavelengths.csv",
    "slope_metrics": "domain_baseline_slopes.csv",
    "depth_metrics": "domain_baseline_depth.csv",
    "shape_qa": "domain_baseline_shape_qa.csv",
    "complexity": "domain_baseline_complexity.csv",
    "selection": "domain_baseline_selection.csv",
    "deltas": "domain_baseline_deltas.csv",
}
REQUIRED_OUTPUT_FILENAMES: tuple[str, ...] = (
    "domain_baseline_split_metrics.csv",
    "domain_baseline_keybands.csv",
    "domain_baseline_wavelengths.csv",
    "domain_baseline_slopes.csv",
    "domain_baseline_depth.csv",
    "domain_baseline_shape_qa.csv",
    "domain_baseline_complexity.csv",
    "domain_baseline_selection.csv",
    "domain_baseline_deltas.csv",
    "e11_run_registry.csv",
    "e11_run_manifest.json",
    "e11_decision_report.md",
)

_METRIC_PREFIX = [
    "model_id",
    "canonical_baseline",
    "aliases",
    "retrained",
    "product_eligible",
    "model_evidence_role",
    "macro_weight",
    "formal_split",
    "evaluation_split",
    "evidence_role",
]
_METRIC_SUFFIX = [
    "n_samples",
    "support_status",
    "n_observed_cells",
    "rmse",
    "mae",
    "bias",
    "r2",
    "r2_status",
    "skill_vs_train_mean",
    "skill_status",
]
TABLE_SCHEMAS: dict[str, tuple[str, ...]] = {
    "split_metrics": tuple([*_METRIC_PREFIX, *_METRIC_SUFFIX]),
    "keyband_metrics": tuple([*_METRIC_PREFIX, "band_nm", *_METRIC_SUFFIX]),
    "wavelength_metrics": tuple([*_METRIC_PREFIX, "wavelength_nm", *_METRIC_SUFFIX]),
    "slope_metrics": tuple(
        [*_METRIC_PREFIX, "slope_name", "start_nm", "end_nm", *_METRIC_SUFFIX]
    ),
    "depth_metrics": tuple(
        [
            *_METRIC_PREFIX,
            "depth_scheme",
            "depth_bin",
            "n_samples",
            "n_observed_cells",
            "target_variance",
            "support_status",
            "rmse",
            "mae",
            "bias",
            "r2",
            "r2_status",
            "skill_vs_train_mean",
            "skill_status",
        ]
    ),
    "shape_qa": tuple(
        [
            *_METRIC_PREFIX,
            *_METRIC_SUFFIX,
            "nonmonotonic_adjacent_fraction",
            "clip_low_fraction",
            "clip_high_fraction",
            "b2_negative_slope_floor_fraction",
        ]
    ),
    "complexity": (
        "model_id",
        "canonical_baseline",
        "formal_split",
        "model_parameter_count",
        "model_bytes",
        "serving_predictor_count",
        "reconstruction_degrees_of_freedom",
        "training_wall_time_seconds",
    ),
    "selection": (
        "model_id",
        "canonical_baseline",
        "formal_split",
        "selection_status",
        "selected_rank",
        "rank_3_validation_rmse",
        "rank_6_validation_rmse",
        "rank_12_validation_rmse",
    ),
}
DELTA_SCHEMA: tuple[str, ...] = (
    "row_type",
    "estimand",
    "canonical_variant",
    "reference_variant",
    "reference_retrained",
    "reference_product_eligible",
    "reference_evidence_role",
    "comparator_variant",
    "comparator_aliases",
    "comparator_retrained",
    "comparator_product_eligible",
    "comparator_evidence_role",
    "table_name",
    "metric_name",
    "key",
    "formal_split",
    "evaluation_split",
    "favorable_direction",
    "reference_value",
    "comparator_value",
    "raw_delta_reference_minus_comparator",
    "favorable_delta",
    "paired_support",
    "delta_status",
    "unweighted_favorable_delta",
    "support_weighted_favorable_delta",
    "unweighted_raw_delta",
    "support_weighted_raw_delta",
    "available_split_count",
    "unavailable_split_count",
)

_SENSITIVE_COLUMN_TOKENS = (
    "prediction",
    "observation",
    "observed_value",
    "target_value",
    "row_id",
    "sample_id",
    "source_id",
    "cruise_id",
    "profile_id",
    "station_id",
    "cast_id",
)
_SENSITIVE_TEXT_RE = re.compile(
    r"(?i)\b(prediction|observation|observed_value|target_value|row_id|sample_id|source_id|cruise_id|profile_id)\b"
)
_ABSOLUTE_PATH_RE = re.compile(
    r"(?i)(?:[A-Z]:[\\/]|\\\\[^\\/\s]+[\\/][^\\/\s]+|/(?:home|Users|mnt|var|tmp|data|private)(?:/|\b))"
)


def _atomic_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    return path


def _atomic_csv(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)
    return path


def _output_record(project_root: Path, path: Path) -> dict[str, str]:
    return {
        "display_path": project_relative(project_root, path),
        "sha256": sha256_file(path),
    }


def _validate_exact_columns(table_name: str, frame: pd.DataFrame, expected: tuple[str, ...]) -> pd.DataFrame:
    actual = tuple(str(column) for column in frame.columns)
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise E11AuditError(
            f"{table_name} schema mismatch: missing={missing} extra={extra}"
        )
    for column in actual:
        lower = column.lower()
        if any(token in lower for token in _SENSITIVE_COLUMN_TOKENS):
            raise E11AuditError(f"{table_name} contains privacy-sensitive column {column}")
    return frame.loc[:, list(expected)].copy()


def _validate_sensitive_text(table_name: str, frame: pd.DataFrame) -> None:
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        for value in frame[column].dropna().astype(str):
            if _ABSOLUTE_PATH_RE.search(value):
                raise E11AuditError(f"{table_name} contains a private absolute path")
            if _SENSITIVE_TEXT_RE.search(value):
                raise E11AuditError(f"{table_name} contains privacy-sensitive text")


def validate_output_schemas_and_privacy(
    *,
    project_root: Path,
    tables: Mapping[str, pd.DataFrame],
    deltas: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    expected_tables = set(OUTPUT_TABLE_FILENAMES) - {"deltas"}
    if set(tables) != expected_tables:
        raise E11AuditError("E11 audit package requires the exact aggregate table set")
    normalized: dict[str, pd.DataFrame] = {}
    for table_name in sorted(expected_tables):
        frame = _validate_exact_columns(table_name, tables[table_name], TABLE_SCHEMAS[table_name])
        _validate_sensitive_text(table_name, frame)
        text = frame.to_csv(index=False)
        if str(project_root.resolve()) in text or project_root.resolve().as_posix() in text:
            raise E11AuditError(f"{table_name} contains a private absolute path")
        normalized[table_name] = frame
    normalized_deltas = _validate_exact_columns("deltas", deltas, DELTA_SCHEMA)
    _validate_sensitive_text("deltas", normalized_deltas)
    return normalized, normalized_deltas


def _expected_key_values(table_name: str, frame: pd.DataFrame) -> set[tuple[object, ...]]:
    key_columns = METRIC_TABLE_KEYS[table_name]
    if not key_columns:
        return {()}
    return {
        tuple(row)
        for row in frame.loc[:, list(key_columns)].drop_duplicates().itertuples(index=False, name=None)
    }


def _validate_metric_table_completeness(table_name: str, frame: pd.DataFrame) -> None:
    key_columns = METRIC_TABLE_KEYS[table_name]
    if set(frame["model_id"].astype(str)) != set(E11_MODEL_ORDER):
        raise E11AuditError(f"{table_name} must contain the full reference and three baselines")
    if set(frame["formal_split"].astype(str)) != set(E11_FORMAL_SPLIT_ORDER):
        raise E11AuditError(f"{table_name} must contain exactly the six E11 formal splits")
    if set(frame["evaluation_split"].astype(str)) != set(EVALUATION_SPLITS):
        raise E11AuditError(f"{table_name} must contain exactly train, validation, and test rows")
    if frame.duplicated(["model_id", "formal_split", "evaluation_split", *key_columns], keep=False).any():
        raise E11AuditError(f"{table_name} contains duplicate package keys")
    expected_keys = _expected_key_values(table_name, frame)
    for model_id in E11_MODEL_ORDER:
        rows = frame.loc[frame["model_id"] == model_id]
        model = E11_MODEL_REGISTRY[model_id]
        if (
            set(rows["aliases"].fillna("").astype(str)) != {";".join(model.aliases)}
            or set(rows["retrained"].astype(bool)) != {model.retrained}
            or set(rows["product_eligible"].astype(bool)) != {model.product_eligible}
            or set(rows["model_evidence_role"].astype(str)) != {model.evidence_role}
            or set(pd.to_numeric(rows["macro_weight"], errors="coerce")) != {model.macro_weight}
        ):
            raise E11AuditError(f"{table_name} has inconsistent model metadata for {model_id}")
        for formal_split in E11_FORMAL_SPLIT_ORDER:
            for evaluation_split in EVALUATION_SPLITS:
                selected = rows.loc[
                    (rows["formal_split"] == formal_split)
                    & (rows["evaluation_split"] == evaluation_split)
                ]
                actual_keys = {
                    tuple(row)
                    for row in selected.loc[:, list(key_columns)].itertuples(index=False, name=None)
                } if key_columns else ({()} if len(selected) == 1 else set())
                if actual_keys != expected_keys:
                    raise E11AuditError(f"{table_name} is incomplete for {model_id}/{formal_split}/{evaluation_split}")
                expected_role = "formal_test" if evaluation_split == "test" else "qa_only"
                if set(selected["evidence_role"].astype(str)) != {expected_role}:
                    raise E11AuditError(f"{table_name} has an invalid evidence role")
    if table_name == "wavelength_metrics":
        wavelengths = set(pd.to_numeric(frame["wavelength_nm"], errors="coerce").astype(int))
        if wavelengths != set(range(275, 501)):
            raise E11AuditError("E11 wavelength table must contain all 226 wavelengths")
    if table_name == "depth_metrics":
        if set(frame["depth_scheme"].astype(str)) != {"v1_reporting", "mechanism_e12"}:
            raise E11AuditError("E11 depth table must contain both depth schemes")


def _validate_complexity(frame: pd.DataFrame) -> None:
    if set(frame["model_id"].astype(str)) != set(E11_MODEL_ORDER):
        raise E11AuditError("E11 complexity table must contain the full reference and three baselines")
    if set(frame["formal_split"].astype(str)) != set(E11_FORMAL_SPLIT_ORDER):
        raise E11AuditError("E11 complexity table must contain all six formal splits")
    if frame.duplicated(["model_id", "formal_split"], keep=False).any():
        raise E11AuditError("E11 complexity table contains duplicate rows")
    baseline_rows = frame.loc[frame["model_id"] != REFERENCE_MODEL_ID]
    times = pd.to_numeric(baseline_rows["training_wall_time_seconds"], errors="coerce")
    if not bool((np.isfinite(times) & (times > 0.0)).all()):
        raise E11AuditError("E11 complexity table requires positive per-job wall times")


def _validate_selection(frame: pd.DataFrame) -> None:
    if set(frame["model_id"].astype(str)) != set(E11_MODEL_ORDER):
        raise E11AuditError("E11 selection table must contain the full reference and three baselines")
    if set(frame["formal_split"].astype(str)) != set(E11_FORMAL_SPLIT_ORDER):
        raise E11AuditError("E11 selection table must contain all six formal splits")
    if frame.duplicated(["model_id", "formal_split"], keep=False).any():
        raise E11AuditError("E11 selection table contains duplicate rows")


def validate_audit_package_completeness(
    tables: Mapping[str, pd.DataFrame],
    deltas: pd.DataFrame,
) -> None:
    for table_name in METRIC_TABLE_KEYS:
        _validate_metric_table_completeness(table_name, tables[table_name])
    _validate_complexity(tables["complexity"])
    _validate_selection(tables["selection"])
    expected_deltas = build_e11_deltas(tables).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            deltas.reset_index(drop=True),
            expected_deltas,
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as exc:
        raise E11AuditError("E11 audit package delta table is incomplete or inconsistent") from exc


def _status_count_lines(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    lines: list[str] = []
    for table_name in sorted(name for name in tables if name in METRIC_TABLE_KEYS):
        frame = tables[table_name]
        for status_column in ("support_status", "r2_status", "skill_status"):
            if status_column not in frame:
                continue
            counts = frame[status_column].fillna("unavailable").astype(str).value_counts().sort_index()
            for status in ("empty", "unavailable", "low_variance", "low_variance_unavailable"):
                count = int(counts.get(status, 0))
                if count:
                    lines.append(f"- table={table_name}; {status_column}={status}; count={count}")
    return lines or ["- no unavailable or low-variance aggregate rows"]


def decision_report(
    tables: Mapping[str, pd.DataFrame],
    deltas: pd.DataFrame,
    *,
    reference_comparison_rows: int,
    reference_max_abs_metric_difference: float,
) -> str:
    split_summary = deltas.loc[
        (deltas["row_type"] == "six_split_summary")
        & (deltas["table_name"] == "split_metrics")
        & (deltas["metric_name"] == "rmse")
        & (deltas["key"] == "overall")
    ].copy()
    lines = [
        "# E11 Domain Spectral Baseline Decision Package",
        "",
        "- status: `evaluation_complete`",
        "- decision_boundary: formal test evidence cannot promote, replace, or retune SPVA-Ag v1.0",
        f"- reference_comparison_rows: `{reference_comparison_rows}`",
        f"- reference_max_abs_metric_difference: `{reference_max_abs_metric_difference}`",
        "- prediction_cache_written: `false`",
        "",
        "## Six-Split Test RMSE Favorable Deltas",
        "",
    ]
    for _, row in split_summary.sort_values("comparator_variant").iterrows():
        lines.append(
            "- "
            f"estimand={row['estimand']}; comparator={row['comparator_variant']}; "
            f"unweighted={row['unweighted_favorable_delta']}; "
            f"support_weighted={row['support_weighted_favorable_delta']}; "
            f"available_splits={row['available_split_count']}; "
            f"status={row['delta_status']}"
        )
    lines.extend(
        [
            "",
            "## Unavailable And Low-Variance Counts",
            "",
            *_status_count_lines(tables),
            "",
            "Empty rows are retained as explicit unsupported strata and are not counted as failures.",
            "",
            "## Output Scope",
            "",
            "- train and validation rows are QA-only",
            "- test rows are formal evidence",
            "- row-level predictions, observations, IDs, and private paths are not emitted",
            "",
        ]
    )
    return "\n".join(lines)


def write_e11_audit_package(
    *,
    project_root: Path | str,
    output_root: Path | str,
    tables: Mapping[str, pd.DataFrame],
    deltas: pd.DataFrame,
    input_fingerprint: str,
    input_snapshot_after_evaluation: Mapping[str, object],
    reference_comparison_rows: int,
    reference_max_abs_metric_difference: float,
) -> dict[str, Path]:
    """Write only the preregistered aggregate E11 package and update manifest."""

    root = Path(project_root).resolve()
    destination = Path(output_root).resolve()
    project_relative(root, destination)
    registry_path = destination / "e11_run_registry.csv"
    manifest_path = destination / "e11_run_manifest.json"
    if not registry_path.is_file() or not manifest_path.is_file():
        raise E11AuditError("E11 audit package requires the training registry and run manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "training_complete_evaluation_pending":
        raise E11AuditError("E11 evaluation requires training_complete_evaluation_pending status")
    if str(input_snapshot_after_evaluation.get("fingerprint", "")) != str(input_fingerprint):
        raise E11AuditError("E11 after-evaluation snapshot must match the immutable input fingerprint")
    tables, deltas = validate_output_schemas_and_privacy(project_root=root, tables=tables, deltas=deltas)
    validate_audit_package_completeness(tables, deltas)

    formal_output_names = {*OUTPUT_TABLE_FILENAMES.values(), "e11_decision_report.md"}
    existing = sorted(name for name in formal_output_names if (destination / name).exists())
    if existing:
        raise E11AuditError(f"E11 formal evaluation outputs are immutable once created: {existing}")

    staging = destination / f".evaluation-staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=False, exist_ok=False)
    promoted: list[Path] = []
    original_manifest = manifest_path.read_bytes()
    try:
        for table_name, filename in OUTPUT_TABLE_FILENAMES.items():
            frame = deltas if table_name == "deltas" else tables[table_name]
            _atomic_csv(staging / filename, frame)
        _atomic_text(
            staging / "e11_decision_report.md",
            decision_report(
                tables,
                deltas,
                reference_comparison_rows=reference_comparison_rows,
                reference_max_abs_metric_difference=reference_max_abs_metric_difference,
            ),
        )
        for filename in sorted(formal_output_names):
            final_path = destination / filename
            (staging / filename).replace(final_path)
            promoted.append(final_path)

        generated: dict[str, Path] = {filename: destination / filename for filename in formal_output_names}
        generated[registry_path.name] = registry_path
        output_records = {filename: _output_record(root, path) for filename, path in generated.items()}
        output_records[manifest_path.name] = {
            "display_path": project_relative(root, manifest_path),
            "sha256": "excluded_self_reference",
        }
        manifest.update(
            {
                "status": "evaluation_complete",
                "evaluation_input_fingerprint": str(input_fingerprint),
                "input_snapshot_after_evaluation": dict(input_snapshot_after_evaluation),
                "reference_comparison": {
                    "rows": int(reference_comparison_rows),
                    "max_abs_metric_difference": float(reference_max_abs_metric_difference),
                },
                "evaluation_contract": {
                    "metric_source": "independent_E01_formulas",
                    "scale": "original_ag",
                    "support": "observed_mask_cells_only",
                    "bias": "prediction_minus_observation",
                    "baseline": "split_specific_train_fold_mean",
                    "formal_estimands": [
                        [f"full_minus_{baseline}", REFERENCE_MODEL_ID, baseline]
                        for baseline in E11_BASELINE_ORDER
                    ],
                    "test_split_macro_gate": list(E11_FORMAL_SPLIT_ORDER),
                    "prediction_cache_written": False,
                    "native_reconstruction": True,
                    "log_clip": list(E11_LOG_CLIP),
                },
                "decision_boundary": {
                    "formal_test_can_promote_or_retune_v1": False,
                    "train_validation_role": "qa_only",
                    "stress_failures_retained": True,
                },
                "model_views": {
                    name: {
                        "aliases": list(value.aliases),
                        "retrained": value.retrained,
                        "product_eligible": value.product_eligible,
                        "evidence_role": value.evidence_role,
                        "macro_weight": value.macro_weight,
                    }
                    for name, value in E11_MODEL_REGISTRY.items()
                },
                "evaluation_outputs": output_records,
            }
        )
        _atomic_text(
            manifest_path,
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        )
        generated[manifest_path.name] = manifest_path
        return {name: generated[name] for name in REQUIRED_OUTPUT_FILENAMES}
    except Exception:
        for path in promoted:
            path.unlink(missing_ok=True)
        restore_path = manifest_path.with_name(f"{manifest_path.name}.restore-{uuid.uuid4().hex}")
        restore_path.write_bytes(original_manifest)
        os.replace(restore_path, manifest_path)
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)


__all__ = [
    "DELTA_SCHEMA",
    "OUTPUT_TABLE_FILENAMES",
    "REQUIRED_OUTPUT_FILENAMES",
    "TABLE_SCHEMAS",
    "_atomic_csv",
    "decision_report",
    "validate_audit_package_completeness",
    "validate_output_schemas_and_privacy",
    "write_e11_audit_package",
]
