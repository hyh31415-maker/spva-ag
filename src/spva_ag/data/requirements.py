from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spva_ag.data.build_model_view import (
    ModelViewBuildConfig,
    TARGET_WAVELENGTHS,
    _forbidden_source_columns,
    _missing_columns,
    _read_table,
)
from spva_ag.models.spva_ag_v1 import (
    DEFAULT_BASE_DYNAMIC_FEATURES,
    DEFAULT_GATE_QC_FEATURES,
    DEFAULT_OPTICAL_FEATURES,
    DEFAULT_STATIC_FEATURES,
)
from spva_ag.training.transforms import replace_sentinels_with_nan


REQUIRED_SAMPLE_COLUMNS: tuple[str, ...] = (
    "sample_id",
    *DEFAULT_BASE_DYNAMIC_FEATURES,
    *DEFAULT_OPTICAL_FEATURES,
    *DEFAULT_STATIC_FEATURES,
    *DEFAULT_GATE_QC_FEATURES,
)
REQUIRED_TARGET_COLUMNS: tuple[str, ...] = ("sample_id", "wavelength_nm", "ag")
COVARIATE_GROUPS: dict[str, tuple[str, ...]] = {
    "base_dynamic": DEFAULT_BASE_DYNAMIC_FEATURES,
    "surface_optical": DEFAULT_OPTICAL_FEATURES,
    "static": DEFAULT_STATIC_FEATURES,
    "gate_qc": DEFAULT_GATE_QC_FEATURES,
}
COVARIATE_HIGH_MISSING_FRACTION = 0.50


@dataclass(frozen=True)
class DataRequirementReport:
    status: str
    sample_table: str
    target_table: str
    output_dir: str
    required_sample_columns: list[str]
    required_target_columns: list[str]
    required_target_wavelengths: list[int]
    missing_files: list[str]
    missing_sample_columns: list[str]
    missing_target_columns: list[str]
    missing_target_wavelengths: list[int]
    duplicate_sample_ids: list[str]
    duplicate_target_keys: list[dict[str, Any]]
    sample_ids_without_targets: list[str]
    target_ids_without_samples: list[str]
    ignored_forbidden_sample_columns: list[str]
    sample_rows: int | None
    target_rows: int | None
    present_target_wavelengths: list[int]
    covariate_group_summary: dict[str, dict[str, Any]]
    covariate_column_coverage: dict[str, float]
    all_missing_covariate_columns: list[str]
    non_numeric_covariate_columns: list[str]
    high_missing_covariate_columns: list[dict[str, Any]]
    covariate_range_issues: list[str]
    issues: list[str]
    warnings: list[str]


def _sample_required_columns(config: ModelViewBuildConfig) -> list[str]:
    return [
        config.sample_id_column,
        *DEFAULT_BASE_DYNAMIC_FEATURES,
        *DEFAULT_OPTICAL_FEATURES,
        *DEFAULT_STATIC_FEATURES,
        *DEFAULT_GATE_QC_FEATURES,
    ]


def _target_required_columns(config: ModelViewBuildConfig) -> list[str]:
    return [config.sample_id_column, config.wavelength_column, config.target_value_column]


def _read_or_issue(path: Path, label: str, issues: list[str]) -> pd.DataFrame | None:
    try:
        return _read_table(path)
    except Exception as exc:  # noqa: BLE001 - report local data blockers without traceback.
        issues.append(f"Could not read {label} table {path}: {exc}")
        return None


def _duplicate_values(frame: pd.DataFrame, column: str) -> list[str]:
    duplicates = frame.loc[frame[column].astype(str).duplicated(), column]
    return sorted(duplicates.astype(str).unique().tolist())


def _duplicate_target_keys(
    frame: pd.DataFrame,
    sample_column: str,
    wavelength_column: str,
) -> list[dict[str, Any]]:
    duplicated = frame.loc[
        frame.duplicated([sample_column, wavelength_column]),
        [sample_column, wavelength_column],
    ]
    out = []
    for row in duplicated.drop_duplicates().itertuples(index=False):
        out.append({"sample_id": str(row[0]), "wavelength_nm": int(row[1])})
    return out


def _covariate_numeric_values(series: pd.Series) -> tuple[np.ndarray, int]:
    numeric = pd.to_numeric(series, errors="coerce")
    non_numeric = int((series.notna() & numeric.isna()).sum())
    values = replace_sentinels_with_nan(numeric.to_numpy(dtype=float))
    return values, non_numeric


def _finite_coverage(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.isfinite(values).mean())


def _negative_count(values: np.ndarray) -> int:
    finite = np.isfinite(values)
    return int((values[finite] < 0).sum())


def _invalid_binary_count(values: np.ndarray) -> int:
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return 0
    return int((~np.isin(finite_values, [0.0, 1.0])).sum())


def _out_of_unit_circle_count(values: np.ndarray) -> int:
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return 0
    return int((np.abs(finite_values) > 1.0 + 1.0e-6).sum())


def _validate_covariates(
    frame: pd.DataFrame,
    issues: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    coverage: dict[str, float] = {}
    numeric_values: dict[str, np.ndarray] = {}
    all_missing: list[str] = []
    non_numeric: list[str] = []
    high_missing: list[dict[str, Any]] = []
    group_summary: dict[str, dict[str, Any]] = {}
    range_issues: list[str] = []

    for group_name, columns in COVARIATE_GROUPS.items():
        present = [column for column in columns if column in frame.columns]
        group_coverages = []
        group_all_missing = []
        for column in present:
            values, non_numeric_count = _covariate_numeric_values(frame[column])
            numeric_values[column] = values
            finite_coverage = _finite_coverage(values)
            coverage[column] = finite_coverage
            group_coverages.append(finite_coverage)
            if non_numeric_count:
                non_numeric.append(column)
                issues.append(
                    f"Covariate {column} contains {non_numeric_count} non-numeric value(s)"
                )
            if finite_coverage == 0.0:
                all_missing.append(column)
                group_all_missing.append(column)
                issues.append(f"Covariate {column} has no finite usable values")
            elif finite_coverage < COVARIATE_HIGH_MISSING_FRACTION:
                entry = {
                    "column": column,
                    "group": group_name,
                    "finite_coverage": finite_coverage,
                }
                high_missing.append(entry)
                warnings.append(
                    f"Covariate {column} has low finite coverage: {finite_coverage:.3f}"
                )

        group_summary[group_name] = {
            "required_columns": len(columns),
            "present_columns": len(present),
            "finite_min_coverage": min(group_coverages) if group_coverages else 0.0,
            "finite_mean_coverage": float(np.mean(group_coverages)) if group_coverages else 0.0,
            "all_missing_columns": group_all_missing,
        }

    for column in [
        "depth_m",
        "satellite_gapfill_level",
        "satellite_source_year_count",
        "local_modis_sample_distance_km",
    ]:
        values = numeric_values.get(column)
        if values is not None:
            count = _negative_count(values)
            if count:
                range_issues.append(f"Covariate {column} has {count} negative value(s)")

    for column in ["satellite_available", "satellite_high_risk_gapfill_flag"]:
        values = numeric_values.get(column)
        if values is not None:
            count = _invalid_binary_count(values)
            if count:
                range_issues.append(f"Covariate {column} has {count} non-binary value(s)")

    for column in [
        "season_sin",
        "season_cos",
        "season2_sin",
        "season2_cos",
        "season3_sin",
        "season3_cos",
    ]:
        values = numeric_values.get(column)
        if values is not None:
            count = _out_of_unit_circle_count(values)
            if count:
                range_issues.append(f"Covariate {column} has {count} value(s) outside [-1, 1]")

    depth = numeric_values.get("depth_m")
    log_depth = numeric_values.get("log1p_depth")
    if depth is not None and log_depth is not None:
        finite = np.isfinite(depth) & np.isfinite(log_depth) & (depth >= 0)
        if finite.any():
            delta = np.abs(log_depth[finite] - np.log1p(depth[finite]))
            mismatch_count = int((delta > 5.0e-3).sum())
            if mismatch_count:
                range_issues.append(
                    "Covariate log1p_depth disagrees with depth_m for "
                    f"{mismatch_count} row(s)"
                )

    for issue in range_issues:
        issues.append(issue)

    return {
        "covariate_group_summary": group_summary,
        "covariate_column_coverage": coverage,
        "all_missing_covariate_columns": sorted(set(all_missing)),
        "non_numeric_covariate_columns": sorted(set(non_numeric)),
        "high_missing_covariate_columns": high_missing,
        "covariate_range_issues": range_issues,
    }


def validate_model_view_inputs(config: ModelViewBuildConfig) -> DataRequirementReport:
    sample_path = Path(config.sample_table)
    target_path = Path(config.target_table)
    output_dir = Path(config.output_dir)
    required_sample = _sample_required_columns(config)
    required_target = _target_required_columns(config)
    issues: list[str] = []
    warnings: list[str] = []

    missing_files = []
    for path in [sample_path, target_path]:
        if not path.exists():
            missing_files.append(str(path))
            issues.append(f"Missing required input file: {path}")

    sample_frame: pd.DataFrame | None = None
    target_frame: pd.DataFrame | None = None
    if not missing_files:
        sample_frame = _read_or_issue(sample_path, "sample", issues)
        target_frame = _read_or_issue(target_path, "target", issues)

    missing_sample_columns: list[str] = []
    duplicate_sample_ids: list[str] = []
    ignored_forbidden_sample_columns: list[str] = []
    sample_ids: set[str] = set()
    sample_rows = None
    covariate_payload: dict[str, Any] = {
        "covariate_group_summary": {},
        "covariate_column_coverage": {},
        "all_missing_covariate_columns": [],
        "non_numeric_covariate_columns": [],
        "high_missing_covariate_columns": [],
        "covariate_range_issues": [],
    }
    if sample_frame is not None:
        sample_rows = int(len(sample_frame))
        missing_sample_columns = _missing_columns(sample_frame, required_sample)
        if missing_sample_columns:
            issues.append(
                f"Source sample table missing required column(s): {missing_sample_columns}"
            )
        if config.sample_id_column in sample_frame.columns:
            duplicate_sample_ids = _duplicate_values(sample_frame, config.sample_id_column)
            if duplicate_sample_ids:
                issues.append(f"Source sample table has duplicate sample id(s): {duplicate_sample_ids}")
            sample_ids = set(sample_frame[config.sample_id_column].astype(str).tolist())
        source_extra = [
            column
            for column in sample_frame.columns
            if column not in required_sample and column != config.sample_id_column
        ]
        ignored_forbidden_sample_columns = sorted(_forbidden_source_columns(source_extra))
        if ignored_forbidden_sample_columns:
            warnings.append(
                "Forbidden or target-adjacent source column(s) are present but ignored: "
                f"{ignored_forbidden_sample_columns}"
            )
        covariate_payload = _validate_covariates(sample_frame, issues, warnings)

    missing_target_columns: list[str] = []
    duplicate_target_keys: list[dict[str, Any]] = []
    present_target_wavelengths: list[int] = []
    missing_target_wavelengths: list[int] = []
    sample_ids_without_targets: list[str] = []
    target_ids_without_samples: list[str] = []
    target_rows = None
    if target_frame is not None:
        target_rows = int(len(target_frame))
        missing_target_columns = _missing_columns(target_frame, required_target)
        if missing_target_columns:
            issues.append(
                f"Source target table missing required column(s): {missing_target_columns}"
            )
        if not missing_target_columns:
            duplicate_target_keys = _duplicate_target_keys(
                target_frame,
                config.sample_id_column,
                config.wavelength_column,
            )
            if duplicate_target_keys:
                issues.append("Source target table has duplicate sample/wavelength rows")
            wavelengths = pd.to_numeric(
                target_frame[config.wavelength_column],
                errors="coerce",
            )
            present_target_wavelengths = sorted(
                int(value)
                for value in wavelengths.dropna().unique().tolist()
                if int(value) in TARGET_WAVELENGTHS
            )
            present_set = set(present_target_wavelengths)
            missing_target_wavelengths = [
                wavelength for wavelength in TARGET_WAVELENGTHS if wavelength not in present_set
            ]
            if missing_target_wavelengths:
                issues.append(
                    "Source target table missing target wavelength(s): "
                    f"{missing_target_wavelengths}"
                )
            if sample_ids:
                target_ids = set(target_frame[config.sample_id_column].astype(str).tolist())
                sample_ids_without_targets = sorted(sample_ids - target_ids)
                target_ids_without_samples = sorted(target_ids - sample_ids)
                if sample_ids_without_targets:
                    issues.append(
                        "Source sample table contains sample id(s) without target rows: "
                        f"{sample_ids_without_targets}"
                    )
                if target_ids_without_samples:
                    warnings.append(
                        "Target table contains id(s) absent from the sample table and will be ignored: "
                        f"{target_ids_without_samples}"
                    )

    status = "blocked" if issues else "ready"
    return DataRequirementReport(
        status=status,
        sample_table=str(sample_path),
        target_table=str(target_path),
        output_dir=str(output_dir),
        required_sample_columns=required_sample,
        required_target_columns=required_target,
        required_target_wavelengths=list(TARGET_WAVELENGTHS),
        missing_files=missing_files,
        missing_sample_columns=missing_sample_columns,
        missing_target_columns=missing_target_columns,
        missing_target_wavelengths=missing_target_wavelengths,
        duplicate_sample_ids=duplicate_sample_ids,
        duplicate_target_keys=duplicate_target_keys,
        sample_ids_without_targets=sample_ids_without_targets,
        target_ids_without_samples=target_ids_without_samples,
        ignored_forbidden_sample_columns=ignored_forbidden_sample_columns,
        sample_rows=sample_rows,
        target_rows=target_rows,
        present_target_wavelengths=present_target_wavelengths,
        covariate_group_summary=covariate_payload["covariate_group_summary"],
        covariate_column_coverage=covariate_payload["covariate_column_coverage"],
        all_missing_covariate_columns=covariate_payload["all_missing_covariate_columns"],
        non_numeric_covariate_columns=covariate_payload["non_numeric_covariate_columns"],
        high_missing_covariate_columns=covariate_payload["high_missing_covariate_columns"],
        covariate_range_issues=covariate_payload["covariate_range_issues"],
        issues=issues,
        warnings=warnings,
    )


def _markdown_list(items: list[Any], *, empty: str) -> str:
    if not items:
        return f"- {empty}\n"
    return "".join(f"- {item}\n" for item in items)


def _covariate_summary_markdown(summary: dict[str, dict[str, Any]]) -> str:
    if not summary:
        return "- unavailable\n"
    lines = []
    for group, payload in summary.items():
        lines.append(
            "- "
            f"{group}: required={payload['required_columns']}, "
            f"present={payload['present_columns']}, "
            f"finite_min_coverage={payload['finite_min_coverage']:.3f}, "
            f"finite_mean_coverage={payload['finite_mean_coverage']:.3f}, "
            f"all_missing={payload['all_missing_columns']}"
        )
    return "\n".join(lines) + "\n"


def requirement_report_to_markdown(report: DataRequirementReport) -> str:
    lines = [
        "# SPVA-Ag Data Requirements Preflight",
        "",
        f"- status: {report.status}",
        f"- sample_table: {report.sample_table}",
        f"- target_table: {report.target_table}",
        f"- output_dir: {report.output_dir}",
        f"- sample_rows: {report.sample_rows if report.sample_rows is not None else 'unavailable'}",
        f"- target_rows: {report.target_rows if report.target_rows is not None else 'unavailable'}",
        f"- required_target_wavelengths: {len(report.required_target_wavelengths)}",
        f"- present_target_wavelengths: {len(report.present_target_wavelengths)}",
        "",
        "## Issues",
        _markdown_list(report.issues, empty="none"),
        "## Warnings",
        _markdown_list(report.warnings, empty="none"),
        "## Missing Sample Columns",
        _markdown_list(report.missing_sample_columns, empty="none"),
        "## Missing Target Columns",
        _markdown_list(report.missing_target_columns, empty="none"),
        "## Missing Target Wavelengths",
        _markdown_list(report.missing_target_wavelengths, empty="none"),
        "## Covariate Group Summary",
        _covariate_summary_markdown(report.covariate_group_summary),
        "## All-Missing Covariates",
        _markdown_list(report.all_missing_covariate_columns, empty="none"),
        "## Non-Numeric Covariates",
        _markdown_list(report.non_numeric_covariate_columns, empty="none"),
        "## High-Missing Covariates",
        _markdown_list(report.high_missing_covariate_columns, empty="none"),
        "## Covariate Range Issues",
        _markdown_list(report.covariate_range_issues, empty="none"),
        "## Ignored Forbidden Sample Columns",
        _markdown_list(report.ignored_forbidden_sample_columns, empty="none"),
    ]
    return "\n".join(lines).rstrip() + "\n"


def write_requirement_report(
    report: DataRequirementReport,
    report_dir: str | Path,
    *,
    stem: str = "data_requirements_preflight",
) -> dict[str, Path]:
    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    markdown_path = out_dir / f"{stem}.md"
    json_path.write_text(
        json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(requirement_report_to_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": markdown_path}


__all__ = [
    "COVARIATE_GROUPS",
    "DataRequirementReport",
    "REQUIRED_SAMPLE_COLUMNS",
    "REQUIRED_TARGET_COLUMNS",
    "requirement_report_to_markdown",
    "validate_model_view_inputs",
    "write_requirement_report",
]
