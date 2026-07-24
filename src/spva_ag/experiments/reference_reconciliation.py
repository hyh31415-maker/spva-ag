from __future__ import annotations

import hashlib
import shutil
import uuid
from pathlib import Path, PurePath
from typing import Any

import pandas as pd


FORMAL_TEST_SPLITS: tuple[str, ...] = (
    "operational_pangaea/test",
    "strict_pangaea/test",
    "seabass_internal/test",
    "coastal_open/test",
    "geographic_block/test",
    "cruise_experiment/test",
)
CONTINUOUS_CORE_METRICS: tuple[str, ...] = (
    "rmse",
    "mae",
    "bias",
    "r2",
    "skill_vs_train_mean",
)
EXACT_COUNT_METRICS: tuple[str, ...] = (
    "n_samples",
    "n_observed_cells",
)
STATUS_METRICS: tuple[str, ...] = (
    "r2_status",
    "skill_status",
)
REQUIRED_METRICS: tuple[str, ...] = CONTINUOUS_CORE_METRICS + EXACT_COUNT_METRICS + STATUS_METRICS
NUMERIC_EPSILON = 1e-12


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_fresh_ignored_output_root(project_root: Path, output_root: Path) -> Path:
    resolved_project = Path(project_root).resolve()
    allowed_root = (resolved_project / "outputs").resolve()
    resolved_output = Path(output_root).resolve()
    try:
        resolved_output.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError(
            f"reference-reconciliation output must stay under ignored outputs/, got: {output_root}"
        ) from exc
    if resolved_output.exists():
        raise FileExistsError(f"reference-reconciliation output root must be fresh and absent: {resolved_output}")
    return resolved_output


def build_display_path_record(
    project_root: Path,
    path: str | Path,
    *,
    sha256: str | None = None,
) -> dict[str, str]:
    project_root = Path(project_root).resolve()
    path_str = str(path)
    candidate = Path(path)
    try:
        resolved_candidate = candidate.resolve()
    except OSError:
        resolved_candidate = None

    if resolved_candidate is not None:
        try:
            display_path = resolved_candidate.relative_to(project_root).as_posix()
        except ValueError:
            display_path = f"external/{PurePath(path_str).name}"
    else:
        display_path = f"external/{PurePath(path_str).name}"

    if sha256 is None:
        if candidate.exists() and candidate.is_file():
            sha256 = sha256_file(candidate)
        else:
            sha256 = "unavailable"

    return {
        "display_path": display_path,
        "sha256": str(sha256),
    }


def _table_issues(frame: pd.DataFrame, *, label: str) -> list[str]:
    issues: list[str] = []
    if "split_name" not in frame.columns:
        issues.append(f"{label}:missing_split_name_column")
    for metric_name in REQUIRED_METRICS:
        if metric_name not in frame.columns:
            issues.append(f"{label}:missing_required_column:{metric_name}")
    if "split_name" in frame.columns:
        filtered = frame.loc[frame["split_name"].isin(FORMAL_TEST_SPLITS), "split_name"]
        duplicates = sorted(set(filtered[filtered.duplicated()].tolist()))
        for split_name in duplicates:
            issues.append(f"{label}:duplicate_formal_split_key:{split_name}")
    return issues


def _duplicate_split_names(issues: list[str]) -> set[str]:
    prefix = "duplicate_formal_split_key:"
    return {issue.split(prefix, 1)[1] for issue in issues if prefix in issue}


def _missing_split_name(issues: list[str]) -> bool:
    return any(issue.endswith("missing_split_name_column") for issue in issues)


def _append_table_issue_rows(rows: list[dict[str, object]], issues: list[str]) -> None:
    for issue in issues:
        metric_name = "table_contract"
        if "missing_required_column:" in issue:
            metric_name = issue.rsplit(":", 1)[-1]
        elif issue.endswith("missing_split_name_column") or "duplicate_formal_split_key:" in issue:
            metric_name = "split_name"
        rows.append(
            {
                "scope": "table",
                "split_name": "table_contract",
                "metric_name": metric_name,
                "comparison_rule": "table_contract",
                "tolerance": None,
                "reference_value": None,
                "candidate_value": None,
                "difference_abs": None,
                "status": "fail",
                "issue": issue,
            }
        )


def _split_index(frame: pd.DataFrame, *, excluded_splits: set[str]) -> pd.DataFrame:
    if "split_name" not in frame.columns:
        return pd.DataFrame(columns=frame.columns)
    filtered = frame.loc[
        frame["split_name"].isin(FORMAL_TEST_SPLITS) & ~frame["split_name"].isin(excluded_splits)
    ].copy()
    return filtered.set_index("split_name", drop=False)


def _to_number(value: object) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return None
    return float(numeric)


def _normalized_scalar(value: object) -> object:
    if pd.isna(value):
        return None
    if hasattr(value, "item") and callable(getattr(value, "item")):
        extracted = value.item()
        if extracted is not value:
            return _normalized_scalar(extracted)
    return value


def _within_tolerance(difference_abs: float, tolerance: float) -> bool:
    return difference_abs <= (tolerance + NUMERIC_EPSILON)


def _append_unavailable_rows(rows: list[dict[str, object]], *, split_name: str, issue: str, tolerance: float) -> None:
    for metric_name in REQUIRED_METRICS:
        rows.append(
            {
                "scope": "split",
                "split_name": split_name,
                "metric_name": metric_name,
                "comparison_rule": "missing_required_value",
                "tolerance": tolerance if metric_name in CONTINUOUS_CORE_METRICS else None,
                "reference_value": None,
                "candidate_value": None,
                "difference_abs": None,
                "status": "unavailable",
                "issue": issue,
            }
        )


def _macro_unavailable_rows(rows: list[dict[str, object]], *, tolerance: float, issue: str) -> None:
    for metric_name in CONTINUOUS_CORE_METRICS:
        rows.append(
            {
                "scope": "macro_mean",
                "split_name": "macro_mean",
                "metric_name": metric_name,
                "comparison_rule": "abs_diff_le_tolerance",
                "tolerance": tolerance,
                "reference_value": None,
                "candidate_value": None,
                "difference_abs": None,
                "status": "unavailable",
                "issue": issue,
            }
        )


def compare_metric_tables(reference: pd.DataFrame, candidate: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    reference_issues = _table_issues(reference, label="reference")
    candidate_issues = _table_issues(candidate, label="candidate")
    _append_table_issue_rows(rows, reference_issues)
    _append_table_issue_rows(rows, candidate_issues)

    reference_missing_split_name = _missing_split_name(reference_issues)
    candidate_missing_split_name = _missing_split_name(candidate_issues)
    reference_duplicate_splits = _duplicate_split_names(reference_issues)
    candidate_duplicate_splits = _duplicate_split_names(candidate_issues)

    reference_by_split = _split_index(reference, excluded_splits=reference_duplicate_splits)
    candidate_by_split = _split_index(candidate, excluded_splits=candidate_duplicate_splits)

    for split_name in FORMAL_TEST_SPLITS:
        if reference_missing_split_name:
            _append_unavailable_rows(rows, split_name=split_name, issue="reference_table_identity_failure", tolerance=tolerance)
            continue
        if candidate_missing_split_name:
            _append_unavailable_rows(rows, split_name=split_name, issue="candidate_table_identity_failure", tolerance=tolerance)
            continue
        if split_name in reference_duplicate_splits:
            _append_unavailable_rows(rows, split_name=split_name, issue="reference_duplicate_formal_split_key", tolerance=tolerance)
            continue
        if split_name in candidate_duplicate_splits:
            _append_unavailable_rows(rows, split_name=split_name, issue="candidate_duplicate_formal_split_key", tolerance=tolerance)
            continue

        reference_present = split_name in reference_by_split.index
        candidate_present = split_name in candidate_by_split.index
        if not reference_present or not candidate_present:
            if not reference_present and not candidate_present:
                issue = "missing_reference_and_candidate_split"
            elif not reference_present:
                issue = "missing_reference_split"
            else:
                issue = "missing_candidate_split"
            _append_unavailable_rows(rows, split_name=split_name, issue=issue, tolerance=tolerance)
            continue

        reference_row = reference_by_split.loc[split_name]
        candidate_row = candidate_by_split.loc[split_name]
        for metric_name in REQUIRED_METRICS:
            if metric_name not in reference.columns or metric_name not in candidate.columns:
                rows.append(
                    {
                        "scope": "split",
                        "split_name": split_name,
                        "metric_name": metric_name,
                        "comparison_rule": "missing_required_column",
                        "tolerance": tolerance if metric_name in CONTINUOUS_CORE_METRICS else None,
                        "reference_value": None,
                        "candidate_value": None,
                        "difference_abs": None,
                        "status": "unavailable",
                        "issue": f"missing_{metric_name}_column",
                    }
                )
                continue

            reference_value = _normalized_scalar(reference_row[metric_name])
            candidate_value = _normalized_scalar(candidate_row[metric_name])

            if metric_name in CONTINUOUS_CORE_METRICS:
                reference_number = _to_number(reference_value)
                candidate_number = _to_number(candidate_value)
                if reference_number is None or candidate_number is None:
                    rows.append(
                        {
                            "scope": "split",
                            "split_name": split_name,
                            "metric_name": metric_name,
                            "comparison_rule": "abs_diff_le_tolerance",
                            "tolerance": tolerance,
                            "reference_value": reference_value,
                            "candidate_value": candidate_value,
                            "difference_abs": None,
                            "status": "unavailable",
                            "issue": "missing_metric_value",
                        }
                    )
                    continue
                difference_abs = abs(reference_number - candidate_number)
                passed = _within_tolerance(difference_abs, tolerance)
                rows.append(
                    {
                        "scope": "split",
                        "split_name": split_name,
                        "metric_name": metric_name,
                        "comparison_rule": "abs_diff_le_tolerance",
                        "tolerance": tolerance,
                        "reference_value": reference_number,
                        "candidate_value": candidate_number,
                        "difference_abs": difference_abs,
                        "status": "pass" if passed else "fail",
                        "issue": "within_tolerance" if passed else "difference_exceeds_tolerance",
                    }
                )
                continue

            if reference_value is None or candidate_value is None:
                rows.append(
                    {
                        "scope": "split",
                        "split_name": split_name,
                        "metric_name": metric_name,
                        "comparison_rule": "exact_equality",
                        "tolerance": None,
                        "reference_value": reference_value,
                        "candidate_value": candidate_value,
                        "difference_abs": None,
                        "status": "unavailable",
                        "issue": "missing_metric_value",
                    }
                )
                continue

            rows.append(
                {
                    "scope": "split",
                    "split_name": split_name,
                    "metric_name": metric_name,
                    "comparison_rule": "exact_equality",
                    "tolerance": None,
                    "reference_value": reference_value,
                    "candidate_value": candidate_value,
                    "difference_abs": 0.0 if reference_value == candidate_value else None,
                    "status": "pass" if reference_value == candidate_value else "fail",
                    "issue": "exact_match" if reference_value == candidate_value else "exact_mismatch",
                }
            )

    if reference_issues or candidate_issues:
        _macro_unavailable_rows(rows, tolerance=tolerance, issue="table_schema_failure")
        return pd.DataFrame(rows)

    for metric_name in CONTINUOUS_CORE_METRICS:
        macro_reference_values: list[float] = []
        macro_candidate_values: list[float] = []
        macro_issue: str | None = None
        for split_name in FORMAL_TEST_SPLITS:
            if split_name not in reference_by_split.index or split_name not in candidate_by_split.index:
                macro_issue = "macro_requires_all_six_splits"
                break
            reference_number = _to_number(reference_by_split.at[split_name, metric_name])
            candidate_number = _to_number(candidate_by_split.at[split_name, metric_name])
            if reference_number is None or candidate_number is None:
                macro_issue = "missing_metric_value"
                break
            macro_reference_values.append(reference_number)
            macro_candidate_values.append(candidate_number)

        if macro_issue is not None:
            rows.append(
                {
                    "scope": "macro_mean",
                    "split_name": "macro_mean",
                    "metric_name": metric_name,
                    "comparison_rule": "abs_diff_le_tolerance",
                    "tolerance": tolerance,
                    "reference_value": None,
                    "candidate_value": None,
                    "difference_abs": None,
                    "status": "unavailable",
                    "issue": macro_issue,
                }
            )
            continue

        reference_mean = sum(macro_reference_values) / len(macro_reference_values)
        candidate_mean = sum(macro_candidate_values) / len(macro_candidate_values)
        difference_abs = abs(reference_mean - candidate_mean)
        passed = _within_tolerance(difference_abs, tolerance)
        rows.append(
            {
                "scope": "macro_mean",
                "split_name": "macro_mean",
                "metric_name": metric_name,
                "comparison_rule": "abs_diff_le_tolerance",
                "tolerance": tolerance,
                "reference_value": reference_mean,
                "candidate_value": candidate_mean,
                "difference_abs": difference_abs,
                "status": "pass" if passed else "fail",
                "issue": "within_tolerance" if passed else "difference_exceeds_tolerance",
            }
        )

    return pd.DataFrame(rows)


def reconciliation_gate_status(comparison: pd.DataFrame) -> str:
    statuses = set(comparison["status"])
    return "pass" if statuses == {"pass"} else "fail"


def _staging_root(final_output_root: Path) -> Path:
    return final_output_root.parent / f".{final_output_root.name}.staging-{uuid.uuid4().hex}"


def _write_report_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _cleanup_staging(staging_root: Path) -> None:
    if staging_root.exists():
        shutil.rmtree(staging_root)


def write_reconciliation_artifacts(
    *,
    project_root: Path,
    output_root: Path,
    comparison: pd.DataFrame,
    tolerance: float,
    reference_table_path: str | Path,
    candidate_table_path: str | Path,
    reproduction_commit: str,
) -> dict[str, Path]:
    project_root = Path(project_root).resolve()
    final_output_root = assert_fresh_ignored_output_root(project_root, Path(output_root))
    reference_record = build_display_path_record(project_root, reference_table_path)
    candidate_record = build_display_path_record(project_root, candidate_table_path)

    staging_root = _staging_root(final_output_root)
    staging_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=False, exist_ok=False)
    try:
        csv_path = staging_root / "reference_reconciliation.csv"
        report_path = staging_root / "reference_reconciliation_report.md"
        comparison.to_csv(csv_path, index=False)

        gate_status = reconciliation_gate_status(comparison)
        counts = comparison["status"].value_counts().to_dict()
        failing_rows = comparison.loc[comparison["status"] != "pass", [
            "scope",
            "split_name",
            "metric_name",
            "status",
            "issue",
            "reference_value",
            "candidate_value",
            "difference_abs",
        ]]
        lines = [
            "# Reference Reconciliation Report",
            "",
            f"- gate_status: `{gate_status}`",
            f"- tolerance: `{tolerance:.2f}`",
            f"- historical_code_commit: `unavailable`",
            f"- reproduction_commit: `{reproduction_commit}`",
            f"- reference_table: `{reference_record['display_path']}`",
            f"- reference_table_sha256: `{reference_record['sha256']}`",
            f"- candidate_table: `{candidate_record['display_path']}`",
            f"- candidate_table_sha256: `{candidate_record['sha256']}`",
            f"- pass_rows: `{counts.get('pass', 0)}`",
            f"- fail_rows: `{counts.get('fail', 0)}`",
            f"- unavailable_rows: `{counts.get('unavailable', 0)}`",
            "",
        ]
        if failing_rows.empty:
            lines.extend(
                [
                    "All required split-level and macro-mean checks passed under the preregistered rules.",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "## Failing Or Unavailable Rows",
                    "",
                    failing_rows.to_markdown(index=False),
                    "",
                ]
            )

        _write_report_text(report_path, "\n".join(lines))
        staging_root.replace(final_output_root)
    except Exception:
        _cleanup_staging(staging_root)
        raise

    return {
        "csv": final_output_root / "reference_reconciliation.csv",
        "report": final_output_root / "reference_reconciliation_report.md",
    }
