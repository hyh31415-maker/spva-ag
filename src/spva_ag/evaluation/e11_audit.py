"""Thin public orchestrator for independent E11 evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import pandas as pd

from spva_ag.evaluation.e11_artifacts import (
    E11AuditError,
    E11BaselineCheckpoint,
    E11_MODEL_ORDER,
    E11_MODEL_REGISTRY,
    EVALUATION_SPLITS,
    REFERENCE_MODEL_ID,
    load_e11_checkpoint,
    load_json_object,
    project_relative,
    replay_e11_checkpoint,
    validate_e11_tree_membership,
    validate_successful_training_artifacts,
)
from spva_ag.evaluation.e11_metrics import (
    add_reference_placeholders,
    annotate_table,
    build_e11_deltas,
    compare_reference_rows,
    complexity_row,
    evaluate_e11_checkpoint,
    load_reference_metric_tables,
    recompute_slope_support,
    reference_complexity_rows,
    reference_selection_rows,
    reference_tables_to_e11,
    selection_row,
    shape_reference_rows,
    split_positions_from_reference,
)
from spva_ag.evaluation.e11_reporting import (
    OUTPUT_TABLE_FILENAMES,
    REQUIRED_OUTPUT_FILENAMES,
    TABLE_SCHEMAS,
    _atomic_csv,
    write_e11_audit_package,
)
from spva_ag.experiments.e11_contract import (
    E11_BASELINE_ORDER,
    E11_EXPERIMENT_ID,
    E11_FORMAL_SPLIT_ORDER,
)
from spva_ag.experiments.e11_domain_baselines import (
    E11ExperimentConfig,
    sanitize_e11_message,
    validate_e11_prerequisites,
)
from spva_ag.experiments.local_run_safety import (
    LocalRunSafetyError,
    validate_e11_plain_tree,
)
from spva_ag.training.dataset import load_model_view


@dataclass(frozen=True)
class E11AuditResult:
    status: str
    generated: dict[str, Path]
    reference_comparison_rows: int
    reference_max_abs_metric_difference: float
    manifest_path: Path
    report_path: Path


def _validate_training_boundary(output_root: Path) -> dict[str, object]:
    manifest_path = output_root / "e11_run_manifest.json"
    registry_path = output_root / "e11_run_registry.csv"
    if not manifest_path.is_file() or not registry_path.is_file():
        raise E11AuditError("E11 evaluation requires the training manifest and registry")
    manifest = load_json_object(manifest_path, label="E11 run manifest")
    if manifest.get("status") != "training_complete_evaluation_pending":
        raise E11AuditError("E11 evaluation requires training_complete_evaluation_pending status")
    try:
        pd.read_csv(registry_path, dtype=str, keep_default_na=False)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise E11AuditError("E11 registry is unreadable") from exc
    return manifest


def _combine_tables(
    *,
    reference_tables: Mapping[str, pd.DataFrame],
    reference_e11: Mapping[str, pd.DataFrame],
    checkpoints: Mapping[tuple[str, str], E11BaselineCheckpoint],
    wall_times: Mapping[tuple[str, str], float],
    view,
    split_positions,
) -> tuple[dict[str, pd.DataFrame], int, float]:
    combined: dict[str, list[pd.DataFrame]] = {
        "split_metrics": [reference_e11["split_metrics"]],
        "keyband_metrics": [reference_e11["keyband_metrics"]],
        "wavelength_metrics": [reference_e11["wavelength_metrics"]],
        "slope_metrics": [reference_e11["slope_metrics"]],
        "depth_metrics": [reference_e11["depth_metrics"]],
        "shape_qa": [shape_reference_rows(reference_e11["split_metrics"])],
    }
    complexity_frames = [reference_complexity_rows()]
    selection_frames = [reference_selection_rows()]

    for formal_split in E11_FORMAL_SPLIT_ORDER:
        for baseline_id in E11_BASELINE_ORDER:
            checkpoint = checkpoints[(formal_split, baseline_id)]
            evaluated = evaluate_e11_checkpoint(checkpoint, view, split_positions[formal_split])
            for table_name, frame in evaluated.items():
                combined[table_name].append(
                    annotate_table(frame, formal_split=formal_split, model_id=baseline_id)
                )
            complexity_frames.append(
                pd.DataFrame(
                    [
                        complexity_row(
                            checkpoint,
                            formal_split=formal_split,
                            training_wall_time_seconds=wall_times[(formal_split, baseline_id)],
                        )
                    ]
                )
            )
            selection_frames.append(pd.DataFrame([selection_row(checkpoint, formal_split=formal_split)]))

    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in combined.items()}
    tables["complexity"] = pd.concat(complexity_frames, ignore_index=True)
    tables["selection"] = pd.concat(selection_frames, ignore_index=True)
    tables = add_reference_placeholders(tables)
    tables = {
        table_name: frame.loc[:, list(TABLE_SCHEMAS[table_name])]
        for table_name, frame in tables.items()
    }
    rows, max_abs = compare_reference_rows(reference_tables, tables)
    return tables, rows, max_abs


def _run_e11_evaluation_impl(
    *,
    project_root: Path | str,
    e00_freeze_manifest: Path | str,
    e00_reproduction_manifest: Path | str,
    e01_manifest: Path | str,
    output_root: Path | str,
    model_root: Path | str,
    config: E11ExperimentConfig | None,
    registry_path: Path | str | None = None,
    device: str = "auto",
) -> E11AuditResult:
    root = Path(project_root).resolve()
    destination = Path(output_root)
    if not destination.is_absolute():
        destination = root / destination
    destination = destination.resolve()
    models = Path(model_root)
    if not models.is_absolute():
        models = root / models
    models = models.resolve()
    if config is None:
        raise E11AuditError("E11 evaluation requires the loaded E11 config authority")
    if registry_path is not None and Path(registry_path).resolve() != destination / "e11_run_registry.csv":
        raise E11AuditError("E11 evaluation registry_path must be the canonical training registry")
    try:
        validate_e11_plain_tree(root, destination, kind="outputs")
        validate_e11_plain_tree(root, models, kind="models")
    except LocalRunSafetyError as exc:
        raise E11AuditError(str(exc)) from exc
    training_manifest = _validate_training_boundary(destination)

    before = validate_e11_prerequisites(
        project_root=root,
        e00_freeze_manifest=e00_freeze_manifest,
        e00_reproduction_manifest=e00_reproduction_manifest,
        e01_manifest=e01_manifest,
    )
    recorded_before = training_manifest.get("input_snapshot_before", {})
    recorded_after = training_manifest.get("input_snapshot_after", {})
    if (
        not isinstance(recorded_before, Mapping)
        or not isinstance(recorded_after, Mapping)
        or recorded_before.get("fingerprint") != before.get("fingerprint")
        or recorded_after.get("fingerprint") != before.get("fingerprint")
    ):
        raise E11AuditError("E11 evaluation requires unchanged training-time immutable input snapshots")
    validate_e11_tree_membership(
        project_root=root,
        output_root=destination,
        model_root=models,
        config=config,
        snapshot=before,
    )

    _, checkpoints, wall_times = validate_successful_training_artifacts(
        project_root=root,
        output_root=destination,
        model_root=models,
        config=config,
        snapshot=before,
        device=device,
    )
    view = load_model_view(root / str(before["model_view_dir"]))
    split_positions = split_positions_from_reference(
        view=view,
        split_config_paths=before["v2_split_config_paths"],
        project_root=root,
        splits_table=root / str(before["splits_table"]),
    )
    slope_support = recompute_slope_support(view, split_positions)
    reference_tables = load_reference_metric_tables(root, e01_manifest)
    reference_e11 = reference_tables_to_e11(reference_tables, slope_support=slope_support)
    tables, comparison_rows, comparison_max_abs = _combine_tables(
        reference_tables=reference_tables,
        reference_e11=reference_e11,
        checkpoints=checkpoints,
        wall_times=wall_times,
        view=view,
        split_positions=split_positions,
    )
    deltas = build_e11_deltas(tables)

    after = validate_e11_prerequisites(
        project_root=root,
        e00_freeze_manifest=e00_freeze_manifest,
        e00_reproduction_manifest=e00_reproduction_manifest,
        e01_manifest=e01_manifest,
    )
    if after.get("fingerprint") != before.get("fingerprint"):
        raise E11AuditError("Immutable E00/E01 inputs changed during E11 evaluation")
    generated = write_e11_audit_package(
        project_root=root,
        output_root=destination,
        tables=tables,
        deltas=deltas,
        input_fingerprint=str(before["fingerprint"]),
        input_snapshot_after_evaluation=after,
        reference_comparison_rows=comparison_rows,
        reference_max_abs_metric_difference=comparison_max_abs,
    )
    return E11AuditResult(
        status="evaluation_complete",
        generated=generated,
        reference_comparison_rows=comparison_rows,
        reference_max_abs_metric_difference=comparison_max_abs,
        manifest_path=destination / "e11_run_manifest.json",
        report_path=destination / "e11_decision_report.md",
    )


def run_e11_evaluation(
    *,
    project_root: Path | str,
    e00_freeze_manifest: Path | str,
    e00_reproduction_manifest: Path | str,
    e01_manifest: Path | str,
    output_root: Path | str,
    model_root: Path | str,
    config: E11ExperimentConfig | None = None,
    registry_path: Path | str | None = None,
    device: str = "auto",
) -> E11AuditResult:
    """Run E11 evaluation and preserve a sanitized blocker on failure."""

    root = Path(project_root).resolve()
    destination = Path(output_root)
    if not destination.is_absolute():
        destination = root / destination
    destination = destination.resolve()
    blocker_path = destination / "e11_evaluation_blocker.json"
    try:
        result = _run_e11_evaluation_impl(
            project_root=root,
            e00_freeze_manifest=e00_freeze_manifest,
            e00_reproduction_manifest=e00_reproduction_manifest,
            e01_manifest=e01_manifest,
            output_root=destination,
            model_root=model_root,
            config=config,
            registry_path=registry_path,
            device=device,
        )
    except Exception as exc:
        try:
            project_relative(root, destination)
            if destination.is_dir():
                (blocker_path.with_suffix(".tmp")).write_text(
                    json.dumps(
                        {
                            "experiment_id": E11_EXPERIMENT_ID,
                            "status": "evaluation_failed",
                            "stage": "evaluation",
                            "error_type": type(exc).__name__,
                            "error": sanitize_e11_message(root, exc),
                        },
                        indent=2,
                        sort_keys=True,
                        ensure_ascii=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                (blocker_path.with_suffix(".tmp")).replace(blocker_path)
        except Exception:
            pass
        raise
    blocker_path.unlink(missing_ok=True)
    return result


def evaluate_e11(
    *,
    config: E11ExperimentConfig,
    registry_path: Path | str,
    output_root: Path | str,
    model_root: Path | str,
    device: str = "auto",
) -> E11AuditResult:
    """Compatibility wrapper matching the Task 4 brief."""

    return run_e11_evaluation(
        project_root=config.project_root,
        e00_freeze_manifest=config.e00_freeze_manifest,
        e00_reproduction_manifest=config.e00_reproduction_manifest,
        e01_manifest=config.e01_manifest,
        output_root=output_root,
        model_root=model_root,
        config=config,
        registry_path=registry_path,
        device=device,
    )


__all__ = [
    "E11AuditError",
    "E11AuditResult",
    "E11BaselineCheckpoint",
    "E11_MODEL_ORDER",
    "E11_MODEL_REGISTRY",
    "EVALUATION_SPLITS",
    "OUTPUT_TABLE_FILENAMES",
    "REFERENCE_MODEL_ID",
    "REQUIRED_OUTPUT_FILENAMES",
    "TABLE_SCHEMAS",
    "_atomic_csv",
    "build_e11_deltas",
    "compare_reference_rows",
    "evaluate_e11",
    "evaluate_e11_checkpoint",
    "load_e11_checkpoint",
    "replay_e11_checkpoint",
    "run_e11_evaluation",
    "write_e11_audit_package",
]
