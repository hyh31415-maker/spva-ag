"""Frozen validation-only comparison contract for the SPVA-Ag method paper."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from spva_ag.training.method_paper import (
    MethodPaperRuntimeError,
    load_yaml_mapping,
    sha256_file,
)
from spva_ag.training.method_paper_retraining import load_retraining_protocol


COMPARISON_STATUS = "spva_ag_method_paper_validation_comparison_frozen_nonexecuting"
MAIN_EXPERIMENT = "spva_ag_main_model"
MEAN_EXPERIMENT = "train_fold_mean_spectrum"
PCA_EXPERIMENT = "fixed_rank24_pca_ridge"
PLAIN_EXPERIMENT = "plain_all_feature_mlp"
ABLATION_EXPERIMENTS = (
    "no_satellite_optical_values_and_support_summary",
    "no_water_column_environment_values_and_support_summary",
    "no_static_terrain",
)
EXPERIMENT_ORDER = (
    MAIN_EXPERIMENT,
    MEAN_EXPERIMENT,
    PCA_EXPERIMENT,
    PLAIN_EXPERIMENT,
    *ABLATION_EXPERIMENTS,
)
TRAINED_EXPERIMENTS = (MEAN_EXPERIMENT, PCA_EXPERIMENT, PLAIN_EXPERIMENT, *ABLATION_EXPERIMENTS)


def _safe_repo_path(repo_root: Path, value: object) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or ".." in relative.parts:
        raise MethodPaperRuntimeError("comparison source path is unsafe")
    return repo_root / relative


def load_validation_comparison_protocol(
    path: str | Path,
    *,
    repo_root: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load, validate, and resolve the strict-QC comparison protocol."""

    overlay = load_yaml_mapping(path)
    if overlay.get("status") != COMPARISON_STATUS:
        raise MethodPaperRuntimeError("validation comparison status drifted")
    source = dict(overlay.get("source_retraining_protocol", {}))
    source_path = _safe_repo_path(Path(repo_root), source.get("relative_path", ""))
    if not source_path.is_file() or sha256_file(source_path) != str(
        source.get("sha256", "")
    ):
        raise MethodPaperRuntimeError("comparison source protocol drifted")
    effective = load_retraining_protocol(source_path, repo_root=repo_root)

    boundary = dict(overlay.get("data_boundary", {}))
    authority = dict(effective["development_authority"])
    frozen_boundary = dict(effective["data_boundary"])
    expected_boundary = {
        "model_view_manifest_name": str(authority["manifest_name"]),
        "model_view_manifest_sha256": str(authority["manifest_sha256"]),
        "split_artifact_name": str(frozen_boundary["split_artifact_name"]),
        "split_artifact_sha256": str(authority["split_sha256"]),
        "split_column": str(frozen_boundary["inner_split_column"]),
        "fit_rows": 218_865,
        "validation_rows": 46_876,
        "total_rows": 265_741,
        "observed_target_cells": 7_916_273,
        "validation_observed_target_cells": 764_222,
        "formal_test_rows_materialized": 0,
        "quotient_components_cross_roles": False,
        "sample_groups_cross_roles": False,
    }
    if boundary != expected_boundary:
        raise MethodPaperRuntimeError("comparison data boundary drifted")

    main = dict(overlay.get("frozen_main_validation_authority", {}))
    members = [dict(item) for item in main.get("members", ())]
    if (
        main.get("model_id") != MAIN_EXPERIMENT
        or main.get("action") != "reuse_frozen_validation_checkpoints"
        or main.get("run_id") != "spva_ag_method_paper_strict_qc_ensemble_20260720_r1"
        or main.get("member_combination") != "median_log"
        or [int(item.get("seed", -1)) for item in members] != [0, 19, 42]
        or [int(item.get("best_epoch", -1)) for item in members] != [21, 17, 26]
    ):
        raise MethodPaperRuntimeError("frozen main validation authority drifted")

    experiments = [dict(item) for item in overlay.get("comparison_experiments", ())]
    if [str(item.get("experiment_id", "")) for item in experiments] != list(
        EXPERIMENT_ORDER
    ):
        raise MethodPaperRuntimeError("comparison experiment order drifted")
    expected_seeds = {
        MAIN_EXPERIMENT: [0, 19, 42],
        MEAN_EXPERIMENT: [],
        PCA_EXPERIMENT: [42],
        PLAIN_EXPERIMENT: [0, 19, 42],
        **{item: [0, 19, 42] for item in ABLATION_EXPERIMENTS},
    }
    if any(
        list(item.get("seeds", ())) != expected_seeds[str(item["experiment_id"])]
        for item in experiments
    ):
        raise MethodPaperRuntimeError("comparison seed set drifted")

    ablations = dict(overlay.get("ablations", {}))
    ablation_items = [dict(item) for item in ablations.get("experiments", ())]
    if [str(item.get("ablation_id", "")) for item in ablation_items] != list(
        ABLATION_EXPERIMENTS
    ):
        raise MethodPaperRuntimeError("comparison ablation set drifted")
    dynamic = set(effective["feature_contract"]["dynamic_features"])
    static = set(effective["feature_contract"]["static_features"])
    all_features = dynamic | static
    for item in ablation_items:
        neutralized = tuple(str(value) for value in item.get("neutralized_features", ()))
        if not neutralized or len(set(neutralized)) != len(neutralized):
            raise MethodPaperRuntimeError("comparison ablation feature list is invalid")
        if not set(neutralized).issubset(all_features):
            raise MethodPaperRuntimeError("comparison ablation feature is not frozen")

    reporting = dict(overlay.get("reporting", {}))
    if (
        reporting.get("role") != "strict_qc_validation_only"
        or reporting.get("representative_magnitudes")
        != ["ag275", "ag350", "ag380", "ag443"]
        or reporting.get("representative_slopes") != ["S275-295", "S380-443"]
        or int(reporting.get("paired_component_bootstrap_replicates", -1)) != 1000
        or reporting.get("formal_test_comparison_claim_allowed") is not False
        or reporting.get("comparison_results_may_reselect_main") is not False
    ):
        raise MethodPaperRuntimeError("comparison reporting contract drifted")
    gate = dict(overlay.get("execution_gate", {}))
    expected_gate = {
        "no_overwrite": True,
        "training_job_concurrency": 1,
        "automatic_concurrency_change_allowed": False,
        "device": "cuda",
        "numerical_precision": "torch_float32_no_amp",
        "formal_test_access_allowed": False,
        "formal_test_may_reselect_or_retune": False,
        "e16_allowed": False,
        "e23_allowed": False,
        "broad_architecture_search_allowed": False,
        "push_allowed": False,
    }
    if gate != expected_gate:
        raise MethodPaperRuntimeError("comparison execution gate drifted")

    protocol = deepcopy(effective)
    protocol["protocol_id"] = str(overlay["protocol_id"])
    protocol["status"] = COMPARISON_STATUS
    protocol["ablations"] = deepcopy(ablations)
    protocol["reporting_contract"]["evaluation_role"] = "strict_qc_validation_only"
    return overlay, protocol


def comparison_experiment_contract(
    protocol: Mapping[str, Any],
    experiment_id: str,
    seed: int | None,
) -> tuple[str, tuple[str, ...], int | None]:
    """Resolve one frozen validation-only comparison arm."""

    experiment = str(experiment_id)
    seeds = tuple(int(value) for value in protocol["common_neural_training"]["seeds"])
    if experiment == MAIN_EXPERIMENT:
        raise MethodPaperRuntimeError("the frozen main arm must be reused")
    if experiment == MEAN_EXPERIMENT:
        if seed is not None:
            raise MethodPaperRuntimeError("mean baseline does not accept a seed")
        return "mean", (), None
    if experiment == PCA_EXPERIMENT:
        if seed not in {None, 42}:
            raise MethodPaperRuntimeError("PCA--Ridge seed must be 42")
        return "pca_ridge", (), 42
    if experiment == PLAIN_EXPERIMENT:
        if seed not in seeds:
            raise MethodPaperRuntimeError("plain MLP seed is outside the frozen set")
        return "plain_all_feature_mlp", (), int(seed)
    ablations = {
        str(item["ablation_id"]): tuple(
            str(value) for value in item["neutralized_features"]
        )
        for item in protocol["ablations"]["experiments"]
    }
    if experiment not in ABLATION_EXPERIMENTS or experiment not in ablations:
        raise MethodPaperRuntimeError("comparison experiment is not frozen")
    if seed not in seeds:
        raise MethodPaperRuntimeError("ablation seed is outside the frozen set")
    return "promoted_auxiliary_residual_moe", ablations[experiment], int(seed)


__all__ = [
    "ABLATION_EXPERIMENTS",
    "COMPARISON_STATUS",
    "EXPERIMENT_ORDER",
    "MAIN_EXPERIMENT",
    "MEAN_EXPERIMENT",
    "PCA_EXPERIMENT",
    "PLAIN_EXPERIMENT",
    "TRAINED_EXPERIMENTS",
    "comparison_experiment_contract",
    "load_validation_comparison_protocol",
]
