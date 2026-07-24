"""Resolve the bounded support-aware inner comparison for the methods paper."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from spva_ag.training.corrective_refit import load_corrective_refit_protocol
from spva_ag.training.method_paper import (
    MethodPaperRuntimeError,
    PreparedMethodPaperData,
    evaluate_inner_selection_prediction,
    load_yaml_mapping,
    normalization_payload,
    sha256_file,
    weighted_wavelength_mean,
)
from spva_ag.training.transforms import make_log_targets


CORRECTIVE_COMPARISON_STATUS = (
    "method_paper_corrective_inner_comparison_frozen_nonexecuting"
)
MAIN_EXPERIMENT = "corrective_moe_slope10"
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


def _safe_repo_path(repo_root: Path, value: object) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or ".." in relative.parts:
        raise MethodPaperRuntimeError("corrective comparison source path is unsafe")
    return repo_root / relative


def load_corrective_comparison_protocol(
    path: str | Path,
    *,
    repo_root: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the comparison freeze and resolve the selected support-aware model."""

    overlay = load_yaml_mapping(path)
    if overlay.get("status") != CORRECTIVE_COMPARISON_STATUS:
        raise MethodPaperRuntimeError("corrective comparison status drifted")
    source = dict(overlay.get("source_refit_protocol", {}))
    source_path = _safe_repo_path(Path(repo_root), source.get("relative_path", ""))
    if not source_path.is_file() or sha256_file(source_path) != str(
        source.get("sha256", "")
    ):
        raise MethodPaperRuntimeError("corrective comparison source protocol drifted")
    refit_overlay, effective = load_corrective_refit_protocol(
        source_path,
        repo_root=repo_root,
    )

    boundary = dict(overlay.get("data_boundary", {}))
    train = dict(refit_overlay["train_authority"])
    expected_boundary = {
        "model_view_manifest_name": str(train["manifest_name"]),
        "model_view_manifest_sha256": str(train["manifest_sha256"]),
        "split_artifact_name": str(train["split_name"]),
        "split_artifact_sha256": str(train["split_sha256"]),
        "split_column": "architecture_exploration_split",
        "fit_rows": 156440,
        "inner_selection_rows": 42885,
        "total_rows": int(train["rows"]),
        "observed_target_cells": int(train["observed_target_cells"]),
        "formal_test_rows": 0,
        "outer_validation_rows_materialized": 0,
        "quotient_components_cross_roles": False,
        "sample_groups_cross_roles": False,
    }
    if any(boundary.get(key) != value for key, value in expected_boundary.items()):
        raise MethodPaperRuntimeError("corrective comparison data boundary drifted")

    main = dict(overlay.get("frozen_main_inner_evidence", {}))
    selection = dict(refit_overlay["selection_authority"])
    if (
        main.get("candidate_id") != MAIN_EXPERIMENT
        or main.get("action") != "reuse_existing_inner_checkpoints_without_training"
        or main.get("run_id") != selection["run_id"]
        or main.get("code_commit") != selection["code_commit"]
        or main.get("final_decision_sha256") != selection["final_decision_sha256"]
        or main.get("member_combination") != "median_log"
    ):
        raise MethodPaperRuntimeError("corrective comparison main evidence drifted")
    members = list(main.get("members", []))
    source_members = list(selection["members"])
    if members != [
        {
            "seed": int(item["seed"]),
            "best_epoch": int(item["fixed_epochs"]),
            "completion_sha256": str(item["completion_sha256"]),
            "metrics_sha256": str(item["metrics_sha256"]),
        }
        for item in source_members
    ]:
        raise MethodPaperRuntimeError("corrective comparison member evidence drifted")

    experiments = list(overlay.get("comparison_experiments", []))
    if [str(item.get("experiment_id", "")) for item in experiments] != list(
        EXPERIMENT_ORDER
    ):
        raise MethodPaperRuntimeError("corrective comparison experiment set drifted")
    expected_seeds = {
        MAIN_EXPERIMENT: [0, 19, 42],
        MEAN_EXPERIMENT: [],
        PCA_EXPERIMENT: [42],
        PLAIN_EXPERIMENT: [0, 19, 42],
        **{item: [0, 19, 42] for item in ABLATION_EXPERIMENTS},
    }
    if any(
        list(item.get("seeds", [])) != expected_seeds[str(item["experiment_id"])]
        for item in experiments
    ):
        raise MethodPaperRuntimeError("corrective comparison seed set drifted")

    contract = dict(overlay.get("comparison_contract", {}))
    if (
        contract.get("main_architecture_or_loss_changed") is not False
        or contract.get("candidate_specific_hyperparameter_search_allowed") is not False
        or contract.get("comparison_results_may_reselect_main") is not False
        or contract.get("neural_seeds") != [0, 19, 42]
        or int(contract.get("neural_max_epochs", -1)) != 35
        or int(contract.get("neural_patience", -1)) != 7
    ):
        raise MethodPaperRuntimeError("corrective comparison contract drifted")
    reporting = dict(overlay.get("reporting", {}))
    if (
        reporting.get("role") != "corrective_inner_selection_development_only"
        or reporting.get("representative_magnitudes")
        != ["ag275", "ag350", "ag380", "ag443"]
        or reporting.get("representative_slopes") != ["S275-295", "S380-443"]
        or reporting.get("interpolated_targets_count_as_validation_truth") is not False
        or reporting.get("outer_validation_comparison_claim_allowed") is not False
        or reporting.get("formal_test_comparison_claim_allowed") is not False
    ):
        raise MethodPaperRuntimeError("corrective comparison reporting drifted")
    gate = dict(overlay.get("execution_gate", {}))
    expected_gate = {
        "preflight_required": True,
        "no_overwrite": True,
        "training_job_concurrency": 1,
        "automatic_concurrency_change_allowed": False,
        "device": "cuda",
        "numerical_precision": "torch_float32_no_amp",
        "outer_validation_access_allowed": False,
        "formal_test_access_allowed": False,
        "e16_allowed": False,
        "e23_allowed": False,
        "broad_architecture_search_allowed": False,
        "push_allowed": False,
    }
    if any(gate.get(key) != value for key, value in expected_gate.items()):
        raise MethodPaperRuntimeError("corrective comparison execution gate drifted")

    protocol = deepcopy(effective)
    protocol["protocol_id"] = str(overlay["protocol_id"])
    protocol["status"] = CORRECTIVE_COMPARISON_STATUS
    protocol["data_boundary"].update(
        {
            "train_manifest_name": str(boundary["model_view_manifest_name"]),
            "split_artifact_name": str(boundary["split_artifact_name"]),
            "inner_split_column": str(boundary["split_column"]),
            "inner_rows": {
                "fit": int(boundary["fit_rows"]),
                "selection": int(boundary["inner_selection_rows"]),
                "original_validation_materialized": 0,
                "formal_test_materialized": 0,
            },
        }
    )
    protocol["common_neural_training"]["seeds"] = [0, 19, 42]
    protocol["main_model_reporting"]["seeds"] = [0, 19, 42]
    protocol["main_model_reporting"]["candidate_id"] = MAIN_EXPERIMENT
    protocol["reporting_contract"]["evaluation_role"] = str(reporting["role"])
    protocol["reporting_contract"]["validation_rows"] = int(
        boundary["inner_selection_rows"]
    )
    return overlay, protocol


def comparison_experiment_contract(
    protocol: Mapping[str, Any],
    experiment_id: str,
    seed: int | None,
) -> tuple[str, tuple[str, ...], int | None]:
    """Resolve one frozen trainable comparison arm and reject the reused main."""

    experiment = str(experiment_id)
    seeds = tuple(int(value) for value in protocol["common_neural_training"]["seeds"])
    if experiment == MAIN_EXPERIMENT:
        raise MethodPaperRuntimeError("the frozen main comparison arm must be reused")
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
    if experiment not in ablations or experiment not in ABLATION_EXPERIMENTS:
        raise MethodPaperRuntimeError("comparison experiment is not frozen")
    if seed not in seeds:
        raise MethodPaperRuntimeError("ablation seed is outside the frozen set")
    return "promoted_auxiliary_residual_moe", ablations[experiment], int(seed)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    def json_safe(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(key): json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(item) for item in value]
        if isinstance(value, (np.integer, np.floating)):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    path.write_text(
        json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def train_corrective_native_mean_baseline(
    protocol: Mapping[str, Any],
    data: PreparedMethodPaperData,
    *,
    run_dir: str | Path,
    protocol_sha256: str,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit the comparison mean from native inner-fit observations only."""

    root = Path(run_dir)
    if root.exists():
        raise FileExistsError("corrective native-mean output already exists")
    root.mkdir(parents=True)
    fit = data.split.fit_positions
    fit_log, native_mask = make_log_targets(
        data.values[fit],
        data.observed_mask[fit],
    )
    mean_log = weighted_wavelength_mean(
        fit_log,
        native_mask,
        data.sample_weights[fit],
    ).astype(np.float32)
    clip = tuple(
        float(value)
        for value in protocol["common_neural_training"]["prediction_log_clip"]
    )
    mean_log = np.clip(mean_log, clip[0], clip[1]).astype(np.float32)
    prediction = np.broadcast_to(
        mean_log.reshape(1, -1),
        (len(data.split.selection_positions), len(mean_log)),
    ).copy()
    metrics = evaluate_inner_selection_prediction(data, prediction, protocol)
    artifact = root / "train_fold_native_mean.npz"
    np.savez_compressed(
        artifact,
        mean_log=mean_log,
        wavelengths_nm=data.wavelengths.astype(np.float32),
    )
    metrics_path = root / "inner_selection_metrics.json"
    _write_json(metrics_path, metrics)
    completed = {
        "status": "method_paper_corrective_native_mean_completed_valid",
        "experiment_id": MEAN_EXPERIMENT,
        "protocol_sha256": str(protocol_sha256),
        "provenance": dict(provenance),
        "artifact_sha256": sha256_file(artifact),
        "inner_selection_metrics_sha256": sha256_file(metrics_path),
        "fit_rows": int(len(fit)),
        "inner_selection_rows": int(len(data.split.selection_positions)),
        "mean_fit_mask": "native_observed_only",
        "outer_validation_rows": 0,
        "formal_test_rows": 0,
        "training_started": False,
        "e16_run": False,
        "e23_run": False,
    }
    _write_json(root / "completed.json", completed)
    return completed


def train_corrective_native_pca_ridge(
    protocol: Mapping[str, Any],
    data: PreparedMethodPaperData,
    *,
    run_dir: str | Path,
    protocol_sha256: str,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Fit fixed PCA--Ridge using native spectral support only."""

    from sklearn.linear_model import Ridge

    from spva_ag.experiments.e11_spectral_targets import fit_missing_aware_pca

    baselines = {
        str(item["baseline_id"]): item for item in protocol["baselines"]
    }
    baseline = dict(baselines[PCA_EXPERIMENT])
    rank = int(baseline["reconstruction_rank"])
    alpha = float(baseline["ridge_alpha"])
    seed = int(baseline["seed"])
    if rank != 24 or alpha != 10.0 or seed != 42:
        raise MethodPaperRuntimeError("corrective PCA--Ridge contract drifted")
    root = Path(run_dir)
    if root.exists():
        raise FileExistsError("corrective PCA--Ridge output already exists")
    root.mkdir(parents=True)
    log_values, native_mask = make_log_targets(data.values, data.observed_mask)
    basis = fit_missing_aware_pca(
        log_values,
        native_mask,
        data.split.fit_positions,
        max_rank=rank,
        min_observed=int(baseline["min_observed_wavelengths"]),
        max_iterations=int(baseline["pca_max_iterations"]),
        tolerance=float(baseline["pca_tolerance"]),
        seed=seed,
    )
    if int(basis.max_rank) != rank or basis.components.shape != (rank, 226):
        raise MethodPaperRuntimeError("corrective PCA did not return rank 24")
    eligible = np.asarray(basis.eligible_train_positions, dtype=np.int64)
    if not set(eligible.tolist()).issubset(set(data.split.fit_positions.tolist())):
        raise MethodPaperRuntimeError("corrective PCA eligible rows escaped inner fit")
    predictors = np.concatenate([data.dynamic, data.static], axis=1)
    ridge = Ridge(alpha=alpha, fit_intercept=True)
    ridge.fit(
        predictors[eligible],
        basis.train_scores[:, :rank],
        sample_weight=data.sample_weights[eligible],
    )
    scores = ridge.predict(predictors[data.split.selection_positions])
    prediction = (
        np.asarray(basis.mean_log, dtype=np.float32).reshape(1, -1)
        + np.asarray(scores, dtype=np.float32)
        @ np.asarray(basis.components[:rank], dtype=np.float32)
    )
    clip = tuple(
        float(value)
        for value in protocol["common_neural_training"]["prediction_log_clip"]
    )
    prediction = np.clip(prediction, clip[0], clip[1]).astype(np.float32)
    metrics = evaluate_inner_selection_prediction(data, prediction, protocol)
    artifact = root / "fixed_rank24_native_pca_ridge.npz"
    np.savez_compressed(
        artifact,
        ridge_coef=np.asarray(ridge.coef_, dtype=np.float32),
        ridge_intercept=np.asarray(ridge.intercept_, dtype=np.float32),
        pca_mean_log=np.asarray(basis.mean_log, dtype=np.float32),
        pca_components=np.asarray(basis.components[:rank], dtype=np.float32),
        wavelengths_nm=data.wavelengths.astype(np.float32),
    )
    normalization_path = root / "normalization.json"
    _write_json(normalization_path, normalization_payload(data))
    metrics_path = root / "inner_selection_metrics.json"
    _write_json(metrics_path, metrics)
    completed = {
        "status": "method_paper_corrective_native_pca_ridge_completed_valid",
        "experiment_id": PCA_EXPERIMENT,
        "rank": rank,
        "ridge_alpha": alpha,
        "seed": seed,
        "pca_eligible_fit_rows": int(len(eligible)),
        "pca_iterations_run": int(basis.iterations_run),
        "pca_relative_missing_change": float(basis.relative_missing_change),
        "protocol_sha256": str(protocol_sha256),
        "provenance": dict(provenance),
        "artifact_sha256": sha256_file(artifact),
        "normalization_sha256": sha256_file(normalization_path),
        "inner_selection_metrics_sha256": sha256_file(metrics_path),
        "fit_rows": int(len(data.split.fit_positions)),
        "inner_selection_rows": int(len(data.split.selection_positions)),
        "pca_fit_mask": "native_observed_only",
        "outer_validation_rows": 0,
        "formal_test_rows": 0,
        "serialized_sklearn_estimator": False,
        "e16_run": False,
        "e23_run": False,
    }
    _write_json(root / "completed.json", completed)
    return completed


__all__ = [
    "ABLATION_EXPERIMENTS",
    "CORRECTIVE_COMPARISON_STATUS",
    "EXPERIMENT_ORDER",
    "MAIN_EXPERIMENT",
    "MEAN_EXPERIMENT",
    "PCA_EXPERIMENT",
    "PLAIN_EXPERIMENT",
    "comparison_experiment_contract",
    "load_corrective_comparison_protocol",
    "train_corrective_native_mean_baseline",
    "train_corrective_native_pca_ridge",
]
