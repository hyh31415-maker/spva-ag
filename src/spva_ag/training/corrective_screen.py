"""Resolve the bounded, support-aware method-paper corrective screen."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from spva_ag.training.method_paper import (
    MethodPaperRuntimeError,
    load_yaml_mapping,
    sha256_file,
)


CORRECTIVE_SCREEN_STATUS = (
    "method_paper_corrective_candidate_screen_frozen_nonexecuting"
)
CORRECTIVE_SCREEN_DECISION_STATUS = (
    "method_paper_corrective_seed42_screen_selected_valid"
)
CORRECTIVE_FINAL_DECISION_STATUS = (
    "method_paper_corrective_multiseed_selection_completed_valid"
)
CORRECTIVE_CANDIDATE_IDS = (
    "corrective_moe_slope3",
    "corrective_moe_slope10",
    "corrective_moe_slope3_rank24",
)


def _safe_repo_path(repo_root: Path, relative_path: object) -> Path:
    relative = Path(str(relative_path))
    if relative.is_absolute() or ".." in relative.parts:
        raise MethodPaperRuntimeError("corrective base protocol path is unsafe")
    return repo_root / relative


def load_corrective_screen_protocol(
    overlay_path: str | Path,
    *,
    repo_root: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and validate the compact overlay, then resolve a full protocol."""

    overlay = load_yaml_mapping(overlay_path)
    if overlay.get("status") != CORRECTIVE_SCREEN_STATUS:
        raise MethodPaperRuntimeError("corrective screen status drifted")
    base_record = dict(overlay.get("base_protocol", {}))
    base_path = _safe_repo_path(Path(repo_root), base_record.get("relative_path", ""))
    if not base_path.is_file() or sha256_file(base_path) != str(
        base_record.get("sha256", "")
    ):
        raise MethodPaperRuntimeError("corrective base protocol hash drifted")
    base = load_yaml_mapping(base_path)
    boundary = dict(overlay.get("data_boundary", {}))
    authorities = dict(overlay.get("corrective_authorities", {}))
    support = dict(overlay.get("native_support_contract", {}))
    profile = dict(overlay.get("profile_weighting", {}))
    screen = dict(overlay.get("candidate_screen", {}))
    guardrails = dict(overlay.get("selection_guardrails", {}))
    gate = dict(overlay.get("execution_gate", {}))

    if boundary.get("formal_test_rows_materialized") != 0:
        raise MethodPaperRuntimeError("formal test entered corrective data boundary")
    if boundary.get("quotient_components_cross_roles") is not False:
        raise MethodPaperRuntimeError("component crossing declaration failed")
    if boundary.get("sample_groups_cross_roles") is not False:
        raise MethodPaperRuntimeError("sample-group crossing declaration failed")
    if screen.get("screen_seed") != 42 or screen.get("eligible_seed_expansion") != [
        0,
        19,
        42,
    ]:
        raise MethodPaperRuntimeError("corrective seed contract drifted")
    candidate_specs = [
        (
            str(item.get("candidate_id", "")),
            float(item.get("slope_loss_weight", -1.0)),
            int(item.get("spectral_output_rank", -1)),
            str(item.get("spectral_output_basis", "")),
        )
        for item in screen.get("candidates", [])
    ]
    expected_candidate_specs = [
        ("corrective_moe_slope3", 3.0, 0, "full"),
        ("corrective_moe_slope10", 10.0, 0, "full"),
        ("corrective_moe_slope3_rank24", 3.0, 24, "cosine"),
    ]
    if candidate_specs != expected_candidate_specs:
        raise MethodPaperRuntimeError("corrective candidate architecture contract drifted")
    candidate_ids = [item[0] for item in candidate_specs]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise MethodPaperRuntimeError("corrective candidate IDs are not unique")
    classes = list(support.get("classes", []))
    expected_classes = [
        ("unsupported", 0, 0, 0.0),
        ("few_band", 1, 5, 0.0),
        ("sparse_multiband", 6, 31, 0.25),
        ("dense_spectrum", 32, 226, 0.25),
    ]
    observed_classes = [
        (
            str(item.get("support_class_id", "")),
            int(item.get("min_observed", -1)),
            int(item.get("max_observed", -1)),
            float(item.get("interpolated_target_weight", -1.0)),
        )
        for item in classes
    ]
    if observed_classes != expected_classes:
        raise MethodPaperRuntimeError("native-support class contract drifted")
    slopes = dict(support.get("slopes", {}))
    if (
        slopes.get("outputs") != ["S275-295", "S380-443"]
        or slopes.get("windows_nm") != [[275, 295], [380, 443]]
        or slopes.get("min_native_observed") != 6
        or slopes.get("min_window_span_fraction") != 0.75
        or slopes.get("observation_prediction_baseline_use_identical_native_support")
        is not True
    ):
        raise MethodPaperRuntimeError("corrective slope-support contract drifted")
    if (
        profile.get("enabled") is not True
        or profile.get("source_file_suffixes") != ["_ac9.sb", "_acs_ag.sb"]
        or float(profile.get("depth_bin_width_m", -1.0)) != 0.25
        or profile.get("invalid_depth_policy") != "retain_base_weight"
    ):
        raise MethodPaperRuntimeError("corrective profile-weighting contract drifted")
    if (
        guardrails.get("required_positive_matched_support_slope_r2")
        != ["S275-295", "S380-443"]
        or float(guardrails.get("log_magnitude_relative_rmse_tolerance_from_best_eligible", -1.0))
        != 0.02
        or guardrails.get("outer_validation_used_for_candidate_selection") is not False
    ):
        raise MethodPaperRuntimeError("corrective selection guardrails drifted")
    forbidden = (
        "formal_test_access_allowed",
        "e16_allowed",
        "e23_allowed",
        "push_allowed",
        "private_absolute_paths_persisted_in_tracked_files",
    )
    if any(gate.get(key) is not False for key in forbidden):
        raise MethodPaperRuntimeError("corrective execution safety gate drifted")

    effective = deepcopy(base)
    effective["protocol_id"] = str(overlay["protocol_id"])
    effective["status"] = CORRECTIVE_SCREEN_STATUS
    effective["data_boundary"] = {
        "original_train_only_view_manifest_sha256": authorities[
            "train_only_manifest_sha256"
        ],
        "inner_diagnostic_split_sha256": authorities["train_only_split_sha256"],
        "inner_split_column": boundary["inner_split_column"],
        "inner_rows": {
            "fit": int(boundary["inner_rows"]["fit"]),
            "selection": int(boundary["inner_rows"]["selection"]),
            "original_validation_materialized": 0,
            "formal_test_materialized": 0,
        },
        "outer_bridge_manifest_sha256": authorities[
            "development_bridge_manifest_sha256"
        ],
        "outer_bridge_split_sha256": authorities[
            "development_bridge_split_sha256"
        ],
        "outer_rows": {
            "fit_pool": int(boundary["development_rows"]["fit_pool"]),
            "validation": int(boundary["development_rows"]["outer_validation"]),
            "formal_test_materialized": 0,
        },
        "train_manifest_name": boundary["train_manifest_name"],
        "split_artifact_name": boundary["split_artifact_name"],
        "materialization_manifest_sha256": authorities[
            "materialization_manifest_sha256"
        ],
        "quotient_components_cross_roles": False,
        "sample_groups_cross_roles": False,
    }
    loss = effective["common_neural_training"]["loss"]
    loss["slope_min_observed"] = int(slopes["min_native_observed"])
    loss["slope_min_span_fraction"] = float(slopes["min_window_span_fraction"])
    loss["interpolated_target_weight"] = 0.25
    loss["native_support_interpolation"] = {
        "enabled": True,
        "classes": deepcopy(classes),
    }
    loss["sample_group_weighting"]["profile_depth_bin_balance"] = deepcopy(
        profile
    )
    effective["common_neural_training"]["seeds"] = [int(screen["screen_seed"])]
    effective["reporting_contract"]["validation_rows"] = int(
        boundary["development_rows"]["outer_validation"]
    )
    effective["reporting_contract"]["slope_min_observed"] = int(
        slopes["min_native_observed"]
    )
    effective["reporting_contract"]["slope_min_span_fraction"] = float(
        slopes["min_window_span_fraction"]
    )
    effective["reporting_contract"]["representative_outputs"][
        "spectral_window_slopes"
    ] = list(slopes["outputs"])
    effective["main_model_reporting"]["action"] = (
        "corrective_inner_train_selection_refit"
    )
    effective["main_model_reporting"]["members"] = []
    effective["main_model_reporting"]["seeds"] = [int(screen["screen_seed"])]
    return overlay, effective


def resolve_corrective_candidate(
    overlay: Mapping[str, Any],
    effective_protocol: Mapping[str, Any],
    candidate_id: str,
    *,
    seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Resolve one of exactly three preregistered candidate arms."""

    candidates = {
        str(item["candidate_id"]): dict(item)
        for item in overlay["candidate_screen"]["candidates"]
    }
    if candidate_id not in candidates:
        raise MethodPaperRuntimeError(f"unknown corrective candidate: {candidate_id}")
    candidate = candidates[candidate_id]
    protocol = deepcopy(dict(effective_protocol))
    protocol["main_model_reporting"]["candidate_id"] = str(candidate_id)
    architecture = protocol["main_model_reporting"]["architecture"]
    architecture["spectral_output_rank"] = int(candidate["spectral_output_rank"])
    architecture["spectral_output_basis"] = str(candidate["spectral_output_basis"])
    protocol["common_neural_training"]["loss"]["slope_loss_weight"] = float(
        candidate["slope_loss_weight"]
    )
    resolved_seeds = (
        [int(value) for value in seeds]
        if seeds is not None
        else [int(overlay["candidate_screen"]["screen_seed"])]
    )
    allowed = set(int(value) for value in overlay["candidate_screen"]["eligible_seed_expansion"])
    if not resolved_seeds or not set(resolved_seeds).issubset(allowed):
        raise MethodPaperRuntimeError("corrective candidate seed set is invalid")
    protocol["common_neural_training"]["seeds"] = resolved_seeds
    protocol["main_model_reporting"]["seeds"] = resolved_seeds
    return protocol


def _finite_metric(record: Mapping[str, Any], key: str) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MethodPaperRuntimeError(f"corrective selection metric is missing: {key}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise MethodPaperRuntimeError(f"corrective selection metric is nonfinite: {key}")
    return numeric


def score_corrective_metrics(
    metrics: Mapping[str, Any],
    guardrails: Mapping[str, Any],
) -> dict[str, Any]:
    """Score one inner-selection result using only matched-support metrics."""

    magnitude = dict(metrics.get("log_sample_group_weighted", {}))
    slopes = dict(metrics.get("representative_slopes", {}))
    required_slopes = [
        str(value)
        for value in guardrails["required_positive_matched_support_slope_r2"]
    ]
    score_contract = dict(guardrails["joint_score"])
    terms = [str(value) for value in score_contract["terms"]]
    weights = [float(value) for value in score_contract["weights"]]
    if (
        terms != ["overall_log_magnitude", "S275-295", "S380-443"]
        or len(weights) != len(terms)
        or not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1.0e-12)
    ):
        raise MethodPaperRuntimeError("corrective joint-score contract drifted")

    records: dict[str, Mapping[str, Any]] = {"overall_log_magnitude": magnitude}
    for slope_id in required_slopes:
        if slope_id not in slopes:
            raise MethodPaperRuntimeError(
                f"corrective matched-support slope metric is missing: {slope_id}"
            )
        records[slope_id] = dict(slopes[slope_id])

    normalized_terms: dict[str, float] = {}
    for term in terms:
        record = records[term]
        rmse = _finite_metric(record, "rmse")
        target_sd = _finite_metric(record, "target_standard_deviation")
        if target_sd <= 1.0e-12:
            raise MethodPaperRuntimeError(
                f"corrective target standard deviation is nonpositive: {term}"
            )
        normalized_terms[term] = rmse / target_sd
    slope_r2 = {
        slope_id: _finite_metric(records[slope_id], "r2")
        for slope_id in required_slopes
    }
    return {
        "overall_log_magnitude_rmse": _finite_metric(magnitude, "rmse"),
        "matched_support_slope_r2": slope_r2,
        "normalized_rmse_terms": normalized_terms,
        "joint_score": float(
            sum(weights[index] * normalized_terms[term] for index, term in enumerate(terms))
        ),
        "positive_slope_r2_guardrail_passed": all(
            value > 0.0 for value in slope_r2.values()
        ),
    }


def select_corrective_screen(
    records: Mapping[str, Mapping[str, Any]],
    guardrails: Mapping[str, Any],
) -> dict[str, Any]:
    """Select seed-42 candidates without consulting outer validation or test."""

    if set(records) != set(CORRECTIVE_CANDIDATE_IDS):
        raise MethodPaperRuntimeError("corrective screen result set is incomplete")
    scored: dict[str, dict[str, Any]] = {}
    for candidate_id in CORRECTIVE_CANDIDATE_IDS:
        record = dict(records[candidate_id])
        parameter_count = int(record.get("parameter_count", -1))
        if parameter_count <= 0:
            raise MethodPaperRuntimeError("corrective parameter count is invalid")
        score = score_corrective_metrics(dict(record.get("metrics", {})), guardrails)
        score["parameter_count"] = parameter_count
        scored[candidate_id] = score

    slope_eligible = [
        candidate_id
        for candidate_id, score in scored.items()
        if score["positive_slope_r2_guardrail_passed"]
    ]
    if not slope_eligible:
        raise MethodPaperRuntimeError("no corrective candidate passed slope guardrails")
    best_magnitude_rmse = min(
        float(scored[candidate_id]["overall_log_magnitude_rmse"])
        for candidate_id in slope_eligible
    )
    tolerance = float(
        guardrails["log_magnitude_relative_rmse_tolerance_from_best_eligible"]
    )
    threshold = best_magnitude_rmse * (1.0 + tolerance)
    eligible = [
        candidate_id
        for candidate_id in slope_eligible
        if float(scored[candidate_id]["overall_log_magnitude_rmse"])
        <= threshold + 1.0e-15
    ]
    for candidate_id, score in scored.items():
        score["log_magnitude_guardrail_threshold"] = threshold
        score["log_magnitude_guardrail_passed"] = candidate_id in eligible
        score["eligible_for_seed_expansion"] = candidate_id in eligible
    ranked = sorted(
        eligible,
        key=lambda candidate_id: (
            float(scored[candidate_id]["joint_score"]),
            int(scored[candidate_id]["parameter_count"]),
            candidate_id,
        ),
    )
    return {
        "status": CORRECTIVE_SCREEN_DECISION_STATUS,
        "screen_seed": 42,
        "screen_selected_candidate": ranked[0],
        "seed_expansion_candidates": ranked,
        "best_eligible_log_magnitude_rmse": best_magnitude_rmse,
        "log_magnitude_guardrail_threshold": threshold,
        "candidate_scores": scored,
        "outer_validation_used": False,
        "formal_test_used": False,
    }


def select_corrective_multiseed(
    records: Mapping[str, Mapping[int, Mapping[str, Any]]],
    guardrails: Mapping[str, Any],
    *,
    expected_candidates: Sequence[str],
    expected_seeds: Sequence[int] = (0, 19, 42),
) -> dict[str, Any]:
    """Freeze the final candidate from inner-selection multi-seed evidence."""

    candidate_ids = [str(value) for value in expected_candidates]
    seed_ids = [int(value) for value in expected_seeds]
    if not candidate_ids or not set(candidate_ids).issubset(CORRECTIVE_CANDIDATE_IDS):
        raise MethodPaperRuntimeError("corrective multi-seed candidate set is invalid")
    if seed_ids != [0, 19, 42]:
        raise MethodPaperRuntimeError("corrective multi-seed set drifted")
    if set(records) != set(candidate_ids):
        raise MethodPaperRuntimeError("corrective multi-seed result set is incomplete")

    aggregate: dict[str, dict[str, Any]] = {}
    for candidate_id in candidate_ids:
        by_seed = records[candidate_id]
        if set(int(seed) for seed in by_seed) != set(seed_ids):
            raise MethodPaperRuntimeError("corrective candidate seed evidence is incomplete")
        scores = [
            score_corrective_metrics(
                dict(by_seed[seed]["metrics"]),
                guardrails,
            )
            for seed in seed_ids
        ]
        parameter_counts = {int(by_seed[seed]["parameter_count"]) for seed in seed_ids}
        if len(parameter_counts) != 1 or next(iter(parameter_counts)) <= 0:
            raise MethodPaperRuntimeError("corrective parameter count drifted across seeds")
        joint_scores = [float(score["joint_score"]) for score in scores]
        magnitude_rmses = [
            float(score["overall_log_magnitude_rmse"]) for score in scores
        ]
        mean_joint = sum(joint_scores) / len(joint_scores)
        score_variance = sum(
            (value - mean_joint) ** 2 for value in joint_scores
        ) / len(joint_scores)
        aggregate[candidate_id] = {
            "parameter_count": next(iter(parameter_counts)),
            "mean_joint_score": mean_joint,
            "joint_score_variance": score_variance,
            "mean_overall_log_magnitude_rmse": sum(magnitude_rmses)
            / len(magnitude_rmses),
            "all_seed_positive_slope_r2_guardrail_passed": all(
                bool(score["positive_slope_r2_guardrail_passed"]) for score in scores
            ),
            "seed_scores": {
                str(seed): scores[index] for index, seed in enumerate(seed_ids)
            },
        }

    slope_eligible = [
        candidate_id
        for candidate_id in candidate_ids
        if aggregate[candidate_id]["all_seed_positive_slope_r2_guardrail_passed"]
    ]
    if not slope_eligible:
        raise MethodPaperRuntimeError("no multi-seed candidate passed slope guardrails")
    best_magnitude_rmse = min(
        float(aggregate[candidate_id]["mean_overall_log_magnitude_rmse"])
        for candidate_id in slope_eligible
    )
    threshold = best_magnitude_rmse * (
        1.0
        + float(
            guardrails["log_magnitude_relative_rmse_tolerance_from_best_eligible"]
        )
    )
    eligible = [
        candidate_id
        for candidate_id in slope_eligible
        if float(aggregate[candidate_id]["mean_overall_log_magnitude_rmse"])
        <= threshold + 1.0e-15
    ]
    for candidate_id, score in aggregate.items():
        score["log_magnitude_guardrail_threshold"] = threshold
        score["log_magnitude_guardrail_passed"] = candidate_id in eligible
        score["eligible_for_final_selection"] = candidate_id in eligible
    ranked = sorted(
        eligible,
        key=lambda candidate_id: (
            float(aggregate[candidate_id]["mean_joint_score"]),
            int(aggregate[candidate_id]["parameter_count"]),
            float(aggregate[candidate_id]["joint_score_variance"]),
            candidate_id,
        ),
    )
    return {
        "status": CORRECTIVE_FINAL_DECISION_STATUS,
        "selected_candidate": ranked[0],
        "evaluated_seeds": seed_ids,
        "eligible_candidates": ranked,
        "best_eligible_mean_log_magnitude_rmse": best_magnitude_rmse,
        "log_magnitude_guardrail_threshold": threshold,
        "candidate_aggregates": aggregate,
        "outer_validation_used": False,
        "formal_test_used": False,
    }


__all__ = [
    "CORRECTIVE_CANDIDATE_IDS",
    "CORRECTIVE_FINAL_DECISION_STATUS",
    "CORRECTIVE_SCREEN_DECISION_STATUS",
    "CORRECTIVE_SCREEN_STATUS",
    "load_corrective_screen_protocol",
    "resolve_corrective_candidate",
    "score_corrective_metrics",
    "select_corrective_multiseed",
    "select_corrective_screen",
]
