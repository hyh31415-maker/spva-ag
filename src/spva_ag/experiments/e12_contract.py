"""Frozen Task 1 interfaces for the E12 fit-only training boundary."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


E12_EXPERIMENT_ID = "E12_surface_protection_depth"
E12_RUN_VERSION = "v1"
E12_FORMAL_SPLIT_ORDER: tuple[str, ...] = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
E12_TRAINED_VARIANT_ORDER: tuple[str, ...] = (
    "no_vertical_adapter_spva",
    "residual_without_surface_gate_spva",
    "unbounded_vertical_residual_spva",
    "surface_only_plain_mlp",
    "all_depth_plain_mlp",
)
E12_PLAIN_HIDDEN_DIMS: tuple[int, ...] = (704, 544, 416)
E12_PLAIN_PARAMETER_COUNT = 743_010
E12_PLAIN_DEPTH_SCOPES: tuple[str, ...] = ("surface", "all_nonnegative")
E12_SURFACE_MAX_DEPTH_M = 20.0
E12_FIT_REPORT_FILES = frozenset(
    {
        "training_history.csv",
        "fit_partition.json",
        "sanitized_config.json",
        "fit_report.md",
        "artifact_manifest.json",
    }
)
E12_FIT_MODEL_FILES = frozenset({"model_state.pt", "normalization.json"})


_TASK1_CONTRACT: dict[str, Any] = {
    "experiment_id": E12_EXPERIMENT_ID,
    "run_version": E12_RUN_VERSION,
    "target_access": {
        "serving_view_loaded_first": True,
        "target_query": "sample_id_filtered",
        "formal_test_rows_materialized": False,
        "storage_row_group_scan_claimed_absent": False,
    },
    "plain_mlp": {
        "hidden_dims": list(E12_PLAIN_HIDDEN_DIMS),
        "trainable_parameter_count": E12_PLAIN_PARAMETER_COUNT,
        "train_depth_scopes": list(E12_PLAIN_DEPTH_SCOPES),
        "validation_depth_scope": "surface",
        "vertical_pair_weight": 0.0,
    },
    "artifacts": {
        "report_files": sorted(E12_FIT_REPORT_FILES),
        "model_files": sorted(E12_FIT_MODEL_FILES),
        "metric_or_prediction_files": [],
    },
}


def normalized_e12_task1_contract() -> dict[str, Any]:
    return deepcopy(_TASK1_CONTRACT)


def validate_e12_task1_contract(payload: Mapping[str, object]) -> dict[str, Any]:
    expected = normalized_e12_task1_contract()
    if dict(payload) != expected:
        raise ValueError("E12 Task 1 contract does not match the frozen contract")
    return expected


__all__ = [
    "E12_EXPERIMENT_ID",
    "E12_FIT_MODEL_FILES",
    "E12_FIT_REPORT_FILES",
    "E12_FORMAL_SPLIT_ORDER",
    "E12_PLAIN_DEPTH_SCOPES",
    "E12_PLAIN_HIDDEN_DIMS",
    "E12_PLAIN_PARAMETER_COUNT",
    "E12_RUN_VERSION",
    "E12_SURFACE_MAX_DEPTH_M",
    "E12_TRAINED_VARIANT_ORDER",
    "normalized_e12_task1_contract",
    "validate_e12_task1_contract",
]
