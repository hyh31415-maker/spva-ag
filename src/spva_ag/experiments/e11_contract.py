"""Single frozen scientific and execution contract for E11 Tasks 1-3."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


E11_EXPERIMENT_ID = "E11_domain_spectral_baselines"
E11_FORMAL_SPLIT_ORDER: tuple[str, ...] = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
E11_BASELINE_ORDER: tuple[str, ...] = (
    "scaled_train_fold_shape",
    "two_slope_piecewise_exponential",
    "missing_aware_pca_basis",
)
E11_SEED = 0
E11_FORMAL_TEST_TUNING_ALLOWED = False
E11_PREDICTION_CACHE_POLICY = "forbidden"
E11_RETRY_POLICY = "documented_infrastructure_failure_with_byte_identical_configs_only"

E11_N_DYNAMIC = 41
E11_N_STATIC = 8
E11_HIDDEN_DIMS: tuple[int, ...] = (512, 512, 384)
E11_ACTIVATION = "gelu"
E11_LAYER_NORM = True
E11_DROPOUT = 0.10
E11_OPTIMIZER = "adamw"
E11_MAX_EPOCHS = 50
E11_PATIENCE = 10
E11_BATCH_SIZE = 4096
E11_LEARNING_RATE = 1.0e-3
E11_WEIGHT_DECAY = 1.0e-4
E11_EARLY_STOPPING_MIN_DELTA = 1.0e-5
E11_VALIDATION_FRACTION = 0.15

B1_ANCHOR_WAVELENGTH_NM = 443
B2_ANCHOR_WAVELENGTH_NM = 443
B2_SLOPE_WINDOWS_NM: tuple[tuple[int, int], ...] = ((275, 295), (380, 443))
B2_SLOPE_MIN_OBSERVED = 6
B2_RECONSTRUCTION_SLOPE_FLOOR = "zero_at_reconstruction_only"
B3_CANDIDATE_RANKS: tuple[int, ...] = (3, 6, 12)
B3_MAX_RANK = 12
B3_MAX_ITERATIONS = 10
B3_TOLERANCE = 1.0e-5
B3_MIN_OBSERVED_WAVELENGTHS = 6
B3_SVD_SEED = 0

E11_LOG_CLIP: tuple[float, float] = (-20.0, 3.0)
E11_NATIVE_POSTPROCESSING = True
E11_SPVA_MONOTONIC_PROJECTION = "forbidden"


_NORMALIZED_CONTRACT: dict[str, Any] = {
    "experiment_id": E11_EXPERIMENT_ID,
    "execution": {
        "formal_split_order": list(E11_FORMAL_SPLIT_ORDER),
        "canonical_baselines": list(E11_BASELINE_ORDER),
        "seed": E11_SEED,
        "formal_test_tuning_allowed": E11_FORMAL_TEST_TUNING_ALLOWED,
        "prediction_cache": E11_PREDICTION_CACHE_POLICY,
        "retry_policy": E11_RETRY_POLICY,
    },
    "training": {
        "hidden_dims": list(E11_HIDDEN_DIMS),
        "activation": E11_ACTIVATION,
        "layer_norm": E11_LAYER_NORM,
        "dropout": E11_DROPOUT,
        "optimizer": E11_OPTIMIZER,
        "max_epochs": E11_MAX_EPOCHS,
        "patience": E11_PATIENCE,
        "batch_size": E11_BATCH_SIZE,
        "learning_rate": E11_LEARNING_RATE,
        "weight_decay": E11_WEIGHT_DECAY,
        "early_stopping_min_delta": E11_EARLY_STOPPING_MIN_DELTA,
        "validation_fraction": E11_VALIDATION_FRACTION,
    },
    "baselines": {
        "scaled_train_fold_shape": {
            "anchor_wavelength_nm": B1_ANCHOR_WAVELENGTH_NM,
        },
        "two_slope_piecewise_exponential": {
            "anchor_wavelength_nm": B2_ANCHOR_WAVELENGTH_NM,
            "slope_windows_nm": [list(window) for window in B2_SLOPE_WINDOWS_NM],
            "slope_min_observed": B2_SLOPE_MIN_OBSERVED,
            "reconstruction_slope_floor": B2_RECONSTRUCTION_SLOPE_FLOOR,
        },
        "missing_aware_pca_basis": {
            "candidate_ranks": list(B3_CANDIDATE_RANKS),
            "max_rank": B3_MAX_RANK,
            "max_iterations": B3_MAX_ITERATIONS,
            "tolerance": B3_TOLERANCE,
            "min_observed_wavelengths": B3_MIN_OBSERVED_WAVELENGTHS,
            "svd_seed": B3_SVD_SEED,
        },
    },
    "inference": {
        "log_clip": list(E11_LOG_CLIP),
        "native_postprocessing": E11_NATIVE_POSTPROCESSING,
        "spva_monotonic_projection": E11_SPVA_MONOTONIC_PROJECTION,
    },
}


def normalized_e11_contract() -> dict[str, Any]:
    """Return an isolated JSON/YAML-normalized copy of the frozen contract."""

    return deepcopy(_NORMALIZED_CONTRACT)


def _assert_exact(actual: object, expected: object, *, path: str) -> None:
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            raise ValueError(f"E11 contract mapping mismatch at {path}")
        expected_keys = {(type(key), key) for key in expected}
        actual_keys = {(type(key), key) for key in actual}
        if actual_keys != expected_keys:
            missing = sorted(repr(key) for key in expected_keys - actual_keys)
            unexpected = sorted(repr(key) for key in actual_keys - expected_keys)
            raise ValueError(
                f"E11 contract mapping mismatch at {path}: "
                f"missing keys {missing}; unexpected keys {unexpected}"
            )
        for key, expected_value in expected.items():
            _assert_exact(actual[key], expected_value, path=f"{path}.{key}")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"E11 contract list mismatch at {path}")
        for index, (actual_value, expected_value) in enumerate(
            zip(actual, expected, strict=True)
        ):
            _assert_exact(actual_value, expected_value, path=f"{path}[{index}]")
        return
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"E11 contract constant mismatch at {path}")


def validate_e11_contract_payload(payload: Mapping[str, object]) -> dict[str, Any]:
    """Validate and normalize the contract-bearing sections of tracked/generated YAML."""

    expected = normalized_e11_contract()
    actual = {key: payload.get(key) for key in expected}
    _assert_exact(actual, expected, path="contract")
    return expected


__all__ = [
    "B1_ANCHOR_WAVELENGTH_NM",
    "B2_ANCHOR_WAVELENGTH_NM",
    "B2_RECONSTRUCTION_SLOPE_FLOOR",
    "B2_SLOPE_MIN_OBSERVED",
    "B2_SLOPE_WINDOWS_NM",
    "B3_CANDIDATE_RANKS",
    "B3_MAX_ITERATIONS",
    "B3_MAX_RANK",
    "B3_MIN_OBSERVED_WAVELENGTHS",
    "B3_SVD_SEED",
    "B3_TOLERANCE",
    "E11_ACTIVATION",
    "E11_BASELINE_ORDER",
    "E11_BATCH_SIZE",
    "E11_DROPOUT",
    "E11_EARLY_STOPPING_MIN_DELTA",
    "E11_EXPERIMENT_ID",
    "E11_FORMAL_SPLIT_ORDER",
    "E11_FORMAL_TEST_TUNING_ALLOWED",
    "E11_HIDDEN_DIMS",
    "E11_LAYER_NORM",
    "E11_LEARNING_RATE",
    "E11_LOG_CLIP",
    "E11_MAX_EPOCHS",
    "E11_NATIVE_POSTPROCESSING",
    "E11_N_DYNAMIC",
    "E11_N_STATIC",
    "E11_OPTIMIZER",
    "E11_PATIENCE",
    "E11_PREDICTION_CACHE_POLICY",
    "E11_RETRY_POLICY",
    "E11_SEED",
    "E11_SPVA_MONOTONIC_PROJECTION",
    "E11_VALIDATION_FRACTION",
    "E11_WEIGHT_DECAY",
    "normalized_e11_contract",
    "validate_e11_contract_payload",
]
