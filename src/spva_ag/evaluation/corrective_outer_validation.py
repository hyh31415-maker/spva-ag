"""Frozen support-aware outer-validation contract for corrective SPVA-Ag v2."""

from __future__ import annotations

import json
from itertools import zip_longest
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from spva_ag.data.build_model_view import TARGET_COLUMNS
from spva_ag.training.corrective_refit import (
    CORRECTIVE_REFIT_ENSEMBLE_STATUS,
    load_corrective_refit_protocol,
)
from spva_ag.training.method_paper import (
    MethodPaperRuntimeError,
    load_yaml_mapping,
    normalization_payload,
    profile_depth_bin_balanced_weights,
    sample_group_power_weights,
    sha256_file,
    weighted_wavelength_mean,
)
from spva_ag.training.transforms import make_log_targets


CORRECTIVE_OUTER_PROTOCOL_STATUS = (
    "method_paper_corrective_outer_validation_frozen_nonexecuting"
)
CORRECTIVE_REFIT_VERIFICATION_STATUS = (
    "method_paper_corrective_refit_independently_verified"
)
CORRECTIVE_OUTER_PREFLIGHT_STATUS = (
    "method_paper_corrective_outer_validation_preflight_passed"
)
CORRECTIVE_OUTER_RESULT_STATUS = (
    "method_paper_corrective_outer_validation_results_completed"
)
CORRECTIVE_OUTER_VERIFICATION_STATUS = (
    "method_paper_corrective_outer_validation_independently_verified"
)
SHA256 = re.compile(r"[0-9a-f]{64}")
GIT_COMMIT = re.compile(r"[0-9a-f]{40}")


def _require_hash(value: object, *, label: str) -> str:
    normalized = str(value).strip().lower()
    if SHA256.fullmatch(normalized) is None:
        raise MethodPaperRuntimeError(f"{label} is not a lowercase SHA-256")
    return normalized


def _require_commit(value: object, *, label: str) -> str:
    normalized = str(value).strip().lower()
    if GIT_COMMIT.fullmatch(normalized) is None:
        raise MethodPaperRuntimeError(f"{label} is not a lowercase Git commit")
    return normalized


def _safe_repo_path(repo_root: Path, value: object) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or ".." in relative.parts:
        raise MethodPaperRuntimeError("corrective outer source path is unsafe")
    return repo_root / relative


def read_json_mapping(path: str | Path, *, label: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise MethodPaperRuntimeError(f"{label} is not a JSON object")
    return payload


def load_corrective_outer_protocol(
    path: str | Path,
    *,
    repo_root: str | Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load the compact evaluation overlay and its effective model protocol."""

    overlay = load_yaml_mapping(path)
    if overlay.get("status") != CORRECTIVE_OUTER_PROTOCOL_STATUS:
        raise MethodPaperRuntimeError("corrective outer protocol status drifted")
    source = dict(overlay.get("source_refit_protocol", {}))
    source_path = _safe_repo_path(Path(repo_root), source.get("relative_path", ""))
    source_hash = _require_hash(source.get("sha256"), label="refit protocol hash")
    if not source_path.is_file() or sha256_file(source_path) != source_hash:
        raise MethodPaperRuntimeError("corrective refit source protocol drifted")
    refit_overlay, effective = load_corrective_refit_protocol(
        source_path,
        repo_root=repo_root,
    )

    refit = dict(overlay.get("refit_authority", {}))
    if (
        refit.get("selected_candidate") != "corrective_moe_slope10"
        or refit.get("member_combination") != "median_log"
        or refit.get("seeds") != [0, 19, 42]
    ):
        raise MethodPaperRuntimeError("corrective refit ensemble identity drifted")
    for key in (
        "independent_verification_certificate_sha256",
        "ensemble_manifest_sha256",
        "shared_normalization_sha256",
    ):
        _require_hash(refit.get(key), label=key)
    _require_commit(refit.get("refit_code_commit"), label="refit code commit")
    _require_commit(refit.get("verifier_code_commit"), label="verifier commit")
    members = list(refit.get("members", ()))
    if [int(item.get("seed", -1)) for item in members] != [0, 19, 42]:
        raise MethodPaperRuntimeError("corrective outer member seeds drifted")
    if [int(item.get("fixed_epochs", -1)) for item in members] != [17, 17, 9]:
        raise MethodPaperRuntimeError("corrective outer fixed epochs drifted")
    for member in members:
        for key in (
            "completion_sha256",
            "checkpoint_sha256",
            "normalization_sha256",
        ):
            _require_hash(member.get(key), label=f"member {key}")

    train = dict(overlay.get("train_authority", {}))
    outer = dict(overlay.get("outer_validation_authority", {}))
    expected_train = {"rows": 199325, "formal_test_rows": 0}
    expected_outer = {
        "fit_pool_rows": 199325,
        "outer_validation_rows": 45617,
        "outer_validation_observed_cells": 669237,
        "formal_test_rows": 0,
    }
    if any(int(train.get(key, -1)) != value for key, value in expected_train.items()):
        raise MethodPaperRuntimeError("corrective outer train boundary drifted")
    if any(int(outer.get(key, -1)) != value for key, value in expected_outer.items()):
        raise MethodPaperRuntimeError("corrective outer validation boundary drifted")
    for record, label in ((train, "train"), (outer, "outer")):
        for key in ("manifest_sha256", "split_sha256"):
            _require_hash(record.get(key), label=f"{label} {key}")
    if (
        outer.get("manifest_name") != "corrective_model_view_manifest.json"
        or outer.get("split_name") != "splits.parquet"
        or outer.get("split_column") != "v1_style_bridge_split"
    ):
        raise MethodPaperRuntimeError("corrective outer layout drifted")

    estimand = dict(overlay.get("estimand", {}))
    support = list(estimand.get("native_support_classes", ()))
    observed_support = [
        (
            item.get("support_class_id"),
            int(item.get("min_observed", -1)),
            int(item.get("max_observed", -1)),
        )
        for item in support
    ]
    if observed_support != [
        ("unsupported", 0, 0),
        ("few_band", 1, 5),
        ("sparse_multiband", 6, 31),
        ("dense_spectrum", 32, 226),
    ]:
        raise MethodPaperRuntimeError("corrective outer support classes drifted")
    if (
        estimand.get("truth_mask") != "native_observed_mask_only"
        or estimand.get("interpolated_targets_count_as_truth") is not False
        or estimand.get("full_fit_baseline")
        != "profile_balanced_native_observed_mean_log_spectrum"
        or estimand.get("slope_outputs") != ["S275-295", "S380-443"]
        or int(estimand.get("slope_min_native_observed", -1)) != 6
        or float(estimand.get("slope_min_span_fraction", -1.0)) != 0.75
    ):
        raise MethodPaperRuntimeError("corrective outer estimand drifted")
    if estimand.get("representative_magnitudes") != [
        "ag275",
        "ag350",
        "ag380",
        "ag443",
    ]:
        raise MethodPaperRuntimeError("corrective representative bands drifted")

    gate = dict(overlay.get("execution_gate", {}))
    expected_gate = {
        "preflight_required": True,
        "no_overwrite": True,
        "device": "cuda",
        "outer_validation_used_for_fit_or_selection": False,
        "formal_test_access_allowed": False,
        "e16_allowed": False,
        "e23_allowed": False,
        "push_allowed": False,
    }
    if any(gate.get(key) != value for key, value in expected_gate.items()):
        raise MethodPaperRuntimeError("corrective outer execution gate drifted")

    effective["data_boundary"].update(
        {
            "outer_manifest_name": str(outer["manifest_name"]),
            "outer_split_name": str(outer["split_name"]),
            "outer_split_column": str(outer["split_column"]),
            "outer_bridge_manifest_sha256": str(outer["manifest_sha256"]),
            "outer_bridge_split_sha256": str(outer["split_sha256"]),
            "outer_validation_observed_cells": int(
                outer["outer_validation_observed_cells"]
            ),
            "outer_rows": {
                "fit_pool": int(outer["fit_pool_rows"]),
                "validation": int(outer["outer_validation_rows"]),
                "formal_test_materialized": 0,
            },
        }
    )
    return overlay, refit_overlay, effective


def validate_refit_verification(
    path: str | Path,
    *,
    overlay: Mapping[str, Any],
) -> dict[str, Any]:
    record = dict(overlay["refit_authority"])
    if sha256_file(path) != str(
        record["independent_verification_certificate_sha256"]
    ):
        raise MethodPaperRuntimeError("refit verification certificate drifted")
    payload = read_json_mapping(path, label="refit verification certificate")
    expected = {
        "status": CORRECTIVE_REFIT_VERIFICATION_STATUS,
        "refit_code_commit": str(record["refit_code_commit"]),
        "verifier_code_commit": str(record["verifier_code_commit"]),
        "ensemble_manifest_sha256": str(record["ensemble_manifest_sha256"]),
        "selected_candidate": str(record["selected_candidate"]),
        "member_combination": str(record["member_combination"]),
        "shared_normalization_sha256": str(record["shared_normalization_sha256"]),
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise MethodPaperRuntimeError("refit verification binding drifted")
    declarations = dict(payload.get("declarations", {}))
    expected_declarations = {
        "formal_test_rows_read": 0,
        "formal_test_values_read": False,
        "outer_validation_rows_read_by_verifier": 0,
        "training_rerun": False,
        "e16_run": False,
        "e23_run": False,
        "absolute_paths_persisted": False,
    }
    if any(
        declarations.get(key) != value
        for key, value in expected_declarations.items()
    ):
        raise MethodPaperRuntimeError("refit verification safety drifted")
    return payload


def validate_refit_ensemble(
    run_root: str | Path,
    *,
    overlay: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = Path(run_root)
    record = dict(overlay["refit_authority"])
    manifest_path = root / "refit_ensemble_manifest.json"
    if sha256_file(manifest_path) != str(record["ensemble_manifest_sha256"]):
        raise MethodPaperRuntimeError("refit ensemble manifest drifted")
    manifest = read_json_mapping(manifest_path, label="refit ensemble manifest")
    if (
        manifest.get("status") != CORRECTIVE_REFIT_ENSEMBLE_STATUS
        or manifest.get("code_commit") != record["refit_code_commit"]
        or manifest.get("selected_candidate") != record["selected_candidate"]
        or manifest.get("member_combination") != record["member_combination"]
        or manifest.get("shared_normalization_sha256")
        != record["shared_normalization_sha256"]
    ):
        raise MethodPaperRuntimeError("refit ensemble binding drifted")
    expected = {int(item["seed"]): dict(item) for item in record["members"]}
    members: list[dict[str, Any]] = []
    for item in manifest.get("members", ()):
        seed = int(item.get("seed", -1))
        if seed not in expected:
            raise MethodPaperRuntimeError("unexpected refit ensemble member")
        frozen = expected.pop(seed)
        leaf = root / str(item["relative_path"])
        checks = {
            "completed.json": "completion_sha256",
            "final_checkpoint.pt": "checkpoint_sha256",
            "normalization.json": "normalization_sha256",
        }
        for filename, key in checks.items():
            if str(item.get(key)) != str(frozen[key]):
                raise MethodPaperRuntimeError("refit member manifest drifted")
            if sha256_file(leaf / filename) != str(frozen[key]):
                raise MethodPaperRuntimeError("refit member artifact drifted")
        members.append(
            {
                **frozen,
                "checkpoint_path": leaf / "final_checkpoint.pt",
                "normalization_path": leaf / "normalization.json",
            }
        )
    if expected or len(members) != 3:
        raise MethodPaperRuntimeError("refit member coverage is incomplete")
    return manifest, sorted(members, key=lambda item: int(item["seed"]))


def native_observed_full_fit_mean_log(data: Any) -> np.ndarray:
    """Compute the profile-balanced train mean using native observations only."""

    values = np.asarray(data.values, dtype=np.float32)
    observed = np.asarray(data.observed_mask, dtype=bool)
    log_values, valid = make_log_targets(values, observed)
    mean_log = weighted_wavelength_mean(
        log_values,
        valid,
        np.asarray(data.sample_weights, dtype=np.float32),
    ).astype(np.float32)
    if mean_log.shape != (226,) or not np.all(np.isfinite(mean_log)):
        raise MethodPaperRuntimeError("native-observed full-fit mean is invalid")
    return mean_log


def full_fit_normalization_payload(data: Any) -> dict[str, Any]:
    """Reproduce the refit's frozen normalization including its fit-role label."""

    return normalization_payload(data, fit_roles=("full_train_fit_pool",))


def stream_native_observed_full_fit_mean_log(
    model_view_dir: str | Path,
    protocol: Mapping[str, Any],
    *,
    expected_rows: int,
    expected_observed_cells: int | None = None,
    batch_size: int = 4096,
) -> tuple[np.ndarray, dict[str, int]]:
    """Stream the exact full-fit native mean without materializing target tables."""

    import pyarrow.parquet as pq

    root = Path(model_view_dir)
    sample_columns = [
        "sample_id",
        "sample_group_id",
        "sample_group_weight",
        "source",
        "source_file",
        "depth_m",
        "quotient_leakage_component_id",
        "datetime_utc",
        "latitude",
        "longitude",
    ]
    samples = pd.read_parquet(root / "samples.parquet", columns=sample_columns)
    if len(samples) != int(expected_rows):
        raise MethodPaperRuntimeError("streaming baseline sample count drifted")
    sample_ids = samples["sample_id"].astype(str).reset_index(drop=True)
    if sample_ids.duplicated().any():
        raise MethodPaperRuntimeError("streaming baseline sample IDs are not unique")
    weighting = dict(
        protocol["common_neural_training"]["loss"]["sample_group_weighting"]
    )
    weights = sample_group_power_weights(
        samples,
        power=float(weighting["weight_power"]),
    )
    profile = dict(weighting.get("profile_depth_bin_balance", {}))
    if bool(profile.get("enabled", False)):
        weights = profile_depth_bin_balanced_weights(
            samples,
            weights,
            np.full(len(samples), "full_fit_pool", dtype=object),
            source_file_suffixes=tuple(profile["source_file_suffixes"]),
            source_file_contains=tuple(profile["source_file_contains"]),
            depth_bin_width_m=float(profile["depth_bin_width_m"]),
            require_single_datetime_and_location=bool(
                profile.get("require_single_datetime_and_location", True)
            ),
            invalid_depth_policy=str(
                profile.get("invalid_depth_policy", "retain_base_weight")
            ),
        )

    columns = ["sample_id", *TARGET_COLUMNS]
    values_file = pq.ParquetFile(root / "values.parquet")
    mask_file = pq.ParquetFile(root / "observed_mask.parquet")
    if (
        values_file.schema_arrow.names != columns
        or mask_file.schema_arrow.names != columns
    ):
        raise MethodPaperRuntimeError("streaming target-store schema drifted")
    if (
        values_file.metadata.num_rows != expected_rows
        or mask_file.metadata.num_rows != expected_rows
    ):
        raise MethodPaperRuntimeError("streaming target-store row count drifted")
    size = int(batch_size)
    if size < 1:
        raise MethodPaperRuntimeError("streaming target batch size must be positive")
    numerator = np.zeros(len(TARGET_COLUMNS), dtype=np.float64)
    denominator = np.zeros(len(TARGET_COLUMNS), dtype=np.float64)
    observed_cells = 0
    rows_read = 0
    batch_count = 0
    maximum_batch_rows = 0
    value_batches = values_file.iter_batches(batch_size=size, columns=columns)
    mask_batches = mask_file.iter_batches(batch_size=size, columns=columns)
    sentinel = object()
    for value_batch, mask_batch in zip_longest(
        value_batches,
        mask_batches,
        fillvalue=sentinel,
    ):
        if value_batch is sentinel or mask_batch is sentinel:
            raise MethodPaperRuntimeError("streaming target-store batches disagree")
        value_frame = value_batch.to_pandas()
        mask_frame = mask_batch.to_pandas()
        if len(value_frame) != len(mask_frame):
            raise MethodPaperRuntimeError("streaming target batch lengths disagree")
        stop = rows_read + len(value_frame)
        expected_ids = sample_ids.iloc[rows_read:stop].tolist()
        value_ids = value_frame["sample_id"].astype(str).tolist()
        mask_ids = mask_frame["sample_id"].astype(str).tolist()
        if value_ids != expected_ids or mask_ids != expected_ids:
            raise MethodPaperRuntimeError("streaming target sample order drifted")
        values = value_frame[list(TARGET_COLUMNS)].to_numpy(dtype=np.float32)
        observed = mask_frame[list(TARGET_COLUMNS)].to_numpy(dtype=bool)
        valid_values = np.isfinite(values) & (values > 0.0)
        if not np.all((~observed) | valid_values):
            raise MethodPaperRuntimeError(
                "streaming observed mask includes an invalid target"
            )
        row_weights = weights[rows_read:stop].astype(np.float64).reshape(-1, 1)
        safe_log = np.where(observed, np.log(np.maximum(values, 1.0e-30)), 0.0)
        numerator += np.sum(safe_log * row_weights, axis=0, dtype=np.float64)
        denominator += np.sum(observed * row_weights, axis=0, dtype=np.float64)
        observed_cells += int(observed.sum())
        rows_read = stop
        batch_count += 1
        maximum_batch_rows = max(maximum_batch_rows, len(value_frame))
    if rows_read != int(expected_rows):
        raise MethodPaperRuntimeError("streaming baseline did not cover all rows")
    if expected_observed_cells is not None and observed_cells != int(
        expected_observed_cells
    ):
        raise MethodPaperRuntimeError("streaming observed-cell count drifted")
    if not np.all(np.isfinite(denominator) & (denominator > 0.0)):
        raise MethodPaperRuntimeError("streaming baseline has unsupported wavelengths")
    mean_log = (numerator / denominator).astype(np.float32)
    if mean_log.shape != (226,) or not np.all(np.isfinite(mean_log)):
        raise MethodPaperRuntimeError("streaming native mean is invalid")
    return mean_log, {
        "rows_read": int(rows_read),
        "observed_cells_read": int(observed_cells),
        "batch_count": int(batch_count),
        "maximum_batch_rows": int(maximum_batch_rows),
    }


__all__ = [
    "CORRECTIVE_OUTER_PREFLIGHT_STATUS",
    "CORRECTIVE_OUTER_PROTOCOL_STATUS",
    "CORRECTIVE_OUTER_RESULT_STATUS",
    "CORRECTIVE_OUTER_VERIFICATION_STATUS",
    "load_corrective_outer_protocol",
    "full_fit_normalization_payload",
    "native_observed_full_fit_mean_log",
    "read_json_mapping",
    "stream_native_observed_full_fit_mean_log",
    "validate_refit_ensemble",
    "validate_refit_verification",
]
