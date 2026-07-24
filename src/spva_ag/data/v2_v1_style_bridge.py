from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from spva_ag.data.build_model_view import TARGET_COLUMNS
from spva_ag.training.dataset import query_fit_target_store


class V1StyleBridgeError(RuntimeError):
    """Raised when the diagnostic v1-style bridge contract fails."""


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise V1StyleBridgeError(f"YAML mapping expected: {path.name}")
    return dict(payload)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise V1StyleBridgeError(f"JSON object expected: {path.name}")
    return dict(payload)


def verify_hash(path: Path, expected: str) -> None:
    if not path.is_file() or sha256_path(path) != str(expected):
        raise V1StyleBridgeError(f"hash mismatch: {path.name}")


def validate_v1_style_recipe(payload: Mapping[str, Any]) -> None:
    split = payload.get("split")
    training = payload.get("training")
    loss = payload.get("loss")
    target = payload.get("target_handling")
    bridge = payload.get("v1_style_bridge")
    if not all(
        isinstance(item, Mapping) for item in (split, training, loss, target, bridge)
    ):
        raise V1StyleBridgeError("v1-style bridge config is incomplete")
    assert isinstance(split, Mapping)
    assert isinstance(training, Mapping)
    assert isinstance(loss, Mapping)
    assert isinstance(target, Mapping)
    assert isinstance(bridge, Mapping)

    expected_split = {
        "column": "v1_style_bridge_split",
        "train_label": "fit_pool",
        "validation_label": "internal_validation_placeholder",
        "test_label": "outer_validation",
        "validation_policy": "pooled_train_validation",
        "validation_fraction": 0.15,
        "validation_seed": 0,
        "leakage_component_column": None,
    }
    for key, expected in expected_split.items():
        if split.get(key) != expected:
            raise V1StyleBridgeError(f"v1 split recipe drift: {key}")

    expected_training = {
        "max_epochs": 50,
        "patience": 10,
        "batch_size": 4096,
        "learning_rate": 0.001,
        "weight_decay": 0.00005,
        "seed": 0,
        "device": "cuda",
    }
    for key, expected in expected_training.items():
        if training.get(key) != expected:
            raise V1StyleBridgeError(f"v1 training recipe drift: {key}")

    sample_weighting = loss.get("sample_group_weighting")
    vertical_pair = loss.get("vertical_pair")
    if (
        not isinstance(sample_weighting, Mapping)
        or sample_weighting.get("enabled") is not False
    ):
        raise V1StyleBridgeError("v1 bridge requires sample-group weighting off")
    if not isinstance(vertical_pair, Mapping):
        raise V1StyleBridgeError("v1 bridge vertical-pair config missing")
    expected_vertical = {
        "enabled": True,
        "weight": 0.03,
        "pair_batch_size": 512,
        "min_depth_separation_m": 20.0,
        "min_common_wavelengths": 20,
        "max_pairs_per_split": 20000,
    }
    for key, expected in expected_vertical.items():
        if vertical_pair.get(key) != expected:
            raise V1StyleBridgeError(f"v1 vertical-pair recipe drift: {key}")
    if target.get("fit_mask") != "observed_mask":
        raise V1StyleBridgeError("v1 bridge must fit observed-mask cells only")
    if target.get("metric_mask") != "observed_mask":
        raise V1StyleBridgeError("v1 bridge metrics must use observed-mask cells")
    required_false = (
        "formal_test_targets_allowed",
        "e16_allowed",
        "e23_allowed",
        "publication_claim_allowed",
    )
    if any(bridge.get(key) is not False for key in required_false):
        raise V1StyleBridgeError("v1 bridge safety declaration drifted")


def _ordered_target_rows(
    path: Path,
    requested_ids: tuple[str, ...],
) -> pd.DataFrame:
    columns = tuple(["sample_id", *TARGET_COLUMNS])
    frame = query_fit_target_store(path, requested_ids, columns)
    if list(frame.columns) != list(columns):
        raise V1StyleBridgeError(f"target schema mismatch: {path.name}")
    frame = frame.copy()
    frame["sample_id"] = frame["sample_id"].astype(str)
    if frame["sample_id"].duplicated().any():
        raise V1StyleBridgeError(f"duplicate target IDs: {path.name}")
    if set(frame["sample_id"]) != set(requested_ids):
        raise V1StyleBridgeError(f"target identity mismatch: {path.name}")
    return (
        frame.set_index("sample_id", drop=False)
        .loc[list(requested_ids)]
        .reset_index(drop=True)
    )


def _artifact_record(path: Path) -> dict[str, Any]:
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_path(path),
    }


def _crossing_count(
    samples: pd.DataFrame,
    roles: np.ndarray,
    column: str,
) -> int:
    frame = pd.DataFrame(
        {
            "group": samples[column].astype(str).to_numpy(),
            "role": roles,
        }
    )
    return int((frame.groupby("group", sort=False)["role"].nunique() > 1).sum())


def _internal_random_roles(
    bridge_samples: pd.DataFrame,
    *,
    pool_mask: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    pool_positions = np.flatnonzero(pool_mask)
    order = np.random.default_rng(seed).permutation(len(pool_positions))
    n_validation = int(round(len(pool_positions) * float(fraction)))
    roles = np.full(len(bridge_samples), "outer_validation", dtype=object)
    roles[pool_positions[order[n_validation:]]] = "train"
    roles[pool_positions[order[:n_validation]]] = "validation"
    return roles


def materialize_v1_style_bridge(
    *,
    config_path: Path,
    source_model_view: Path,
    output_root: Path,
) -> Path:
    payload = load_yaml(config_path)
    validate_v1_style_recipe(payload)
    bridge = payload["v1_style_bridge"]
    identity = payload["run_identity"]
    assert isinstance(bridge, Mapping)
    assert isinstance(identity, Mapping)

    if output_root.exists():
        raise V1StyleBridgeError("bridge output exists; overwrite refused")
    partial = output_root.with_name(f"{output_root.name}.partial")
    if partial.exists():
        raise V1StyleBridgeError("bridge partial exists; explicit audit required")
    partial.mkdir(parents=True)

    try:
        source_paths = {
            name: source_model_view / filename
            for name, filename in {
                "samples": "samples.parquet",
                "splits": "splits.parquet",
                "values": "values.parquet",
                "observed_mask": "observed_mask.parquet",
            }.items()
        }
        expected_hashes = identity.get("source_artifact_sha256")
        if not isinstance(expected_hashes, Mapping):
            raise V1StyleBridgeError("source artifact hashes missing")
        for name, path in source_paths.items():
            verify_hash(path, str(expected_hashes.get(name) or ""))

        samples = pd.read_parquet(source_paths["samples"])
        splits = pd.read_parquet(source_paths["splits"])
        sample_ids = samples["sample_id"].astype(str)
        split_ids = splits["sample_id"].astype(str)
        if sample_ids.duplicated().any() or split_ids.duplicated().any():
            raise V1StyleBridgeError("source sample or split IDs are duplicated")
        if set(sample_ids) != set(split_ids):
            raise V1StyleBridgeError("source model-view/split identity mismatch")

        split_column = str(bridge["source_split_column"])
        joined = pd.DataFrame(
            {"sample_id": sample_ids, "_position": np.arange(len(samples))}
        ).merge(
            splits[["sample_id", split_column]].astype({"sample_id": str}),
            on="sample_id",
            how="left",
            validate="one_to_one",
        )
        if joined[split_column].isna().any():
            raise V1StyleBridgeError("source split labels are incomplete")

        source_train = str(bridge["source_train_label"])
        source_outer = str(bridge["source_outer_validation_label"])
        source_forbidden = str(bridge["source_forbidden_label"])
        source_roles = joined[split_column].astype(str)
        allowed = source_roles.isin([source_train, source_outer]).to_numpy()
        bridge_samples = samples.iloc[joined.loc[allowed, "_position"]].copy()
        bridge_samples.reset_index(drop=True, inplace=True)
        bridge_source_roles = source_roles[allowed].reset_index(drop=True)
        bridge_samples["source_internal_provisional_split"] = bridge_source_roles
        bridge_samples["v1_style_bridge_split"] = np.where(
            bridge_source_roles.eq(source_train), "fit_pool", "outer_validation"
        )

        expected_counts = bridge["expected_source_counts"]
        if not isinstance(expected_counts, Mapping):
            raise V1StyleBridgeError("expected bridge counts missing")
        observed_counts = source_roles.value_counts().to_dict()
        for label, expected in expected_counts.items():
            if int(observed_counts.get(str(label), 0)) != int(expected):
                raise V1StyleBridgeError(f"source split count drift: {label}")
        if source_forbidden in set(bridge_source_roles):
            raise V1StyleBridgeError("formal-test row entered the bridge")
        expected_bridge = int(expected_counts[source_train]) + int(
            expected_counts[source_outer]
        )
        if len(bridge_samples) != expected_bridge:
            raise V1StyleBridgeError("bridge row count drifted")

        requested_ids = tuple(bridge_samples["sample_id"].astype(str))
        values = _ordered_target_rows(source_paths["values"], requested_ids)
        observed = _ordered_target_rows(source_paths["observed_mask"], requested_ids)
        value_array = (
            values[list(TARGET_COLUMNS)]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=np.float32)
        )
        mask_array = observed[list(TARGET_COLUMNS)].to_numpy(dtype=bool)
        if not np.all((~mask_array) | (np.isfinite(value_array) & (value_array > 0))):
            raise V1StyleBridgeError("observed bridge target is invalid")

        split_columns = [
            "sample_id",
            "v1_style_bridge_split",
            "source_internal_provisional_split",
            "quotient_leakage_component_id",
            "sample_group_id",
            "sample_group_weight",
        ]
        bridge_splits = bridge_samples[split_columns].copy()

        sample_path = partial / "samples.parquet"
        split_path = partial / "splits.parquet"
        values_path = partial / "values.parquet"
        observed_path = partial / "observed_mask.parquet"
        bridge_samples.to_parquet(sample_path, index=False)
        bridge_splits.to_parquet(split_path, index=False)
        values.to_parquet(values_path, index=False)
        observed.to_parquet(observed_path, index=False)

        pool_mask = bridge_samples["v1_style_bridge_split"].eq("fit_pool").to_numpy()
        internal_roles = _internal_random_roles(
            bridge_samples,
            pool_mask=pool_mask,
            fraction=float(payload["split"]["validation_fraction"]),
            seed=int(payload["split"]["validation_seed"]),
        )
        manifest = {
            "schema_version": 1,
            "status": "materialized_v1_style_bridge_view",
            "bridge_id": bridge["bridge_id"],
            "config_sha256": sha256_path(config_path),
            "source_artifact_sha256": dict(expected_hashes),
            "counts": {
                "source_train_pool": int(pool_mask.sum()),
                "internal_train": int((internal_roles == "train").sum()),
                "internal_validation": int((internal_roles == "validation").sum()),
                "outer_validation": int(
                    bridge_samples["v1_style_bridge_split"].eq("outer_validation").sum()
                ),
                "formal_test_rows_materialized": 0,
                "records": int(len(bridge_samples)),
                "observed_target_cells": int(mask_array.sum()),
            },
            "diagnostic_split": {
                "validation_fraction": float(payload["split"]["validation_fraction"]),
                "validation_seed": int(payload["split"]["validation_seed"]),
                "quotient_components_crossing_internal_random_split": (
                    _crossing_count(
                        bridge_samples.loc[pool_mask].reset_index(drop=True),
                        internal_roles[pool_mask],
                        "quotient_leakage_component_id",
                    )
                ),
                "sample_groups_crossing_internal_random_split": (
                    _crossing_count(
                        bridge_samples.loc[pool_mask].reset_index(drop=True),
                        internal_roles[pool_mask],
                        "sample_group_id",
                    )
                ),
            },
            "target_policy": {
                "fit_mask": "observed_mask",
                "training_mask_artifact_present": False,
                "interpolated_mask_artifact_present": False,
                "missing_target_cells_are_not_zero": True,
            },
            "declarations": {
                "formal_test_target_rows_returned_to_python": False,
                "source_validation_used_for_fit_or_early_stopping": False,
                "random_split_is_primary_evidence": False,
                "e16_run": False,
                "e23_run": False,
                "publication_claim_allowed": False,
            },
            "artifacts": {
                "samples": _artifact_record(sample_path),
                "splits": _artifact_record(split_path),
                "values": _artifact_record(values_path),
                "observed_mask": _artifact_record(observed_path),
            },
        }
        manifest_path = partial / "v1_style_bridge_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(partial, output_root)
        return output_root / manifest_path.name
    except Exception:
        if partial.exists() and not any(partial.iterdir()):
            shutil.rmtree(partial)
        raise


__all__ = [
    "V1StyleBridgeError",
    "load_json",
    "load_yaml",
    "materialize_v1_style_bridge",
    "sha256_path",
    "validate_v1_style_recipe",
    "verify_hash",
]
