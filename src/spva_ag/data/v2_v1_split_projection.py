from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from spva_ag.data.build_model_view import TARGET_COLUMNS
from spva_ag.training.dataset import query_fit_target_store


V1_ASSIGNMENT_COLUMNS = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
V1_TRAINING_VIEWS = (
    "operational_pangaea",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
SOURCE_ARTIFACTS = {
    "samples": "samples.parquet",
    "splits": "splits.parquet",
    "values": "values.parquet",
    "observed_mask": "observed_mask.parquet",
    "training_mask": "training_mask.parquet",
    "interpolated_mask": "interpolated_mask.parquet",
}


class V1SplitProjectionError(RuntimeError):
    """Raised when the test-sealed historical v1 split projection is invalid."""


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise V1SplitProjectionError(f"YAML mapping expected: {path.name}")
    return dict(payload)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise V1SplitProjectionError(f"JSON object expected: {path.name}")
    return dict(payload)


def verify_hash(path: Path, expected: str) -> None:
    if not path.is_file() or sha256_path(path) != str(expected):
        raise V1SplitProjectionError(f"hash mismatch: {path.name}")


def validate_projection_recipe(payload: Mapping[str, Any]) -> None:
    split = payload.get("split")
    training = payload.get("training")
    loss = payload.get("loss")
    target = payload.get("target_handling")
    projection = payload.get("diagnostic_v1_split_projection")
    if not all(
        isinstance(item, Mapping)
        for item in (split, training, loss, target, projection)
    ):
        raise V1SplitProjectionError("v1 split projection config is incomplete")
    assert isinstance(split, Mapping)
    assert isinstance(training, Mapping)
    assert isinstance(loss, Mapping)
    assert isinstance(target, Mapping)
    assert isinstance(projection, Mapping)

    expected_split = {
        "column": "operational_pangaea",
        "train_label": "train",
        "validation_label": "validation",
        "test_label": "test",
        "validation_policy": "pooled_train_validation",
        "validation_fraction": 0.15,
        "validation_seed": 0,
        "leakage_component_column": None,
        "diagnostic_allow_cross_role_sample_groups": True,
    }
    for key, expected in expected_split.items():
        if split.get(key) != expected:
            raise V1SplitProjectionError(f"v1 split projection drift: {key}")

    expected_training = {
        "max_epochs": 50,
        "patience": 10,
        "batch_size": 4096,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "seed": 42,
        "device": "cuda",
    }
    for key, expected in expected_training.items():
        if training.get(key) != expected:
            raise V1SplitProjectionError(f"v2 r3 training recipe drift: {key}")
    sample_weighting = loss.get("sample_group_weighting")
    vertical_pair = loss.get("vertical_pair")
    if not isinstance(sample_weighting, Mapping):
        raise V1SplitProjectionError("sample-group weighting config missing")
    expected_weighting = {
        "enabled": True,
        "group_column": "sample_group_id",
        "weight_column": "v1_projected_sample_group_weight",
    }
    for key, expected in expected_weighting.items():
        if sample_weighting.get(key) != expected:
            raise V1SplitProjectionError(f"sample-group weighting drift: {key}")
    if (
        not isinstance(vertical_pair, Mapping)
        or vertical_pair.get("enabled") is not False
    ):
        raise V1SplitProjectionError("vertical-pair loss must remain disabled")
    if target.get("fit_mask") != "training_mask":
        raise V1SplitProjectionError("fit mask must remain training_mask")
    if target.get("metric_mask") != "observed_mask":
        raise V1SplitProjectionError("metric mask must remain observed_mask")
    if tuple(projection.get("viable_views", ())) != V1_TRAINING_VIEWS:
        raise V1SplitProjectionError("viable v1 split view list drifted")
    aliases = projection.get("exact_aliases")
    if not isinstance(aliases, Mapping) or aliases.get("seabass_internal") != (
        "operational_pangaea"
    ):
        raise V1SplitProjectionError("operational/SeaBASS exact alias drifted")
    unavailable = projection.get("unavailable_views")
    if not isinstance(unavailable, Mapping) or "strict_pangaea" not in unavailable:
        raise V1SplitProjectionError("strict-PANGAEA unavailable declaration missing")
    required_false = (
        "formal_v2_test_targets_allowed",
        "strict_pangaea_synthetic_test_allowed",
        "e16_allowed",
        "e23_allowed",
        "publication_claim_allowed",
    )
    if any(projection.get(key) is not False for key in required_false):
        raise V1SplitProjectionError("v1 split projection safety declaration drifted")


def _v1_lineage_key(sample_id: object) -> str | None:
    value = str(sample_id)
    lowered = value.lower()
    clivar_prefix = "seabass_clivar_doc20220722::"
    if lowered.startswith(clivar_prefix):
        return f"clivar|{value.split('::', 1)[1].lower()}"
    if not lowered.startswith("seabass::"):
        return None
    path, locator = value[len("seabass::") :].rsplit("::", 1)
    if not locator.lower().startswith("row_"):
        return None
    normalized_path = path.replace("\\", "/").lower()
    return f"seabass|{normalized_path}|{locator.lower()}"


def _lineage_keys(
    lineage: pd.DataFrame,
    clivar_fingerprints: pd.DataFrame,
) -> pd.Series:
    if clivar_fingerprints["source_locator"].astype(str).duplicated().any():
        raise V1SplitProjectionError("CLIVAR source locator is not unique")
    locator_to_filename = dict(
        zip(
            clivar_fingerprints["source_locator"].astype(str),
            clivar_fingerprints["filename"].astype(str),
            strict=True,
        )
    )
    keys: list[str | None] = []
    row_pattern = re.compile(r"(?:^|;)data_row=(\d+)(?:;|$)")
    for row in lineage.itertuples(index=False):
        source_id = str(row.source_id)
        if source_id == "clivar_doc_20220722":
            filename = locator_to_filename.get(str(row.source_locator))
            keys.append(None if filename is None else f"clivar|{filename.lower()}")
            continue
        if source_id == "seabass_local_archive":
            path = str(row.source_relative_path).replace("\\", "/")
            marker = "seabass/files/"
            marker_position = path.lower().find(marker)
            match = row_pattern.search(str(row.source_locator))
            if marker_position >= 0 and match is not None:
                relative = path[marker_position + len(marker) :].lower()
                keys.append(f"seabass|{relative}|row_{match.group(1)}")
            else:
                keys.append(None)
            continue
        keys.append(None)
    return pd.Series(keys, index=lineage.index, dtype="object")


def _artifact_record(path: Path) -> dict[str, Any]:
    return {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_path(path),
    }


def _ordered_rows(
    path: Path,
    requested_ids: tuple[str, ...],
) -> pd.DataFrame:
    columns = tuple(["sample_id", *TARGET_COLUMNS])
    frame = query_fit_target_store(path, requested_ids, columns).copy()
    if list(frame.columns) != list(columns):
        raise V1SplitProjectionError(f"target schema mismatch: {path.name}")
    frame["sample_id"] = frame["sample_id"].astype(str)
    if frame["sample_id"].duplicated().any():
        raise V1SplitProjectionError(f"duplicate target IDs: {path.name}")
    if set(frame["sample_id"]) != set(requested_ids):
        raise V1SplitProjectionError(f"target identity mismatch: {path.name}")
    return (
        frame.set_index("sample_id", drop=False)
        .loc[list(requested_ids)]
        .reset_index(drop=True)
    )


def _group_crossings(frame: pd.DataFrame, view: str, group: str) -> int:
    return int((frame.groupby(group, sort=False)[view].nunique() > 1).sum())


def _verify_source_artifacts(
    source_model_view: Path,
    source_manifest: Mapping[str, Any],
) -> dict[str, Path]:
    artifacts = source_manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise V1SplitProjectionError("source model-view artifact map missing")
    paths: dict[str, Path] = {}
    for name, default_name in SOURCE_ARTIFACTS.items():
        record = artifacts.get(name)
        if not isinstance(record, Mapping):
            raise V1SplitProjectionError(f"source artifact record missing: {name}")
        relative = Path(str(record.get("path") or default_name))
        if relative.is_absolute() or ".." in relative.parts:
            raise V1SplitProjectionError("unsafe source artifact path")
        path = source_model_view / relative
        verify_hash(path, str(record.get("sha256") or ""))
        if path.stat().st_size != int(record.get("bytes", -1)):
            raise V1SplitProjectionError(f"source artifact size drift: {name}")
        paths[name] = path
    return paths


def materialize_v1_split_projection(
    *,
    config_path: Path,
    source_model_view: Path,
    v1_split_authority: Path,
    exact_spectrum_lineage: Path,
    clivar_fingerprints: Path,
    output_root: Path,
) -> Path:
    payload = load_yaml(config_path)
    validate_projection_recipe(payload)
    projection = payload["diagnostic_v1_split_projection"]
    identity = payload["run_identity"]
    assert isinstance(projection, Mapping)
    assert isinstance(identity, Mapping)
    if output_root.exists():
        raise V1SplitProjectionError("projection output exists; overwrite refused")
    partial = output_root.with_name(f"{output_root.name}.partial")
    if partial.exists():
        raise V1SplitProjectionError(
            "projection partial exists; explicit audit required"
        )
    partial.mkdir(parents=True)
    try:
        manifest_path = (
            source_model_view / "internal_provisional_model_view_manifest.json"
        )
        verify_hash(manifest_path, str(identity["source_model_view_manifest_sha256"]))
        verify_hash(v1_split_authority, str(identity["v1_split_authority_sha256"]))
        verify_hash(
            exact_spectrum_lineage, str(identity["exact_spectrum_lineage_sha256"])
        )
        verify_hash(clivar_fingerprints, str(identity["clivar_fingerprint_sha256"]))
        source_manifest = load_json(manifest_path)
        source_paths = _verify_source_artifacts(source_model_view, source_manifest)

        source_samples = pd.read_parquet(source_paths["samples"])
        source_splits = pd.read_parquet(source_paths["splits"])
        v1 = pd.read_parquet(v1_split_authority)
        lineage = pd.read_parquet(exact_spectrum_lineage)
        clivar = pd.read_parquet(clivar_fingerprints)
        expected_rows = {
            "source": int(projection["expected_source_records"]),
            "v1": int(projection["expected_v1_authority_records"]),
            "lineage": int(projection["expected_lineage_records"]),
            "clivar": int(projection["expected_clivar_fingerprint_records"]),
        }
        observed_rows = {
            "source": len(source_samples),
            "v1": len(v1),
            "lineage": len(lineage),
            "clivar": len(clivar),
        }
        if observed_rows != expected_rows:
            raise V1SplitProjectionError("projection input row count drifted")
        for name, frame in (
            ("source samples", source_samples),
            ("source splits", source_splits),
            ("v1 assignments", v1),
            ("lineage", lineage),
        ):
            identity_column = "record_id" if name == "lineage" else "sample_id"
            if (
                identity_column not in frame
                or frame[identity_column].astype(str).duplicated().any()
            ):
                raise V1SplitProjectionError(
                    f"{name} identity is missing or duplicated"
                )
        if not set(V1_ASSIGNMENT_COLUMNS).issubset(v1.columns):
            raise V1SplitProjectionError("v1 assignment columns are incomplete")

        source_role_column = str(projection["source_split_column"])
        source_identity = source_samples[["sample_id"]].copy()
        source_identity["sample_id"] = source_identity["sample_id"].astype(str)
        aligned = source_identity.merge(
            source_splits[["sample_id", source_role_column]].astype({"sample_id": str}),
            on="sample_id",
            how="left",
            validate="one_to_one",
        )
        if aligned[source_role_column].isna().any():
            raise V1SplitProjectionError("source split labels are incomplete")
        source_roles = aligned[source_role_column].astype(str)
        forbidden = str(projection["source_forbidden_label"])
        if int((source_roles == forbidden).sum()) != int(
            projection["expected_source_formal_test_records"]
        ):
            raise V1SplitProjectionError("source formal-test count drifted")

        # The source formal v2 test is removed before lineage matching and before any
        # target/mask store is opened. This order is the diagnostic test seal.
        eligible_positions = np.flatnonzero(source_roles.ne(forbidden).to_numpy())
        eligible_samples = (
            source_samples.iloc[eligible_positions].copy().reset_index(drop=True)
        )
        eligible_samples["source_internal_provisional_split"] = source_roles.iloc[
            eligible_positions
        ].reset_index(drop=True)

        lineage = lineage.copy()
        lineage["_lineage_key"] = _lineage_keys(lineage, clivar)
        lineage_lookup = lineage[["record_id", "source_id", "_lineage_key"]].copy()
        lineage_lookup["record_id"] = lineage_lookup["record_id"].astype(str)
        eligible = eligible_samples.merge(
            lineage_lookup,
            left_on="sample_id",
            right_on="record_id",
            how="left",
            validate="one_to_one",
        )

        v1 = v1.copy()
        v1["_lineage_key"] = v1["sample_id"].map(_v1_lineage_key)
        v1_lookup = v1.loc[
            v1["_lineage_key"].notna(),
            ["sample_id", "_lineage_key", *V1_ASSIGNMENT_COLUMNS],
        ].copy()
        if v1_lookup["_lineage_key"].duplicated().any():
            raise V1SplitProjectionError("v1 lineage keys are not unique")
        joined = eligible.loc[eligible["_lineage_key"].notna()].merge(
            v1_lookup,
            on="_lineage_key",
            how="left",
            suffixes=("", "_v1"),
            validate="many_to_one",
        )
        projected = (
            joined.loc[joined["sample_id_v1"].notna()].copy().reset_index(drop=True)
        )

        full_lineage = source_samples[["sample_id"]].copy()
        full_lineage["sample_id"] = full_lineage["sample_id"].astype(str)
        full_lineage = full_lineage.merge(
            lineage_lookup,
            left_on="sample_id",
            right_on="record_id",
            how="left",
            validate="one_to_one",
        )
        full_joined = full_lineage.loc[full_lineage["_lineage_key"].notna()].merge(
            v1_lookup[["_lineage_key", "sample_id"]],
            on="_lineage_key",
            how="left",
            suffixes=("", "_v1"),
            validate="many_to_one",
        )
        exact_matches = int(full_joined["sample_id_v1"].notna().sum())
        projected_ids = set(projected["sample_id"].astype(str))
        formal_ids = set(
            aligned.loc[source_roles.eq(forbidden), "sample_id"].astype(str)
        )
        formal_matches_excluded = exact_matches - len(projected_ids)
        if projected_ids & formal_ids:
            raise V1SplitProjectionError("formal v2 test row entered projection")
        observed_match_counts = {
            "exact_matches": exact_matches,
            "unmatched": len(source_samples) - exact_matches,
            "formal_matches_excluded": formal_matches_excluded,
            "projection": len(projected),
        }
        expected_match_counts = {
            "exact_matches": int(projection["expected_exact_lineage_matches"]),
            "unmatched": int(projection["expected_unmatched_source_records"]),
            "formal_matches_excluded": int(
                projection["expected_formal_test_matches_excluded"]
            ),
            "projection": int(projection["expected_projection_records"]),
        }
        if observed_match_counts != expected_match_counts:
            raise V1SplitProjectionError("v1/source lineage projection counts drifted")

        expected_source_counts = {
            str(key): int(value)
            for key, value in projection["expected_projection_source_counts"].items()
        }
        observed_source_counts = {
            str(key): int(value)
            for key, value in projected["source_id"].value_counts().items()
        }
        if observed_source_counts != expected_source_counts:
            raise V1SplitProjectionError("projected source counts drifted")
        expected_view_counts = projection["expected_view_counts"]
        observed_view_counts: dict[str, dict[str, int]] = {}
        for view in V1_ASSIGNMENT_COLUMNS:
            counts = {
                label: int((projected[view].astype(str) == label).sum())
                for label in ("train", "validation", "test")
            }
            observed_view_counts[view] = counts
            expected = {
                str(key): int(value)
                for key, value in expected_view_counts[view].items()
            }
            if counts != expected:
                raise V1SplitProjectionError(f"projected v1 role count drift: {view}")
        if (
            not projected["operational_pangaea"]
            .astype(str)
            .equals(projected["seabass_internal"].astype(str))
        ):
            raise V1SplitProjectionError("projected operational/SeaBASS alias drifted")
        if observed_view_counts["strict_pangaea"]["test"] != 0:
            raise V1SplitProjectionError(
                "strict-PANGAEA unavailable view unexpectedly has test rows"
            )

        authority_weights = pd.to_numeric(
            projected["sample_group_weight"], errors="coerce"
        )
        if not np.all(np.isfinite(authority_weights) & (authority_weights > 0.0)):
            raise V1SplitProjectionError("source sample-group weights are invalid")
        retained_sums = authority_weights.groupby(
            projected["sample_group_id"].astype(str)
        ).transform("sum")
        projected["v1_projected_sample_group_weight"] = (
            authority_weights / retained_sums
        )
        projected_group_sums = (
            projected["v1_projected_sample_group_weight"]
            .groupby(projected["sample_group_id"].astype(str))
            .sum()
        )
        if not np.allclose(projected_group_sums.to_numpy(), 1.0, rtol=0.0, atol=1.0e-9):
            raise V1SplitProjectionError(
                "projected sample-group weights do not sum to one"
            )
        weights_changed = int(
            (
                ~np.isclose(
                    projected["v1_projected_sample_group_weight"],
                    authority_weights,
                    rtol=0.0,
                    atol=1.0e-12,
                )
            ).sum()
        )

        drop_columns = ["record_id_y", "_lineage_key", "sample_id_v1"]
        projected_samples = projected.drop(
            columns=[column for column in drop_columns if column in projected]
        ).copy()
        if "record_id_x" in projected_samples:
            projected_samples.rename(columns={"record_id_x": "record_id"}, inplace=True)
        requested_ids = tuple(projected_samples["sample_id"].astype(str))

        # Target stores are first queried only after the formal-test seal and all
        # metadata-only lineage/count checks above have passed.
        target_frames = {
            name: _ordered_rows(source_paths[name], requested_ids)
            for name in (
                "values",
                "observed_mask",
                "training_mask",
                "interpolated_mask",
            )
        }
        values_array = (
            target_frames["values"][list(TARGET_COLUMNS)]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=np.float32)
        )
        observed_array = target_frames["observed_mask"][list(TARGET_COLUMNS)].to_numpy(
            dtype=bool
        )
        training_array = target_frames["training_mask"][list(TARGET_COLUMNS)].to_numpy(
            dtype=bool
        )
        interpolated_array = target_frames["interpolated_mask"][
            list(TARGET_COLUMNS)
        ].to_numpy(dtype=bool)
        if not np.all(
            (~observed_array) | (np.isfinite(values_array) & (values_array > 0.0))
        ):
            raise V1SplitProjectionError("projected observed target cells are invalid")
        if not np.all(
            (~training_array) | (np.isfinite(values_array) & (values_array > 0.0))
        ):
            raise V1SplitProjectionError("projected training target cells are invalid")
        if np.any(interpolated_array & ~training_array) or np.any(
            interpolated_array & observed_array
        ):
            raise V1SplitProjectionError(
                "projected interpolation mask semantics drifted"
            )

        split_columns = [
            "sample_id",
            "source_internal_provisional_split",
            "quotient_leakage_component_id",
            "sample_group_id",
            "v1_projected_sample_group_weight",
            *V1_ASSIGNMENT_COLUMNS,
        ]
        projected_splits = projected_samples[split_columns].copy()
        output_paths = {
            "samples": partial / "samples.parquet",
            "splits": partial / "splits.parquet",
            "values": partial / "values.parquet",
            "observed_mask": partial / "observed_mask.parquet",
            "training_mask": partial / "training_mask.parquet",
            "interpolated_mask": partial / "interpolated_mask.parquet",
        }
        projected_samples.to_parquet(output_paths["samples"], index=False)
        projected_splits.to_parquet(output_paths["splits"], index=False)
        for name, frame in target_frames.items():
            frame.to_parquet(output_paths[name], index=False)

        view_diagnostics = {
            view: {
                "role_counts": observed_view_counts[view],
                "sample_groups_crossing_roles": _group_crossings(
                    projected_splits, view, "sample_group_id"
                ),
                "quotient_components_crossing_roles": _group_crossings(
                    projected_splits, view, "quotient_leakage_component_id"
                ),
            }
            for view in V1_ASSIGNMENT_COLUMNS
        }
        manifest = {
            "schema_version": 1,
            "status": "materialized_test_sealed_v1_split_projection",
            "projection_id": projection["projection_id"],
            "config_sha256": sha256_path(config_path),
            "source_model_view_manifest_sha256": sha256_path(manifest_path),
            "authority_sha256": {
                "v1_split": sha256_path(v1_split_authority),
                "exact_spectrum_lineage": sha256_path(exact_spectrum_lineage),
                "clivar_fingerprint": sha256_path(clivar_fingerprints),
            },
            "counts": {
                **observed_match_counts,
                "source_formal_test_records": int((source_roles == forbidden).sum()),
                "formal_v2_test_rows_materialized": 0,
                "observed_target_cells": int(observed_array.sum()),
                "training_target_cells": int(training_array.sum()),
                "interpolated_training_cells": int(interpolated_array.sum()),
                "sample_group_weight_rows_changed": weights_changed,
            },
            "projection_source_counts": observed_source_counts,
            "view_diagnostics": view_diagnostics,
            "exact_aliases": {"seabass_internal": "operational_pangaea"},
            "unavailable_views": dict(projection["unavailable_views"]),
            "target_policy": {
                "fit_mask": "training_mask",
                "metric_mask": "observed_mask",
                "interpolation_mask": "interpolated_mask",
                "missing_target_cells_are_not_zero": True,
            },
            "declarations": {
                "formal_v2_test_excluded_before_lineage_projection": True,
                "formal_v2_test_target_rows_returned_to_python": False,
                "strict_pangaea_test_synthesized": False,
                "v1_split_views_are_independent": False,
                "sample_group_crossings_are_diagnostic_and_explicit": True,
                "architecture_changed": False,
                "e16_run": False,
                "e23_run": False,
                "publication_claim_allowed": False,
            },
            "artifacts": {
                name: _artifact_record(path) for name, path in output_paths.items()
            },
        }
        projection_manifest = partial / "v1_split_projection_manifest.json"
        projection_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(partial, output_root)
        return output_root / projection_manifest.name
    except Exception:
        if partial.exists() and not any(partial.iterdir()):
            shutil.rmtree(partial)
        raise


__all__ = [
    "V1_ASSIGNMENT_COLUMNS",
    "V1_TRAINING_VIEWS",
    "V1SplitProjectionError",
    "load_json",
    "load_yaml",
    "materialize_v1_split_projection",
    "sha256_path",
    "validate_projection_recipe",
    "verify_hash",
]
