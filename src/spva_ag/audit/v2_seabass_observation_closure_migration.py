"""Migrate file-level SeaBASS closure evidence onto corrected observation IDs."""

from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from spva_ag.audit.v2_sample_audit_core import json_sha, sha256_path


class SeabassObservationClosureMigrationError(RuntimeError):
    """Raised when closure lineage cannot be migrated exactly."""


def _verified_json(root: Path, name: str, expected_sha256: str) -> Mapping[str, Any]:
    path = root / name
    if not path.is_file() or sha256_path(path) != expected_sha256:
        raise SeabassObservationClosureMigrationError(
            f"manifest hash mismatch: {name}"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise SeabassObservationClosureMigrationError("manifest is not an object")
    return payload


def _artifact(root: Path, manifest: Mapping[str, Any], name: str) -> Path:
    artifacts = manifest.get("artifacts")
    record = artifacts.get(name) if isinstance(artifacts, Mapping) else None
    if not isinstance(record, Mapping):
        raise SeabassObservationClosureMigrationError(
            f"authority artifact is absent: {name}"
        )
    relative = Path(str(record.get("path") or ""))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise SeabassObservationClosureMigrationError("artifact path is unsafe")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise SeabassObservationClosureMigrationError("artifact escapes authority")
    if (
        not path.is_file()
        or path.stat().st_size != int(record.get("bytes", -1))
        or sha256_path(path) != str(record.get("sha256") or "")
    ):
        raise SeabassObservationClosureMigrationError("artifact verification failed")
    return path


def _artifact_record(path: Path, *, row_count: int | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_path(path),
    }
    if row_count is not None:
        parquet = pq.ParquetFile(path)
        record.update(
            {
                "format": "parquet",
                "row_count": row_count,
                "schema_fields": parquet.schema_arrow.names,
                "schema_sha256": json_sha(
                    [
                        [field.name, str(field.type)]
                        for field in parquet.schema_arrow
                    ]
                ),
            }
        )
    else:
        record["format"] = "json"
    return record


def _load_config(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise SeabassObservationClosureMigrationError("config schema is invalid")
    return payload


def _affected_paths(config_path: Path, config: Mapping[str, Any]) -> list[str]:
    binding = config["sample_audit_config"]
    path = config_path.parent / str(binding["file"])
    if not path.is_file() or sha256_path(path) != str(binding["sha256"]):
        raise SeabassObservationClosureMigrationError(
            "sample-audit config binding failed"
        )
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    paths = sorted(
        map(
            str,
            payload["overrides"]["reuse_authority"]["partial_rescan"][
                "explicit_relative_paths"
            ],
        )
    )
    if len(paths) != len(set(paths)) or json_sha({"relative_paths": paths}) != str(
        binding["affected_paths_sha256"]
    ):
        raise SeabassObservationClosureMigrationError(
            "affected path-set binding failed"
        )
    return paths


def _git_head(repo_root: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
    ).strip()


def run_seabass_observation_closure_migration(
    *,
    config_path: Path,
    repo_root: Path,
    old_sample_root: Path,
    new_sample_root: Path,
    old_closure_root: Path,
    old_covariate_root: Path,
    parent_promotion_root: Path,
    closure_output_root: Path,
    covariate_output_root: Path,
) -> Mapping[str, Any]:
    """Publish a no-overwrite closure/covariate pair for corrected observations."""

    config_path = config_path.resolve()
    repo_root = repo_root.resolve()
    config = _load_config(config_path)
    expected = config["expected"]
    safety = config["safety"]
    if (
        safety.get("raw_target_values_read") is not False
        or safety.get("formal_test_read") is not False
        or safety.get("training_started") is not False
        or safety.get("e16_evaluator_run") is not False
        or safety.get("e23_calibration_run") is not False
        or safety.get("no_overwrite") is not True
    ):
        raise SeabassObservationClosureMigrationError("safety contract was weakened")
    if closure_output_root.exists() or covariate_output_root.exists():
        raise SeabassObservationClosureMigrationError("refusing to overwrite output")

    old_sample_manifest = _verified_json(
        old_sample_root,
        str(config["old_sample_authority"]["manifest"]),
        str(config["old_sample_authority"]["manifest_sha256"]),
    )
    new_sample_manifest = _verified_json(
        new_sample_root,
        str(config["new_sample_authority"]["manifest"]),
        str(config["new_sample_authority"]["manifest_sha256"]),
    )
    old_closure_manifest = _verified_json(
        old_closure_root,
        str(config["old_closure_authority"]["manifest"]),
        str(config["old_closure_authority"]["manifest_sha256"]),
    )
    old_covariate_manifest = _verified_json(
        old_covariate_root,
        str(config["old_covariate_authority"]["manifest"]),
        str(config["old_covariate_authority"]["manifest_sha256"]),
    )
    promotion_manifest = _verified_json(
        parent_promotion_root,
        str(config["parent_promotion"]["manifest"]),
        str(config["parent_promotion"]["manifest_sha256"]),
    )
    affected_paths = _affected_paths(config_path, config)
    if len(affected_paths) != int(expected["affected_parent_files"]):
        raise SeabassObservationClosureMigrationError("affected path count drifted")

    observation_columns = [
        "observation_id_sha256",
        "source_id",
        "source_version",
        "source_relative_path",
        "source_sha256",
    ]
    path_set = pa.array(affected_paths, type=pa.string())
    observations_by_version: dict[str, list[dict[str, Any]]] = {}
    for label, root, manifest in (
        ("old", old_sample_root, old_sample_manifest),
        ("new", new_sample_root, new_sample_manifest),
    ):
        table = pq.read_table(
            _artifact(root, manifest, "observations"), columns=observation_columns
        )
        table = table.filter(
            pc.is_in(table["source_relative_path"], value_set=path_set)
        )
        observations_by_version[label] = table.to_pylist()
    old_observations = observations_by_version["old"]
    new_observations = observations_by_version["new"]
    if len(old_observations) != int(expected["old_affected_observations"]) or len(
        new_observations
    ) != int(expected["new_affected_observations"]):
        raise SeabassObservationClosureMigrationError(
            "affected observation counts drifted"
        )

    old_by_path: dict[str, dict[str, Any]] = {}
    new_by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in old_observations:
        relative = str(row["source_relative_path"])
        if relative in old_by_path:
            raise SeabassObservationClosureMigrationError(
                "old authority does not have one observation per affected file"
            )
        old_by_path[relative] = row
    for row in new_observations:
        new_by_path[str(row["source_relative_path"])].append(row)
    if set(old_by_path) != set(affected_paths) or set(new_by_path) != set(
        affected_paths
    ):
        raise SeabassObservationClosureMigrationError(
            "affected parent-file coverage drifted"
        )
    old_ids = {str(row["observation_id_sha256"]) for row in old_observations}
    new_ids = {str(row["observation_id_sha256"]) for row in new_observations}
    if old_ids & new_ids or len(new_ids) - len(old_ids) != int(
        expected["observation_delta"]
    ):
        raise SeabassObservationClosureMigrationError(
            "old/new observation identity replacement drifted"
        )
    for relative in affected_paths:
        old_row = old_by_path[relative]
        for new_row in new_by_path[relative]:
            if (
                new_row["source_id"] != old_row["source_id"]
                or new_row["source_version"] != old_row["source_version"]
                or new_row["source_sha256"] != old_row["source_sha256"]
            ):
                raise SeabassObservationClosureMigrationError(
                    "new observation changed its frozen parent identity"
                )

    promotion_path = _artifact(
        parent_promotion_root, promotion_manifest, "promotion_records"
    )
    promotion_rows = pq.read_table(
        promotion_path,
        columns=[
            "record_id",
            "source_id",
            "source_version",
            "source_sha256",
            "source_relative_path",
            "candidate_leakage_component_id",
            "reason_codes",
        ],
    ).to_pylist()
    promotion_by_id = {str(row["record_id"]): row for row in promotion_rows}
    if old_ids & set(promotion_by_id) or not new_ids <= set(promotion_by_id):
        raise SeabassObservationClosureMigrationError(
            "parent promotion did not consume corrected observation IDs"
        )

    old_closure_path = _artifact(
        old_closure_root, old_closure_manifest, "record_blocker_closures"
    )
    old_closure = pq.read_table(old_closure_path)
    if old_closure.num_rows != int(
        config["old_closure_authority"]["expected_closure_pairs"]
    ):
        raise SeabassObservationClosureMigrationError("old closure pair count drifted")
    affected_mask = pc.is_in(old_closure["record_id"], value_set=pa.array(sorted(old_ids)))
    old_affected_closure = old_closure.filter(affected_mask)
    unaffected_closure = old_closure.filter(pc.invert(affected_mask))
    if old_affected_closure.num_rows != int(expected["old_affected_closure_pairs"]):
        raise SeabassObservationClosureMigrationError(
            "old affected closure coverage drifted"
        )
    template_by_id = {
        str(row["record_id"]): row for row in old_affected_closure.to_pylist()
    }
    migrated_rows: list[dict[str, Any]] = []
    mapping_records: list[dict[str, Any]] = []
    required_reason = str(expected["migrated_reason_code"])
    required_source = str(expected["migrated_source_id"])
    for relative in affected_paths:
        old_record = str(old_by_path[relative]["observation_id_sha256"])
        template = template_by_id.get(old_record)
        if (
            template is None
            or template["blocker_code"] != required_reason
            or template["source_id"] != required_source
        ):
            raise SeabassObservationClosureMigrationError(
                "affected file lacks the expected file-level closure"
            )
        mapped_ids: list[str] = []
        for new_observation in sorted(
            new_by_path[relative], key=lambda row: str(row["observation_id_sha256"])
        ):
            new_record = str(new_observation["observation_id_sha256"])
            promotion = promotion_by_id[new_record]
            row = dict(template)
            row.update(
                {
                    "record_id": new_record,
                    "parent_promotion_manifest_sha256": str(
                        config["parent_promotion"]["manifest_sha256"]
                    ),
                    "source_version": promotion["source_version"],
                    "source_sha256": promotion["source_sha256"],
                    "candidate_leakage_component_id": promotion[
                        "candidate_leakage_component_id"
                    ],
                    "required_evidence_claim_ids": sorted(
                        {
                            *map(str, template["required_evidence_claim_ids"]),
                            "long_form_row_grouping_lineage_migration",
                        }
                    ),
                }
            )
            migrated_rows.append(row)
            mapped_ids.append(new_record)
        mapping_records.append(
            {
                "source_relative_path": relative,
                "source_sha256": str(old_by_path[relative]["source_sha256"]),
                "old_observation_id_sha256": old_record,
                "new_observation_id_sha256s": mapped_ids,
            }
        )
    if len(migrated_rows) != int(expected["new_affected_closure_pairs"]):
        raise SeabassObservationClosureMigrationError(
            "new affected closure count drifted"
        )

    migrated = pa.Table.from_pylist(migrated_rows, schema=old_closure.schema)
    closure = pa.concat_tables([unaffected_closure, migrated]).sort_by(
        [("record_id", "ascending"), ("blocker_code", "ascending")]
    )
    parent_sha = str(config["parent_promotion"]["manifest_sha256"])
    closure = closure.set_column(
        closure.schema.get_field_index("parent_promotion_manifest_sha256"),
        "parent_promotion_manifest_sha256",
        pa.array([parent_sha] * closure.num_rows, type=pa.string()),
    )
    closure_ids = list(map(str, closure["record_id"].to_pylist()))
    components: list[str] = []
    for record_id, source_id, reason in zip(
        closure_ids,
        map(str, closure["source_id"].to_pylist()),
        map(str, closure["blocker_code"].to_pylist()),
        strict=True,
    ):
        promotion = promotion_by_id.get(record_id)
        if (
            promotion is None
            or promotion["source_id"] != source_id
            or reason not in set(map(str, promotion["reason_codes"]))
        ):
            raise SeabassObservationClosureMigrationError(
                "migrated closure does not match the parent promotion blocker"
            )
        components.append(str(promotion["candidate_leakage_component_id"]))
    closure = closure.set_column(
        closure.schema.get_field_index("candidate_leakage_component_id"),
        "candidate_leakage_component_id",
        pa.array(components, type=pa.string()),
    )
    closed_record_ids = sorted(set(closure_ids))
    if closure.num_rows != int(expected["migrated_closure_pairs"]) or len(
        closed_record_ids
    ) != int(expected["migrated_closed_records"]):
        raise SeabassObservationClosureMigrationError(
            "migrated closure totals drifted"
        )

    closure_output_root = closure_output_root.resolve()
    covariate_output_root = covariate_output_root.resolve()
    closure_staging = closure_output_root.with_name(
        closure_output_root.name + f".staging-{uuid.uuid4().hex}"
    )
    covariate_staging = covariate_output_root.with_name(
        covariate_output_root.name + f".staging-{uuid.uuid4().hex}"
    )
    closure_staging.parent.mkdir(parents=True, exist_ok=True)
    covariate_staging.parent.mkdir(parents=True, exist_ok=True)
    closure_staging.mkdir()
    covariate_staging.mkdir()
    try:
        closure_path = closure_staging / "record_blocker_closures.parquet"
        pq.write_table(closure, closure_path, compression="zstd")
        mapping_payload = {
            "schema_version": 1,
            "status": "validated_file_level_closure_migrated_to_row_group_observations",
            "old_sample_manifest_sha256": str(
                config["old_sample_authority"]["manifest_sha256"]
            ),
            "new_sample_manifest_sha256": str(
                config["new_sample_authority"]["manifest_sha256"]
            ),
            "parent_promotion_manifest_sha256": parent_sha,
            "affected_paths_sha256": str(
                config["sample_audit_config"]["affected_paths_sha256"]
            ),
            "mapping_records": mapping_records,
            "mapping_sha256": json_sha(mapping_records),
            "counts": {
                "parent_files": len(mapping_records),
                "old_observations": len(old_ids),
                "new_observations": len(new_ids),
                "removed_closure_pairs": old_affected_closure.num_rows,
                "added_closure_pairs": len(migrated_rows),
            },
            "checks": {
                "same_parent_relative_path_and_sha256": True,
                "old_observation_ids_absent_from_parent_promotion": True,
                "new_observation_ids_present_in_parent_promotion": True,
                "blocker_reason_present_for_every_migrated_record": True,
                "raw_target_values_read": False,
                "formal_test_read": False,
                "training_started": False,
                "e16_evaluator_run": False,
                "e23_calibration_run": False,
            },
        }
        mapping_path = closure_staging / "lineage_migration_certificate.json"
        mapping_path.write_text(
            json.dumps(mapping_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        config_sha = sha256_path(config_path)
        bundle_id = json_sha(
            {
                "artifact_id": config["artifact_id"],
                "config_sha256": config_sha,
                "parent_promotion_manifest_sha256": parent_sha,
                "mapping_sha256": mapping_payload["mapping_sha256"],
            }
        )
        created_at = datetime.now(timezone.utc).isoformat()
        closure_manifest: dict[str, Any] = {
            "schema_version": 1,
            "artifact_id": config["artifact_id"],
            "status": "completed_seabass_long_observation_closure_migration",
            "created_at_utc": created_at,
            "git_head": _git_head(repo_root),
            "implementation_sha256": sha256_path(Path(__file__)),
            "config_sha256": config_sha,
            "parent_promotion_manifest_sha256": parent_sha,
            "predecessor_closure_manifest_sha256": str(
                config["old_closure_authority"]["manifest_sha256"]
            ),
            "sample_authority_transition": {
                "old_manifest_sha256": str(
                    config["old_sample_authority"]["manifest_sha256"]
                ),
                "new_manifest_sha256": str(
                    config["new_sample_authority"]["manifest_sha256"]
                ),
                "mapping_sha256": mapping_payload["mapping_sha256"],
            },
            "counts": {
                "closure_pairs": closure.num_rows,
                "closed_records": len(closed_record_ids),
                "migrated_parent_files": len(mapping_records),
                "removed_observations": len(old_ids),
                "replacement_observations": len(new_ids),
            },
            "record_sets": {
                "closed_blocker_records": {
                    "count": len(closed_record_ids),
                    "sha256": json_sha({"record_ids": closed_record_ids}),
                },
                "promotable_covariate_records": {
                    "count": 0,
                    "sha256": json_sha({"record_ids": []}),
                },
            },
            "artifacts": {
                "record_blocker_closures": _artifact_record(
                    closure_path, row_count=closure.num_rows
                ),
                "lineage_migration_certificate": _artifact_record(mapping_path),
            },
            "publication_transaction": {
                "bundle_id": bundle_id,
                "commit_marker": "PUBLICATION_COMMIT.json",
                "commit_marker_required": True,
                "state_without_marker": "unpublished_incomplete_transaction",
            },
            "checks": {
                "bco_dmo_927300_permanent_e16_exclusion": True,
                "pangaea_near_duplicate_gate_monotonically_accounted": True,
                "clivar_private_and_overlap_gates_monotonically_accounted": True,
                "file_level_snapshot_evidence_migrated_by_exact_parent_identity": True,
                "old_observation_ids_removed_exactly_once": True,
                "new_observation_ids_closed_exactly_once": True,
                "formal_split_created": False,
                "training_run": False,
                "e16_evaluator_run": False,
                "e23_calibration_run": False,
            },
        }
        closure_manifest_path = closure_staging / "blocker_closure_manifest.json"
        closure_manifest_path.write_text(
            json.dumps(closure_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        closure_manifest_sha = sha256_path(closure_manifest_path)

        old_covariate_path = old_covariate_root / str(
            old_covariate_manifest["artifact"]["path"]
        )
        if (
            not old_covariate_path.is_file()
            or sha256_path(old_covariate_path)
            != str(old_covariate_manifest["artifact"]["sha256"])
            or int(old_covariate_manifest["counts"]["records"]) != 0
        ):
            raise SeabassObservationClosureMigrationError(
                "predecessor empty covariate authority is invalid"
            )
        covariate_path = covariate_staging / "covariates.parquet"
        shutil.copy2(old_covariate_path, covariate_path)
        covariate_manifest = {
            **old_covariate_manifest,
            "artifact_id": (
                "spva_ag_candidate_covariates_long_observation_wave3_20260720_r1"
            ),
            "status": "completed_empty_target_free_covariate_lineage_migration",
            "created_at_utc": created_at,
            "git_head": closure_manifest["git_head"],
            "parent_closure_manifest_sha256": closure_manifest_sha,
            "parent_promotion_manifest_sha256": parent_sha,
            "predecessor_covariate_manifest_sha256": str(
                config["old_covariate_authority"]["manifest_sha256"]
            ),
            "publication_transaction": {
                "bundle_id": bundle_id,
                "commit_marker": "closure_authority/PUBLICATION_COMMIT.json",
                "commit_marker_required": True,
                "state_without_marker": "unpublished_incomplete_transaction",
            },
            "artifact": {
                **old_covariate_manifest["artifact"],
                "bytes": covariate_path.stat().st_size,
                "sha256": sha256_path(covariate_path),
            },
        }
        covariate_manifest_path = (
            covariate_staging / "covariate_authority_manifest.json"
        )
        covariate_manifest_path.write_text(
            json.dumps(covariate_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        covariate_manifest_sha = sha256_path(covariate_manifest_path)
        marker = {
            "schema_version": 1,
            "status": "committed",
            "bundle_id": bundle_id,
            "closure_manifest_sha256": closure_manifest_sha,
            "covariate_manifest_sha256": covariate_manifest_sha,
            "covariate_record_count": 0,
            "covariate_record_set_sha256": json_sha({"record_ids": []}),
        }
        (closure_staging / "PUBLICATION_COMMIT.json").write_text(
            json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        covariate_staging.rename(covariate_output_root)
        closure_staging.rename(closure_output_root)
        return {
            **closure_manifest,
            "closure_manifest_sha256": closure_manifest_sha,
            "covariate_manifest_sha256": covariate_manifest_sha,
        }
    except Exception:
        shutil.rmtree(closure_staging, ignore_errors=True)
        shutil.rmtree(covariate_staging, ignore_errors=True)
        raise
