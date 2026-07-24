"""Hash-bound overlap post-processing for v2 sample-lineage authorities.

The engine consumes already-audited lineage and registered file metadata.  It
never reopens raw targets, so overlap rules can evolve without rescanning an
unchanged target parent.
"""

from __future__ import annotations

import csv
import json
import platform
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import yaml

from spva_ag.audit import v2_sample_audit_core as core


class SampleOverlapAuditError(RuntimeError):
    """Raised when a parent authority or overlap publication is unsafe."""


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise SampleOverlapAuditError("invalid overlap configuration")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            )
            stream.write("\n")


def _write_csv(
    path: Path, rows: Iterable[Mapping[str, Any]], fields: Sequence[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _git_head(repo_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _normalize_route(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _route_from_seabass_path(path: str, anchor: str) -> str:
    parts = PurePosixPath(path).parts
    folded = [part.casefold() for part in parts]
    try:
        index = folded.index(anchor.casefold())
    except ValueError:
        return ""
    return parts[index + 1] if index + 1 < len(parts) else ""


def build_suffix_family_candidates(
    *,
    observations: Sequence[Mapping[str, Any]],
    family_files: Sequence[Mapping[str, Any]],
    route_directory_anchor: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Match complete SeaBASS basenames to underscore-delimited suffixes."""

    suffix_index: dict[str, list[Mapping[str, Any]]] = {}
    for observation in observations:
        filename = str(observation.get("filename_raw", "")).casefold()
        parts = filename.split("_")
        for index in range(1, len(parts)):
            suffix = "_".join(parts[index:])
            suffix_index.setdefault(suffix, []).append(observation)
    candidates: list[dict[str, Any]] = []
    matched_files: set[str] = set()
    route_counts: Counter[str] = Counter()
    for file_row in family_files:
        path = str(file_row["relative_path"])
        basename = PurePosixPath(path).name.casefold()
        route = _route_from_seabass_path(path, route_directory_anchor)
        for observation in suffix_index.get(basename, []):
            matched_files.add(path)
            cruise = str(observation.get("cruise_or_line_raw", ""))
            filename = str(observation.get("filename_raw", ""))
            filename_designator = filename.split("_", maxsplit=1)[0]
            route_normalized = _normalize_route(route)
            supported = bool(route_normalized) and (
                _normalize_route(cruise).startswith(route_normalized)
                or route_normalized in _normalize_route(filename_designator)
            )
            route_status = (
                "supported_by_workbook_cruise_or_filename_designator"
                if supported
                else "unresolved_suffix_match_only"
            )
            route_counts[route_status] += 1
            candidates.append(
                {
                    "candidate_id_sha256": core.json_sha(
                        [
                            "seabass_filename_suffix",
                            observation["excel_row"],
                            path,
                        ]
                    ),
                    "left_source_id": "clivar_doc_20220722",
                    "left_sheet": "Sheet1",
                    "left_excel_row": observation["excel_row"],
                    "left_filename_raw": filename,
                    "left_cruise_or_line_raw": cruise,
                    "right_source_id": "seabass_local_archive",
                    "right_relative_path": path,
                    "right_basename": PurePosixPath(path).name,
                    "right_route_directory": route,
                    "match_basis": (
                        "exact_casefolded_SeaBASS_basename_as_complete_"
                        "workbook_filename_suffix"
                    ),
                    "route_support_status": route_status,
                    "automatic_duplicate_exclusion": False,
                    "candidate_review_only": True,
                    "formal_split_authority": False,
                }
            )
    candidates.sort(
        key=lambda row: (
            int(row["left_excel_row"]),
            str(row["right_relative_path"]),
        )
    )
    matched_observations = {int(row["left_excel_row"]) for row in candidates}
    counts = {
        "observation_rows": len(observations),
        "matched_observations": len(matched_observations),
        "unmatched_observations": len(observations) - len(matched_observations),
        "family_files": len(family_files),
        "matched_family_files": len(matched_files),
        "unmatched_family_files": len(family_files) - len(matched_files),
        "candidate_pairs": len(candidates),
        "route_supported_candidate_pairs": route_counts[
            "supported_by_workbook_cruise_or_filename_designator"
        ],
        "route_unresolved_candidate_pairs": route_counts[
            "unresolved_suffix_match_only"
        ],
    }
    return candidates, counts


def _verified_cached_parent(
    *,
    path: Path,
    expected_sha256: str,
    cache_root: Path,
    repo_root: Path,
    local_root: Path,
) -> Path:
    try:
        return core.materialize_verified_input(
            source_path=path,
            expected_sha256=expected_sha256,
            cache_root=cache_root,
            repo_root=repo_root,
            local_root=local_root,
            error_type=SampleOverlapAuditError,
        )
    except core.SampleAuditCoreError as exc:
        raise SampleOverlapAuditError(str(exc)) from exc


def run_suffix_family_overlap_audit(
    *,
    config_path: Path,
    clivar_audit_dir: Path,
    source_registry_dir: Path,
    output_dir: Path,
    repo_root: Path,
    local_root: Path,
    implementation_path: Path,
) -> dict[str, Any]:
    config = _load_yaml(config_path)
    if (
        config.get("source_id") != "clivar_doc_20220722"
        or config.get("source_version")
        != "private_workbook_2022-07-22_sha256_b340dad0"
    ):
        raise SampleOverlapAuditError("overlap source scope changed")
    rule = config["seabass_family_rule"]
    if (
        rule.get("source_id") != "seabass_local_archive"
        or rule.get("relative_path_prefix")
        != "seabass/files/UCSB/CRSEO/clivar/"
        or rule.get("basename_casefold") is not True
        or rule.get("workbook_prefix_separator") != "_"
        or rule.get("route_support_is_required_for_candidate") is not False
        or rule.get("automatic_duplicate_exclusion") is not False
    ):
        raise SampleOverlapAuditError("SeaBASS suffix-family rule changed")
    component_contract = config["candidate_component_contract"]
    required_members = sorted(component_contract["required_members"])
    if (
        required_members
        != sorted(
            [
                "bco_dmo_3291",
                "bco_dmo_927300",
                "clivar_doc_20220722",
                "nomad_seabass_v2a",
                "seabass_local_archive",
            ]
        )
        or component_contract.get("formal_split_authority") is not False
        or component_contract.get("cross_formal_partition_allowed") is not False
    ):
        raise SampleOverlapAuditError("candidate component contract changed")
    try:
        core.validate_repo_external_subroot(
            repo_root=repo_root,
            local_root=local_root,
            path=output_dir,
            allowed_relative_root=Path("v2/audits"),
        )
        clivar_audit_dir = core.validate_repo_external_subroot(
            repo_root=repo_root,
            local_root=local_root,
            path=clivar_audit_dir,
            allowed_relative_root=Path("v2/audits"),
        )
        source_registry_dir = core.validate_repo_external_subroot(
            repo_root=repo_root,
            local_root=local_root,
            path=source_registry_dir,
            allowed_relative_root=Path("v2/audits"),
        )
    except core.SampleAuditCoreError as exc:
        raise SampleOverlapAuditError(str(exc)) from exc
    if not clivar_audit_dir.is_dir() or not source_registry_dir.is_dir():
        raise SampleOverlapAuditError("overlap parent authority is not a directory")
    if output_dir.exists():
        raise SampleOverlapAuditError("refusing to overwrite overlap output")

    parent = config["clivar_sample_authority"]
    registry = config["source_registry_authority"]
    verified_root = local_root / "v2" / "cache" / "overlap_parent_inputs"
    parent_manifest_path = _verified_cached_parent(
        path=clivar_audit_dir / "clivar_private_sample_lineage_audit_manifest.json",
        expected_sha256=str(parent["manifest_sha256"]),
        cache_root=verified_root,
        repo_root=repo_root,
        local_root=local_root,
    )
    parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    observation_artifact = parent_manifest.get("artifacts", {}).get(
        "observation_lineage", {}
    )
    component_artifact = parent_manifest.get("artifacts", {}).get(
        "candidate_leakage_components", {}
    )
    if (
        parent_manifest.get("artifact_id") != parent["audit_id"]
        or observation_artifact.get("sha256")
        != parent["observation_lineage_sha256"]
        or observation_artifact.get("row_count") != parent["observation_rows"]
        or component_artifact.get("sha256") != parent["candidate_component_sha256"]
        or parent_manifest.get("declarations", {}).get("approved_for_modeling")
        is not False
    ):
        raise SampleOverlapAuditError("CLIVAR sample parent authority drifted")
    observation_path = _verified_cached_parent(
        path=clivar_audit_dir / str(observation_artifact["path"]),
        expected_sha256=str(observation_artifact["sha256"]),
        cache_root=verified_root,
        repo_root=repo_root,
        local_root=local_root,
    )
    component_path = _verified_cached_parent(
        path=clivar_audit_dir / str(component_artifact["path"]),
        expected_sha256=str(component_artifact["sha256"]),
        cache_root=verified_root,
        repo_root=repo_root,
        local_root=local_root,
    )
    registry_manifest_path = _verified_cached_parent(
        path=source_registry_dir / "source_registry_manifest.json",
        expected_sha256=str(registry["manifest_sha256"]),
        cache_root=verified_root,
        repo_root=repo_root,
        local_root=local_root,
    )
    registry_manifest = json.loads(
        registry_manifest_path.read_text(encoding="utf-8")
    )
    if (
        registry_manifest.get("audit_id") != registry["audit_id"]
        or registry_manifest.get("artifacts", {})
        .get("source_file_map", {})
        .get("sha256")
        != registry["source_file_map_sha256"]
    ):
        raise SampleOverlapAuditError("source registry overlap authority drifted")
    source_map_path = _verified_cached_parent(
        path=source_registry_dir / "source_file_map.csv",
        expected_sha256=str(registry["source_file_map_sha256"]),
        cache_root=verified_root,
        repo_root=repo_root,
        local_root=local_root,
    )

    implementation = implementation_path.resolve(strict=True)
    core_path = Path(str(core.__file__)).resolve(strict=True)
    cache_payload = {
        "raw_file_sha256": parent["observation_lineage_sha256"],
        "raw_file_bytes": int(observation_artifact["bytes"]),
        "source_id": config["source_id"],
        "source_version": config["source_version"],
        "audit_config_sha256": core.sha256_path(config_path),
        "adapter_implementation_sha256": core.sha256_path(implementation),
        "core_implementation_sha256": core.sha256_path(core_path),
        "artifact_schema_version": config["manifest_contract"]["schema_version"],
        "dependency_versions": {
            "python": platform.python_version(),
            "pyyaml": str(yaml.__version__),
        },
    }
    cache_root = local_root / "v2" / "cache" / "v2_sample_overlap"
    try:
        cached = core.materialize_content_cache(
            cache_root=cache_root,
            cache_key_payload=cache_payload,
            output_dir=output_dir,
            manifest_name="clivar_overlap_resolution_manifest.json",
            repo_root=repo_root,
            local_root=local_root,
        )
    except core.SampleAuditCoreError as exc:
        raise SampleOverlapAuditError(str(exc)) from exc
    if cached is not None:
        return cached

    observations = [
        json.loads(line)
        for line in observation_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(observations) != int(parent["observation_rows"]):
        raise SampleOverlapAuditError("observation lineage row count drifted")
    with source_map_path.open(encoding="utf-8", newline="") as stream:
        source_rows = [dict(row) for row in csv.DictReader(stream)]
    family_files = [
        row
        for row in source_rows
        if row["source_id"] == rule["source_id"]
        and row["relative_path"].casefold().startswith(
            str(rule["relative_path_prefix"]).casefold()
        )
    ]
    candidates, counts = build_suffix_family_candidates(
        observations=observations,
        family_files=family_files,
        route_directory_anchor=str(rule["route_directory_anchor"]),
    )
    counts = {
        "source_registry_files": len(source_rows),
        "non_family_registry_files": len(source_rows) - len(family_files),
        **counts,
    }
    with component_path.open(encoding="utf-8", newline="") as stream:
        component_rows = [dict(row) for row in csv.DictReader(stream)]
    if len(component_rows) != 1:
        raise SampleOverlapAuditError("candidate component cardinality changed")
    component = component_rows[0]
    members = sorted(json.loads(component["members"]))
    if (
        members != required_members
        or component.get("formal_split_authority") != "False"
        or component.get("cross_formal_partition_allowed") != "False"
    ):
        raise SampleOverlapAuditError("candidate component members drifted")
    component_manifest = {
        "component_id_sha256": component["component_id_sha256"],
        "source_count": int(component["source_count"]),
        "members": members,
        "status": component["status"],
        "evidence_basis": component["evidence_basis"],
        "formal_split_authority": False,
        "cross_formal_partition_allowed": False,
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    try:
        paths = {
            "candidates": staging / "clivar_seabass_suffix_candidates.jsonl",
            "summary": staging / "clivar_overlap_resolution_summary.csv",
            "component": staging / "clivar_overlap_candidate_component.csv",
            "findings": staging / "findings.csv",
            "manifest": staging / "clivar_overlap_resolution_manifest.json",
        }
        summary_rows = [
            {"metric": key, "value": value, "status": "machine_generated"}
            for key, value in counts.items()
        ]
        _write_jsonl(paths["candidates"], candidates)
        _write_csv(paths["summary"], summary_rows, ["metric", "value", "status"])
        _write_csv(paths["component"], [component], list(component))
        _write_csv(paths["findings"], [], ["severity", "kind", "detail"])
        candidate_fields = (
            list(candidates[0])
            if candidates
            else [
                "candidate_id_sha256",
                "left_source_id",
                "left_sheet",
                "left_excel_row",
                "left_filename_raw",
                "left_cruise_or_line_raw",
                "right_source_id",
                "right_relative_path",
                "right_basename",
                "right_route_directory",
                "match_basis",
                "route_support_status",
                "automatic_duplicate_exclusion",
                "candidate_review_only",
                "formal_split_authority",
            ]
        )
        contract = config["manifest_contract"]
        artifacts = {
            "candidates": core.build_artifact_record(
                path=paths["candidates"],
                row_count=len(candidates),
                grain="cross_source_overlap_candidate_pair",
                schema_fields=candidate_fields,
                storage_class=contract["storage_class"],
                retention_rule=contract["retention_rule"],
            ),
            "summary": core.build_artifact_record(
                path=paths["summary"],
                row_count=len(summary_rows),
                grain="overlap_metric",
                schema_fields=["metric", "value", "status"],
                storage_class=contract["storage_class"],
                retention_rule=contract["retention_rule"],
            ),
            "component": core.build_artifact_record(
                path=paths["component"],
                row_count=1,
                grain="candidate_leakage_component",
                schema_fields=list(component),
                storage_class=contract["storage_class"],
                retention_rule=contract["retention_rule"],
            ),
            "findings": core.build_artifact_record(
                path=paths["findings"],
                row_count=0,
                grain="audit_finding",
                schema_fields=["severity", "kind", "detail"],
                storage_class=contract["storage_class"],
                retention_rule=contract["retention_rule"],
            ),
        }
        manifest = {
            "schema_version": 1,
            "artifact_id": config["audit_id"],
            "artifact_version": contract["artifact_version"],
            "status": "completed_suffix_candidates_quarantined",
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "replay_command": contract["replay_command"],
            "config_sha256": core.sha256_path(config_path),
            "code": {
                "git_head": _git_head(repo_root),
                "implementation_sha256": core.sha256_path(implementation),
                "core_implementation_sha256": core.sha256_path(core_path),
            },
            "content_addressed_cache": {
                "cache_key": core.cache_key(cache_payload),
                "cache_key_payload": cache_payload,
                "raw_target_values_cached": False,
            },
            "ordered_parent_artifacts": [
                {
                    "role": "clivar_sample_manifest",
                    "sha256": parent["manifest_sha256"],
                },
                {
                    "role": "clivar_observation_lineage",
                    "sha256": parent["observation_lineage_sha256"],
                },
                {
                    "role": "clivar_candidate_component",
                    "sha256": parent["candidate_component_sha256"],
                },
                {
                    "role": "source_registry_manifest",
                    "sha256": registry["manifest_sha256"],
                },
                {
                    "role": "source_registry_file_map",
                    "sha256": registry["source_file_map_sha256"],
                },
            ],
            "counts": counts,
            "artifacts": artifacts,
            "checks": {
                "all_parent_artifact_hashes": "passed",
                "observation_and_family_file_reconciliation": "passed",
                "suffix_candidate_rule": "passed",
                "candidate_component_members": "passed",
            },
            "declarations": {
                "raw_workbook_opened": False,
                "target_values_read": False,
                "raw_target_values_persisted": False,
                "lineage_metadata_only_postprocessing": True,
                "automatic_duplicate_exclusion": False,
                "formal_split_authority_created": False,
                "training_started": False,
                "approved_for_modeling": False,
                "files_moved_or_deleted": False,
            },
            "candidate_component": component_manifest,
            "storage_and_retention": {
                "storage_class": contract["storage_class"],
                "portable_root": "${SPVA_AG_LOCAL_ROOT}/v2/audits",
                "retention_rule": contract["retention_rule"],
            },
        }
        _write_json(paths["manifest"], manifest)
        try:
            core.publish_content_cache(
                source_dir=staging,
                cache_root=cache_root,
                cache_key_payload=cache_payload,
                repo_root=repo_root,
                local_root=local_root,
                audit_manifest_name=paths["manifest"].name,
            )
            shutil.rmtree(staging)
            cached_manifest = core.materialize_content_cache(
                cache_root=cache_root,
                cache_key_payload=cache_payload,
                output_dir=output_dir,
                manifest_name=paths["manifest"].name,
                repo_root=repo_root,
                local_root=local_root,
            )
            if cached_manifest is None:
                raise SampleOverlapAuditError("published overlap cache disappeared")
        except core.SampleAuditCoreError as exc:
            raise SampleOverlapAuditError(str(exc)) from exc
        return cached_manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


__all__ = [
    "SampleOverlapAuditError",
    "build_suffix_family_candidates",
    "run_suffix_family_overlap_audit",
]
