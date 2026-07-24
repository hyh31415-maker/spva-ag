"""Reconcile reviewed PANGAEA metadata with frozen local source accounting."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import stat
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


class PANGAEAMetadataAuditError(RuntimeError):
    """Raised when the PANGAEA metadata overlay is incomplete or inconsistent."""


DOI_PATTERN = re.compile(r"^10\.1594/PANGAEA\.([0-9]+)$")
SOURCE_PATTERN = re.compile(r"^pangaea_([0-9]+)$")
KEY_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_:-]*$")
TARGET_MANIFEST_BASENAME = "target_structure_audit_manifest.json"
TARGET_SUMMARY_BASENAME = "target_source_structure_summary.csv"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise PANGAEAMetadataAuditError(f"invalid YAML authority: {path.name}")
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PANGAEAMetadataAuditError(f"invalid JSON authority: {path.name}")
    return payload


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def _is_reparse_or_symlink(path: Path, path_stat: os.stat_result) -> bool:
    file_attributes = int(getattr(path_stat, "st_file_attributes", 0))
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return path.is_symlink() or bool(file_attributes & reparse_flag)


def _read_verified_authority_file(
    *,
    root: Path,
    basename: str,
    expected_basename: str,
    expected_sha256: str,
    maximum_bytes: int,
) -> bytes:
    if basename != expected_basename:
        raise PANGAEAMetadataAuditError("non-canonical target authority basename")
    root_stat = os.lstat(root)
    if not stat.S_ISDIR(root_stat.st_mode) or _is_reparse_or_symlink(root, root_stat):
        raise PANGAEAMetadataAuditError(
            "target-structure authority root is not a regular directory"
        )
    path = root / basename
    path_stat_before = os.lstat(path)
    if (
        not stat.S_ISREG(path_stat_before.st_mode)
        or _is_reparse_or_symlink(path, path_stat_before)
        or path_stat_before.st_size > maximum_bytes
    ):
        raise PANGAEAMetadataAuditError(
            "target-structure authority file is not a bounded regular file"
        )
    resolved_root = root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise PANGAEAMetadataAuditError(
            "target-structure authority path escaped its root"
        ) from exc
    identity_before = _identity(path_stat_before)
    with path.open("rb") as stream:
        descriptor_before = os.fstat(stream.fileno())
        path_stat_at_open = os.lstat(path)
        if (
            _identity(descriptor_before) != identity_before
            or _identity(path_stat_at_open) != identity_before
            or _is_reparse_or_symlink(path, path_stat_at_open)
        ):
            raise PANGAEAMetadataAuditError(
                "target-structure authority identity changed before read"
            )
        digest = hashlib.sha256()
        payload = bytearray()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            payload.extend(chunk)
            if len(payload) > maximum_bytes:
                raise PANGAEAMetadataAuditError(
                    "target-structure authority file exceeded its byte limit"
                )
        descriptor_after = os.fstat(stream.fileno())
    path_stat_after = os.lstat(path)
    if (
        _identity(descriptor_after) != _identity(descriptor_before)
        or _identity(path_stat_after) != identity_before
        or _is_reparse_or_symlink(path, path_stat_after)
    ):
        raise PANGAEAMetadataAuditError(
            "target-structure authority identity changed during read"
        )
    if digest.hexdigest() != expected_sha256:
        raise PANGAEAMetadataAuditError(
            f"target {expected_basename} hash mismatch"
        )
    return bytes(payload)


def _json_from_bytes(payload: bytes, *, label: str) -> dict[str, Any]:
    parsed = json.loads(payload.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise PANGAEAMetadataAuditError(f"invalid {label} authority")
    return parsed


def _csv_from_bytes(payload: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _spreadsheet_safe(value: Any) -> Any:
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _validate_safety(config: Mapping[str, Any]) -> None:
    required = {
        "target_values_may_be_read": False,
        "target_data_rows_may_be_parsed": False,
        "approved_for_modeling": False,
        "files_may_be_moved_or_deleted": False,
        "formal_split_authority_created": False,
    }
    for key, expected in required.items():
        if config.get(key) is not expected:
            raise PANGAEAMetadataAuditError(f"unsafe PANGAEA metadata switch: {key}")
    if config.get("source_version_status") != "provider_version_not_declared":
        raise PANGAEAMetadataAuditError("PANGAEA source version was invented")
    if config.get("record_state_required") != "findable":
        raise PANGAEAMetadataAuditError("unsafe DataCite state requirement")
    if config.get("landing_publication_state_required") != "published":
        raise PANGAEAMetadataAuditError("unsafe landing-state requirement")


def _load_target_summary(
    *, config: Mapping[str, Any], target_structure_dir: Path
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    authority = config["target_structure_authority"]
    manifest_payload = _read_verified_authority_file(
        root=target_structure_dir,
        basename=str(authority["manifest_file"]),
        expected_basename=TARGET_MANIFEST_BASENAME,
        expected_sha256=str(authority["manifest_sha256"]),
        maximum_bytes=1024 * 1024,
    )
    summary_payload = _read_verified_authority_file(
        root=target_structure_dir,
        basename=str(authority["source_summary_file"]),
        expected_basename=TARGET_SUMMARY_BASENAME,
        expected_sha256=str(authority["source_summary_sha256"]),
        maximum_bytes=16 * 1024 * 1024,
    )
    manifest = _json_from_bytes(manifest_payload, label="target manifest")
    if (
        manifest.get("audit_id") != authority["audit_id"]
        or manifest.get("status") != authority["status"]
        or manifest.get("artifacts", {}).get("source_summary", {}).get("sha256")
        != authority["source_summary_sha256"]
    ):
        raise PANGAEAMetadataAuditError("target-structure authority semantics mismatch")
    rows = [
        row
        for row in _csv_from_bytes(summary_payload)
        if SOURCE_PATTERN.fullmatch(str(row.get("source_id", "")))
    ]
    return rows, manifest


def _as_accession(value: Any, *, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise PANGAEAMetadataAuditError(f"invalid accession in {label}")
    return value


def _iso_date(value: Any) -> str:
    text = str(value)
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise PANGAEAMetadataAuditError(
            f"invalid PANGAEA publication date: {text}"
        ) from exc
    return parsed.isoformat()


def _validate_records(
    config: Mapping[str, Any], local_rows: Sequence[Mapping[str, str]]
) -> list[dict[str, Any]]:
    records = config.get("records")
    if not isinstance(records, list):
        raise PANGAEAMetadataAuditError("PANGAEA records are missing")
    expected = config["expected_counts"]
    if len(records) != int(expected["sources"]):
        raise PANGAEAMetadataAuditError("PANGAEA record count mismatch")
    local_by_id = {str(row["source_id"]): row for row in local_rows}
    if len(local_by_id) != len(local_rows):
        raise PANGAEAMetadataAuditError("duplicate PANGAEA source-summary row")
    normalized: list[dict[str, Any]] = []
    accessions: set[int] = set()
    keys: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise PANGAEAMetadataAuditError("non-object PANGAEA record")
        accession = _as_accession(record.get("accession"), label="records")
        if accession in accessions:
            raise PANGAEAMetadataAuditError("duplicate PANGAEA accession")
        accessions.add(accession)
        source_id = f"pangaea_{accession}"
        doi = f"10.1594/PANGAEA.{accession}"
        if DOI_PATTERN.fullmatch(doi) is None or source_id not in local_by_id:
            raise PANGAEAMetadataAuditError("PANGAEA DOI/source identity mismatch")
        key = str(record.get("proposed_bib_key", ""))
        if KEY_PATTERN.fullmatch(key) is None or key in keys:
            raise PANGAEAMetadataAuditError("invalid or duplicate proposed BibTeX key")
        keys.add(key)
        title = str(record.get("official_title", "")).strip()
        if not title or any(ord(character) < 32 for character in title):
            raise PANGAEAMetadataAuditError("invalid official PANGAEA title")
        license_id = str(record.get("license", ""))
        if license_id not in {"CC-BY-3.0", "CC-BY-4.0"}:
            raise PANGAEAMetadataAuditError("unexpected PANGAEA license")
        local = local_by_id[source_id]
        parent_bytes = int(record.get("parent_bytes", -1))
        if (
            int(local["parent_files"]) != 1
            or int(local["parent_bytes"]) != parent_bytes
            or local["provider"] != config["provider"]
        ):
            raise PANGAEAMetadataAuditError(
                f"local PANGAEA accounting mismatch for {source_id}"
            )
        normalized.append(
            {
                "source_id": source_id,
                "accession": accession,
                "official_title": title,
                "persistent_identifier": f"doi:{doi}",
                "landing_page": str(config["official_endpoints"]["landing_template"]).format(
                    accession=accession
                ),
                "publication_date": _iso_date(record.get("published_on")),
                "source_version": "provider_version_not_declared",
                "record_state": config["record_state_required"],
                "landing_publication_state": config[
                    "landing_publication_state_required"
                ],
                "license_or_terms": license_id,
                "citation_status": (
                    "verified_official_metadata_bibliography_entry_pending"
                ),
                "citation_key": "",
                "proposed_bib_key": key,
                "parent_files": 1,
                "parent_bytes": parent_bytes,
                "approved_for_modeling": False,
                "formal_split_authority": False,
            }
        )
    if set(local_by_id) != {row["source_id"] for row in normalized}:
        raise PANGAEAMetadataAuditError("PANGAEA source set does not reconcile")
    actual = {
        "sources": len(normalized),
        "parent_files": sum(int(row["parent_files"]) for row in normalized),
        "parent_bytes": sum(int(row["parent_bytes"]) for row in normalized),
        "cc_by_3_0_sources": sum(
            row["license_or_terms"] == "CC-BY-3.0" for row in normalized
        ),
        "cc_by_4_0_sources": sum(
            row["license_or_terms"] == "CC-BY-4.0" for row in normalized
        ),
        "provider_version_declared_sources": sum(
            row["source_version"] != "provider_version_not_declared"
            for row in normalized
        ),
        "retracted_or_superseded_sources": 0,
        "bibliography_entries_added_in_this_step": 0,
    }
    if any(actual[key] != int(value) for key, value in expected.items()):
        raise PANGAEAMetadataAuditError("PANGAEA aggregate contract mismatch")
    normalized.sort(key=lambda row: int(row["accession"]))
    return normalized


def _validate_relations_and_groups(
    config: Mapping[str, Any], source_rows: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    accessions = {int(row["accession"]) for row in source_rows}
    parent_rows: list[dict[str, Any]] = []
    parent_pairs: set[tuple[int, int]] = set()
    for relation in config.get("official_parent_relations", []):
        child = _as_accession(relation.get("child"), label="parent relation")
        parent = _as_accession(relation.get("parent"), label="parent relation")
        pair = (child, parent)
        if child not in accessions or pair in parent_pairs:
            raise PANGAEAMetadataAuditError("invalid official parent relation")
        parent_pairs.add(pair)
        parent_rows.append(
            {
                "source_id": f"pangaea_{child}",
                "relation": "official_parent_dataset",
                "related_identifier": f"doi:10.1594/PANGAEA.{parent}",
                "related_source_id": "",
                "split_separation_allowed": False,
            }
        )
    local_rows: list[dict[str, Any]] = []
    local_pairs: set[tuple[int, str, int]] = set()
    allowed_relations = {"IsDerivedFrom", "References"}
    for relation in config.get("local_doi_relations", []):
        source = _as_accession(relation.get("source"), label="local relation")
        related = _as_accession(relation.get("related"), label="local relation")
        relation_type = str(relation.get("relation", ""))
        triple = (source, relation_type, related)
        if (
            source not in accessions
            or related not in accessions
            or source == related
            or relation_type not in allowed_relations
            or triple in local_pairs
        ):
            raise PANGAEAMetadataAuditError("invalid local DOI relation")
        local_pairs.add(triple)
        local_rows.append(
            {
                "source_id": f"pangaea_{source}",
                "relation": relation_type,
                "related_identifier": f"doi:10.1594/PANGAEA.{related}",
                "related_source_id": f"pangaea_{related}",
                "split_separation_allowed": False,
            }
        )
    groups: list[dict[str, Any]] = []
    group_ids: set[str] = set()
    group_pairs: set[frozenset[int]] = set()
    adjacency: dict[int, set[int]] = {accession: set() for accession in accessions}
    for group in config.get("mandatory_grouping_strata", []):
        group_id = str(group.get("group_id", ""))
        members = [
            _as_accession(value, label=f"group {group_id}")
            for value in group.get("members", [])
        ]
        if (
            not group_id
            or group_id in group_ids
            or len(members) < 2
            or len(members) != len(set(members))
            or not set(members).issubset(accessions)
            or not str(group.get("basis", "")).strip()
        ):
            raise PANGAEAMetadataAuditError("invalid mandatory grouping stratum")
        group_ids.add(group_id)
        for left in members:
            for right in members:
                if left != right:
                    adjacency[left].add(right)
                    group_pairs.add(frozenset((left, right)))
        groups.append(
            {
                "group_id": group_id,
                "basis": str(group["basis"]),
                "member_count": len(members),
                "members": json.dumps(
                    [f"pangaea_{value}" for value in sorted(members)]
                ),
                "formal_split_authority": False,
                "separation_blocked_pending_sample_level_overlap_audit": True,
            }
        )
    for source, _, related in local_pairs:
        if frozenset((source, related)) not in group_pairs:
            raise PANGAEAMetadataAuditError(
                "local DOI relation lacks a mandatory grouping stratum"
            )
    children_by_parent: dict[int, set[int]] = {}
    for child, parent in parent_pairs:
        children_by_parent.setdefault(parent, set()).add(child)
    for parent, children in children_by_parent.items():
        if len(children) < 2:
            continue
        for left in children:
            for right in children:
                if left < right and frozenset((left, right)) not in group_pairs:
                    raise PANGAEAMetadataAuditError(
                        "official parent siblings lack a mandatory grouping "
                        f"stratum: parent={parent}"
                    )
    components: list[dict[str, Any]] = []
    seen: set[int] = set()
    for start in sorted(accessions):
        if start in seen:
            continue
        stack = [start]
        component: set[int] = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(sorted(adjacency[current] - component, reverse=True))
        seen.update(component)
        members = [f"pangaea_{value}" for value in sorted(component)]
        components.append(
            {
                "component_id_sha256": _json_sha(members),
                "source_count": len(members),
                "members": json.dumps(members),
                "status": "candidate_split_component_not_frozen",
                "formal_split_authority": False,
            }
        )
    parent_rows.sort(key=lambda row: (row["source_id"], row["related_identifier"]))
    local_rows.sort(
        key=lambda row: (row["source_id"], row["relation"], row["related_source_id"])
    )
    groups.sort(key=lambda row: row["group_id"])
    components.sort(key=lambda row: (row["source_count"], row["members"]))
    return parent_rows + local_rows, groups, components


def _write_artifacts(
    *,
    output_dir: Path,
    source_rows: Sequence[Mapping[str, Any]],
    relation_rows: Sequence[Mapping[str, Any]],
    group_rows: Sequence[Mapping[str, Any]],
    component_rows: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> None:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.with_name(f".{output_dir.name}.staging-{os.getpid()}")
    if output_dir.exists() or staging.exists():
        raise PANGAEAMetadataAuditError("refusing to overwrite metadata audit output")
    staging.mkdir()
    paths = {
        "source_summary": staging / "pangaea_official_metadata_summary.csv",
        "relations": staging / "pangaea_official_relations.csv",
        "groups": staging / "pangaea_mandatory_grouping_strata.csv",
        "components": staging / "pangaea_candidate_split_components.csv",
        "findings": staging / "findings.csv",
        "manifest": staging / "pangaea_metadata_audit_manifest.json",
    }
    _write_csv(
        paths["source_summary"],
        [
            {key: _spreadsheet_safe(value) for key, value in row.items()}
            for row in source_rows
        ],
        list(source_rows[0]),
    )
    _write_csv(
        paths["relations"],
        [
            {key: _spreadsheet_safe(value) for key, value in row.items()}
            for row in relation_rows
        ],
        list(relation_rows[0]),
    )
    _write_csv(
        paths["groups"],
        [
            {key: _spreadsheet_safe(value) for key, value in row.items()}
            for row in group_rows
        ],
        list(group_rows[0]),
    )
    _write_csv(
        paths["components"],
        [
            {key: _spreadsheet_safe(value) for key, value in row.items()}
            for row in component_rows
        ],
        list(component_rows[0]),
    )
    _write_csv(paths["findings"], [], ["severity", "kind", "detail"])
    artifacts = {
        key: {"path": path.name, "sha256": _sha256(path)}
        for key, path in paths.items()
        if key != "manifest"
    }
    payload = {**manifest, "artifacts": artifacts}
    _write_json(paths["manifest"], payload)
    staging.replace(output_dir)


def run_pangaea_metadata_audit(
    *,
    config_path: Path,
    target_structure_dir: Path,
    output_dir: Path,
    implementation_path: Path,
) -> dict[str, Any]:
    """Validate official metadata without opening any candidate target parent."""

    config = _load_yaml(config_path)
    _validate_safety(config)
    local_rows, target_manifest = _load_target_summary(
        config=config, target_structure_dir=target_structure_dir
    )
    source_rows = _validate_records(config, local_rows)
    relation_rows, group_rows, component_rows = _validate_relations_and_groups(
        config, source_rows
    )
    membership_counts: Counter[int] = Counter()
    for group in config["mandatory_grouping_strata"]:
        membership_counts.update(int(value) for value in group["members"])
    component_sizes = Counter(int(row["source_count"]) for row in component_rows)
    manifest = {
        "schema_version": 1,
        "review_id": config["review_id"],
        "status": "verified_official_metadata_only",
        "config_sha256": _sha256(config_path),
        "implementation_sha256": _sha256(implementation_path),
        "target_structure_manifest_sha256": config["target_structure_authority"][
            "manifest_sha256"
        ],
        "target_source_summary_sha256": config["target_structure_authority"][
            "source_summary_sha256"
        ],
        "target_inventory_fingerprint": target_manifest["inventory_fingerprint"],
        "metadata_checked_at_utc": str(config["metadata_checked_at_utc"]),
        "counts": {
            **{key: int(value) for key, value in config["expected_counts"].items()},
            "official_parent_relations": sum(
                row["relation"] == "official_parent_dataset"
                for row in relation_rows
            ),
            "local_doi_relations": sum(
                row["relation"] != "official_parent_dataset"
                for row in relation_rows
            ),
            "mandatory_grouping_strata": len(group_rows),
            "sources_in_multiple_grouping_strata": sum(
                count > 1 for count in membership_counts.values()
            ),
            "candidate_split_components": len(component_rows),
            "multi_source_candidate_split_components": sum(
                int(row["source_count"]) > 1 for row in component_rows
            ),
            "component_size_distribution": dict(sorted(component_sizes.items())),
            "findings": 0,
            "blocking_findings": 0,
        },
        "declarations": {
            "official_identity_rights_and_family_metadata_reviewed": True,
            "provider_version_declared": False,
            "local_snapshot_equivalence_to_current_provider_content_proven": False,
            "local_retrieval_timestamp_available": False,
            "bibliography_entries_added": False,
            "proposed_bib_keys_are_active_citation_keys": False,
            "target_parent_files_opened": False,
            "target_data_rows_parsed": False,
            "target_values_read": False,
            "files_moved_or_deleted": False,
            "approved_for_modeling": False,
            "formal_split_authority_created": False,
            "scientific_resolution_changed": False,
            "network_access_during_validation": False,
        },
        "unresolved_boundaries": list(config["unresolved_boundaries"]),
    }
    _write_artifacts(
        output_dir=output_dir,
        source_rows=source_rows,
        relation_rows=relation_rows,
        group_rows=group_rows,
        component_rows=component_rows,
        manifest=manifest,
    )
    final_manifest = _load_json(output_dir / "pangaea_metadata_audit_manifest.json")
    return final_manifest


__all__ = ["PANGAEAMetadataAuditError", "run_pangaea_metadata_audit"]
