"""Source-registry expansion and file-level mapping from the frozen raw inventory."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping, Sequence

import yaml

from spva_ag.audit.v1_consumer_map import validate_fullhash_inventory_authority


REQUIRED_FIELDS = {
    "source_id",
    "canonical_name",
    "source_version",
    "provider",
    "persistent_identifier",
    "landing_page",
    "license_or_terms",
    "citation_status",
    "citation_key",
    "companion_citation_keys",
    "retrieved_at_utc",
    "retrieval_method",
    "data_role",
    "allowed_uses",
    "owner_decision",
    "default_file_disposition",
    "path_prefixes",
}
PENDING_TOKENS = {
    "pending",
    "pending_verification",
    "unavailable_preexisting_local_file",
    "pending_metadata_and_rights_review",
}
ALLOWED_FILE_DISPOSITIONS = {
    "retained_pending_source_approval",
    "excluded_incomplete_download",
    "retained_engineering_smoke_fixture",
    "retained_source_archive",
    "retained_source_documentation",
    "excluded_corrupt_or_empty",
    "retained_diagnostic_only_forbidden_predictor",
}
BIB_ENTRY_START = re.compile(
    r"(?m)^\s*@[A-Za-z]+\s*\{\s*(?P<key>[^,\s]+)\s*,"
)


class SourceRegistryError(ValueError):
    """Raised when raw files cannot be assigned to exact source records."""


def load_registry(path: Path) -> dict[str, object]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise SourceRegistryError("unsupported source-registry schema")
    return payload


def _materialize(
    raw: Mapping[str, object],
    defaults: Mapping[str, object],
    *,
    path_prefixes: Sequence[str] | None = None,
) -> dict[str, object]:
    record = {**defaults, **raw}
    if path_prefixes is not None:
        record["path_prefixes"] = list(path_prefixes)
    missing = sorted(REQUIRED_FIELDS - set(record))
    if missing:
        raise SourceRegistryError(f"source record lacks required fields: {missing}")
    source_id = str(record["source_id"])
    if not re.fullmatch(r"[a-z0-9_]+", source_id):
        raise SourceRegistryError(f"source_id is not stable/portable: {source_id}")
    prefixes = record["path_prefixes"]
    if not isinstance(prefixes, list) or not prefixes:
        raise SourceRegistryError(f"source has no path prefixes: {source_id}")
    record["path_prefixes"] = [str(prefix).strip("/") for prefix in prefixes]
    default_disposition = str(record["default_file_disposition"])
    if default_disposition != "retained_pending_source_approval":
        raise SourceRegistryError(
            f"source default file disposition must fail closed: {source_id}"
        )
    companion_keys = record["companion_citation_keys"]
    if not isinstance(companion_keys, list) or not all(
        isinstance(key, str) and key for key in companion_keys
    ):
        raise SourceRegistryError(
            f"companion citation keys must be a string list: {source_id}"
        )
    raw_rules = record.get("file_rules", [])
    if not isinstance(raw_rules, list):
        raise SourceRegistryError(f"file rules must be a list: {source_id}")
    rules = []
    seen_paths: set[str] = set()
    for raw_rule in raw_rules:
        if not isinstance(raw_rule, Mapping):
            raise SourceRegistryError(f"file rule must be an object: {source_id}")
        missing_rule_fields = {
            "relative_path",
            "disposition",
            "reason",
        } - set(raw_rule)
        if missing_rule_fields:
            raise SourceRegistryError(
                f"file rule lacks required fields for {source_id}: "
                f"{sorted(missing_rule_fields)}"
            )
        relative_path = str(raw_rule["relative_path"]).strip("/")
        pure_path = PurePosixPath(relative_path)
        if pure_path.is_absolute() or ".." in pure_path.parts:
            raise SourceRegistryError(
                f"file rule path is not portable for {source_id}: {relative_path}"
            )
        if relative_path in seen_paths:
            raise SourceRegistryError(
                f"duplicate file rule path for {source_id}: {relative_path}"
            )
        if not any(
            relative_path == prefix or relative_path.startswith(prefix + "/")
            for prefix in record["path_prefixes"]
        ):
            raise SourceRegistryError(
                f"file rule is outside source prefixes for {source_id}: {relative_path}"
            )
        disposition = str(raw_rule["disposition"])
        if disposition not in ALLOWED_FILE_DISPOSITIONS:
            raise SourceRegistryError(
                f"unsupported file disposition for {source_id}: {disposition}"
            )
        reason = str(raw_rule["reason"]).strip()
        if not reason:
            raise SourceRegistryError(f"file rule reason is empty: {source_id}")
        seen_paths.add(relative_path)
        rules.append(
            {
                "relative_path": relative_path,
                "disposition": disposition,
                "reason": reason,
            }
        )
    record["file_rules"] = rules
    source_disposition = record.get("source_file_disposition")
    source_reason = record.get("source_file_disposition_reason")
    if source_disposition is None and source_reason is not None:
        raise SourceRegistryError(
            f"source disposition reason lacks a disposition: {source_id}"
        )
    if source_disposition is not None:
        source_disposition = str(source_disposition)
        if source_disposition not in ALLOWED_FILE_DISPOSITIONS or (
            source_disposition == "retained_pending_source_approval"
        ):
            raise SourceRegistryError(
                f"unsupported source-level file disposition for {source_id}: "
                f"{source_disposition}"
            )
        if str(record["data_role"]) not in {
            "diagnostic_only_forbidden_predictor",
            "discovery_metadata_only",
            "grouping_and_qc_only",
            "mapping_qc_only",
        }:
            raise SourceRegistryError(
                f"candidate source cannot exclude every file by default: {source_id}"
            )
        source_reason = str(source_reason or "").strip()
        if not source_reason:
            raise SourceRegistryError(
                f"source-level file disposition reason is empty: {source_id}"
            )
        record["source_file_disposition"] = source_disposition
        record["source_file_disposition_reason"] = source_reason
    return record


def expand_registry(
    *,
    registry: Mapping[str, object],
    raw_inventory_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    defaults = registry.get("defaults") or {}
    if not isinstance(defaults, Mapping):
        raise SourceRegistryError("registry defaults must be an object")
    records = [
        _materialize(raw, defaults)
        for raw in registry.get("sources", [])
        if isinstance(raw, Mapping)
    ]
    raw_paths = [PurePosixPath(str(row["relative_path"])) for row in raw_inventory_rows]
    for raw_template in registry.get("directory_templates", []):
        if not isinstance(raw_template, Mapping):
            raise SourceRegistryError("directory template must be an object")
        parent = str(raw_template["parent_prefix"]).strip("/")
        pattern = re.compile(str(raw_template["child_pattern"]))
        children = sorted(
            {
                path.parts[len(PurePosixPath(parent).parts)]
                for path in raw_paths
                if len(path.parts) > len(PurePosixPath(parent).parts)
                and path.parts[: len(PurePosixPath(parent).parts)]
                == PurePosixPath(parent).parts
            }
        )
        matched_children = 0
        for child in children:
            match = pattern.fullmatch(child)
            if match is None:
                continue
            matched_children += 1
            substitutions = {f"group{index}": value for index, value in enumerate(match.groups(), 1)}
            raw = {
                key: value
                for key, value in raw_template.items()
                if key
                not in {
                    "template_id",
                    "parent_prefix",
                    "child_pattern",
                    "source_id_template",
                    "canonical_name_template",
                }
            }
            raw["source_id"] = str(raw_template["source_id_template"]).format(**substitutions)
            raw["canonical_name"] = str(raw_template["canonical_name_template"]).format(
                **substitutions
            )
            records.append(
                _materialize(raw, defaults, path_prefixes=[f"{parent}/{child}"])
            )
        if matched_children == 0:
            raise SourceRegistryError(
                f"directory template matched no inventory children: {raw_template.get('template_id')}"
            )
    source_ids = [str(record["source_id"]) for record in records]
    if len(source_ids) != len(set(source_ids)):
        raise SourceRegistryError("source registry contains duplicate source IDs")
    return sorted(records, key=lambda record: str(record["source_id"]))


def _prefix_matches(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")


def map_raw_files(
    *,
    raw_inventory_rows: Sequence[Mapping[str, object]],
    source_records: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    mappings: list[dict[str, object]] = []
    findings: list[dict[str, object]] = []
    matched_rule_paths: set[tuple[str, str]] = set()
    for row in raw_inventory_rows:
        relative = str(row["relative_path"])
        matched = [
            record
            for record in source_records
            if any(_prefix_matches(relative, str(prefix)) for prefix in record["path_prefixes"])
        ]
        if len(matched) != 1:
            findings.append(
                {
                    "severity": "Critical",
                    "kind": "unmapped_raw_file" if not matched else "multiply_mapped_raw_file",
                    "root_alias": row["root_alias"],
                    "relative_path": relative,
                    "match_count": len(matched),
                }
            )
            continue
        record = matched[0]
        rules = {
            str(rule["relative_path"]): rule
            for rule in record.get("file_rules", [])
        }
        rule = rules.get(relative)
        if rule is None:
            if "source_file_disposition" in record:
                disposition = str(record["source_file_disposition"])
                disposition_reason = str(record["source_file_disposition_reason"])
            else:
                disposition = str(record["default_file_disposition"])
                disposition_reason = "source_level_approval_required"
        else:
            disposition = str(rule["disposition"])
            disposition_reason = str(rule["reason"])
            matched_rule_paths.add((str(record["source_id"]), relative))
        mappings.append(
            {
                "source_id": record["source_id"],
                "root_alias": row["root_alias"],
                "relative_path": relative,
                "bytes": int(row["bytes"]),
                "suffix": row["suffix"],
                "sha256": row["sha256"],
                "file_disposition": disposition,
                "disposition_reason": disposition_reason,
            }
        )
    for record in source_records:
        source_id = str(record["source_id"])
        for rule in record.get("file_rules", []):
            rule_path = str(rule["relative_path"])
            if (source_id, rule_path) not in matched_rule_paths:
                findings.append(
                    {
                        "severity": "Critical",
                        "kind": "configured_file_rule_unmatched",
                        "source_id": source_id,
                        "root_alias": "source_raw",
                        "relative_path": rule_path,
                        "match_count": 0,
                    }
                )
    return mappings, findings


def validate_registry_citation_keys(
    *,
    source_records: Sequence[Mapping[str, object]],
    bibliography_path: Path,
) -> None:
    if not bibliography_path.is_file():
        raise SourceRegistryError(f"bibliography does not exist: {bibliography_path}")
    bibliography_keys = {
        match.group("key")
        for match in BIB_ENTRY_START.finditer(
            bibliography_path.read_text(encoding="utf-8")
        )
    }
    for record in source_records:
        source_id = str(record["source_id"])
        primary = record["citation_key"]
        status = str(record["citation_status"]).lower()
        if "verified" in status and not primary:
            raise SourceRegistryError(
                f"verified source has no citation key: {source_id}"
            )
        keys = [
            *([str(primary)] if primary else []),
            *(str(key) for key in record["companion_citation_keys"]),
        ]
        missing = sorted(set(keys) - bibliography_keys)
        if missing:
            raise SourceRegistryError(
                f"source citation keys are absent from bibliography for {source_id}: {missing}"
            )


def _metadata_pending(record: Mapping[str, object]) -> list[str]:
    pending = []
    for field in (
        "provider",
        "persistent_identifier",
        "landing_page",
        "license_or_terms",
        "citation_status",
        "retrieved_at_utc",
        "owner_decision",
    ):
        value = str(record[field]).lower()
        if value in PENDING_TOKENS or "pending" in value:
            pending.append(field)
    return pending


def build_source_summaries(
    *,
    source_records: Sequence[Mapping[str, object]],
    mappings: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    grouped: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for mapping in mappings:
        grouped[str(mapping["source_id"])].append(mapping)
    summaries = []
    unresolved = []
    for record in source_records:
        source_id = str(record["source_id"])
        files = sorted(grouped[source_id], key=lambda row: str(row["relative_path"]))
        digest = hashlib.sha256()
        candidate_digest = hashlib.sha256()
        for row in files:
            digest_line = (
                f"{row['relative_path']}\t{row['bytes']}\t{row['sha256']}\n".encode(
                    "utf-8"
                )
            )
            digest.update(digest_line)
            if row["file_disposition"] == "retained_pending_source_approval":
                candidate_digest.update(digest_line)
        candidate_files = [
            row
            for row in files
            if row["file_disposition"] == "retained_pending_source_approval"
        ]
        excluded_files = [
            row
            for row in files
            if row["file_disposition"] != "retained_pending_source_approval"
        ]
        pending = _metadata_pending(record)
        summaries.append(
            {
                "source_id": source_id,
                "canonical_name": record["canonical_name"],
                "source_version": record["source_version"],
                "provider": record["provider"],
                "data_role": record["data_role"],
                "target_audit_route": record.get(
                    "target_audit_route", "generic_target_source_structure"
                ),
                "file_count": len(files),
                "bytes": sum(int(row["bytes"]) for row in files),
                "candidate_file_count": len(candidate_files),
                "candidate_bytes": sum(int(row["bytes"]) for row in candidate_files),
                "excluded_file_count": len(excluded_files),
                "excluded_bytes": sum(int(row["bytes"]) for row in excluded_files),
                "suffixes": ";".join(sorted({str(row["suffix"]) for row in files})),
                "file_set_sha256": digest.hexdigest(),
                "candidate_file_set_sha256": candidate_digest.hexdigest(),
                "persistent_identifier": record["persistent_identifier"],
                "license_or_terms": record["license_or_terms"],
                "citation_status": record["citation_status"],
                "citation_key": record["citation_key"],
                "companion_citation_keys": ";".join(record["companion_citation_keys"]),
                "owner_decision": record["owner_decision"],
                "metadata_status": "pending_verification" if pending else "complete",
                "approved_for_modeling": False,
            }
        )
        for field in pending:
            unresolved.append(
                {
                    "source_id": source_id,
                    "field": field,
                    "status": "pending_verification",
                    "blocks_modeling": True,
                }
            )
    return summaries, unresolved


def _write_csv(path: Path, rows: Iterable[Mapping[str, object]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_source_registry_bundle(
    *,
    output_dir: Path,
    repo_root: Path,
    registry_path: Path,
    inventory_manifest: Mapping[str, object],
    source_records: Sequence[Mapping[str, object]],
    mappings: Sequence[Mapping[str, object]],
    findings: Sequence[Mapping[str, object]],
    summaries: Sequence[Mapping[str, object]],
    unresolved: Sequence[Mapping[str, object]],
    audit_id: str = "v2_source_registry_r2_20260714",
) -> dict[str, Path]:
    resolved_output = output_dir.resolve()
    resolved_repo = repo_root.resolve()
    if resolved_output == resolved_repo or resolved_output.is_relative_to(resolved_repo):
        raise SourceRegistryError("source-registry output must be outside the repository root")
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = output_dir / "source_file_map.csv"
    _write_csv(
        mapping_path,
        mappings,
        (
            "source_id",
            "root_alias",
            "relative_path",
            "bytes",
            "suffix",
            "sha256",
            "file_disposition",
            "disposition_reason",
        ),
    )
    summary_path = output_dir / "source_summary.csv"
    _write_csv(
        summary_path,
        summaries,
        (
            "source_id",
            "canonical_name",
            "source_version",
            "provider",
            "data_role",
            "target_audit_route",
            "file_count",
            "bytes",
            "candidate_file_count",
            "candidate_bytes",
            "excluded_file_count",
            "excluded_bytes",
            "suffixes",
            "file_set_sha256",
            "candidate_file_set_sha256",
            "persistent_identifier",
            "license_or_terms",
            "citation_status",
            "citation_key",
            "companion_citation_keys",
            "owner_decision",
            "metadata_status",
            "approved_for_modeling",
        ),
    )
    unresolved_path = output_dir / "unresolved_metadata.csv"
    _write_csv(
        unresolved_path,
        unresolved,
        ("source_id", "field", "status", "blocks_modeling"),
    )
    findings_path = output_dir / "findings.csv"
    _write_csv(
        findings_path,
        findings,
        (
            "severity",
            "kind",
            "source_id",
            "root_alias",
            "relative_path",
            "match_count",
        ),
    )
    role_counts = Counter(str(row["data_role"]) for row in summaries)
    manifest = {
        "schema_version": 1,
        "audit_id": audit_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": (
            "mapping_blocked" if findings else "mapping_complete_metadata_verification_pending"
        ),
        "source_root_alias": "source_raw",
        "registry_sha256": hashlib.sha256(registry_path.read_bytes()).hexdigest(),
        "inventory_fingerprint": inventory_manifest["inventory_fingerprint"],
        "counts": {
            "source_records": len(source_records),
            "raw_files": len(mappings),
            "raw_bytes": sum(int(row["bytes"]) for row in mappings),
            "findings": len(findings),
            "unresolved_metadata_fields": len(unresolved),
            "approved_for_modeling_sources": 0,
            "candidate_files_pending_approval": sum(
                int(row["candidate_file_count"]) for row in summaries
            ),
            "excluded_files": sum(int(row["excluded_file_count"]) for row in summaries),
            "source_roles": dict(sorted(role_counts.items())),
        },
        "declarations": {
            "inventory_metadata_only": True,
            "raw_files_opened": False,
            "target_values_read": False,
            "formal_test_targets_read": False,
            "pending_source_approved_for_modeling": False,
            "excluded_file_approved_for_modeling": False,
            "scientific_resolution_changed": False,
            "files_moved_or_deleted": False,
        },
        "artifacts": {
            "source_file_map": {
                "path": mapping_path.name,
                "sha256": hashlib.sha256(mapping_path.read_bytes()).hexdigest(),
            },
            "source_summary": {
                "path": summary_path.name,
                "sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            },
            "unresolved_metadata": {
                "path": unresolved_path.name,
                "sha256": hashlib.sha256(unresolved_path.read_bytes()).hexdigest(),
            },
            "findings": {
                "path": findings_path.name,
                "sha256": hashlib.sha256(findings_path.read_bytes()).hexdigest(),
            },
        },
    }
    manifest_path = output_dir / "source_registry_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_path = output_dir / "source_registry_report.md"
    report_path.write_text(
        "\n".join(
            [
                f"# SPVA-Ag v2 Source Registry {audit_id}",
                "",
                f"- Status: `{manifest['status']}`",
                f"- Source records: `{len(source_records)}`",
                f"- Raw files mapped: `{len(mappings)}`",
                f"- Raw bytes mapped: `{manifest['counts']['raw_bytes']}`",
                f"- Mapping findings: `{len(findings)}`",
                f"- Unresolved metadata fields: `{len(unresolved)}`",
                f"- Candidate files pending approval: `{manifest['counts']['candidate_files_pending_approval']}`",
                f"- Files excluded with retained provenance: `{manifest['counts']['excluded_files']}`",
                "- Approved for modeling: `0`",
                "",
                "This initial registry proves file ownership only. Provider metadata,",
                "persistent identifiers, licenses, landing pages, and citations marked",
                "pending must be verified from authoritative records before modeling.",
                "No raw scientific file or target value was opened.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "manifest": manifest_path,
        "mapping": mapping_path,
        "summary": summary_path,
        "unresolved": unresolved_path,
        "findings": findings_path,
        "report": report_path,
    }


def run_source_registry_audit(
    *,
    registry_path: Path,
    inventory_path: Path,
    inventory_manifest_path: Path,
    output_dir: Path,
    repo_root: Path,
    audit_id: str = "v2_source_registry_r2_20260714",
) -> dict[str, Path]:
    inventory_rows, inventory_manifest = validate_fullhash_inventory_authority(
        inventory_path=inventory_path,
        manifest_path=inventory_manifest_path,
    )
    registry = load_registry(registry_path)
    source_alias = str(registry.get("source_root_alias", ""))
    raw_rows = [row for row in inventory_rows if row["root_alias"] == source_alias]
    if not raw_rows:
        raise SourceRegistryError("full-hash inventory contains no configured raw-source rows")
    records = expand_registry(registry=registry, raw_inventory_rows=raw_rows)
    bibliography_relative = Path(str(registry.get("bibliography_path", "")))
    if bibliography_relative.is_absolute() or not bibliography_relative.parts:
        raise SourceRegistryError("bibliography_path must be a repository-relative path")
    bibliography_path = (repo_root / bibliography_relative).resolve()
    if not bibliography_path.is_relative_to(repo_root.resolve()):
        raise SourceRegistryError("bibliography_path resolves outside the repository")
    validate_registry_citation_keys(
        source_records=records,
        bibliography_path=bibliography_path,
    )
    mappings, findings = map_raw_files(
        raw_inventory_rows=raw_rows,
        source_records=records,
    )
    summaries, unresolved = build_source_summaries(
        source_records=records,
        mappings=mappings,
    )
    return write_source_registry_bundle(
        output_dir=output_dir,
        repo_root=repo_root,
        registry_path=registry_path,
        inventory_manifest=inventory_manifest,
        source_records=records,
        mappings=mappings,
        findings=findings,
        summaries=summaries,
        unresolved=unresolved,
        audit_id=audit_id,
    )


__all__ = [
    "SourceRegistryError",
    "build_source_summaries",
    "expand_registry",
    "load_registry",
    "map_raw_files",
    "run_source_registry_audit",
    "validate_registry_citation_keys",
    "write_source_registry_bundle",
]
