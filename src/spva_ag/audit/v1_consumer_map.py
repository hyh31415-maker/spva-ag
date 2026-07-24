"""Static tracked-text consumer map for the frozen v1 file inventory."""

from __future__ import annotations

import bisect
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from spva_ag.audit.v2_inventory import inventory_fingerprint


PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z0-9_.$(){}-]+[\\/])+[A-Za-z0-9_.$(){}-]+"
)
TEXT_SUFFIXES = {
    ".cff",
    ".csv",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
DEFAULT_PREFIXES = {
    "repo_data": "data",
    "repo_models": "models",
    "repo_outputs": "outputs",
    "source_raw": "source_raw",
    "source_interim": "source_interim",
    "source_processed": "source_processed",
    "source_covariates": "source_covariates",
}
DEFAULT_RETENTION_DECISIONS = {
    "repo_data": "frozen_v1_archive_in_place",
    "repo_models": "frozen_v1_archive_in_place",
    "repo_outputs": "frozen_v1_archive_in_place",
    "source_raw": "retain_immutable_pending_source_registry",
    "source_interim": "retain_pending_lineage_review",
    "source_processed": "retain_pending_lineage_review",
    "source_covariates": "retain_pending_lineage_review",
}


class ConsumerMapError(ValueError):
    """Raised when a v1 consumer map would be incomplete or unsafe."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inventory(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ConsumerMapError(f"invalid inventory JSONL line {line_number}") from exc
            if not isinstance(row, dict):
                raise ConsumerMapError(f"inventory line {line_number} is not an object")
            required = {"root_alias", "relative_path", "classification", "sha256"}
            if not required.issubset(row):
                raise ConsumerMapError(f"inventory line {line_number} lacks required fields")
            rows.append(row)
    if not rows:
        raise ConsumerMapError("inventory is empty")
    return rows


def validate_fullhash_inventory_authority(
    *,
    inventory_path: Path,
    manifest_path: Path,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Bind the second full-hash manifest to its exact inventory JSONL."""

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConsumerMapError("invalid full-hash inventory manifest") from exc
    if not isinstance(manifest, dict):
        raise ConsumerMapError("full-hash inventory manifest must be an object")
    if manifest.get("archive_status") != "inventory_complete_not_archive_complete":
        raise ConsumerMapError("full-hash inventory is not complete")
    comparison = manifest.get("comparison") or {}
    if comparison.get("status") != "complete" or comparison.get("identical") is not True:
        raise ConsumerMapError("full-hash inventory lacks an identical second pass")
    blockers = manifest.get("blockers") or {}
    if any(
        int(blockers.get(name, -1)) != 0
        for name in (
            "unclassified_file_count",
            "pending_hash_file_count",
            "critical_or_high_finding_count",
        )
    ):
        raise ConsumerMapError("full-hash inventory retains blockers")
    if (manifest.get("hash_policy") or {}).get("mode") != "full":
        raise ConsumerMapError("inventory authority was not generated in full-hash mode")

    rows = load_inventory(inventory_path)
    artifact = (manifest.get("artifacts") or {}).get("inventory") or {}
    if artifact.get("sha256") != sha256_file(inventory_path):
        raise ConsumerMapError("inventory JSONL SHA-256 disagrees with its manifest")
    if str(manifest.get("inventory_fingerprint", "")) != inventory_fingerprint(rows):
        raise ConsumerMapError("inventory fingerprint disagrees with its JSONL rows")
    root_summaries = manifest.get("root_summaries") or []
    declared_count = sum(int(item.get("file_count", 0)) for item in root_summaries)
    if declared_count != len(rows):
        raise ConsumerMapError("inventory file count disagrees with its manifest")
    if any(
        row.get("hash_status") != "complete"
        or len(str(row.get("sha256") or "")) != 64
        for row in rows
    ):
        raise ConsumerMapError("inventory contains an incomplete file hash")
    return rows, manifest


def tracked_text_files(repo_root: Path) -> list[Path]:
    try:
        output = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=repo_root,
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ConsumerMapError("unable to enumerate tracked files") from exc
    paths = []
    for raw in output.split(b"\0"):
        if not raw:
            continue
        relative = raw.decode("utf-8", errors="strict")
        path = repo_root / relative
        if path.suffix.lower() in TEXT_SUFFIXES and path.is_file():
            paths.append(path)
    return sorted(paths, key=lambda item: item.relative_to(repo_root).as_posix())


def _canonical_inventory_paths(
    rows: Sequence[Mapping[str, object]],
    prefixes: Mapping[str, str],
) -> tuple[list[str], dict[str, tuple[str, str]]]:
    by_path: dict[str, tuple[str, str]] = {}
    for row in rows:
        alias = str(row["root_alias"])
        relative = str(row["relative_path"]).replace("\\", "/").lstrip("./")
        prefix = prefixes.get(alias)
        if prefix is None:
            raise ConsumerMapError(f"inventory root lacks a tracked prefix: {alias}")
        canonical = f"{prefix.strip('/')}/{relative}"
        if canonical in by_path:
            raise ConsumerMapError(f"ambiguous canonical inventory path: {canonical}")
        by_path[canonical] = (alias, relative)
    return sorted(by_path), by_path


def _matched_paths(candidate: str, sorted_paths: Sequence[str]) -> tuple[list[str], str | None]:
    normalized = candidate.replace("\\", "/").removeprefix("./").rstrip("/")
    index = bisect.bisect_left(sorted_paths, normalized)
    if index < len(sorted_paths) and sorted_paths[index] == normalized:
        return [normalized], "exact_file"
    prefix = normalized + "/"
    start = bisect.bisect_left(sorted_paths, prefix)
    matches: list[str] = []
    while start < len(sorted_paths) and sorted_paths[start].startswith(prefix):
        matches.append(sorted_paths[start])
        start += 1
    return (matches, "directory_subtree") if matches else ([], None)


def scan_consumer_references(
    *,
    repo_root: Path,
    tracked_files: Sequence[Path],
    inventory_rows: Sequence[Mapping[str, object]],
    prefixes: Mapping[str, str] = DEFAULT_PREFIXES,
    max_text_bytes: int = 8 * 1024 * 1024,
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    """Map explicit tracked path literals to inventoried files or subtrees."""

    sorted_paths, by_path = _canonical_inventory_paths(inventory_rows, prefixes)
    references: list[dict[str, object]] = []
    findings: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, int, str]] = set()
    for path in tracked_files:
        consumer = path.resolve().relative_to(repo_root.resolve()).as_posix()
        try:
            size = path.stat().st_size
            if size > max_text_bytes:
                findings.append(
                    {
                        "severity": "Important",
                        "kind": "tracked_text_exceeds_scan_limit",
                        "consumer_path": consumer,
                        "detail": str(size),
                    }
                )
                continue
            lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
        except (OSError, UnicodeError) as exc:
            findings.append(
                {
                    "severity": "Important",
                    "kind": "tracked_text_unreadable",
                    "consumer_path": consumer,
                    "detail": type(exc).__name__,
                }
            )
            continue
        for line_number, line in enumerate(lines, start=1):
            for match in PATH_PATTERN.finditer(line):
                literal = match.group(0)
                matched, match_kind = _matched_paths(literal, sorted_paths)
                if match_kind is None:
                    continue
                for canonical in matched:
                    alias, relative = by_path[canonical]
                    key = (alias, relative, consumer, line_number, literal)
                    if key in seen:
                        continue
                    seen.add(key)
                    references.append(
                        {
                            "root_alias": alias,
                            "relative_path": relative,
                            "consumer_path": consumer,
                            "line_number": line_number,
                            "literal": literal.replace("\\", "/"),
                            "match_kind": match_kind,
                        }
                    )
    references.sort(
        key=lambda row: (
            str(row["root_alias"]),
            str(row["relative_path"]),
            str(row["consumer_path"]),
            int(row["line_number"]),
        )
    )
    return references, findings


def build_consumer_rows(
    *,
    inventory_rows: Sequence[Mapping[str, object]],
    references: Sequence[Mapping[str, object]],
    retention_decisions: Mapping[str, str] = DEFAULT_RETENTION_DECISIONS,
) -> list[dict[str, object]]:
    by_file: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for reference in references:
        by_file[(str(reference["root_alias"]), str(reference["relative_path"]))].append(
            reference
        )
    rows = []
    for inventory in inventory_rows:
        alias = str(inventory["root_alias"])
        relative = str(inventory["relative_path"])
        decision = retention_decisions.get(alias)
        if decision is None:
            raise ConsumerMapError(f"inventory root lacks retention decision: {alias}")
        matched = by_file[(alias, relative)]
        consumers = sorted({str(item["consumer_path"]) for item in matched})
        rows.append(
            {
                "root_alias": alias,
                "relative_path": relative,
                "classification": inventory["classification"],
                "sha256": inventory["sha256"],
                "consumer_count": len(consumers),
                "reference_count": len(matched),
                "consumer_paths": ";".join(consumers),
                "mapping_status": "explicit_tracked_reference" if matched else "owner_review_required",
                "retention_decision": decision,
                "deletion_authorized": False,
            }
        )
    return sorted(rows, key=lambda row: (str(row["root_alias"]), str(row["relative_path"])))


def _write_csv(path: Path, rows: Iterable[Mapping[str, object]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_consumer_map_bundle(
    *,
    output_dir: Path,
    repo_root: Path,
    inventory_path: Path,
    inventory_fingerprint: str,
    consumer_rows: Sequence[Mapping[str, object]],
    references: Sequence[Mapping[str, object]],
    findings: Sequence[Mapping[str, str]],
    audit_id: str = "v1_consumer_map_20260714",
) -> dict[str, Path]:
    resolved_output = output_dir.resolve()
    resolved_repo = repo_root.resolve()
    if resolved_output == resolved_repo or resolved_output.is_relative_to(resolved_repo):
        raise ConsumerMapError("consumer-map output must be outside the repository root")
    output_dir.mkdir(parents=True, exist_ok=True)
    map_path = output_dir / "consumer_map.csv"
    _write_csv(
        map_path,
        consumer_rows,
        (
            "root_alias",
            "relative_path",
            "classification",
            "sha256",
            "consumer_count",
            "reference_count",
            "consumer_paths",
            "mapping_status",
            "retention_decision",
            "deletion_authorized",
        ),
    )
    references_path = output_dir / "consumer_references.csv"
    _write_csv(
        references_path,
        references,
        (
            "root_alias",
            "relative_path",
            "consumer_path",
            "line_number",
            "literal",
            "match_kind",
        ),
    )
    findings_path = output_dir / "findings.csv"
    _write_csv(
        findings_path,
        findings,
        ("severity", "kind", "consumer_path", "detail"),
    )
    summary_counter: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    for row in consumer_rows:
        key = (
            str(row["root_alias"]),
            str(row["classification"]),
            str(row["retention_decision"]),
        )
        summary_counter[key]["file_count"] += 1
        summary_counter[key][str(row["mapping_status"])] += 1
    summary_rows = [
        {
            "root_alias": key[0],
            "classification": key[1],
            "retention_decision": key[2],
            "file_count": counts["file_count"],
            "explicit_reference_count": counts["explicit_tracked_reference"],
            "owner_review_required_count": counts["owner_review_required"],
        }
        for key, counts in sorted(summary_counter.items())
    ]
    summary_path = output_dir / "consumer_summary.csv"
    _write_csv(
        summary_path,
        summary_rows,
        (
            "root_alias",
            "classification",
            "retention_decision",
            "file_count",
            "explicit_reference_count",
            "owner_review_required_count",
        ),
    )
    manifest = {
        "schema_version": 1,
        "audit_id": audit_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "scan_complete_owner_review_pending",
        "scope": "tracked_text_to_frozen_v1_inventory_consumer_map",
        "inventory": {
            "sha256": sha256_file(inventory_path),
            "fingerprint": inventory_fingerprint,
            "file_count": len(consumer_rows),
        },
        "counts": {
            "explicitly_referenced_files": sum(
                row["mapping_status"] == "explicit_tracked_reference" for row in consumer_rows
            ),
            "owner_review_required_files": sum(
                row["mapping_status"] == "owner_review_required" for row in consumer_rows
            ),
            "reference_records": len(references),
            "findings": len(findings),
        },
        "root_retention_decisions": {
            alias: sorted(
                {str(row["retention_decision"]) for row in consumer_rows if row["root_alias"] == alias}
            )
            for alias in sorted({str(row["root_alias"]) for row in consumer_rows})
        },
        "declarations": {
            "tracked_text_only": True,
            "scientific_files_opened": False,
            "target_values_read": False,
            "formal_test_targets_read": False,
            "unmapped_means_deletable": False,
            "files_moved_or_deleted": False,
        },
        "artifacts": {
            "consumer_map": {"path": map_path.name, "sha256": sha256_file(map_path)},
            "consumer_references": {
                "path": references_path.name,
                "sha256": sha256_file(references_path),
            },
            "consumer_summary": {
                "path": summary_path.name,
                "sha256": sha256_file(summary_path),
            },
            "findings": {"path": findings_path.name, "sha256": sha256_file(findings_path)},
        },
    }
    manifest_path = output_dir / "consumer_map_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_path = output_dir / "consumer_map_report.md"
    report_path.write_text(
        "\n".join(
            [
                "# Frozen v1 Consumer Map",
                "",
                f"- Status: `{manifest['status']}`",
                f"- Inventoried files: `{len(consumer_rows)}`",
                f"- Explicitly referenced files: `{manifest['counts']['explicitly_referenced_files']}`",
                f"- Owner review required: `{manifest['counts']['owner_review_required_files']}`",
                f"- Static reference records: `{len(references)}`",
                "",
                "The scan covers explicit path literals in tracked text. An unmapped file is",
                "not authorized for deletion; it requires source/owner and runtime-consumer",
                "review. No scientific file content or target value was opened.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "manifest": manifest_path,
        "map": map_path,
        "references": references_path,
        "summary": summary_path,
        "findings": findings_path,
        "report": report_path,
    }


__all__ = [
    "ConsumerMapError",
    "DEFAULT_PREFIXES",
    "DEFAULT_RETENTION_DECISIONS",
    "build_consumer_rows",
    "load_inventory",
    "scan_consumer_references",
    "tracked_text_files",
    "validate_fullhash_inventory_authority",
    "write_consumer_map_bundle",
]
