"""Read-only file inventory for the v1 archive and v2 data-governance reset."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable, Mapping, Sequence


HASH_MODES = {"none", "small", "full"}
CANONICAL_ALIAS_CLASSES = {
    "v1_archive": "archive",
    "v2_raw": "raw_source",
    "v2_staging": "staging_data",
    "v2_harmonized": "harmonized_data",
    "v2_model_views": "model_view",
    "v2_splits": "split_artifact",
    "v2_caches": "cache",
    "v2_runs": "run_artifact",
    "v2_models": "model_artifact",
    "v2_products": "product",
    "v2_figures": "figure",
    "v2_reports": "report",
}
INVENTORY_FIELDS = (
    "root_alias",
    "relative_path",
    "bytes",
    "mtime_ns",
    "suffix",
    "classification",
    "sha256",
    "hash_status",
    "duplicate_group",
)


class InventoryError(ValueError):
    """Raised when a requested read-only inventory cannot be constructed."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_root_specs(specs: Sequence[str]) -> dict[str, Path]:
    """Parse ``alias=path`` roots and reject ambiguous aliases."""

    roots: dict[str, Path] = {}
    for raw in specs:
        alias, separator, raw_path = raw.partition("=")
        alias = alias.strip()
        raw_path = raw_path.strip()
        if not separator or not alias or not raw_path:
            raise InventoryError(f"root must use alias=path syntax: {raw!r}")
        if not alias.replace("_", "").replace("-", "").isalnum():
            raise InventoryError(f"root alias is not portable: {alias!r}")
        if alias in roots:
            raise InventoryError(f"duplicate root alias: {alias}")
        roots[alias] = Path(os.path.expandvars(os.path.expanduser(raw_path))).resolve()
    if not roots:
        raise InventoryError("at least one root is required")
    return roots


def classify_path(root_alias: str, relative_path: str) -> str:
    """Assign a conservative owner-stage class without opening file content."""

    alias = root_alias.lower()
    parts = tuple(part.lower() for part in Path(relative_path).parts)
    name = parts[-1] if parts else ""
    part_set = set(parts)

    metadata_tokens = {
        "metadata",
        "licenses",
        "license",
        "checksums",
        "citations",
        "provenance",
    }
    is_source_owned = alias in {"v2_raw", "source_raw"} or (
        alias == "repo_data" and bool(part_set & {"raw", "sources", "private_sources"})
    )
    is_metadata_path = bool(part_set & metadata_tokens) or name.startswith(
        ("source_record", "checksum")
    )
    if is_source_owned and is_metadata_path:
        return "source_metadata"
    if alias in {"v2_models", "repo_models"}:
        if Path(relative_path).suffix.lower() in {".pt", ".pth", ".ckpt", ".onnx"}:
            return "checkpoint"
        if part_set & {"checkpoints", "checkpoint"}:
            return "checkpoint"
        return "model_artifact"
    if alias in CANONICAL_ALIAS_CLASSES:
        return CANONICAL_ALIAS_CLASSES[alias]
    existing_owner_classes = {
        "source_raw": "raw_source",
        "source_interim": "staging_data",
        "source_processed": "harmonized_data",
        "source_covariates": "predictor_data",
    }
    if alias in existing_owner_classes:
        return existing_owner_classes[alias]
    if part_set & {"checkpoints", "checkpoint"}:
        return "checkpoint"
    if part_set & {"products", "product"}:
        return "product"
    if part_set & {"reports", "report", "manuscript"}:
        return "report"
    if part_set & {"figures", "figure"}:
        return "figure"
    if part_set & {"runs", "predictions", "metrics", "supplementary_experiments"}:
        return "run_artifact"
    if "split" in alias or part_set & {"splits", "assignments"}:
        return "split_artifact"
    if "cache" in alias or part_set & {"cache", "caches"}:
        return "cache"
    if "model_view" in alias or part_set & {
        "model_view",
        "model_views",
        "local_model_views",
    }:
        return "model_view"
    if "raw" in alias or part_set & {"raw", "sources", "private_sources"}:
        return "raw_source"
    if "interim" in alias or part_set & {"interim", "staging"}:
        return "staging_data"
    if "processed" in alias or part_set & {"processed", "harmonized"}:
        return "harmonized_data"
    if "covariate" in alias or part_set & {
        "covariates",
        "predictors",
        "private_source_inputs",
    }:
        return "predictor_data"
    if "archive" in alias:
        return "archive"
    if "model" in alias or part_set & {"models"}:
        return "model_artifact"
    if "output" in alias or "outputs" in part_set:
        return "generated_output"
    return "unknown"


def _iter_files(root: Path) -> tuple[list[Path], list[dict[str, str]]]:
    files: list[Path] = []
    findings: list[dict[str, str]] = []
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                ordered = sorted(entries, key=lambda entry: entry.name.casefold())
        except OSError as exc:
            findings.append(
                {
                    "severity": "Critical",
                    "kind": "directory_unreadable",
                    "relative_path": directory.relative_to(root).as_posix() or ".",
                    "detail": type(exc).__name__,
                }
            )
            continue
        for entry in reversed(ordered):
            path = Path(entry.path)
            relative = path.relative_to(root).as_posix()
            try:
                if entry.is_symlink():
                    findings.append(
                        {
                            "severity": "Critical",
                            "kind": "linked_path_not_inventoried",
                            "relative_path": relative,
                            "detail": "symlink_or_junction",
                        }
                    )
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                elif entry.is_file(follow_symlinks=False):
                    files.append(path)
                else:
                    findings.append(
                        {
                            "severity": "High",
                            "kind": "unsupported_file_type",
                            "relative_path": relative,
                            "detail": "not_regular_file_or_directory",
                        }
                    )
            except OSError as exc:
                findings.append(
                    {
                        "severity": "Critical",
                        "kind": "path_unreadable",
                        "relative_path": relative,
                        "detail": type(exc).__name__,
                    }
                )
    return sorted(files, key=lambda path: path.relative_to(root).as_posix()), findings


def _scan_root(
    *,
    root_alias: str,
    root: Path,
    hash_mode: str,
    max_hash_bytes: int,
) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    if not root.exists():
        return [], [
            {
                "root_alias": root_alias,
                "severity": "Critical",
                "kind": "root_missing",
                "relative_path": ".",
                "detail": "configured root does not exist",
            }
        ]
    if not root.is_dir() or root.is_symlink():
        return [], [
            {
                "root_alias": root_alias,
                "severity": "Critical",
                "kind": "root_not_regular_directory",
                "relative_path": ".",
                "detail": "root must be a non-linked directory",
            }
        ]

    paths, root_findings = _iter_files(root)
    findings = [{"root_alias": root_alias, **item} for item in root_findings]
    rows: list[dict[str, object]] = []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        try:
            stat = path.stat()
            should_hash = hash_mode == "full" or (
                hash_mode == "small" and stat.st_size <= max_hash_bytes
            )
            sha256 = _sha256(path) if should_hash else None
            hash_status = "complete" if should_hash else (
                "not_requested" if hash_mode == "none" else "pending_size_threshold"
            )
            rows.append(
                {
                    "root_alias": root_alias,
                    "relative_path": relative,
                    "bytes": int(stat.st_size),
                    "mtime_ns": int(stat.st_mtime_ns),
                    "suffix": path.suffix.lower(),
                    "classification": classify_path(root_alias, relative),
                    "sha256": sha256,
                    "hash_status": hash_status,
                    "duplicate_group": None,
                }
            )
        except OSError as exc:
            findings.append(
                {
                    "root_alias": root_alias,
                    "severity": "Critical",
                    "kind": "file_read_failed",
                    "relative_path": relative,
                    "detail": type(exc).__name__,
                }
            )
    return rows, findings


def _assign_duplicate_groups(rows: list[dict[str, object]]) -> None:
    by_hash: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        sha256 = row.get("sha256")
        if sha256:
            by_hash[str(sha256)].append(row)
    for sha256, members in by_hash.items():
        if len(members) > 1:
            group = f"sha256_{sha256[:16]}"
            for row in members:
                row["duplicate_group"] = group


def inventory_fingerprint(rows: Sequence[Mapping[str, object]]) -> str:
    """Return a stable fingerprint over alias-relative file identity."""

    normalized = [
        {
            field: row.get(field)
            for field in INVENTORY_FIELDS
            if field != "duplicate_group"
        }
        for row in sorted(
            rows,
            key=lambda item: (str(item["root_alias"]), str(item["relative_path"])),
        )
    ]
    return _json_digest(normalized)


def compare_inventories(
    previous: Sequence[Mapping[str, object]],
    current: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Compare two scans by root alias and relative path."""

    def keyed(rows: Sequence[Mapping[str, object]]) -> dict[tuple[str, str], tuple[object, ...]]:
        return {
            (str(row["root_alias"]), str(row["relative_path"])): (
                row.get("bytes"),
                row.get("mtime_ns"),
                row.get("sha256"),
                row.get("hash_status"),
                row.get("classification"),
            )
            for row in rows
        }

    old = keyed(previous)
    new = keyed(current)
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    changed = sorted(key for key in set(old) & set(new) if old[key] != new[key])
    return {
        "identical": not (added or removed or changed),
        "added_count": len(added),
        "removed_count": len(removed),
        "changed_count": len(changed),
        "added": [{"root_alias": alias, "relative_path": path} for alias, path in added],
        "removed": [
            {"root_alias": alias, "relative_path": path} for alias, path in removed
        ],
        "changed": [
            {"root_alias": alias, "relative_path": path} for alias, path in changed
        ],
    }


def _git_snapshot(repo_root: Path | None) -> dict[str, object]:
    if repo_root is None:
        return {"status": "not_requested"}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status_lines = subprocess.run(
            ["git", "status", "--short"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"status": "unavailable", "reason": type(exc).__name__}
    return {
        "status": "complete",
        "commit": commit,
        "dirty": bool(status_lines),
        "dirty_paths": [line[3:].replace("\\", "/") for line in status_lines],
    }


def _gpu_snapshot() -> dict[str, object]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "reason": type(exc).__name__}
    gpus = []
    for index, line in enumerate(completed.stdout.splitlines()):
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3:
            gpus.append(
                {
                    "index": index,
                    "name": fields[0],
                    "driver_version": fields[1],
                    "memory_total_mib": int(fields[2]),
                }
            )
    return {"status": "complete", "gpus": gpus}


def run_inventory(
    *,
    roots: Mapping[str, Path],
    hash_mode: str = "none",
    max_hash_bytes: int = 64 * 1024 * 1024,
    repo_root: Path | None = None,
) -> dict[str, object]:
    """Scan configured roots without reading scientific file contents."""

    if hash_mode not in HASH_MODES:
        raise InventoryError(f"unsupported hash mode: {hash_mode}")
    if max_hash_bytes < 0:
        raise InventoryError("max_hash_bytes must be non-negative")

    rows: list[dict[str, object]] = []
    findings: list[dict[str, str]] = []
    for alias, root in sorted(roots.items()):
        root_rows, root_findings = _scan_root(
            root_alias=alias,
            root=Path(root),
            hash_mode=hash_mode,
            max_hash_bytes=max_hash_bytes,
        )
        rows.extend(root_rows)
        findings.extend(root_findings)
    rows.sort(key=lambda row: (str(row["root_alias"]), str(row["relative_path"])))
    _assign_duplicate_groups(rows)

    root_summaries = []
    for alias in sorted(roots):
        selected = [row for row in rows if row["root_alias"] == alias]
        root_summaries.append(
            {
                "root_alias": alias,
                "file_count": len(selected),
                "bytes": sum(int(row["bytes"]) for row in selected),
                "hashed_file_count": sum(row["hash_status"] == "complete" for row in selected),
                "unknown_file_count": sum(row["classification"] == "unknown" for row in selected),
                "finding_count": sum(item["root_alias"] == alias for item in findings),
            }
        )

    class_counts: Counter[str] = Counter(str(row["classification"]) for row in rows)
    class_bytes: Counter[str] = Counter()
    for row in rows:
        class_bytes[str(row["classification"])] += int(row["bytes"])
    classification_summaries = [
        {
            "classification": name,
            "file_count": class_counts[name],
            "bytes": class_bytes[name],
        }
        for name in sorted(class_counts)
    ]
    unclassified = class_counts["unknown"]
    pending_hash = sum(row["hash_status"] != "complete" for row in rows)
    critical_high = sum(item["severity"] in {"Critical", "High"} for item in findings)
    archive_status = (
        "inventory_complete_not_archive_complete"
        if not (unclassified or pending_hash or critical_high)
        else "incomplete_pending_hash_classification_or_readability"
    )
    return {
        "rows": rows,
        "findings": findings,
        "root_summaries": root_summaries,
        "classification_summaries": classification_summaries,
        "inventory_fingerprint": inventory_fingerprint(rows),
        "archive_status": archive_status,
        "blockers": {
            "unclassified_file_count": unclassified,
            "pending_hash_file_count": pending_hash,
            "critical_or_high_finding_count": critical_high,
        },
        "hash_policy": {
            "algorithm": "sha256",
            "mode": hash_mode,
            "max_hash_bytes": max_hash_bytes if hash_mode == "small" else None,
        },
        "declarations": {
            "read_only_scan": True,
            "scientific_file_content_read": hash_mode != "none",
            "scientific_values_parsed": False,
            "target_values_read": False,
            "formal_test_targets_read": False,
            "files_moved_or_deleted": False,
        },
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "logical_cpu_count": os.cpu_count(),
            "gpu": _gpu_snapshot(),
        },
        "git": _git_snapshot(repo_root),
    }


def _write_csv(path: Path, rows: Iterable[Mapping[str, object]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InventoryError(f"invalid JSONL at line {line_number}: {path}") from exc
            if not isinstance(payload, dict):
                raise InventoryError(f"JSONL row is not an object at line {line_number}: {path}")
            rows.append(payload)
    return rows


def write_inventory_bundle(
    *,
    result: Mapping[str, object],
    roots: Mapping[str, Path],
    output_dir: Path,
    audit_id: str,
    config_sha256: str | None = None,
    previous_inventory: Path | None = None,
) -> dict[str, Path]:
    """Write public alias-relative inventory files and a separate local alias map."""

    resolved_output = output_dir.resolve()
    for alias, root in roots.items():
        if resolved_output == root.resolve() or resolved_output.is_relative_to(root.resolve()):
            raise InventoryError(
                f"output_dir must be outside inventoried root {alias} to prevent self-inclusion"
            )
    inventory_path = output_dir / "inventory.jsonl"
    previous_rows: list[dict[str, object]] | None = None
    if previous_inventory is not None:
        if previous_inventory.resolve() == inventory_path.resolve():
            raise InventoryError(
                "previous_inventory must differ from the current inventory output"
            )
        previous_rows = _load_jsonl(previous_inventory)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(result["rows"])
    findings = list(result["findings"])

    with inventory_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    root_summary_path = output_dir / "root_summary.csv"
    _write_csv(
        root_summary_path,
        result["root_summaries"],
        (
            "root_alias",
            "file_count",
            "bytes",
            "hashed_file_count",
            "unknown_file_count",
            "finding_count",
        ),
    )
    class_summary_path = output_dir / "classification_summary.csv"
    _write_csv(
        class_summary_path,
        result["classification_summaries"],
        ("classification", "file_count", "bytes"),
    )
    findings_path = output_dir / "findings.csv"
    _write_csv(
        findings_path,
        findings,
        ("root_alias", "severity", "kind", "relative_path", "detail"),
    )
    duplicates = [row for row in rows if row.get("duplicate_group")]
    duplicates_path = output_dir / "duplicate_content.csv"
    _write_csv(duplicates_path, duplicates, INVENTORY_FIELDS)

    comparison: dict[str, object] = {"status": "not_requested"}
    if previous_rows is not None:
        comparison = {
            "status": "complete",
            **compare_inventories(previous_rows, rows),
        }
    comparison_path = output_dir / "comparison.json"
    comparison_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    local_alias_path = output_dir / "root_aliases.local.json"
    local_alias_path.write_text(
        json.dumps(
            {alias: str(path.resolve()) for alias, path in sorted(roots.items())},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    generated_at = datetime.now(UTC).isoformat()
    manifest = {
        "schema_version": 1,
        "audit_id": audit_id,
        "generated_at_utc": generated_at,
        "scope": "v1_starting_state_read_only_inventory",
        "archive_status": result["archive_status"],
        "inventory_fingerprint": result["inventory_fingerprint"],
        "config_sha256": config_sha256,
        "root_aliases": sorted(roots),
        "root_summaries": result["root_summaries"],
        "classification_summaries": result["classification_summaries"],
        "blockers": result["blockers"],
        "hash_policy": result["hash_policy"],
        "declarations": result["declarations"],
        "environment": result["environment"],
        "git": result["git"],
        "comparison": comparison,
        "artifacts": {
            "inventory": {
                "path": inventory_path.name,
                "sha256": _sha256(inventory_path),
            },
            "root_summary": {
                "path": root_summary_path.name,
                "sha256": _sha256(root_summary_path),
            },
            "classification_summary": {
                "path": class_summary_path.name,
                "sha256": _sha256(class_summary_path),
            },
            "findings": {"path": findings_path.name, "sha256": _sha256(findings_path)},
            "duplicate_content": {
                "path": duplicates_path.name,
                "sha256": _sha256(duplicates_path),
            },
            "comparison": {
                "path": comparison_path.name,
                "sha256": _sha256(comparison_path),
            },
        },
        "local_only_alias_map": local_alias_path.name,
    }
    manifest_path = output_dir / "inventory_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    total_files = sum(int(item["file_count"]) for item in result["root_summaries"])
    total_bytes = sum(int(item["bytes"]) for item in result["root_summaries"])
    report_path = output_dir / "inventory_report.md"
    report_path.write_text(
        "\n".join(
            [
                "# SPVA-Ag v2 Starting-State Inventory",
                "",
                f"- Audit ID: `{audit_id}`",
                f"- Generated: `{generated_at}`",
                f"- Archive status: `{result['archive_status']}`",
                f"- Files: `{total_files}`",
                f"- Bytes: `{total_bytes}`",
                f"- Inventory fingerprint: `{result['inventory_fingerprint']}`",
                f"- Unclassified files: `{result['blockers']['unclassified_file_count']}`",
                f"- Pending file hashes: `{result['blockers']['pending_hash_file_count']}`",
                f"- Critical/High read findings: `{result['blockers']['critical_or_high_finding_count']}`",
                "",
                "This is a read-only first-pass inventory. It does not authorize file movement,",
                "deletion, model training, formal-test target access, or an archive-complete claim.",
                "The local root-alias map is private and is not part of the public manifest.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "manifest": manifest_path,
        "inventory": inventory_path,
        "root_summary": root_summary_path,
        "classification_summary": class_summary_path,
        "findings": findings_path,
        "duplicates": duplicates_path,
        "comparison": comparison_path,
        "local_aliases": local_alias_path,
        "report": report_path,
    }


def config_sha256(path: Path | None) -> str | None:
    """Hash the safe tracked audit configuration when supplied."""

    return _sha256(path) if path is not None else None


__all__ = [
    "HASH_MODES",
    "INVENTORY_FIELDS",
    "InventoryError",
    "classify_path",
    "compare_inventories",
    "config_sha256",
    "inventory_fingerprint",
    "parse_root_specs",
    "run_inventory",
    "write_inventory_bundle",
]
