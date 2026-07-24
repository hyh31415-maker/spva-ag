"""Metadata-only decomposition of a hash-frozen local SeaBASS snapshot."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import stat
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterable, Mapping, Sequence

import yaml


class SeaBASSMetadataAuditError(RuntimeError):
    """Raised when a SeaBASS metadata authority or safety boundary is invalid."""


def _sha256(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise SeaBASSMetadataAuditError(f"invalid YAML authority: {path.name}")
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SeaBASSMetadataAuditError(f"invalid JSON authority: {path.name}")
    return payload


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise SeaBASSMetadataAuditError(
                    f"non-object JSONL row at {path.name}:{line_number}"
                )
            rows.append(payload)
    return rows


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def _write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _finding(
    kind: str,
    *,
    relative_path: str,
    detail: str,
    severity: str = "Important",
) -> dict[str, str]:
    return {
        "severity": severity,
        "kind": kind,
        "relative_path": relative_path,
        "detail": detail,
    }


def _validate_safety_contract(config: Mapping[str, Any]) -> None:
    required = {
        "rehash_current_parent_files": True,
        "raw_bytes_may_be_hashed_opaquely": True,
        "header_metadata_may_be_parsed": True,
        "target_values_may_be_read": False,
        "target_data_rows_may_be_parsed": False,
        "scientific_arrays_may_be_indexed": False,
        "files_may_be_moved_or_deleted": False,
        "approved_for_modeling": False,
        "blind_or_confirmatory_validation_authority_created": False,
    }
    for key, expected in required.items():
        if config.get(key) is not expected:
            raise SeaBASSMetadataAuditError(f"unsafe SeaBASS audit switch: {key}")
    for key, minimum, maximum in (
        ("hash_chunk_bytes", 64 * 1024, 64 * 1024 * 1024),
        ("max_workers", 1, 64),
        ("maximum_header_lines", 1, 100_000),
        ("maximum_header_bytes", 1024, 16 * 1024 * 1024),
        ("maximum_metadata_value_bytes", 1, 1024 * 1024),
    ):
        value = config.get(key)
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not minimum <= value <= maximum
        ):
            raise SeaBASSMetadataAuditError(f"invalid bounded audit setting: {key}")
    contract = config.get("format_contract")
    if not isinstance(contract, Mapping):
        raise SeaBASSMetadataAuditError("SeaBASS format contract is missing")
    allowed = [str(key) for key in contract.get("allowed_value_keys", [])]
    forbidden = [str(key) for key in contract.get("forbidden_value_keys", [])]
    required_family = [str(key) for key in contract.get("required_family_keys", [])]
    if (
        not allowed
        or len(allowed) != len(set(allowed))
        or set(allowed) & set(forbidden)
        or not set(required_family).issubset(allowed)
    ):
        raise SeaBASSMetadataAuditError("unsafe or ambiguous metadata-key contract")
    disposition = config.get("source_disposition")
    required_disposition = {
        "official_single_dataset_identifier_available": False,
        "official_single_version_available": False,
        "official_single_creator_list_available": False,
        "official_single_doi_available": False,
        "mixed_archive_cc_license_claim_allowed": False,
        "experiment_level_provider_mapping_required": True,
        "experiment_level_pi_mapping_required": True,
        "experiment_level_doi_mapping_required": True,
        "local_acquisition_timestamp_required": True,
    }
    if not isinstance(disposition, Mapping) or any(
        disposition.get(key) is not expected
        for key, expected in required_disposition.items()
    ):
        raise SeaBASSMetadataAuditError("unsafe SeaBASS source disposition")


def _load_structure_authority(
    *,
    config: Mapping[str, Any],
    target_structure_dir: Path,
    target_structure_implementation_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    authority = config["target_structure_authority"]
    manifest_path = target_structure_dir / str(authority["manifest_file"])
    parent_path = target_structure_dir / str(authority["parent_structure_file"])
    if _sha256(manifest_path) != authority["manifest_sha256"]:
        raise SeaBASSMetadataAuditError("target-structure manifest hash mismatch")
    if _sha256(parent_path) != authority["parent_structure_sha256"]:
        raise SeaBASSMetadataAuditError("target parent-structure hash mismatch")
    if _sha256(target_structure_implementation_path) != authority[
        "implementation_sha256"
    ]:
        raise SeaBASSMetadataAuditError("target-structure implementation drift")
    manifest = _load_json(manifest_path)
    if (
        manifest.get("audit_id") != authority["audit_id"]
        or manifest.get("status") != authority["status"]
        or manifest.get("implementation_sha256") != authority["implementation_sha256"]
        or manifest.get("artifacts", {}).get("parent_structure", {}).get("sha256")
        != authority["parent_structure_sha256"]
    ):
        raise SeaBASSMetadataAuditError("target-structure authority semantics mismatch")
    source_id = str(config["source_id"])
    format_contract = config["format_contract"]
    accepted_status = str(format_contract["accepted_header_status"])
    selected = [
        row
        for row in _load_jsonl(parent_path)
        if row.get("source_id") == source_id
        and row.get("file_format") == "seabass"
    ]
    for row in selected:
        _canonical_relative_path(
            str(row.get("relative_path", "")),
            prefix=str(format_contract["relative_path_prefix"]),
            suffix=str(format_contract["suffix"]),
        )
        if (
            row.get("header_status") != accepted_status
            or row.get("matches_source_registry_authority") is not True
        ):
            raise SeaBASSMetadataAuditError(
                "selected SeaBASS authority row is ineligible"
            )
    expected = config["expected_counts"]
    if len(selected) != int(expected["parent_files"]):
        raise SeaBASSMetadataAuditError("SeaBASS parent-file count mismatch")
    if sum(int(row["bytes"]) for row in selected) != int(expected["parent_bytes"]):
        raise SeaBASSMetadataAuditError("SeaBASS parent-byte count mismatch")
    relative_paths = [str(row["relative_path"]) for row in selected]
    if len(relative_paths) != len(set(relative_paths)):
        raise SeaBASSMetadataAuditError("duplicate SeaBASS authority path")
    selected.sort(key=lambda row: str(row["relative_path"]))
    selection_sha256 = _json_sha(
        [
            [
                row["relative_path"],
                int(row["bytes"]),
                row["sha256"],
                row["header_raw_sha256"],
                int(row["header_line_count"]),
                int(row["header_bytes"]),
            ]
            for row in selected
        ]
    )
    return selected, manifest, selection_sha256


def _canonical_relative_path(
    relative_path: str, *, prefix: str, suffix: str
) -> PurePosixPath:
    if (
        not relative_path
        or "\\" in relative_path
        or "\x00" in relative_path
        or ":" in relative_path
    ):
        raise SeaBASSMetadataAuditError("non-canonical SeaBASS relative path")
    pure = PurePosixPath(relative_path)
    prefix_path = PurePosixPath(prefix)
    if (
        pure.is_absolute()
        or ".." in pure.parts
        or pure.as_posix() != relative_path
        or pure.parts[: len(prefix_path.parts)] != prefix_path.parts
        or not pure.name.endswith(suffix)
    ):
        raise SeaBASSMetadataAuditError("non-canonical SeaBASS relative path")
    return pure


def _is_reparse_or_symlink(path: Path, path_stat: os.stat_result) -> bool:
    file_attributes = int(getattr(path_stat, "st_file_attributes", 0))
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return path.is_symlink() or bool(file_attributes & reparse_flag)


def _resolve_registered_regular_file(
    source_root: Path, relative: PurePosixPath
) -> tuple[Path, os.stat_result]:
    root_stat = os.lstat(source_root)
    if _is_reparse_or_symlink(source_root, root_stat):
        raise SeaBASSMetadataAuditError("source root is a link or reparse point")
    current = source_root
    final_stat = root_stat
    for index, part in enumerate(relative.parts):
        current = current / part
        final_stat = os.lstat(current)
        if _is_reparse_or_symlink(current, final_stat):
            raise SeaBASSMetadataAuditError(
                f"registered SeaBASS component is a link or reparse point: {relative}"
            )
        is_final = index == len(relative.parts) - 1
        if not is_final and not stat.S_ISDIR(final_stat.st_mode):
            raise SeaBASSMetadataAuditError(
                f"registered SeaBASS parent is not a directory: {relative}"
            )
    if not stat.S_ISREG(final_stat.st_mode):
        raise SeaBASSMetadataAuditError(
            f"registered SeaBASS path is not a regular file: {relative}"
        )
    resolved = current.resolve(strict=True)
    try:
        resolved.relative_to(source_root.resolve(strict=True))
    except ValueError as exc:
        raise SeaBASSMetadataAuditError(
            f"registered SeaBASS path escaped source root: {relative}"
        ) from exc
    return current, final_stat


def _decode_allowed_value(raw: bytes, *, maximum_bytes: int) -> str:
    if len(raw) > maximum_bytes:
        raise SeaBASSMetadataAuditError("allowed SeaBASS metadata value is oversized")
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            value = raw.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - latin-1 decoding cannot fail
        raise AssertionError("latin-1 decoding cannot fail")
    if any(ord(character) < 32 for character in value):
        raise SeaBASSMetadataAuditError(
            "allowed SeaBASS metadata value contains a control character"
        )
    return value


def _parse_header(
    stream: BinaryIO,
    *,
    maximum_header_lines: int,
    maximum_header_bytes: int,
    maximum_metadata_value_bytes: int,
    end_markers: set[bytes],
    allowed_keys: set[str],
    forbidden_keys: set[str],
) -> dict[str, Any]:
    line_count = 0
    byte_count = 0
    raw_digest = hashlib.sha256()
    begin_seen = False
    end_seen = False
    non_header_before_end = False
    duplicate_keys: set[str] = set()
    metadata: dict[str, str] = {}
    forbidden_declared: set[str] = set()
    while line_count < maximum_header_lines and byte_count < maximum_header_bytes:
        remaining = maximum_header_bytes - byte_count
        line = stream.readline(remaining + 1)
        if not line:
            break
        line_count += 1
        byte_count += len(line)
        raw_digest.update(line)
        stripped = line.strip().lstrip(b"\xef\xbb\xbf")
        folded = stripped.lower()
        if line_count == 1:
            begin_seen = folded == b"/begin_header"
            if not begin_seen:
                break
            continue
        if folded in end_markers:
            end_seen = True
            break
        if stripped and not stripped.startswith((b"/", b"!")):
            non_header_before_end = True
            break
        if not stripped.startswith(b"/") or b"=" not in stripped:
            continue
        raw_key, raw_value = stripped[1:].split(b"=", 1)
        try:
            key = raw_key.decode("ascii").strip().lower()
        except UnicodeDecodeError:
            continue
        if key in forbidden_keys:
            forbidden_declared.add(key)
        if key not in allowed_keys:
            continue
        value = _decode_allowed_value(
            raw_value, maximum_bytes=maximum_metadata_value_bytes
        )
        if key in metadata:
            duplicate_keys.add(key)
        else:
            metadata[key] = value
    if byte_count > maximum_header_bytes:
        status = "header_byte_limit_exceeded"
    elif not begin_seen:
        status = "missing_begin_header"
    elif not end_seen:
        status = (
            "non_header_record_before_end_header"
            if non_header_before_end
            else "missing_end_header"
        )
    else:
        status = "parsed_seabass_metadata_header"
    return {
        "status": status,
        "header_line_count": line_count,
        "header_bytes": byte_count,
        "header_raw_sha256": raw_digest.hexdigest(),
        "metadata": metadata,
        "duplicate_keys": sorted(duplicate_keys),
        "forbidden_declared": sorted(forbidden_declared),
    }


def _audit_parent(
    authority: Mapping[str, Any],
    *,
    source_root: Path,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    relative_path = str(authority["relative_path"])
    format_contract = config["format_contract"]
    pure = _canonical_relative_path(
        relative_path,
        prefix=str(format_contract["relative_path_prefix"]),
        suffix=str(format_contract["suffix"]),
    )
    path, path_stat_before = _resolve_registered_regular_file(source_root, pure)
    path_identity_before = (
        path_stat_before.st_dev,
        path_stat_before.st_ino,
        path_stat_before.st_size,
        path_stat_before.st_mtime_ns,
    )
    chunk_bytes = int(config["hash_chunk_bytes"])
    expected_bytes = int(authority["bytes"])
    with path.open("rb") as stream:
        descriptor_before = os.fstat(stream.fileno())
        descriptor_identity_before = (
            descriptor_before.st_dev,
            descriptor_before.st_ino,
            descriptor_before.st_size,
            descriptor_before.st_mtime_ns,
        )
        path_stat_at_open = os.lstat(path)
        path_identity_at_open = (
            path_stat_at_open.st_dev,
            path_stat_at_open.st_ino,
            path_stat_at_open.st_size,
            path_stat_at_open.st_mtime_ns,
        )
        if (
            _is_reparse_or_symlink(path, path_stat_at_open)
            or descriptor_identity_before != path_identity_before
            or path_identity_at_open != path_identity_before
        ):
            raise SeaBASSMetadataAuditError(
                "SeaBASS path identity changed before the open handle was verified"
            )
        digest = hashlib.sha256()
        bytes_hashed = 0
        prefix_limit = int(config["maximum_header_bytes"]) + 1
        captured_prefix = bytearray()
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
            bytes_hashed += len(chunk)
            if len(captured_prefix) < prefix_limit:
                remaining = prefix_limit - len(captured_prefix)
                captured_prefix.extend(chunk[:remaining])
        current_sha256 = digest.hexdigest()
        descriptor_after = os.fstat(stream.fileno())
        descriptor_identity_after = (
            descriptor_after.st_dev,
            descriptor_after.st_ino,
            descriptor_after.st_size,
            descriptor_after.st_mtime_ns,
        )
        descriptor_stable = descriptor_identity_before == descriptor_identity_after
        content_matches_authority = (
            descriptor_stable
            and current_sha256 == authority["sha256"]
            and bytes_hashed == expected_bytes
            and descriptor_before.st_size == expected_bytes
        )
        if content_matches_authority:
            parsed = _parse_header(
                io.BytesIO(bytes(captured_prefix)),
                maximum_header_lines=int(config["maximum_header_lines"]),
                maximum_header_bytes=int(config["maximum_header_bytes"]),
                maximum_metadata_value_bytes=int(
                    config["maximum_metadata_value_bytes"]
                ),
                end_markers={
                    str(value).encode("ascii").lower()
                    for value in format_contract["end_markers"]
                },
                allowed_keys={
                    str(value) for value in format_contract["allowed_value_keys"]
                },
                forbidden_keys={
                    str(value) for value in format_contract["forbidden_value_keys"]
                },
            )
        else:
            parsed = {
                "status": "not_parsed_parent_authority_mismatch",
                "header_line_count": 0,
                "header_bytes": 0,
                "header_raw_sha256": "",
                "metadata": {},
                "duplicate_keys": [],
                "forbidden_declared": [],
            }
    findings: list[dict[str, str]] = []
    if not descriptor_stable:
        findings.append(
            _finding(
                "parent_changed_during_audit",
                relative_path=relative_path,
                detail="open-file identity changed during hash/header audit",
                severity="Critical",
            )
        )
    if current_sha256 != authority["sha256"]:
        findings.append(
            _finding(
                "parent_content_drift",
                relative_path=relative_path,
                detail="current full-file hash differs from frozen authority",
                severity="Critical",
            )
        )
    if bytes_hashed != expected_bytes or descriptor_before.st_size != expected_bytes:
        findings.append(
            _finding(
                "parent_size_drift",
                relative_path=relative_path,
                detail="current full-file byte count differs from frozen authority",
                severity="Critical",
            )
        )
    if parsed["status"] != "parsed_seabass_metadata_header":
        findings.append(
            _finding(
                "metadata_header_not_confirmed",
                relative_path=relative_path,
                detail=f"status={parsed['status']}",
            )
        )
    header_boundary_matches = content_matches_authority and (
        parsed["header_raw_sha256"] == authority["header_raw_sha256"]
        and parsed["header_line_count"] == int(authority["header_line_count"])
        and parsed["header_bytes"] == int(authority["header_bytes"])
    )
    if content_matches_authority and not header_boundary_matches:
        findings.append(
            _finding(
                "header_boundary_authority_mismatch",
                relative_path=relative_path,
                detail="metadata parser boundary differs from frozen structure audit",
                severity="Critical",
            )
        )
    if parsed["duplicate_keys"]:
        findings.append(
            _finding(
                "duplicate_allowed_metadata_key",
                relative_path=relative_path,
                detail="keys=" + ",".join(parsed["duplicate_keys"]),
            )
        )
    if parsed["forbidden_declared"]:
        findings.append(
            _finding(
                "forbidden_metadata_key_declared",
                relative_path=relative_path,
                detail="keys=" + ",".join(parsed["forbidden_declared"]),
            )
        )
    metadata = parsed["metadata"]
    required_family = [
        str(value) for value in config["format_contract"]["required_family_keys"]
    ]
    missing_family = [key for key in required_family if not metadata.get(key, "")]
    if missing_family:
        findings.append(
            _finding(
                "missing_family_metadata",
                relative_path=relative_path,
                detail="keys=" + ",".join(missing_family),
            )
        )
    path_stat_after = os.lstat(path)
    path_identity_after = (
        path_stat_after.st_dev,
        path_stat_after.st_ino,
        path_stat_after.st_size,
        path_stat_after.st_mtime_ns,
    )
    if path_identity_before != path_identity_after:
        findings.append(
            _finding(
                "parent_path_changed_during_audit",
                relative_path=relative_path,
                detail="path identity changed during hash/header audit",
                severity="Critical",
            )
        )
    metadata_trusted = (
        content_matches_authority
        and header_boundary_matches
        and descriptor_stable
        and path_identity_before == path_identity_after
    )
    if not metadata_trusted:
        metadata = {}
    experiment = metadata.get("experiment", "")
    cruise = metadata.get("cruise", "")
    family_id = _json_sha([config["source_id"], experiment, cruise])
    row = {
        "source_id": config["source_id"],
        "relative_path": relative_path,
        "bytes": expected_bytes,
        "sha256": current_sha256 if content_matches_authority else "",
        "matches_target_structure_authority": metadata_trusted,
        "header_raw_sha256": (
            parsed["header_raw_sha256"] if metadata_trusted else ""
        ),
        "experiment": experiment,
        "cruise": cruise,
        "family_id_sha256": family_id,
        "investigators": metadata.get("investigators", ""),
        "affiliations": metadata.get("affiliations", ""),
        "data_type": metadata.get("data_type", ""),
        "received": metadata.get("received", ""),
        "received_present": bool(metadata.get("received", "")),
        "doi_declared": "doi" in parsed["forbidden_declared"],
        "approved_for_modeling": False,
        "blind_or_confirmatory_validation_authority": False,
    }
    return row, findings


def _build_family_rows(file_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in file_rows:
        grouped[(str(row["experiment"]), str(row["cruise"]))].append(row)
    result: list[dict[str, Any]] = []
    for (experiment, cruise), rows in sorted(grouped.items()):
        family_ids = {str(row["family_id_sha256"]) for row in rows}
        if len(family_ids) != 1:
            raise SeaBASSMetadataAuditError("family hash is not deterministic")
        investigator_values = sorted(
            {str(row["investigators"]) for row in rows if row["investigators"]}
        )
        affiliation_values = sorted(
            {str(row["affiliations"]) for row in rows if row["affiliations"]}
        )
        data_type_values = sorted(
            {str(row["data_type"]) for row in rows if row["data_type"]}
        )
        received_values = sorted(
            {str(row["received"]) for row in rows if row["received"]}
        )
        result.append(
            {
                "family_id_sha256": next(iter(family_ids)),
                "experiment": experiment,
                "cruise": cruise,
                "file_count": len(rows),
                "bytes": sum(int(row["bytes"]) for row in rows),
                "investigator_declaration_count": len(investigator_values),
                "investigator_declarations_sha256": _json_sha(investigator_values),
                "affiliation_declaration_count": len(affiliation_values),
                "affiliation_declarations_sha256": _json_sha(affiliation_values),
                "data_type_count": len(data_type_values),
                "data_types": json.dumps(data_type_values, ensure_ascii=False),
                "received_value_count": len(received_values),
                "received_missing_files": sum(
                    not bool(row["received_present"]) for row in rows
                ),
                "official_mapping_status": (
                    "pending_experiment_pi_doi_access_and_overlap_review"
                ),
                "approved_for_modeling": False,
            }
        )
    return result


def _vocabularies(file_rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    return {
        key: sorted({str(row[key]) for row in file_rows if row[key]})
        for key in (
            "experiment",
            "cruise",
            "investigators",
            "affiliations",
            "data_type",
            "received",
        )
    }


def _spreadsheet_safe(value: Any) -> Any:
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _actual_counts(
    file_rows: Sequence[Mapping[str, Any]],
    family_rows: Sequence[Mapping[str, Any]],
    vocabularies: Mapping[str, Sequence[str]],
) -> dict[str, int]:
    return {
        "parent_files": len(file_rows),
        "parent_bytes": sum(int(row["bytes"]) for row in file_rows),
        "experiment_values": len(vocabularies["experiment"]),
        "cruise_values": len(vocabularies["cruise"]),
        "experiment_cruise_pairs": len(family_rows),
        "investigator_declarations": len(vocabularies["investigators"]),
        "affiliation_declarations": len(vocabularies["affiliations"]),
        "data_type_values": len(vocabularies["data_type"]),
        "received_present_files": sum(
            bool(row["received_present"]) for row in file_rows
        ),
        "received_missing_files": sum(
            not bool(row["received_present"]) for row in file_rows
        ),
        "received_values": len(vocabularies["received"]),
        "doi_declared_files": sum(bool(row["doi_declared"]) for row in file_rows),
    }


def run_seabass_metadata_audit(
    *,
    config_path: Path,
    target_structure_dir: Path,
    root_aliases_path: Path,
    output_dir: Path,
    implementation_path: Path,
    target_structure_implementation_path: Path,
) -> dict[str, Any]:
    """Hash parents, then read only approved SeaBASS header metadata fields."""

    config = _load_yaml(config_path)
    _validate_safety_contract(config)
    authority_rows, structure_manifest, selection_sha256 = _load_structure_authority(
        config=config,
        target_structure_dir=target_structure_dir,
        target_structure_implementation_path=target_structure_implementation_path,
    )
    aliases = _load_json(root_aliases_path)
    alias = str(config["source_root_alias"])
    if alias not in aliases:
        raise SeaBASSMetadataAuditError("source root alias is unresolved")
    source_root = Path(str(aliases[alias]))
    if not source_root.is_absolute() or not source_root.is_dir():
        raise SeaBASSMetadataAuditError("source root alias is not a directory")

    def audit(
        row: Mapping[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, str]]]:
        return _audit_parent(row, source_root=source_root, config=config)

    worker_count = min(int(config["max_workers"]), len(authority_rows))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        results = list(executor.map(audit, authority_rows))
    file_rows = sorted((result[0] for result in results), key=lambda row: row["relative_path"])
    findings = [finding for result in results for finding in result[1]]
    family_rows = _build_family_rows(file_rows)
    vocabularies = _vocabularies(file_rows)
    counts = _actual_counts(file_rows, family_rows, vocabularies)
    for key, expected in config["expected_counts"].items():
        if counts.get(str(key)) != int(expected):
            findings.append(
                _finding(
                    "aggregate_contract_mismatch",
                    relative_path="",
                    detail=(
                        f"metric={key};expected={int(expected)};"
                        f"actual={counts.get(str(key))}"
                    ),
                )
            )
    findings.sort(
        key=lambda row: (
            row["severity"],
            row["kind"],
            row["relative_path"],
            row["detail"],
        )
    )
    if output_dir.exists():
        raise SeaBASSMetadataAuditError("refusing to overwrite an existing output directory")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.with_name(f".{output_dir.name}.staging-{os.getpid()}")
    if staging_dir.exists():
        raise SeaBASSMetadataAuditError("staging output directory already exists")
    staging_dir.mkdir()
    paths = {
        "file_metadata": staging_dir / "seabass_file_metadata.jsonl",
        "source_families": staging_dir / "seabass_experiment_cruise_families.csv",
        "vocabularies": staging_dir / "seabass_metadata_vocabularies.json",
        "findings": staging_dir / "findings.csv",
        "manifest": staging_dir / "seabass_metadata_audit_manifest.json",
    }
    _write_jsonl(paths["file_metadata"], file_rows)
    _write_csv(
        paths["source_families"],
        [
            {key: _spreadsheet_safe(value) for key, value in row.items()}
            for row in family_rows
        ],
        [
            "family_id_sha256",
            "experiment",
            "cruise",
            "file_count",
            "bytes",
            "investigator_declaration_count",
            "investigator_declarations_sha256",
            "affiliation_declaration_count",
            "affiliation_declarations_sha256",
            "data_type_count",
            "data_types",
            "received_value_count",
            "received_missing_files",
            "official_mapping_status",
            "approved_for_modeling",
        ],
    )
    _write_json(paths["vocabularies"], vocabularies)
    _write_csv(
        paths["findings"],
        findings,
        ["severity", "kind", "relative_path", "detail"],
    )
    blocking = sum(
        row["severity"] in {"Critical", "Important"} for row in findings
    )
    artifacts = {
        key: {"path": path.name, "sha256": _sha256(path)}
        for key, path in paths.items()
        if key != "manifest"
    }
    manifest = {
        "schema_version": 1,
        "audit_id": config["audit_id"],
        "source_id": config["source_id"],
        "status": (
            "passed_metadata_decomposition_only" if blocking == 0 else "blocked"
        ),
        "config_sha256": _sha256(config_path),
        "implementation_sha256": _sha256(implementation_path),
        "target_structure_manifest_sha256": config[
            "target_structure_authority"
        ]["manifest_sha256"],
        "target_parent_structure_sha256": config[
            "target_structure_authority"
        ]["parent_structure_sha256"],
        "target_structure_implementation_sha256": structure_manifest[
            "implementation_sha256"
        ],
        "selected_parent_authority_sha256": selection_sha256,
        "counts": {
            **counts,
            "findings": len(findings),
            "blocking_findings": blocking,
        },
        "source_disposition": dict(config["source_disposition"]),
        "declarations": {
            "all_selected_parent_files_rehashed": all(
                bool(row["matches_target_structure_authority"]) for row in file_rows
            ),
            "raw_bytes_hashed_opaquely": True,
            "header_metadata_parsed": True,
            "allowed_header_value_keys": list(
                config["format_contract"]["allowed_value_keys"]
            ),
            "target_data_rows_parsed": False,
            "target_values_read": False,
            "scientific_arrays_indexed": False,
            "files_moved_or_deleted": False,
            "scientific_resolution_changed": False,
            "approved_for_modeling": False,
            "blind_or_confirmatory_validation_authority_created": False,
            "cpu_parallelism_changed_scientific_scope": False,
            "single_dataset_doi_or_license_inferred": False,
        },
        "artifacts": artifacts,
    }
    _write_json(paths["manifest"], manifest)
    staging_dir.replace(output_dir)
    return manifest


__all__ = ["SeaBASSMetadataAuditError", "run_seabass_metadata_audit"]
