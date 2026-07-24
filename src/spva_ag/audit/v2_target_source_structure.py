"""Hash-bound target-source structure audit with a strict no-value-read boundary."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import stat
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterable, Mapping, Sequence

import yaml


class TargetSourceStructureError(RuntimeError):
    """Raised when target structure authorities or safety switches are invalid."""


ALLOWED_CANDIDATE_TARGET_DELEGATIONS = {
    "clivar_doc_20220722": "dedicated_clivar_private_sample_lineage"
}


def _sha256(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise TargetSourceStructureError(f"invalid YAML authority: {path.name}")
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TargetSourceStructureError(f"invalid JSON authority: {path.name}")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _decode_header(raw: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise AssertionError("latin-1 decoding cannot fail")


def _safe_fields(raw: bytes, delimiter: str) -> tuple[list[str], str]:
    if not raw:
        return [], "missing_header_record"
    text, encoding = _decode_header(raw.rstrip(b"\r\n"))
    try:
        fields = next(csv.reader([text], delimiter=delimiter, strict=True))
    except csv.Error:
        return [], "malformed_header"
    normalized = [field.strip() for field in fields]
    if not normalized or any(not field for field in normalized):
        return [], "empty_header_field"
    if any(
        any(ord(character) < 32 and character != "\t" for character in field)
        for field in normalized
    ):
        return [], "control_character_in_header"
    folded = [field.casefold() for field in normalized]
    if len(folded) != len(set(folded)):
        return [], "duplicate_header_field"
    return normalized, f"parsed_{encoding}"


def _hash_remainder(stream: BinaryIO, digest: Any, *, chunk_bytes: int) -> int:
    counted = 0
    for chunk in iter(lambda: stream.read(chunk_bytes), b""):
        digest.update(chunk)
        counted += len(chunk)
    return counted


def _parse_first_line_table_header(
    stream: BinaryIO,
    *,
    delimiter: str,
    maximum_header_bytes: int,
    required_fields: Sequence[str],
) -> dict[str, Any]:
    first = stream.readline(maximum_header_bytes + 1)
    if len(first) > maximum_header_bytes or (first and not first.endswith(b"\n")):
        fields, header_status = [], "header_byte_limit_or_line_terminator_failure"
    else:
        fields, header_status = _safe_fields(first, delimiter)
    if fields and not set(required_fields).issubset(fields):
        fields, header_status = [], "required_header_fields_missing"
    return {
        "header_status": header_status,
        "header_line_count": 1 if first else 0,
        "header_bytes": len(first),
        "header_raw_sha256": hashlib.sha256(first).hexdigest(),
        "field_count": len(fields),
        "fields_sha256": _json_sha(fields) if fields else "",
        "fields": fields,
        "header_key_count": 0,
        "header_keys_sha256": "",
    }


def _parse_pangaea_header(
    stream: BinaryIO,
    *,
    maximum_header_lines: int,
    maximum_header_bytes: int,
    preamble_magic: bytes,
) -> dict[str, Any]:
    lines = 0
    header_bytes = 0
    ended_metadata = False
    preamble_confirmed = False
    table_header = b""
    while lines < maximum_header_lines and header_bytes < maximum_header_bytes:
        remaining = maximum_header_bytes - header_bytes
        line = stream.readline(remaining + 1)
        if not line:
            break
        lines += 1
        header_bytes += len(line)
        if not ended_metadata:
            if lines == 1:
                preamble_confirmed = line.startswith(preamble_magic)
            if b"*/" in line:
                ended_metadata = True
            continue
        table_header = line
        break
    if header_bytes > maximum_header_bytes:
        status = "header_byte_limit_exceeded"
        fields = []
    elif not preamble_confirmed:
        status = "pangaea_preamble_magic_mismatch"
        fields = []
    elif not ended_metadata:
        status = "missing_metadata_terminator"
        fields = []
    elif not table_header:
        status = "missing_table_header"
        fields = []
    else:
        fields, parsed = _safe_fields(table_header, "\t")
        status = parsed
    return {
        "header_status": status,
        "header_line_count": lines,
        "header_bytes": header_bytes,
        "header_raw_sha256": hashlib.sha256(table_header).hexdigest(),
        "field_count": len(fields),
        "fields_sha256": _json_sha(fields) if fields else "",
        "fields": fields,
        "header_key_count": 0,
        "header_keys_sha256": "",
    }


def _parse_seabass_line(line: bytes) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped.startswith(b"/") or b"=" not in stripped:
        return None
    raw_key, raw_value = stripped[1:].split(b"=", 1)
    key = raw_key.decode("ascii", errors="ignore").strip().lower()
    value, _ = _decode_header(raw_value)
    return key, value.strip()


def _split_seabass_header_list(value: str) -> list[str]:
    """Split SeaBASS /fields and /units, which are comma-delimited metadata."""

    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_seabass_header(
    stream: BinaryIO,
    *,
    maximum_header_lines: int,
    maximum_header_bytes: int,
    end_markers: Sequence[bytes],
) -> dict[str, Any]:
    lines = 0
    header_bytes = 0
    begin_seen = False
    end_seen = False
    end_marker = ""
    non_header_before_end = False
    metadata: dict[str, str] = {}
    raw_header_digest = hashlib.sha256()
    while lines < maximum_header_lines and header_bytes < maximum_header_bytes:
        remaining = maximum_header_bytes - header_bytes
        line = stream.readline(remaining + 1)
        if not line:
            break
        raw_header_digest.update(line)
        lines += 1
        header_bytes += len(line)
        stripped = line.strip().lstrip(b"\xef\xbb\xbf").lower()
        if lines == 1 and stripped == b"/begin_header":
            begin_seen = True
            continue
        if lines == 1:
            break
        if stripped in end_markers:
            end_seen = True
            end_marker = stripped.decode("ascii")
            break
        if stripped and not stripped.startswith((b"/", b"!")):
            non_header_before_end = True
            break
        parsed = _parse_seabass_line(line)
        if parsed is not None:
            key, value = parsed
            metadata[key] = value
    delimiter = metadata.get("delimiter", "comma")
    fields = _split_seabass_header_list(metadata.get("fields", ""))
    units = _split_seabass_header_list(metadata.get("units", ""))
    if header_bytes > maximum_header_bytes:
        status = "header_byte_limit_exceeded"
        fields = []
        units = []
    elif not begin_seen:
        status = "missing_begin_header"
        fields = []
        units = []
    elif not end_seen:
        status = (
            "non_header_record_before_end_header"
            if non_header_before_end
            else "missing_end_header"
        )
    elif metadata.get("units") == metadata.get("missing") and fields:
        status = "units_unavailable_sentinel"
        units = []
    elif not fields:
        status = "missing_fields_metadata"
    elif len(fields) != len(units):
        status = "field_unit_count_mismatch"
    else:
        status = "parsed_seabass_header"
    keys = sorted(metadata)
    return {
        "header_status": status,
        "header_line_count": lines,
        "header_bytes": header_bytes,
        "header_raw_sha256": raw_header_digest.hexdigest(),
        "field_count": len(fields),
        "fields_sha256": _json_sha(fields) if fields else "",
        "fields": fields,
        "unit_count": len(units),
        "units_sha256": _json_sha(units) if units else "",
        "units": units,
        "header_key_count": len(keys),
        "header_keys_sha256": _json_sha(keys),
        "header_keys": keys,
        "delimiter": delimiter,
        "end_marker": end_marker,
        "missing_declared": "missing" in metadata,
        "doi_declared": "doi" in metadata,
        "experiment_declared": "experiment" in metadata,
        "cruise_declared": "cruise" in metadata,
    }


def _member_kind(
    name: str,
    is_dir: bool,
    *,
    notes_members: Mapping[str, str],
    headerless_members: set[str],
) -> str:
    if is_dir:
        return "directory"
    basename = PurePosixPath(name.replace("\\", "/")).name
    if basename == ".DS_Store":
        return "metadata_ds_store"
    if name in notes_members:
        return "metadata_notes"
    if name in headerless_members:
        return "candidate_text_spectrum_headerless"
    if basename.lower().endswith(".txt"):
        return "candidate_text_spectrum_headered"
    return "unexpected_member"


def _audit_zip(
    stream: BinaryIO,
    *,
    source_id: str,
    relative_path: str,
    chunk_bytes: int,
    text_member_magic: bytes,
    maximum_header_bytes: int,
    maximum_member_uncompressed_bytes: int,
    maximum_compression_ratio: float,
    notes_members: Mapping[str, str],
    headerless_members: set[str],
    access_incident_members: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    with zipfile.ZipFile(stream) as archive:
        seen_names: set[str] = set()
        seen_casefolded: set[str] = set()
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            kind = _member_kind(
                name,
                info.is_dir(),
                notes_members=notes_members,
                headerless_members=headerless_members,
            )
            pure_name = PurePosixPath(name)
            unsafe_name = pure_name.is_absolute() or ".." in pure_name.parts
            duplicate = name in seen_names or name.casefold() in seen_casefolded
            seen_names.add(name)
            seen_casefolded.add(name.casefold())
            encrypted = bool(info.flag_bits & 0x1)
            unix_mode = (info.external_attr >> 16) & 0xFFFF
            symlink = stat.S_ISLNK(unix_mode)
            unsupported_compression = info.compress_type not in {
                zipfile.ZIP_STORED,
                zipfile.ZIP_DEFLATED,
            }
            oversized = info.file_size > maximum_member_uncompressed_bytes
            compression_ratio = info.file_size / max(info.compress_size, 1)
            ratio_exceeded = compression_ratio > maximum_compression_ratio
            if (
                unsafe_name
                or duplicate
                or encrypted
                or symlink
                or unsupported_compression
                or oversized
                or ratio_exceeded
            ):
                findings.append(
                    _finding(
                        "unsafe_archive_member",
                        source_id=source_id,
                        relative_path=relative_path,
                        detail=(
                            f"member={name};unsafe_name={unsafe_name};duplicate={duplicate};"
                            f"encrypted={encrypted};symlink={symlink};"
                            f"unsupported_compression={unsupported_compression};"
                            f"oversized={oversized};ratio_exceeded={ratio_exceeded}"
                        ),
                        severity="Critical",
                    )
                )
                continue
            if info.is_dir():
                rows.append(
                    {
                        "source_id": source_id,
                        "parent_relative_path": relative_path,
                        "member_path": name,
                        "member_kind": kind,
                        "bytes": 0,
                        "compressed_bytes": 0,
                        "expected_crc32": f"{info.CRC:08x}",
                        "computed_crc32": "00000000",
                        "sha256": hashlib.sha256(b"").hexdigest(),
                        "header_status": "not_applicable_directory",
                        "header_raw_sha256": "",
                        "field_count": 0,
                        "fields_sha256": "",
                        "registered_pre_final_target_access_incident": False,
                        "blind_or_confirmatory_validation_eligible": False,
                    }
                )
                continue
            digest = hashlib.sha256()
            crc = 0
            counted = 0
            first = b""
            with archive.open(info, "r") as stream:
                if kind in {"candidate_text_spectrum_headered", "metadata_notes"}:
                    first = stream.readline(maximum_header_bytes + 1)
                    digest.update(first)
                    crc = zlib.crc32(first, crc)
                    counted += len(first)
                for chunk in iter(lambda: stream.read(chunk_bytes), b""):
                    digest.update(chunk)
                    crc = zlib.crc32(chunk, crc)
                    counted += len(chunk)
            if kind == "candidate_text_spectrum_headered":
                if len(first) > maximum_header_bytes:
                    parsed = "text_member_header_byte_limit_exceeded"
                else:
                    parsed = (
                        "confirmed_spectrasuite_magic"
                        if first.rstrip(b"\r\n") == text_member_magic
                        else "text_member_magic_mismatch"
                    )
                fields: list[str] = []
            elif kind == "metadata_notes":
                expected_magic = str(notes_members[name]).encode("ascii")
                parsed = (
                    "confirmed_notes_magic"
                    if first.rstrip(b"\r\n") == expected_magic
                    else "notes_magic_mismatch"
                )
                fields = []
            elif kind == "candidate_text_spectrum_headerless":
                parsed = "opaque_hash_only_registered_headerless_spectrum"
                fields = []
            else:
                parsed = "not_parsed_metadata_member"
                fields = []
            row = {
                "source_id": source_id,
                "parent_relative_path": relative_path,
                "member_path": name,
                "member_kind": kind,
                "bytes": counted,
                "compressed_bytes": info.compress_size,
                "expected_crc32": f"{info.CRC:08x}",
                "computed_crc32": f"{crc & 0xFFFFFFFF:08x}",
                "sha256": digest.hexdigest(),
                "header_status": parsed,
                "header_raw_sha256": hashlib.sha256(first).hexdigest() if first else "",
                "field_count": len(fields),
                "fields_sha256": _json_sha(fields) if fields else "",
                "registered_pre_final_target_access_incident": (
                    name in access_incident_members
                ),
                "blind_or_confirmatory_validation_eligible": False,
            }
            rows.append(row)
            if counted != info.file_size:
                findings.append(
                    _finding(
                        "archive_member_size_mismatch",
                        source_id=source_id,
                        relative_path=relative_path,
                        detail=f"member={name};expected={info.file_size};actual={counted}",
                    )
                )
            if row["computed_crc32"] != row["expected_crc32"]:
                findings.append(
                    _finding(
                        "archive_member_crc_mismatch",
                        source_id=source_id,
                        relative_path=relative_path,
                        detail=f"member={name}",
                    )
                )
            if kind == "unexpected_member":
                findings.append(
                    _finding(
                        "unexpected_archive_member",
                        source_id=source_id,
                        relative_path=relative_path,
                        detail=f"member={name}",
                    )
                )
            if (
                kind == "candidate_text_spectrum_headered"
                and parsed != "confirmed_spectrasuite_magic"
            ):
                findings.append(
                    _finding(
                        "archive_member_header_not_confirmed",
                        source_id=source_id,
                        relative_path=relative_path,
                        detail=f"member={name};status={parsed}",
                    )
                )
            if kind == "metadata_notes" and parsed != "confirmed_notes_magic":
                findings.append(
                    _finding(
                        "archive_notes_magic_not_confirmed",
                        source_id=source_id,
                        relative_path=relative_path,
                        detail=f"member={name};status={parsed}",
                    )
                )
    return rows, findings


def _finding(
    kind: str,
    *,
    source_id: str,
    relative_path: str,
    detail: str,
    severity: str = "Important",
) -> dict[str, str]:
    return {
        "severity": severity,
        "kind": kind,
        "source_id": source_id,
        "relative_path": relative_path,
        "detail": detail,
    }


def _format_for_row(row: Mapping[str, str], config: Mapping[str, Any]) -> str:
    source_id = row["source_id"]
    relative_path = row["relative_path"]
    contracts = config["format_contracts"]
    if source_id in set(contracts["bco_csv_required_fields"]):
        return "bco_csv"
    if source_id == contracts["bco_zip_source_id"]:
        return "bco_zip"
    if source_id == contracts["nomad_seabass_source_id"]:
        return "seabass"
    if source_id.startswith(str(contracts["pangaea_source_prefix"])):
        return "pangaea_tsv"
    if source_id == contracts["seabass_archive_source_id"]:
        if relative_path in set(contracts["seabass_metadata_csv_paths"]):
            return "seabass_metadata_csv"
        if relative_path.endswith(".sb"):
            return "seabass"
    raise TargetSourceStructureError(
        f"no exact target format contract for {source_id}:{relative_path}"
    )


def _is_reparse_or_symlink(path: Path, path_stat: os.stat_result) -> bool:
    file_attributes = int(getattr(path_stat, "st_file_attributes", 0))
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return path.is_symlink() or bool(file_attributes & reparse_flag)


def _resolve_registered_regular_file(
    source_root: Path,
    relative: PurePosixPath,
) -> tuple[Path, os.stat_result]:
    root_stat = os.lstat(source_root)
    if _is_reparse_or_symlink(source_root, root_stat):
        raise TargetSourceStructureError("source root is a link or reparse point")
    current = source_root
    final_stat = root_stat
    for index, part in enumerate(relative.parts):
        current = current / part
        final_stat = os.lstat(current)
        if _is_reparse_or_symlink(current, final_stat):
            raise TargetSourceStructureError(
                f"registered target component is a link or reparse point: {relative}"
            )
        is_final = index == len(relative.parts) - 1
        if not is_final and not stat.S_ISDIR(final_stat.st_mode):
            raise TargetSourceStructureError(
                f"registered target parent is not a directory: {relative}"
            )
    if not stat.S_ISREG(final_stat.st_mode):
        raise TargetSourceStructureError(
            f"registered target path is not a regular file: {relative}"
        )
    resolved = current.resolve(strict=True)
    try:
        resolved.relative_to(source_root.resolve(strict=True))
    except ValueError as exc:
        raise TargetSourceStructureError(
            f"registered target path escaped source root: {relative}"
        ) from exc
    return current, final_stat


def _unparsed_header(status: str) -> dict[str, Any]:
    return {
        "header_status": status,
        "header_line_count": 0,
        "header_bytes": 0,
        "header_raw_sha256": "",
        "field_count": 0,
        "fields_sha256": "",
        "fields": [],
        "header_key_count": 0,
        "header_keys_sha256": "",
    }


def _audit_parent(
    row: Mapping[str, str],
    *,
    source_root: Path,
    config: Mapping[str, Any],
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    relative_path = row["relative_path"]
    pure = PurePosixPath(relative_path)
    if pure.is_absolute() or ".." in pure.parts:
        raise TargetSourceStructureError(f"unsafe relative path: {relative_path}")
    path, link_stat = _resolve_registered_regular_file(source_root, pure)
    identity_before = (
        link_stat.st_dev,
        link_stat.st_ino,
        link_stat.st_size,
        link_stat.st_mtime_ns,
    )
    source_id = row["source_id"]
    file_format = _format_for_row(row, config)
    chunk_bytes = int(config["hash_chunk_bytes"])
    max_lines = int(config["maximum_header_lines"])
    max_bytes = int(config["maximum_header_bytes"])
    expected_bytes = int(row["bytes"])
    archive_rows: list[dict[str, Any]] = []
    archive_findings: list[dict[str, Any]] = []
    with path.open("rb") as stream:
        descriptor_before = os.fstat(stream.fileno())
        digest = hashlib.sha256()
        total = _hash_remainder(stream, digest, chunk_bytes=chunk_bytes)
        current_sha256 = digest.hexdigest()
        content_matches_authority = (
            current_sha256 == row["sha256"]
            and total == expected_bytes
            and descriptor_before.st_size == expected_bytes
        )
        if content_matches_authority:
            stream.seek(0)
            if file_format in {"bco_csv", "seabass_metadata_csv"}:
                required_fields = (
                    config["format_contracts"]["bco_csv_required_fields"][source_id]
                    if file_format == "bco_csv"
                    else []
                )
                header = _parse_first_line_table_header(
                    stream,
                    delimiter=",",
                    maximum_header_bytes=max_bytes,
                    required_fields=required_fields,
                )
            elif file_format == "pangaea_tsv":
                header = _parse_pangaea_header(
                    stream,
                    maximum_header_lines=max_lines,
                    maximum_header_bytes=max_bytes,
                    preamble_magic=str(
                        config["format_contracts"]["pangaea_preamble_magic"]
                    ).encode("ascii"),
                )
            elif file_format == "seabass":
                header = _parse_seabass_header(
                    stream,
                    maximum_header_lines=max_lines,
                    maximum_header_bytes=max_bytes,
                    end_markers=[
                        str(marker).encode("ascii")
                        for marker in config["format_contracts"][
                            "seabass_end_markers"
                        ]
                    ],
                )
            elif file_format == "bco_zip":
                header = _unparsed_header("archive_parent_opaque_hash")
                archive_contract = config["archive_contracts"][source_id]
                archive_rows, archive_findings = _audit_zip(
                    stream,
                    source_id=source_id,
                    relative_path=relative_path,
                    chunk_bytes=chunk_bytes,
                    text_member_magic=str(
                        config["format_contracts"]["bco_zip_text_member_magic"]
                    ).encode("ascii"),
                    maximum_header_bytes=max_bytes,
                    maximum_member_uncompressed_bytes=int(
                        archive_contract["maximum_member_uncompressed_bytes"]
                    ),
                    maximum_compression_ratio=float(
                        archive_contract["maximum_compression_ratio"]
                    ),
                    notes_members={
                        str(name): str(magic)
                        for name, magic in config["format_contracts"][
                            "bco_zip_notes_members"
                        ].items()
                    },
                    headerless_members={
                        str(name)
                        for name in config["format_contracts"][
                            "bco_zip_headerless_spectrum_members"
                        ]
                    },
                    access_incident_members={
                        str(member)
                        for incident in config["registered_access_incidents"]
                        if incident["source_id"] == source_id
                        for member in incident["affected_archive_members"]
                    },
                )
            else:
                raise AssertionError(file_format)
        else:
            header = _unparsed_header("not_parsed_parent_authority_mismatch")
        descriptor_after = os.fstat(stream.fileno())
    result = {
        "sha256": current_sha256,
        "bytes_hashed": total,
        **header,
    }
    descriptor_identity_before = (
        descriptor_before.st_dev,
        descriptor_before.st_ino,
        descriptor_before.st_size,
        descriptor_before.st_mtime_ns,
    )
    descriptor_identity_after = (
        descriptor_after.st_dev,
        descriptor_after.st_ino,
        descriptor_after.st_size,
        descriptor_after.st_mtime_ns,
    )
    if descriptor_identity_before != descriptor_identity_after:
        archive_findings.append(
            _finding(
                "parent_changed_during_audit",
                source_id=source_id,
                relative_path=relative_path,
                detail="open-file identity changed during hash/header audit",
                severity="Critical",
            )
        )
    findings: list[dict[str, Any]] = list(archive_findings)
    if path.stat().st_size != expected_bytes or result["bytes_hashed"] != expected_bytes:
        findings.append(
            _finding(
                "parent_size_mismatch",
                source_id=source_id,
                relative_path=relative_path,
                detail=(
                    f"authority={expected_bytes};stat={path.stat().st_size};"
                    f"hashed={result['bytes_hashed']}"
                ),
            )
        )
    if result["sha256"] != row["sha256"]:
        findings.append(
            _finding(
                "parent_content_drift",
                source_id=source_id,
                relative_path=relative_path,
                detail=f"expected={row['sha256']};actual={result['sha256']}",
                severity="Critical",
            )
        )
    accepted_status = {
        "bco_csv": {"parsed_utf-8-sig", "parsed_latin-1"},
        "pangaea_tsv": {"parsed_utf-8-sig", "parsed_latin-1"},
        "seabass": {"parsed_seabass_header"},
        "seabass_metadata_csv": {"parsed_utf-8-sig", "parsed_latin-1"},
        "bco_zip": {"archive_parent_opaque_hash"},
    }[file_format]
    registered_anomaly = config.get("registered_header_anomalies", {}).get(
        relative_path
    )
    registered_anomaly_matched = False
    if registered_anomaly is not None:
        registered_anomaly_matched = (
            registered_anomaly.get("source_id") == source_id
            and registered_anomaly.get("status") == result["header_status"]
            and int(registered_anomaly.get("required_field_count", -1))
            == int(result["field_count"])
            and registered_anomaly.get("approved_for_modeling") is False
        )
        if registered_anomaly_matched:
            accepted_status = set(accepted_status) | {result["header_status"]}
        else:
            findings.append(
                _finding(
                    "registered_header_anomaly_mismatch",
                    source_id=source_id,
                    relative_path=relative_path,
                    detail=(
                        f"expected_status={registered_anomaly.get('status')};"
                        f"actual_status={result['header_status']};"
                        f"expected_field_count={registered_anomaly.get('required_field_count')};"
                        f"actual_field_count={result['field_count']}"
                    ),
                )
            )
    if result["header_status"] not in accepted_status:
        findings.append(
            _finding(
                "parent_header_not_confirmed",
                source_id=source_id,
                relative_path=relative_path,
                detail=f"format={file_format};status={result['header_status']}",
            )
        )
    link_stat_after = os.lstat(path)
    identity_after = (
        link_stat_after.st_dev,
        link_stat_after.st_ino,
        link_stat_after.st_size,
        link_stat_after.st_mtime_ns,
    )
    if identity_before != identity_after:
        findings.append(
            _finding(
                "parent_path_changed_during_audit",
                source_id=source_id,
                relative_path=relative_path,
                detail="path identity changed during hash/header audit",
                severity="Critical",
            )
        )
    classification = (
        "metadata_only_not_target_data"
        if file_format == "seabass_metadata_csv"
        else "candidate_target_structure_only_pending_all_value_qc_and_source_approval"
    )
    parent = {
        "source_id": source_id,
        "relative_path": relative_path,
        "file_format": file_format,
        "classification": classification,
        "bytes": expected_bytes,
        "sha256": result["sha256"],
        "matches_source_registry_authority": (
            result["sha256"] == row["sha256"] and result["bytes_hashed"] == expected_bytes
        ),
        "header_status": result["header_status"],
        "header_line_count": result["header_line_count"],
        "header_bytes": result["header_bytes"],
        "header_raw_sha256": result["header_raw_sha256"],
        "field_count": result["field_count"],
        "fields_sha256": result["fields_sha256"],
        "header_key_count": result.get("header_key_count", 0),
        "header_keys_sha256": result.get("header_keys_sha256", ""),
        "unit_count": result.get("unit_count", 0),
        "units_sha256": result.get("units_sha256", ""),
        "delimiter": result.get("delimiter", ""),
        "end_marker": result.get("end_marker", ""),
        "missing_declared": result.get("missing_declared", False),
        "doi_declared": result.get("doi_declared", False),
        "experiment_declared": result.get("experiment_declared", False),
        "cruise_declared": result.get("cruise_declared", False),
        "approved_for_modeling": False,
        "registered_header_anomaly": registered_anomaly_matched,
        "registered_pre_final_target_access_incident_members": sum(
            len(incident["affected_archive_members"])
            for incident in config["registered_access_incidents"]
            if incident["source_id"] == source_id
        ),
        "blind_or_confirmatory_validation_authority": False,
    }
    signature = {
        "source_id": source_id,
        "file_format": file_format,
        "header_status": result["header_status"],
        "fields_sha256": result["fields_sha256"],
        "field_count": result["field_count"],
        "fields": result.get("fields", []),
        "units_sha256": result.get("units_sha256", ""),
        "unit_count": result.get("unit_count", 0),
        "units": result.get("units", []),
        "header_keys_sha256": result.get("header_keys_sha256", ""),
        "header_key_count": result.get("header_key_count", 0),
        "header_keys": result.get("header_keys", []),
        "delimiter": result.get("delimiter", ""),
        "end_marker": result.get("end_marker", ""),
    }
    return parent, signature, archive_rows, findings


def _validate_safety_contract(config: Mapping[str, Any]) -> None:
    required = {
        "rehash_current_parent_files": True,
        "rehash_archive_members": True,
        "raw_bytes_may_be_hashed_opaquely": True,
        "target_values_may_be_read": False,
        "target_data_rows_may_be_parsed": False,
        "header_metadata_may_be_parsed": True,
        "files_may_be_moved_or_deleted": False,
        "approved_for_modeling": False,
    }
    for key, expected in required.items():
        if config.get(key) is not expected:
            raise TargetSourceStructureError(f"unsafe target audit switch: {key}")
    for key, minimum, maximum in (
        ("hash_chunk_bytes", 64 * 1024, 64 * 1024 * 1024),
        ("max_workers", 1, 64),
        ("maximum_header_lines", 1, 100_000),
        ("maximum_header_bytes", 1024, 16 * 1024 * 1024),
    ):
        value = config.get(key)
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not minimum <= value <= maximum
        ):
            raise TargetSourceStructureError(f"invalid bounded audit setting: {key}")
    incidents = config.get("registered_access_incidents")
    if not isinstance(incidents, list):
        raise TargetSourceStructureError("registered access incident ledger is missing")
    incident_members: set[str] = set()
    incident_ids: set[str] = set()
    expected_archive_source = config["format_contracts"]["bco_zip_source_id"]
    for incident in incidents:
        required_incident = {
            "occurred_before_final_valid_audit": True,
            "target_values_exposed_to_operator_or_agent": True,
            "values_retained_in_final_artifacts": False,
            "used_for_selection_training_or_evaluation": False,
            "blind_or_confirmatory_validation_eligible": False,
        }
        if not isinstance(incident, Mapping) or any(
            incident.get(key) is not expected
            for key, expected in required_incident.items()
        ):
            raise TargetSourceStructureError("unsafe or incomplete access incident record")
        incident_id = str(incident.get("incident_id", "")).strip()
        if not incident_id or incident_id in incident_ids:
            raise TargetSourceStructureError("access incident ID is empty or duplicated")
        incident_ids.add(incident_id)
        if incident.get("source_id") != expected_archive_source:
            raise TargetSourceStructureError(
                "access incident source differs from the exact archive source"
            )
        if not str(incident.get("scope", "")).strip():
            raise TargetSourceStructureError("access incident scope is empty")
        members = incident.get("affected_archive_members")
        if not isinstance(members, list) or not members:
            raise TargetSourceStructureError("access incident lacks exact member paths")
        for member in members:
            normalized = str(member)
            if normalized in incident_members:
                raise TargetSourceStructureError("duplicate access-incident member path")
            incident_members.add(normalized)
    headerless = {
        str(member)
        for member in config["format_contracts"][
            "bco_zip_headerless_spectrum_members"
        ]
    }
    if incident_members != headerless:
        raise TargetSourceStructureError(
            "access incident members differ from exact headerless-member quarantine"
        )


def _load_registry_authority(
    *,
    config: Mapping[str, Any],
    source_registry_dir: Path,
    source_registry_config_path: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    if _sha256(source_registry_config_path) != config[
        "expected_source_registry_config_sha256"
    ]:
        raise TargetSourceStructureError("tracked source-registry config hash mismatch")
    manifest_path = source_registry_dir / "source_registry_manifest.json"
    if _sha256(manifest_path) != config["expected_source_registry_manifest_sha256"]:
        raise TargetSourceStructureError("source-registry manifest hash mismatch")
    manifest = _load_json(manifest_path)
    if manifest.get("status") != "mapping_complete_metadata_verification_pending":
        raise TargetSourceStructureError("source-registry authority has unsafe status")
    if manifest.get("registry_sha256") != config[
        "expected_source_registry_config_sha256"
    ]:
        raise TargetSourceStructureError("source-registry manifest config hash mismatch")
    if manifest.get("inventory_fingerprint") != config[
        "expected_inventory_fingerprint"
    ]:
        raise TargetSourceStructureError("source-registry inventory fingerprint mismatch")
    map_meta = manifest.get("artifacts", {}).get("source_file_map", {})
    summary_meta = manifest.get("artifacts", {}).get("source_summary", {})
    if map_meta.get("sha256") != config["expected_source_file_map_sha256"]:
        raise TargetSourceStructureError("source-file-map manifest hash mismatch")
    if summary_meta.get("sha256") != config["expected_source_summary_sha256"]:
        raise TargetSourceStructureError("source-summary manifest hash mismatch")
    map_path = source_registry_dir / str(map_meta.get("path", ""))
    summary_path = source_registry_dir / str(summary_meta.get("path", ""))
    if _sha256(map_path) != config["expected_source_file_map_sha256"]:
        raise TargetSourceStructureError("source-file-map bytes changed")
    if _sha256(summary_path) != config["expected_source_summary_sha256"]:
        raise TargetSourceStructureError("source-summary bytes changed")
    with map_path.open(encoding="utf-8", newline="") as stream:
        map_rows = [dict(row) for row in csv.DictReader(stream)]
    with summary_path.open(encoding="utf-8", newline="") as stream:
        summary_rows = [dict(row) for row in csv.DictReader(stream)]
    return map_rows, summary_rows, manifest


def _partition_candidate_targets(
    *,
    config: Mapping[str, Any],
    summary_rows: Sequence[Mapping[str, str]],
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Separate generic targets from explicitly delegated source-specific audits."""

    all_targets = [
        dict(row) for row in summary_rows if row["data_role"] == "candidate_target"
    ]
    expected_delegations = {
        str(source_id): str(route)
        for source_id, route in config.get(
            "delegated_candidate_target_sources", {}
        ).items()
    }
    if "delegated_candidate_target_sources" in config and (
        expected_delegations != ALLOWED_CANDIDATE_TARGET_DELEGATIONS
    ):
        raise TargetSourceStructureError(
            "candidate-target audit delegation policy is not the frozen CLIVAR route"
        )
    observed_delegations = {
        row["source_id"]: row.get(
            "target_audit_route", "generic_target_source_structure"
        )
        for row in all_targets
        if row.get("target_audit_route", "generic_target_source_structure")
        != "generic_target_source_structure"
    }
    if observed_delegations != expected_delegations:
        raise TargetSourceStructureError("candidate-target audit delegation changed")
    targets = [
        row
        for row in all_targets
        if row.get("target_audit_route", "generic_target_source_structure")
        == "generic_target_source_structure"
    ]
    return targets, observed_delegations


def _select_and_validate_targets(
    *,
    config: Mapping[str, Any],
    map_rows: Sequence[Mapping[str, str]],
    summary_rows: Sequence[Mapping[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    targets, _ = _partition_candidate_targets(
        config=config,
        summary_rows=summary_rows,
    )
    expected_ids = [str(item) for item in config["expected_source_ids"]]
    observed_ids = sorted(row["source_id"] for row in targets)
    if observed_ids != sorted(expected_ids) or len(observed_ids) != len(set(observed_ids)):
        raise TargetSourceStructureError("candidate-target source set changed")
    if len(targets) != int(config["expected_source_count"]):
        raise TargetSourceStructureError("candidate-target source count changed")
    if any(row.get("approved_for_modeling", "").lower() != "false" for row in targets):
        raise TargetSourceStructureError("candidate target was prematurely approved")
    target_ids = set(observed_ids)
    selected = [dict(row) for row in map_rows if row["source_id"] in target_ids]
    selected.sort(key=lambda row: (row["source_id"], row["relative_path"]))
    if len(selected) != int(config["expected_parent_file_count"]):
        raise TargetSourceStructureError("candidate-target parent file count changed")
    observed_bytes = sum(int(row["bytes"]) for row in selected)
    if observed_bytes != int(config["expected_parent_bytes"]):
        raise TargetSourceStructureError("candidate-target parent bytes changed")
    if any(row["root_alias"] != config["source_root_alias"] for row in selected):
        raise TargetSourceStructureError("candidate-target root alias changed")
    if any(row["file_disposition"] != "retained_pending_source_approval" for row in selected):
        raise TargetSourceStructureError("candidate-target file disposition changed")
    selected_digest = hashlib.sha256()
    for row in sorted(
        selected,
        key=lambda item: (item["root_alias"], item["relative_path"], item["source_id"]),
    ):
        payload = [
            row["root_alias"],
            row["relative_path"],
            int(row["bytes"]),
            row["sha256"],
            row["source_id"],
        ]
        selected_digest.update(
            (
                json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
                + "\n"
            ).encode("utf-8")
        )
    if selected_digest.hexdigest() != config["expected_selected_file_set_sha256"]:
        raise TargetSourceStructureError("candidate-target selected file-set digest changed")
    suffixes: dict[str, dict[str, int]] = {}
    suffix_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in selected:
        suffix_groups[row["suffix"]].append(row)
    for suffix, rows in sorted(suffix_groups.items()):
        suffixes[suffix] = {
            "files": len(rows),
            "bytes": sum(int(row["bytes"]) for row in rows),
        }
    expected_suffixes = {
        str(key): {"files": int(value["files"]), "bytes": int(value["bytes"])}
        for key, value in config["expected_suffixes"].items()
    }
    if suffixes != expected_suffixes:
        raise TargetSourceStructureError("candidate-target suffix accounting changed")
    providers: dict[str, dict[str, int]] = {}
    provider_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in targets:
        provider_groups[row["provider"]].append(row)
    for provider, rows in sorted(provider_groups.items()):
        providers[provider] = {
            "sources": len(rows),
            "files": sum(int(row["file_count"]) for row in rows),
            "bytes": sum(int(row["bytes"]) for row in rows),
        }
    expected_providers = {
        str(key): {
            "sources": int(value["sources"]),
            "files": int(value["files"]),
            "bytes": int(value["bytes"]),
        }
        for key, value in config["expected_providers"].items()
    }
    if providers != expected_providers:
        raise TargetSourceStructureError("candidate-target provider accounting changed")
    metadata_paths = {
        row["relative_path"]
        for row in selected
        if _format_for_row(row, config) == "seabass_metadata_csv"
    }
    if metadata_paths != set(config["format_contracts"]["seabass_metadata_csv_paths"]):
        raise TargetSourceStructureError("SeaBASS metadata-only path set changed")
    selected_paths = {row["relative_path"]: row["source_id"] for row in selected}
    for anomaly_path, anomaly in config.get("registered_header_anomalies", {}).items():
        if selected_paths.get(anomaly_path) != anomaly.get("source_id"):
            raise TargetSourceStructureError(
                f"registered header anomaly is outside exact target authority: {anomaly_path}"
            )
    for row in selected:
        _format_for_row(row, config)
    selected_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in selected:
        selected_by_source[row["source_id"]].append(row)
    for authority in targets:
        rows = selected_by_source[authority["source_id"]]
        if len(rows) != int(authority["file_count"]):
            raise TargetSourceStructureError(
                f"per-source file reconciliation failed: {authority['source_id']}"
            )
        if sum(int(row["bytes"]) for row in rows) != int(authority["bytes"]):
            raise TargetSourceStructureError(
                f"per-source byte reconciliation failed: {authority['source_id']}"
            )
    return selected, targets


def _validate_archive_contract(
    *,
    config: Mapping[str, Any],
    archive_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for source_id, raw_contract in config["archive_contracts"].items():
        rows = [row for row in archive_rows if row["source_id"] == source_id]
        kinds = Counter(row["member_kind"] for row in rows)
        actual = {
            "expected_member_count": len(rows),
            "expected_directory_count": kinds["directory"],
            "expected_text_member_count": (
                kinds["candidate_text_spectrum_headered"]
                + kinds["candidate_text_spectrum_headerless"]
                + kinds["metadata_notes"]
            ),
            "expected_headered_spectrum_count": kinds[
                "candidate_text_spectrum_headered"
            ],
            "expected_headerless_spectrum_count": kinds[
                "candidate_text_spectrum_headerless"
            ],
            "expected_notes_member_count": kinds["metadata_notes"],
            "expected_ds_store_count": kinds["metadata_ds_store"],
            "expected_uncompressed_bytes": sum(int(row["bytes"]) for row in rows),
            "expected_text_uncompressed_bytes": sum(
                int(row["bytes"])
                for row in rows
                if row["member_kind"]
                in {
                    "candidate_text_spectrum_headered",
                    "candidate_text_spectrum_headerless",
                    "metadata_notes",
                }
            ),
            "expected_headered_spectrum_bytes": sum(
                int(row["bytes"])
                for row in rows
                if row["member_kind"] == "candidate_text_spectrum_headered"
            ),
            "expected_headerless_spectrum_bytes": sum(
                int(row["bytes"])
                for row in rows
                if row["member_kind"] == "candidate_text_spectrum_headerless"
            ),
            "expected_notes_member_bytes": sum(
                int(row["bytes"])
                for row in rows
                if row["member_kind"] == "metadata_notes"
            ),
            "expected_ds_store_uncompressed_bytes": sum(
                int(row["bytes"])
                for row in rows
                if row["member_kind"] == "metadata_ds_store"
            ),
        }
        expected = {
            key: int(value)
            for key, value in raw_contract.items()
            if key.startswith("expected_")
        }
        for key, expected_value in expected.items():
            if actual[key] != expected_value:
                findings.append(
                    _finding(
                        "archive_contract_mismatch",
                        source_id=source_id,
                        relative_path="",
                        detail=f"{key}:expected={expected_value};actual={actual[key]}",
                    )
                )
    return findings


def run_target_source_structure_audit(
    *,
    config_path: Path,
    source_registry_config_path: Path,
    source_registry_dir: Path,
    root_aliases_path: Path,
    output_dir: Path,
    implementation_path: Path,
) -> dict[str, Any]:
    """Run the target audit without semantically decoding any target data row."""

    config = _load_yaml(config_path)
    _validate_safety_contract(config)
    map_rows, summary_rows, registry_manifest = _load_registry_authority(
        config=config,
        source_registry_dir=source_registry_dir,
        source_registry_config_path=source_registry_config_path,
    )
    selected, target_summaries = _select_and_validate_targets(
        config=config,
        map_rows=map_rows,
        summary_rows=summary_rows,
    )
    aliases = _load_json(root_aliases_path)
    alias = str(config["source_root_alias"])
    if alias not in aliases:
        raise TargetSourceStructureError("source root alias is unresolved")
    source_root = Path(str(aliases[alias]))
    if not source_root.is_absolute() or not source_root.is_dir():
        raise TargetSourceStructureError("source root alias is not a directory")
    worker_count = min(int(config["max_workers"]), len(selected))

    def audit(row: Mapping[str, str]) -> tuple[
        dict[str, Any],
        dict[str, Any],
        list[dict[str, Any]],
        list[dict[str, Any]],
    ]:
        return _audit_parent(row, source_root=source_root, config=config)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        results = list(executor.map(audit, selected))
    parent_rows = [result[0] for result in results]
    raw_signatures = [result[1] for result in results]
    archive_rows = [row for result in results for row in result[2]]
    findings = [row for result in results for row in result[3]]
    findings.extend(_validate_archive_contract(config=config, archive_rows=archive_rows))
    parent_rows.sort(key=lambda row: (row["source_id"], row["relative_path"]))
    archive_rows.sort(
        key=lambda row: (row["source_id"], row["parent_relative_path"], row["member_path"])
    )
    findings.sort(
        key=lambda row: (
            row["severity"],
            row["kind"],
            row["source_id"],
            row["relative_path"],
            row["detail"],
        )
    )

    signature_groups: dict[str, dict[str, Any]] = {}
    for parent, signature in zip(parent_rows, raw_signatures, strict=True):
        key = _json_sha(signature)
        if key not in signature_groups:
            signature_groups[key] = {
                "signature_sha256": key,
                **signature,
                "file_count": 0,
                "bytes": 0,
            }
        signature_groups[key]["file_count"] += 1
        signature_groups[key]["bytes"] += int(parent["bytes"])
    signature_rows = sorted(
        signature_groups.values(),
        key=lambda row: (row["source_id"], row["file_format"], row["signature_sha256"]),
    )

    parent_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in parent_rows:
        parent_by_source[row["source_id"]].append(row)
    source_rows: list[dict[str, Any]] = []
    summary_by_id = {row["source_id"]: row for row in target_summaries}
    for source_id in sorted(parent_by_source):
        rows = parent_by_source[source_id]
        authority = summary_by_id[source_id]
        source_rows.append(
            {
                "source_id": source_id,
                "provider": authority["provider"],
                "source_version": authority["source_version"],
                "persistent_identifier": authority["persistent_identifier"],
                "license_or_terms": authority["license_or_terms"],
                "citation_status": authority["citation_status"],
                "owner_decision": authority["owner_decision"],
                "parent_files": len(rows),
                "parent_bytes": sum(int(row["bytes"]) for row in rows),
                "metadata_only_files": sum(
                    row["classification"] == "metadata_only_not_target_data" for row in rows
                ),
                "registered_header_anomalies": sum(
                    bool(row["registered_header_anomaly"]) for row in rows
                ),
                "registered_pre_final_target_access_incident_members": sum(
                    int(row["registered_pre_final_target_access_incident_members"])
                    for row in rows
                ),
                "header_signatures": sum(
                    signature["source_id"] == source_id for signature in signature_rows
                ),
                "header_statuses": json.dumps(
                    dict(sorted(Counter(row["header_status"] for row in rows).items())),
                    sort_keys=True,
                ),
                "approved_for_modeling": False,
                "blind_or_confirmatory_validation_authority": False,
            }
        )

    if sum(int(row["bytes"]) for row in parent_rows) != int(
        config["expected_parent_bytes"]
    ):
        raise TargetSourceStructureError("post-audit parent-byte accounting failed")
    if not all(row["matches_source_registry_authority"] for row in parent_rows):
        if not any(row["kind"] == "parent_content_drift" for row in findings):
            raise TargetSourceStructureError("authority mismatch lacked an explicit finding")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "parent_structure": output_dir / "target_parent_structure.jsonl",
        "header_signatures": output_dir / "target_header_signatures.jsonl",
        "source_summary": output_dir / "target_source_structure_summary.csv",
        "archive_members": output_dir / "target_archive_member_lineage.jsonl",
        "findings": output_dir / "findings.csv",
        "manifest": output_dir / "target_structure_audit_manifest.json",
    }
    _write_jsonl(paths["parent_structure"], parent_rows)
    _write_jsonl(paths["header_signatures"], signature_rows)
    _write_jsonl(paths["archive_members"], archive_rows)
    _write_csv(
        paths["source_summary"],
        source_rows,
        [
            "source_id",
            "provider",
            "source_version",
            "persistent_identifier",
            "license_or_terms",
            "citation_status",
            "owner_decision",
            "parent_files",
            "parent_bytes",
            "metadata_only_files",
            "registered_header_anomalies",
            "registered_pre_final_target_access_incident_members",
            "header_signatures",
            "header_statuses",
            "approved_for_modeling",
            "blind_or_confirmatory_validation_authority",
        ],
    )
    _write_csv(
        paths["findings"],
        findings,
        ["severity", "kind", "source_id", "relative_path", "detail"],
    )
    blocking = sum(row["severity"] in {"Critical", "Important"} for row in findings)
    artifacts = {
        key: {"path": path.name, "sha256": _sha256(path)}
        for key, path in paths.items()
        if key != "manifest"
    }
    manifest = {
        "schema_version": 1,
        "audit_id": config["audit_id"],
        "status": "passed_structure_only" if blocking == 0 else "blocked",
        "config_sha256": _sha256(config_path),
        "implementation_sha256": _sha256(implementation_path),
        "source_registry_manifest_sha256": config[
            "expected_source_registry_manifest_sha256"
        ],
        "source_file_map_sha256": config["expected_source_file_map_sha256"],
        "source_summary_sha256": config["expected_source_summary_sha256"],
        "inventory_fingerprint": registry_manifest["inventory_fingerprint"],
        "counts": {
            "sources": len(source_rows),
            "delegated_candidate_target_sources": len(
                config.get("delegated_candidate_target_sources", {})
            ),
            "parent_files": len(parent_rows),
            "parent_bytes": sum(int(row["bytes"]) for row in parent_rows),
            "metadata_only_parent_files": sum(
                row["classification"] == "metadata_only_not_target_data"
                for row in parent_rows
            ),
            "registered_header_anomalies": sum(
                bool(row["registered_header_anomaly"]) for row in parent_rows
            ),
            "registered_pre_final_target_access_incident_members": sum(
                bool(row["registered_pre_final_target_access_incident"])
                for row in archive_rows
            ),
            "header_signatures": len(signature_rows),
            "archive_members": len(archive_rows),
            "archive_member_bytes": sum(int(row["bytes"]) for row in archive_rows),
            "findings": len(findings),
            "blocking_findings": blocking,
        },
        "declarations": {
            "all_parent_files_rehashed": True,
            "all_archive_members_rehashed": (
                len(archive_rows)
                == sum(
                    int(contract["expected_member_count"])
                    for contract in config["archive_contracts"].values()
                )
            ),
            "raw_bytes_hashed_opaquely": True,
            "header_metadata_parsed": True,
            "target_data_rows_parsed": False,
            "target_values_read": False,
            "target_values_read_in_final_valid_run": False,
            "pre_final_target_access_incident_registered": True,
            "pre_final_target_access_incident_used_for_modeling_or_evaluation": False,
            "blind_or_confirmatory_validation_authority_created": False,
            "formal_test_targets_read": False,
            "files_moved_or_deleted": False,
            "scientific_resolution_changed": False,
            "approved_for_modeling": False,
            "delegated_candidate_targets_require_separate_hash_bound_audits": True,
            "cpu_parallelism_changed_scientific_scope": False,
        },
        "artifacts": artifacts,
    }
    _write_json(paths["manifest"], manifest)
    return manifest


__all__ = [
    "TargetSourceStructureError",
    "run_target_source_structure_audit",
]
