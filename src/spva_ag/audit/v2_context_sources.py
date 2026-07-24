"""Hash-bound structural audit for v2 predictor and mapping context sources."""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import re
import time
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterable, Mapping, Sequence

import h5py
import numpy as np
import yaml

from spva_ag.audit.v1_consumer_map import validate_fullhash_inventory_authority
from spva_ag.audit.v2_netcdf_headers import (
    load_root_aliases,
    validate_source_registry_authority,
)


HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
CONTAINER_KINDS = {"zip_netcdf", "zip_listing", "hdf5_netcdf", "csv_header"}
GLOBAL_ATTRIBUTE_ALLOWLIST = {
    "Conventions",
    "GRIB_centre",
    "GRIB_centreDescription",
    "date_created",
    "geospatial_bounds_crs",
    "id",
    "institution",
    "license",
    "metadata_link",
    "product_version",
    "spatial_resolution",
    "time_coverage_end",
    "time_coverage_resolution",
    "time_coverage_start",
    "title",
}
VARIABLE_ATTRIBUTE_ALLOWLIST = {
    "GRIB_Nx",
    "GRIB_Ny",
    "GRIB_cfName",
    "GRIB_gridType",
    "GRIB_iDirectionIncrementInDegrees",
    "GRIB_jDirectionIncrementInDegrees",
    "GRIB_latitudeOfFirstGridPointInDegrees",
    "GRIB_latitudeOfLastGridPointInDegrees",
    "GRIB_longitudeOfFirstGridPointInDegrees",
    "GRIB_longitudeOfLastGridPointInDegrees",
    "GRIB_paramId",
    "GRIB_stepType",
    "add_offset",
    "axis",
    "coordinates",
    "flag_masks",
    "flag_meanings",
    "grid_mapping",
    "long_name",
    "scale_factor",
    "standard_name",
    "units",
    "valid_range",
}


class ContextSourceAuditError(ValueError):
    """Raised when the context-source audit authority or contract is invalid."""


def _normalize(value: object) -> object:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, np.generic):
        return _normalize(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "O":
            return "internal_hdf5_reference_metadata"
        return [_normalize(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def load_context_audit_config(path: Path) -> dict[str, object]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ContextSourceAuditError("unsupported context-source audit schema")
    sources = payload.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ContextSourceAuditError("context-source audit has no sources")
    source_ids: list[str] = []
    group_ids: list[str] = []
    for source in sources:
        if not isinstance(source, dict):
            raise ContextSourceAuditError("context source must be an object")
        source_id = str(source.get("source_id", ""))
        source_ids.append(source_id)
        groups = source.get("groups")
        if not isinstance(groups, list) or not groups:
            raise ContextSourceAuditError(f"context source has no groups: {source_id}")
        for group in groups:
            if not isinstance(group, dict):
                raise ContextSourceAuditError("context group must be an object")
            required = {
                "group_id",
                "container_kind",
                "path_regex",
                "expected_count",
                "support",
            }
            missing = required - set(group)
            if missing:
                raise ContextSourceAuditError(
                    f"context group lacks required fields: {sorted(missing)}"
                )
            if group["container_kind"] not in CONTAINER_KINDS:
                raise ContextSourceAuditError(
                    f"unsupported context container: {group['container_kind']}"
                )
            re.compile(str(group["path_regex"]))
            group_ids.append(str(group["group_id"]))
    if len(source_ids) != len(set(source_ids)) or any(not item for item in source_ids):
        raise ContextSourceAuditError("context source IDs are invalid or duplicated")
    if len(group_ids) != len(set(group_ids)):
        raise ContextSourceAuditError("context group IDs are duplicated")
    known_groups = set(group_ids)
    for key in ("coverage_checks", "conditional_capture_checks"):
        for check in payload.get(key, []):
            if not isinstance(check, dict):
                raise ContextSourceAuditError(f"{key} item must be an object")
            referenced = set(str(item) for item in check.get("group_ids", []))
            if not referenced or not referenced.issubset(known_groups):
                raise ContextSourceAuditError(
                    f"{key} references unknown groups: {check.get('check_id')}"
                )
    for constraint in payload.get("support_constraints", []):
        referenced = set(str(item) for item in constraint.get("verified_by_groups", []))
        if not referenced or not referenced.issubset(known_groups):
            raise ContextSourceAuditError(
                "support constraint references unknown groups: "
                f"{constraint.get('constraint_id')}"
            )
    return payload


def _group_index(config: Mapping[str, object]) -> dict[str, dict[str, object]]:
    return {
        str(group["group_id"]): {**group, "source_id": source["source_id"]}
        for source in config["sources"]
        for group in source["groups"]
    }


def select_context_candidate_files(
    *,
    source_map_rows: Sequence[Mapping[str, str]],
    config: Mapping[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    selected: list[dict[str, object]] = []
    findings: list[dict[str, object]] = []
    configured_sources = {
        str(source["source_id"]): source for source in config["sources"]
    }
    for source_id, source in configured_sources.items():
        rows = sorted(
            (
                row
                for row in source_map_rows
                if row.get("source_id") == source_id
                and row.get("file_disposition")
                == "retained_pending_source_approval"
            ),
            key=lambda row: str(row["relative_path"]),
        )
        expected = int(source["expected_candidate_file_count"])
        if len(rows) != expected:
            findings.append(
                _finding(
                    "Critical",
                    "source_candidate_file_count_mismatch",
                    source_id,
                    "",
                    "",
                    f"expected={expected};actual={len(rows)}",
                )
            )
        group_counts: Counter[str] = Counter()
        for row in rows:
            relative = str(row["relative_path"])
            matches: list[tuple[Mapping[str, object], re.Match[str]]] = []
            for group in source["groups"]:
                match = re.fullmatch(str(group["path_regex"]), relative)
                if match is not None:
                    matches.append((group, match))
            if len(matches) != 1:
                findings.append(
                    _finding(
                        "Critical",
                        "context_file_group_match_error",
                        source_id,
                        "",
                        relative,
                        f"match_count={len(matches)}",
                    )
                )
                continue
            group, match = matches[0]
            group_id = str(group["group_id"])
            group_counts[group_id] += 1
            selected.append(
                {
                    **row,
                    "group_id": group_id,
                    "captures": match.groupdict(),
                }
            )
        for group in source["groups"]:
            group_id = str(group["group_id"])
            expected = int(group["expected_count"])
            if group_counts[group_id] != expected:
                findings.append(
                    _finding(
                        "Critical",
                        "context_group_file_count_mismatch",
                        source_id,
                        group_id,
                        "",
                        f"expected={expected};actual={group_counts[group_id]}",
                    )
                )
    return selected, findings


def validate_capture_coverage(
    *,
    selected_rows: Sequence[Mapping[str, object]],
    config: Mapping[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    findings: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for check in config.get("coverage_checks", []):
        group_ids = set(str(item) for item in check["group_ids"])
        capture_names = list(check["captures"])
        expected_values = [
            [str(value) for value in check["captures"][name]]
            for name in capture_names
        ]
        expected = set(itertools.product(*expected_values))
        actual_list = [
            tuple(str(row["captures"].get(name, "")) for name in capture_names)
            for row in selected_rows
            if str(row["group_id"]) in group_ids
        ]
        actual = set(actual_list)
        status = "passed"
        if actual != expected or len(actual_list) != len(actual):
            status = "blocked"
            findings.append(
                _finding(
                    "Critical",
                    "capture_cartesian_coverage_mismatch",
                    "",
                    ";".join(sorted(group_ids)),
                    "",
                    (
                        f"check={check['check_id']};expected={len(expected)};"
                        f"actual_unique={len(actual)};actual_rows={len(actual_list)}"
                    ),
                )
            )
        summaries.append(
            {
                "check_id": check["check_id"],
                "kind": "capture_cartesian",
                "group_ids": sorted(group_ids),
                "expected_combinations": len(expected),
                "actual_rows": len(actual_list),
                "actual_unique_combinations": len(actual),
                "status": status,
            }
        )
    for check in config.get("conditional_capture_checks", []):
        group_ids = set(str(item) for item in check["group_ids"])
        relevant = [
            row for row in selected_rows if str(row["group_id"]) in group_ids
        ]
        mismatches = 0
        for row in relevant:
            captures = row["captures"]
            condition = int(captures[str(check["condition_capture"])])
            actual = str(captures[str(check["value_capture"])])
            expected = [
                str(item["value"])
                for item in check["expected_ranges"]
                if int(item["start"]) <= condition <= int(item["end"])
            ]
            if len(expected) != 1 or actual != expected[0]:
                mismatches += 1
        status = "passed" if mismatches == 0 else "blocked"
        if mismatches:
            findings.append(
                _finding(
                    "Critical",
                    "conditional_capture_mismatch",
                    "",
                    ";".join(sorted(group_ids)),
                    "",
                    f"check={check['check_id']};mismatches={mismatches}",
                )
            )
        summaries.append(
            {
                "check_id": check["check_id"],
                "kind": "conditional_capture",
                "group_ids": sorted(group_ids),
                "expected_combinations": len(relevant),
                "actual_rows": len(relevant),
                "actual_unique_combinations": len(relevant) - mismatches,
                "status": status,
            }
        )
    return summaries, findings


def _finding(
    severity: str,
    kind: str,
    source_id: str,
    group_id: str,
    relative_path: str,
    detail: str,
) -> dict[str, object]:
    return {
        "severity": severity,
        "kind": kind,
        "source_id": source_id,
        "group_id": group_id,
        "relative_path": relative_path,
        "detail": detail,
    }


def _hash_file(path: Path, chunk_bytes: int) -> tuple[str, float, float]:
    digest = hashlib.sha256()
    started = time.perf_counter()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    elapsed = max(time.perf_counter() - started, 1e-9)
    return (
        digest.hexdigest(),
        elapsed,
        path.stat().st_size / (1024 * 1024) / elapsed,
    )


def extract_hdf5_structure(
    handle: BinaryIO,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Read HDF5 object metadata without indexing coordinate/scientific arrays."""

    handle.seek(0)
    if handle.read(len(HDF5_MAGIC)) != HDF5_MAGIC:
        raise ContextSourceAuditError("selected NetCDF member is not HDF5")
    handle.seek(0)
    with h5py.File(handle, "r") as dataset:
        global_attributes = {
            str(name): _normalize(value)
            for name, value in dataset.attrs.items()
            if str(name) in GLOBAL_ATTRIBUTE_ALLOWLIST
        }
        variables: list[dict[str, object]] = []

        def visitor(name: str, item: object) -> None:
            if not isinstance(item, h5py.Dataset):
                return
            variables.append(
                {
                    "variable": name,
                    "shape": list(item.shape),
                    "dtype": str(item.dtype),
                    "chunks": list(item.chunks) if item.chunks is not None else None,
                    "compression": item.compression,
                    "compression_options": _normalize(item.compression_opts),
                    "shuffle": bool(item.shuffle),
                    "fletcher32": bool(item.fletcher32),
                    "attributes": {
                        str(attr_name): _normalize(attr_value)
                        for attr_name, attr_value in item.attrs.items()
                        if str(attr_name) in VARIABLE_ATTRIBUTE_ALLOWLIST
                    },
                }
            )

        dataset.visititems(visitor)
    return (
        {
            "container": "NetCDF4_HDF5",
            "global_attributes": global_attributes,
        },
        sorted(variables, key=lambda item: str(item["variable"])),
    )


def _validate_netcdf_contract(
    *,
    source_id: str,
    group_id: str,
    relative_path: str,
    contract: Mapping[str, object],
    header: Mapping[str, object],
    variables: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    globals_ = header["global_attributes"]
    missing_globals = sorted(
        set(contract.get("required_global_attributes", [])) - set(globals_)
    )
    if missing_globals:
        findings.append(
            _finding(
                "Critical",
                "missing_required_global_attributes",
                source_id,
                group_id,
                relative_path,
                ";".join(missing_globals),
            )
        )
    for name, expected in (contract.get("expected_global_attributes") or {}).items():
        actual = globals_.get(name)
        if actual != expected:
            findings.append(
                _finding(
                    "Critical",
                    "global_attribute_mismatch",
                    source_id,
                    group_id,
                    relative_path,
                    f"{name}:expected={expected};actual={actual}",
                )
            )
    variable_map = {str(item["variable"]): item for item in variables}
    missing_variables = sorted(
        set(contract.get("required_variables", [])) - set(variable_map)
    )
    if missing_variables:
        findings.append(
            _finding(
                "Critical",
                "missing_required_variables",
                source_id,
                group_id,
                relative_path,
                ";".join(missing_variables),
            )
        )
    for name, expected_shape in (contract.get("expected_shapes") or {}).items():
        variable = variable_map.get(name)
        if variable is not None and variable["shape"] != expected_shape:
            findings.append(
                _finding(
                    "Critical",
                    "variable_shape_mismatch",
                    source_id,
                    group_id,
                    relative_path,
                    f"{name}:expected={expected_shape};actual={variable['shape']}",
                )
            )
    for variable_name, expected_attributes in (
        contract.get("expected_variable_attributes") or {}
    ).items():
        variable = variable_map.get(variable_name)
        if variable is None:
            continue
        actual_attributes = variable["attributes"]
        for name, expected in expected_attributes.items():
            actual = actual_attributes.get(name)
            if actual != expected:
                findings.append(
                    _finding(
                        "Critical",
                        "variable_attribute_mismatch",
                        source_id,
                        group_id,
                        relative_path,
                        (
                            f"{variable_name}.{name}:expected={expected};"
                            f"actual={actual}"
                        ),
                    )
                )
    return findings


def _hash_zip_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    chunk_bytes: int,
) -> str:
    digest = hashlib.sha256()
    with archive.open(info, "r") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _member_row(
    *,
    source_id: str,
    group_id: str,
    relative_path: str,
    info: zipfile.ZipInfo,
    member_sha256: str,
) -> dict[str, object]:
    return {
        "source_id": source_id,
        "group_id": group_id,
        "root_alias": "source_raw",
        "relative_path": relative_path,
        "member_path": info.filename,
        "is_directory": info.is_dir(),
        "uncompressed_bytes": info.file_size,
        "compressed_bytes": info.compress_size,
        "crc32": f"{info.CRC:08x}",
        "member_sha256": member_sha256,
        "member_timestamp": "-".join(
            [
                f"{info.date_time[0]:04d}",
                f"{info.date_time[1]:02d}",
                f"{info.date_time[2]:02d}",
            ]
        )
        + "T"
        + ":".join(
            [
                f"{info.date_time[3]:02d}",
                f"{info.date_time[4]:02d}",
                f"{info.date_time[5]:02d}",
            ]
        ),
    }


def audit_context_files(
    *,
    selected_rows: Sequence[Mapping[str, object]],
    inventory_rows: Sequence[Mapping[str, object]],
    config: Mapping[str, object],
    source_root: Path,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    inventory_index = {
        (str(row["root_alias"]), str(row["relative_path"])): row
        for row in inventory_rows
    }
    groups = _group_index(config)
    source_alias = str(config["source_root_alias"])
    source_root = source_root.resolve()
    chunk_bytes = int(config["hash_chunk_bytes"])
    file_rows: list[dict[str, object]] = []
    member_rows: list[dict[str, object]] = []
    variable_rows: list[dict[str, object]] = []
    csv_rows: list[dict[str, object]] = []
    findings: list[dict[str, object]] = []
    for row in selected_rows:
        source_id = str(row["source_id"])
        group_id = str(row["group_id"])
        relative = str(row["relative_path"])
        group = groups[group_id]
        inventory_row = inventory_index.get((source_alias, relative))
        if inventory_row is None or (
            str(inventory_row["sha256"]) != str(row["sha256"])
            or int(inventory_row["bytes"]) != int(row["bytes"])
        ):
            findings.append(
                _finding(
                    "Critical",
                    "source_map_inventory_disagreement",
                    source_id,
                    group_id,
                    relative,
                    "missing row, SHA-256 mismatch, or byte-count mismatch",
                )
            )
            continue
        local_path = source_root.joinpath(*PurePosixPath(relative).parts).resolve()
        if not local_path.is_relative_to(source_root) or not local_path.is_file():
            findings.append(
                _finding(
                    "Critical",
                    "selected_local_file_missing_or_outside_root",
                    source_id,
                    group_id,
                    relative,
                    "",
                )
            )
            continue
        current_sha, hash_seconds, hash_mib_s = _hash_file(local_path, chunk_bytes)
        if current_sha != str(row["sha256"]) or local_path.stat().st_size != int(
            row["bytes"]
        ):
            findings.append(
                _finding(
                    "Critical",
                    "selected_local_file_changed_since_inventory",
                    source_id,
                    group_id,
                    relative,
                    "",
                )
            )
            continue
        container_kind = str(group["container_kind"])
        structure: dict[str, object] = {}
        try:
            if container_kind in {"zip_netcdf", "zip_listing"}:
                with zipfile.ZipFile(local_path) as archive:
                    infos = archive.infolist()
                    names = [info.filename for info in infos]
                    expected_count = int(group["expected_member_count"])
                    if len(infos) != expected_count:
                        findings.append(
                            _finding(
                                "Critical",
                                "archive_member_count_mismatch",
                                source_id,
                                group_id,
                                relative,
                                f"expected={expected_count};actual={len(infos)}",
                            )
                        )
                    for member_contract in group.get("required_member_patterns", []):
                        if isinstance(member_contract, Mapping):
                            pattern = str(member_contract["pattern"])
                            expected_matches = int(member_contract["expected_count"])
                        else:
                            pattern = str(member_contract)
                            expected_matches = 1
                        matches = [name for name in names if re.fullmatch(pattern, name)]
                        if len(matches) != expected_matches:
                            findings.append(
                                _finding(
                                    "Critical",
                                    "archive_required_member_pattern_mismatch",
                                    source_id,
                                    group_id,
                                    relative,
                                    (
                                        f"pattern={pattern};expected={expected_matches};"
                                        f"matches={len(matches)}"
                                    ),
                                )
                            )
                    netcdf_specs = {
                        str(item["member_name"]): item
                        for item in group.get("netcdf_members", [])
                    }
                    if netcdf_specs and set(names) != set(netcdf_specs):
                        findings.append(
                            _finding(
                                "Critical",
                                "archive_netcdf_member_set_mismatch",
                                source_id,
                                group_id,
                                relative,
                                f"expected={sorted(netcdf_specs)};actual={sorted(names)}",
                            )
                        )
                    for info in infos:
                        if info.is_dir():
                            member_sha = hashlib.sha256(b"").hexdigest()
                            member_rows.append(
                                _member_row(
                                    source_id=source_id,
                                    group_id=group_id,
                                    relative_path=relative,
                                    info=info,
                                    member_sha256=member_sha,
                                )
                            )
                            continue
                        if info.filename in netcdf_specs:
                            payload = archive.read(info)
                            member_sha = hashlib.sha256(payload).hexdigest()
                            header, variables = extract_hdf5_structure(io.BytesIO(payload))
                            findings.extend(
                                _validate_netcdf_contract(
                                    source_id=source_id,
                                    group_id=group_id,
                                    relative_path=f"{relative}::{info.filename}",
                                    contract=netcdf_specs[info.filename],
                                    header=header,
                                    variables=variables,
                                )
                            )
                            for variable in variables:
                                variable_rows.append(
                                    {
                                        "source_id": source_id,
                                        "group_id": group_id,
                                        "root_alias": source_alias,
                                        "relative_path": relative,
                                        "member_path": info.filename,
                                        **variable,
                                    }
                                )
                        else:
                            member_sha = _hash_zip_member(archive, info, chunk_bytes)
                        member_rows.append(
                            _member_row(
                                source_id=source_id,
                                group_id=group_id,
                                relative_path=relative,
                                info=info,
                                member_sha256=member_sha,
                            )
                        )
                    version_member = group.get("version_member")
                    if version_member:
                        version_text = archive.read(str(version_member)).decode(
                            "utf-8", errors="strict"
                        ).strip()
                        if version_text != str(group["expected_version_text"]):
                            findings.append(
                                _finding(
                                    "Critical",
                                    "archive_version_text_mismatch",
                                    source_id,
                                    group_id,
                                    relative,
                                    (
                                        f"expected={group['expected_version_text']};"
                                        f"actual={version_text}"
                                    ),
                                )
                            )
                        structure["version_text"] = version_text
                    structure["archive_member_count"] = len(infos)
                    structure["archive_uncompressed_bytes"] = sum(
                        info.file_size for info in infos
                    )
            elif container_kind == "hdf5_netcdf":
                with local_path.open("rb") as handle:
                    header, variables = extract_hdf5_structure(handle)
                findings.extend(
                    _validate_netcdf_contract(
                        source_id=source_id,
                        group_id=group_id,
                        relative_path=relative,
                        contract=group,
                        header=header,
                        variables=variables,
                    )
                )
                for variable in variables:
                    variable_rows.append(
                        {
                            "source_id": source_id,
                            "group_id": group_id,
                            "root_alias": source_alias,
                            "relative_path": relative,
                            "member_path": "",
                            **variable,
                        }
                    )
                structure["global_attributes"] = header["global_attributes"]
                structure["variable_count"] = len(variables)
            elif container_kind == "csv_header":
                with local_path.open("r", encoding="utf-8-sig", newline="") as handle:
                    header_lines = [
                        handle.readline().rstrip("\r\n")
                        for _ in range(int(group["header_lines"]))
                    ]
                if header_lines != group["expected_header_lines"]:
                    findings.append(
                        _finding(
                            "Critical",
                            "csv_header_mismatch",
                            source_id,
                            group_id,
                            relative,
                            json.dumps(header_lines, ensure_ascii=False),
                        )
                    )
                csv_rows.append(
                    {
                        "source_id": source_id,
                        "group_id": group_id,
                        "root_alias": source_alias,
                        "relative_path": relative,
                        "header_lines": header_lines,
                    }
                )
                structure["header_line_count"] = len(header_lines)
            else:
                raise ContextSourceAuditError("unreachable container kind")
        except (
            ContextSourceAuditError,
            OSError,
            RuntimeError,
            UnicodeError,
            zipfile.BadZipFile,
        ) as exc:
            findings.append(
                _finding(
                    "Critical",
                    "context_container_structure_open_failed",
                    source_id,
                    group_id,
                    relative,
                    type(exc).__name__,
                )
            )
            continue
        file_rows.append(
            {
                "source_id": source_id,
                "group_id": group_id,
                "root_alias": source_alias,
                "relative_path": relative,
                "bytes": int(row["bytes"]),
                "sha256": current_sha,
                "hash_seconds": hash_seconds,
                "hash_mib_per_second": hash_mib_s,
                "container_kind": container_kind,
                "captures": row["captures"],
                "structure": structure,
            }
        )
    return file_rows, member_rows, variable_rows, csv_rows, findings


def _write_csv(
    path: Path,
    rows: Iterable[Mapping[str, object]],
    fields: Sequence[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
            )


def write_context_audit_bundle(
    *,
    output_dir: Path,
    repo_root: Path,
    config_path: Path,
    registry_manifest_path: Path,
    inventory_manifest: Mapping[str, object],
    config: Mapping[str, object],
    selected_rows: Sequence[Mapping[str, object]],
    file_rows: Sequence[Mapping[str, object]],
    member_rows: Sequence[Mapping[str, object]],
    variable_rows: Sequence[Mapping[str, object]],
    csv_rows: Sequence[Mapping[str, object]],
    coverage_rows: Sequence[Mapping[str, object]],
    findings: Sequence[Mapping[str, object]],
) -> dict[str, Path]:
    resolved_output = output_dir.resolve()
    resolved_repo = repo_root.resolve()
    if resolved_output == resolved_repo or resolved_output.is_relative_to(resolved_repo):
        raise ContextSourceAuditError("context audit output must be outside repository")
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_findings = list(findings)
    groups = _group_index(config)
    actual_group_counts = Counter(str(row["group_id"]) for row in file_rows)
    for group_id, group in groups.items():
        expected = int(group["expected_count"])
        if actual_group_counts[group_id] != expected:
            effective_findings.append(
                _finding(
                    "Critical",
                    "output_group_file_count_mismatch",
                    str(group["source_id"]),
                    group_id,
                    "",
                    f"expected={expected};actual={actual_group_counts[group_id]}",
                )
            )
    files_path = output_dir / "context_file_structure.jsonl"
    files_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in file_rows
        ),
        encoding="utf-8",
    )
    members_path = output_dir / "archive_members.csv"
    _write_csv(
        members_path,
        member_rows,
        (
            "source_id",
            "group_id",
            "root_alias",
            "relative_path",
            "member_path",
            "is_directory",
            "uncompressed_bytes",
            "compressed_bytes",
            "crc32",
            "member_sha256",
            "member_timestamp",
        ),
    )
    variables_path = output_dir / "netcdf_variable_structure.csv"
    _write_csv(
        variables_path,
        variable_rows,
        (
            "source_id",
            "group_id",
            "root_alias",
            "relative_path",
            "member_path",
            "variable",
            "shape",
            "dtype",
            "chunks",
            "compression",
            "compression_options",
            "shuffle",
            "fletcher32",
            "attributes",
        ),
    )
    csv_path = output_dir / "csv_headers.csv"
    _write_csv(
        csv_path,
        csv_rows,
        ("source_id", "group_id", "root_alias", "relative_path", "header_lines"),
    )
    coverage_path = output_dir / "coverage_checks.csv"
    _write_csv(
        coverage_path,
        coverage_rows,
        (
            "check_id",
            "kind",
            "group_ids",
            "expected_combinations",
            "actual_rows",
            "actual_unique_combinations",
            "status",
        ),
    )
    finding_path = output_dir / "findings.csv"
    _write_csv(
        finding_path,
        effective_findings,
        ("severity", "kind", "source_id", "group_id", "relative_path", "detail"),
    )
    blockers = [
        row
        for row in effective_findings
        if row.get("severity") in {"Critical", "Important"}
    ]
    failed_sources = {
        str(row["source_id"]) for row in blockers if row.get("source_id")
    }
    failed_groups = {
        group_id
        for row in blockers
        for group_id in str(row.get("group_id", "")).split(";")
        if group_id
    }
    group_rows = [
        {
            "source_id": group["source_id"],
            "group_id": group_id,
            "file_count": actual_group_counts[group_id],
            "status": (
                "blocked"
                if group_id in failed_groups or str(group["source_id"]) in failed_sources
                else "passed"
            ),
            "support": group["support"],
        }
        for group_id, group in sorted(groups.items())
    ]
    group_path = output_dir / "group_structure_summary.csv"
    _write_csv(
        group_path,
        group_rows,
        ("source_id", "group_id", "file_count", "status", "support"),
    )
    passed_groups = {str(row["group_id"]) for row in group_rows if row["status"] == "passed"}
    constraint_rows = []
    for constraint in config.get("support_constraints", []):
        required = set(str(item) for item in constraint["verified_by_groups"])
        constraint_rows.append(
            {
                "constraint_id": constraint["constraint_id"],
                "verified_by_groups": sorted(required),
                "status": (
                    "verified_from_structure"
                    if required.issubset(passed_groups)
                    else "blocked_by_structure_finding"
                ),
                "consequence": constraint["consequence"],
            }
        )
    constraint_path = output_dir / "support_constraints.csv"
    _write_csv(
        constraint_path,
        constraint_rows,
        ("constraint_id", "verified_by_groups", "status", "consequence"),
    )
    artifacts = {}
    for name, path in (
        ("file_structure", files_path),
        ("archive_members", members_path),
        ("netcdf_variables", variables_path),
        ("csv_headers", csv_path),
        ("coverage_checks", coverage_path),
        ("group_summary", group_path),
        ("support_constraints", constraint_path),
        ("findings", finding_path),
    ):
        artifacts[name] = {
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest = {
        "schema_version": 1,
        "audit_id": config["audit_id"],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": "blocked" if blockers else "passed_structure_only",
        "inputs": {
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "source_registry_manifest_sha256": hashlib.sha256(
                registry_manifest_path.read_bytes()
            ).hexdigest(),
            "inventory_fingerprint": inventory_manifest["inventory_fingerprint"],
        },
        "counts": {
            "selected_files": len(selected_rows),
            "verified_files": len(file_rows),
            "verified_parent_bytes": sum(int(row["bytes"]) for row in file_rows),
            "archive_members": len(member_rows),
            "archive_member_uncompressed_bytes": sum(
                int(row["uncompressed_bytes"]) for row in member_rows
            ),
            "netcdf_variables": len(variable_rows),
            "csv_headers": len(csv_rows),
            "groups": len(group_rows),
            "coverage_checks": len(coverage_rows),
            "support_constraints": len(constraint_rows),
            "findings": len(effective_findings),
            "critical_or_important_findings": len(blockers),
        },
        "declarations": {
            "raw_predictor_or_QA_files_opened": True,
            "full_parent_file_bytes_read_for_sha256": True,
            "full_archive_member_bytes_read_for_sha256_and_CRC": True,
            "HDF5_object_metadata_read": True,
            "CSV_header_lines_read": True,
            "scientific_array_values_indexed": False,
            "coordinate_array_values_indexed": False,
            "shapefile_geometry_or_attribute_values_parsed": False,
            "CSV_data_rows_parsed": False,
            "target_values_read": False,
            "formal_test_targets_read": False,
            "source_approved_for_modeling": False,
            "scientific_resolution_changed": False,
            "files_moved_or_deleted": False,
        },
        "artifacts": artifacts,
    }
    manifest_path = output_dir / "context_structure_audit_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_path = output_dir / "context_structure_audit_report.md"
    report_path.write_text(
        "\n".join(
            [
                "# SPVA-Ag v2 Context Source Structure Audit",
                "",
                f"- Status: `{manifest['status']}`",
                f"- Selected files: `{len(selected_rows)}`",
                f"- Hash-verified files: `{len(file_rows)}`",
                f"- Verified parent bytes: `{manifest['counts']['verified_parent_bytes']}`",
                f"- Archive members hashed: `{len(member_rows)}`",
                f"- NetCDF variables described: `{len(variable_rows)}`",
                f"- CSV headers described: `{len(csv_rows)}`",
                f"- Critical/Important findings: `{len(blockers)}`",
                "",
                "The audit hashed every selected parent file and every archive member,",
                "read HDF5 object metadata, and read only registered CSV header lines.",
                "It did not index scientific/coordinate arrays, parse shapefile",
                "features or CSV data rows, read targets, move files, or change grids.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "manifest": manifest_path,
        "report": report_path,
        "files": files_path,
        "members": members_path,
        "variables": variables_path,
        "csv_headers": csv_path,
        "coverage": coverage_path,
        "groups": group_path,
        "constraints": constraint_path,
        "findings": finding_path,
    }


def run_context_source_structure_audit(
    *,
    config_path: Path,
    inventory_path: Path,
    inventory_manifest_path: Path,
    source_registry_dir: Path,
    source_registry_config_path: Path,
    root_aliases_path: Path,
    output_dir: Path,
    repo_root: Path,
) -> dict[str, Path]:
    inventory_rows, inventory_manifest = validate_fullhash_inventory_authority(
        inventory_path=inventory_path,
        manifest_path=inventory_manifest_path,
    )
    config = load_context_audit_config(config_path)
    source_alias = str(config["source_root_alias"])
    roots = load_root_aliases(root_aliases_path, source_alias)
    source_map_rows, _ = validate_source_registry_authority(
        registry_dir=source_registry_dir,
        registry_config_path=source_registry_config_path,
        inventory_fingerprint=str(inventory_manifest["inventory_fingerprint"]),
    )
    selected_rows, selection_findings = select_context_candidate_files(
        source_map_rows=source_map_rows,
        config=config,
    )
    coverage_rows, coverage_findings = validate_capture_coverage(
        selected_rows=selected_rows,
        config=config,
    )
    file_rows, member_rows, variable_rows, csv_rows, structure_findings = (
        audit_context_files(
            selected_rows=selected_rows,
            inventory_rows=inventory_rows,
            config=config,
            source_root=roots[source_alias],
        )
    )
    return write_context_audit_bundle(
        output_dir=output_dir,
        repo_root=repo_root,
        config_path=config_path,
        registry_manifest_path=source_registry_dir / "source_registry_manifest.json",
        inventory_manifest=inventory_manifest,
        config=config,
        selected_rows=selected_rows,
        file_rows=file_rows,
        member_rows=member_rows,
        variable_rows=variable_rows,
        csv_rows=csv_rows,
        coverage_rows=coverage_rows,
        findings=[
            *selection_findings,
            *coverage_findings,
            *structure_findings,
        ],
    )


__all__ = [
    "ContextSourceAuditError",
    "audit_context_files",
    "extract_hdf5_structure",
    "load_context_audit_config",
    "run_context_source_structure_audit",
    "select_context_candidate_files",
    "validate_capture_coverage",
    "write_context_audit_bundle",
]
