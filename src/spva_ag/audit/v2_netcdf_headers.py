"""Hash-bound, header-only audit for v2 environmental NetCDF sources."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping, Sequence

import h5py
import numpy as np
import yaml

from spva_ag.audit.v1_consumer_map import (
    sha256_file,
    validate_fullhash_inventory_authority,
)


HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
INTERNAL_HDF5_ATTRIBUTES = {
    "CLASS",
    "DIMENSION_LIST",
    "NAME",
    "REFERENCE_LIST",
}
PUBLIC_VARIABLE_ATTRIBUTES = {
    "axis",
    "bounds",
    "cell_methods",
    "climatology",
    "coordinates",
    "grid_mapping",
    "long_name",
    "positive",
    "standard_name",
    "units",
    "vert_crs_epsg",
    "vert_crs_name",
}


class NetCDFHeaderAuditError(ValueError):
    """Raised when the header audit authority or output boundary is invalid."""


def _normalize_metadata_value(value: object) -> object:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, np.generic):
        return _normalize_metadata_value(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "O":
            return "internal_hdf5_reference_metadata"
        return [_normalize_metadata_value(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_normalize_metadata_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def load_header_audit_config(path: Path) -> dict[str, object]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise NetCDFHeaderAuditError("unsupported NetCDF header-audit schema")
    sources = payload.get("sources")
    if not isinstance(sources, list) or not sources:
        raise NetCDFHeaderAuditError("header audit has no configured sources")
    source_ids = [str(item.get("source_id")) for item in sources if isinstance(item, dict)]
    if len(source_ids) != len(sources) or len(source_ids) != len(set(source_ids)):
        raise NetCDFHeaderAuditError("header-audit source IDs are invalid or duplicated")
    group_ids: list[str] = []
    for source in sources:
        groups = source.get("file_groups")
        if not isinstance(groups, list) or not groups:
            raise NetCDFHeaderAuditError(
                f"header-audit source has no file groups: {source['source_id']}"
            )
        for group in groups:
            if not isinstance(group, dict):
                raise NetCDFHeaderAuditError("file group must be an object")
            required = {
                "group_id",
                "path_regex",
                "expected_count",
                "required_variables",
                "expected_shapes",
                "primary_variable",
                "required_primary_attributes",
                "support",
            }
            missing = required - set(group)
            if missing:
                raise NetCDFHeaderAuditError(
                    f"file group lacks required fields: {sorted(missing)}"
                )
            re.compile(str(group["path_regex"]))
            group_ids.append(str(group["group_id"]))
    if len(group_ids) != len(set(group_ids)):
        raise NetCDFHeaderAuditError("header-audit group IDs are duplicated")
    known_groups = set(group_ids)
    for constraint in payload.get("support_constraints", []):
        if not isinstance(constraint, dict):
            raise NetCDFHeaderAuditError("support constraint must be an object")
        verified_by = set(str(item) for item in constraint.get("verified_by_groups", []))
        if not verified_by or not verified_by.issubset(known_groups):
            raise NetCDFHeaderAuditError(
                f"support constraint references unknown groups: {constraint.get('constraint_id')}"
            )
    return payload


def load_root_aliases(path: Path, required_alias: str) -> dict[str, Path]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise NetCDFHeaderAuditError("invalid local root-alias map") from exc
    if not isinstance(payload, dict) or required_alias not in payload:
        raise NetCDFHeaderAuditError(f"local root-alias map lacks {required_alias}")
    roots = {str(alias): Path(str(value)).resolve() for alias, value in payload.items()}
    if not roots[required_alias].is_dir():
        raise NetCDFHeaderAuditError(f"resolved source root does not exist: {required_alias}")
    return roots


def validate_source_registry_authority(
    *,
    registry_dir: Path,
    registry_config_path: Path,
    inventory_fingerprint: str,
) -> tuple[list[dict[str, str]], dict[str, object]]:
    manifest_path = registry_dir / "source_registry_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise NetCDFHeaderAuditError("invalid source-registry manifest") from exc
    if not isinstance(manifest, dict):
        raise NetCDFHeaderAuditError("source-registry manifest must be an object")
    if manifest.get("inventory_fingerprint") != inventory_fingerprint:
        raise NetCDFHeaderAuditError("source registry uses a different inventory authority")
    if int((manifest.get("counts") or {}).get("findings", -1)) != 0:
        raise NetCDFHeaderAuditError("source registry retains mapping findings")
    if manifest.get("status") != "mapping_complete_metadata_verification_pending":
        raise NetCDFHeaderAuditError("source registry is not mapping-complete")
    registry_sha = hashlib.sha256(registry_config_path.read_bytes()).hexdigest()
    if manifest.get("registry_sha256") != registry_sha:
        raise NetCDFHeaderAuditError("source-registry config SHA-256 disagrees with manifest")
    artifacts = manifest.get("artifacts") or {}
    for artifact_name in ("source_file_map", "source_summary", "findings"):
        artifact = artifacts.get(artifact_name) or {}
        artifact_path = registry_dir / str(artifact.get("path", ""))
        if not artifact_path.is_file() or sha256_file(artifact_path) != artifact.get("sha256"):
            raise NetCDFHeaderAuditError(
                f"source-registry artifact is missing or changed: {artifact_name}"
            )
    mapping_path = registry_dir / str(artifacts["source_file_map"]["path"])
    with mapping_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != int((manifest.get("counts") or {}).get("raw_files", -1)):
        raise NetCDFHeaderAuditError("source file-map count disagrees with manifest")
    return rows, manifest


def select_candidate_files(
    *,
    source_map_rows: Sequence[Mapping[str, str]],
    config: Mapping[str, object],
) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    selected: list[dict[str, str]] = []
    findings: list[dict[str, object]] = []
    source_specs = {
        str(source["source_id"]): source
        for source in config["sources"]
        if isinstance(source, Mapping)
    }
    grouped: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in source_map_rows:
        if (
            row.get("source_id") in source_specs
            and row.get("file_disposition") == "retained_pending_source_approval"
            and row.get("suffix", "").lower() == ".nc"
        ):
            grouped[str(row["source_id"])].append(row)
    for source_id, source in source_specs.items():
        rows = sorted(grouped[source_id], key=lambda item: str(item["relative_path"]))
        expected_file_count = int(source["expected_file_count"])
        if len(rows) != expected_file_count:
            findings.append(
                {
                    "severity": "Critical",
                    "kind": "source_candidate_file_count_mismatch",
                    "source_id": source_id,
                    "group_id": "",
                    "relative_path": "",
                    "detail": f"expected={expected_file_count};actual={len(rows)}",
                }
            )
        group_counts: Counter[str] = Counter()
        for row in rows:
            relative = str(row["relative_path"])
            matched_groups = [
                group
                for group in source["file_groups"]
                if re.fullmatch(str(group["path_regex"]), relative)
            ]
            if len(matched_groups) != 1:
                findings.append(
                    {
                        "severity": "Critical",
                        "kind": "netcdf_file_group_match_error",
                        "source_id": source_id,
                        "group_id": "",
                        "relative_path": relative,
                        "detail": f"match_count={len(matched_groups)}",
                    }
                )
                continue
            group_id = str(matched_groups[0]["group_id"])
            group_counts[group_id] += 1
            selected.append({**row, "group_id": group_id})
        for group in source["file_groups"]:
            group_id = str(group["group_id"])
            expected_count = int(group["expected_count"])
            if group_counts[group_id] != expected_count:
                findings.append(
                    {
                        "severity": "Critical",
                        "kind": "netcdf_group_file_count_mismatch",
                        "source_id": source_id,
                        "group_id": group_id,
                        "relative_path": "",
                        "detail": f"expected={expected_count};actual={group_counts[group_id]}",
                    }
                )
    return selected, findings


def _hash_file(path: Path, chunk_bytes: int) -> tuple[str, float, float]:
    digest = hashlib.sha256()
    started = time.perf_counter()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    elapsed = max(time.perf_counter() - started, 1e-9)
    throughput = path.stat().st_size / (1024 * 1024) / elapsed
    return digest.hexdigest(), elapsed, throughput


def extract_hdf5_netcdf_header(path: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Read HDF5/NetCDF metadata only; never index a scientific or coordinate array."""

    started = time.perf_counter()
    with path.open("rb") as handle:
        if handle.read(len(HDF5_MAGIC)) != HDF5_MAGIC:
            raise NetCDFHeaderAuditError("selected NetCDF is not an HDF5 container")
        handle.seek(0)
        with h5py.File(handle, "r") as dataset:
            global_attributes = {
                str(name): _normalize_metadata_value(value)
                for name, value in dataset.attrs.items()
                if not str(name).startswith("_")
            }
            variables: list[dict[str, object]] = []

            def visitor(name: str, item: object) -> None:
                if not isinstance(item, h5py.Dataset):
                    return
                dimension_scales: list[list[str]] = []
                for axis in range(len(item.shape)):
                    try:
                        scales = [
                            str(scale.name).lstrip("/")
                            for _, scale in item.dims[axis].items()
                        ]
                    except (AttributeError, RuntimeError, TypeError, ValueError):
                        scales = []
                    dimension_scales.append(scales)
                attributes = {
                    str(attr_name): _normalize_metadata_value(attr_value)
                    for attr_name, attr_value in item.attrs.items()
                    if str(attr_name) in PUBLIC_VARIABLE_ATTRIBUTES
                    and str(attr_name) not in INTERNAL_HDF5_ATTRIBUTES
                }
                variables.append(
                    {
                        "variable": name,
                        "shape": list(item.shape),
                        "dtype": str(item.dtype),
                        "chunks": list(item.chunks) if item.chunks is not None else None,
                        "compression": item.compression,
                        "compression_options": _normalize_metadata_value(
                            item.compression_opts
                        ),
                        "shuffle": bool(item.shuffle),
                        "fletcher32": bool(item.fletcher32),
                        "dimension_scales": dimension_scales,
                        "attributes": attributes,
                    }
                )

            dataset.visititems(visitor)
    return (
        {
            "container": "NetCDF4_HDF5",
            "global_attributes": global_attributes,
            "global_attribute_names": sorted(global_attributes),
            "header_seconds": time.perf_counter() - started,
        },
        sorted(variables, key=lambda item: str(item["variable"])),
    )


def _group_spec_index(config: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    return {
        str(group["group_id"]): {
            **group,
            "common_required_global_attributes": source.get(
                "common_required_global_attributes", []
            ),
        }
        for source in config["sources"]
        for group in source["file_groups"]
    }


def validate_header_against_group(
    *,
    source_id: str,
    group: Mapping[str, object],
    relative_path: str,
    header: Mapping[str, object],
    variables: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []

    def finding(kind: str, detail: str) -> None:
        findings.append(
            {
                "severity": "Critical",
                "kind": kind,
                "source_id": source_id,
                "group_id": group["group_id"],
                "relative_path": relative_path,
                "detail": detail,
            }
        )

    global_attributes = header["global_attributes"]
    required_globals = {
        *group.get("common_required_global_attributes", []),
        *group.get("required_global_attributes", []),
    }
    missing_globals = sorted(required_globals - set(global_attributes))
    if missing_globals:
        finding("missing_required_global_attributes", ";".join(missing_globals))
    for name, expected in (group.get("expected_global_attributes") or {}).items():
        actual = global_attributes.get(name)
        if actual != expected:
            finding(
                "global_attribute_mismatch",
                f"{name}:expected={json.dumps(expected)};actual={json.dumps(actual)}",
            )
    variable_map = {str(variable["variable"]): variable for variable in variables}
    missing_variables = sorted(set(group["required_variables"]) - set(variable_map))
    if missing_variables:
        finding("missing_required_variables", ";".join(missing_variables))
    for variable_name, expected_shape in group["expected_shapes"].items():
        variable = variable_map.get(variable_name)
        if variable is None:
            continue
        if variable["shape"] != expected_shape:
            finding(
                "variable_shape_mismatch",
                f"{variable_name}:expected={expected_shape};actual={variable['shape']}",
            )
    primary = variable_map.get(str(group["primary_variable"]))
    if primary is not None:
        missing_primary_attributes = sorted(
            set(group["required_primary_attributes"]) - set(primary["attributes"])
        )
        if missing_primary_attributes:
            finding(
                "missing_primary_variable_attributes",
                ";".join(missing_primary_attributes),
            )
    return findings


def audit_selected_files(
    *,
    selected_rows: Sequence[Mapping[str, str]],
    inventory_rows: Sequence[Mapping[str, object]],
    config: Mapping[str, object],
    source_root: Path,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    inventory_index = {
        (str(row["root_alias"]), str(row["relative_path"])): row
        for row in inventory_rows
    }
    group_index = _group_spec_index(config)
    file_headers: list[dict[str, object]] = []
    variable_rows: list[dict[str, object]] = []
    findings: list[dict[str, object]] = []
    source_alias = str(config["source_root_alias"])
    chunk_bytes = int(config["hash_chunk_bytes"])
    resolved_root = source_root.resolve()
    for row in selected_rows:
        relative = str(row["relative_path"])
        source_id = str(row["source_id"])
        group_id = str(row["group_id"])
        key = (source_alias, relative)
        inventory_row = inventory_index.get(key)
        if inventory_row is None:
            findings.append(
                {
                    "severity": "Critical",
                    "kind": "selected_file_absent_from_inventory",
                    "source_id": source_id,
                    "group_id": group_id,
                    "relative_path": relative,
                    "detail": "",
                }
            )
            continue
        if (
            row["sha256"] != inventory_row["sha256"]
            or int(row["bytes"]) != int(inventory_row["bytes"])
        ):
            findings.append(
                {
                    "severity": "Critical",
                    "kind": "source_map_inventory_disagreement",
                    "source_id": source_id,
                    "group_id": group_id,
                    "relative_path": relative,
                    "detail": "SHA-256 or byte count differs",
                }
            )
            continue
        local_path = resolved_root.joinpath(*PurePosixPath(relative).parts).resolve()
        if not local_path.is_relative_to(resolved_root) or not local_path.is_file():
            findings.append(
                {
                    "severity": "Critical",
                    "kind": "selected_local_file_missing_or_outside_root",
                    "source_id": source_id,
                    "group_id": group_id,
                    "relative_path": relative,
                    "detail": "",
                }
            )
            continue
        current_sha, hash_seconds, hash_mib_s = _hash_file(local_path, chunk_bytes)
        if current_sha != row["sha256"] or local_path.stat().st_size != int(row["bytes"]):
            findings.append(
                {
                    "severity": "Critical",
                    "kind": "selected_local_file_changed_since_inventory",
                    "source_id": source_id,
                    "group_id": group_id,
                    "relative_path": relative,
                    "detail": "current SHA-256 or byte count differs",
                }
            )
            continue
        try:
            header, variables = extract_hdf5_netcdf_header(local_path)
        except (OSError, RuntimeError, NetCDFHeaderAuditError) as exc:
            findings.append(
                {
                    "severity": "Critical",
                    "kind": "netcdf_header_open_failed",
                    "source_id": source_id,
                    "group_id": group_id,
                    "relative_path": relative,
                    "detail": type(exc).__name__,
                }
            )
            continue
        findings.extend(
            validate_header_against_group(
                source_id=source_id,
                group=group_index[group_id],
                relative_path=relative,
                header=header,
                variables=variables,
            )
        )
        file_headers.append(
            {
                "source_id": source_id,
                "group_id": group_id,
                "root_alias": source_alias,
                "relative_path": relative,
                "bytes": int(row["bytes"]),
                "sha256": current_sha,
                "hash_seconds": hash_seconds,
                "hash_mib_per_second": hash_mib_s,
                "container": header["container"],
                "header_seconds": header["header_seconds"],
                "global_attributes": header["global_attributes"],
                "global_attribute_names": header["global_attribute_names"],
                "variable_count": len(variables),
            }
        )
        for variable in variables:
            variable_rows.append(
                {
                    "source_id": source_id,
                    "group_id": group_id,
                    "root_alias": source_alias,
                    "relative_path": relative,
                    **variable,
                }
            )
    return file_headers, variable_rows, findings


def _write_csv(path: Path, rows: Iterable[Mapping[str, object]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            serialized = {
                key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                if isinstance(value, (dict, list))
                else value
                for key, value in row.items()
            }
            writer.writerow(serialized)


def write_header_audit_bundle(
    *,
    output_dir: Path,
    repo_root: Path,
    config_path: Path,
    registry_manifest_path: Path,
    inventory_manifest: Mapping[str, object],
    config: Mapping[str, object],
    selected_rows: Sequence[Mapping[str, str]],
    file_headers: Sequence[Mapping[str, object]],
    variable_rows: Sequence[Mapping[str, object]],
    findings: Sequence[Mapping[str, object]],
) -> dict[str, Path]:
    resolved_output = output_dir.resolve()
    resolved_repo = repo_root.resolve()
    if resolved_output == resolved_repo or resolved_output.is_relative_to(resolved_repo):
        raise NetCDFHeaderAuditError("header-audit output must be outside the repository")
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_findings = list(findings)
    group_counts = Counter(str(row["group_id"]) for row in file_headers)
    group_index = _group_spec_index(config)
    group_source_ids = {
        str(group["group_id"]): str(source["source_id"])
        for source in config["sources"]
        for group in source["file_groups"]
    }
    for group_id, group in group_index.items():
        expected_count = int(group["expected_count"])
        if group_counts[group_id] != expected_count:
            effective_findings.append(
                {
                    "severity": "Critical",
                    "kind": "output_group_header_count_mismatch",
                    "source_id": group_source_ids[group_id],
                    "group_id": group_id,
                    "relative_path": "",
                    "detail": f"expected={expected_count};actual={group_counts[group_id]}",
                }
            )
    headers_path = output_dir / "netcdf_file_headers.jsonl"
    headers_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in file_headers
        ),
        encoding="utf-8",
    )
    variables_path = output_dir / "netcdf_variable_headers.csv"
    _write_csv(
        variables_path,
        variable_rows,
        (
            "source_id",
            "group_id",
            "root_alias",
            "relative_path",
            "variable",
            "shape",
            "dtype",
            "chunks",
            "compression",
            "compression_options",
            "shuffle",
            "fletcher32",
            "dimension_scales",
            "attributes",
        ),
    )
    finding_path = output_dir / "findings.csv"
    _write_csv(
        finding_path,
        effective_findings,
        ("severity", "kind", "source_id", "group_id", "relative_path", "detail"),
    )
    failed_groups = {
        str(row["group_id"])
        for row in effective_findings
        if row.get("group_id") and row.get("severity") in {"Critical", "Important"}
    }
    failed_sources = {
        str(row["source_id"])
        for row in effective_findings
        if row.get("source_id") and row.get("severity") in {"Critical", "Important"}
    }
    group_rows = [
        {
            "source_id": group_source_ids[group_id],
            "group_id": group_id,
            "file_count": group_counts[group_id],
            "status": (
                "blocked"
                if group_id in failed_groups
                or group_source_ids[group_id] in failed_sources
                else "passed"
            ),
            "support": group["support"],
        }
        for group_id, group in sorted(group_index.items())
    ]
    group_path = output_dir / "group_header_summary.csv"
    _write_csv(
        group_path,
        group_rows,
        ("source_id", "group_id", "file_count", "status", "support"),
    )
    passed_groups = {
        str(row["group_id"]) for row in group_rows if row["status"] == "passed"
    }
    constraint_rows = []
    for constraint in config.get("support_constraints", []):
        required_groups = set(str(item) for item in constraint["verified_by_groups"])
        constraint_rows.append(
            {
                "constraint_id": constraint["constraint_id"],
                "source_id": constraint["source_id"],
                "verified_by_groups": sorted(required_groups),
                "status": (
                    "verified_from_headers"
                    if required_groups.issubset(passed_groups)
                    else "blocked_by_header_finding"
                ),
                "consequence": constraint["consequence"],
            }
        )
    constraint_path = output_dir / "support_constraints.csv"
    _write_csv(
        constraint_path,
        constraint_rows,
        ("constraint_id", "source_id", "verified_by_groups", "status", "consequence"),
    )
    blockers = [
        row
        for row in effective_findings
        if row.get("severity") in {"Critical", "Important"}
    ]
    artifacts = {}
    for name, path in (
        ("file_headers", headers_path),
        ("variable_headers", variables_path),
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
        "status": "blocked" if blockers else "passed_header_only",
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
            "verified_file_headers": len(file_headers),
            "verified_bytes": sum(int(row["bytes"]) for row in file_headers),
            "variables": len(variable_rows),
            "groups": len(group_rows),
            "support_constraints": len(constraint_rows),
            "findings": len(effective_findings),
            "critical_or_important_findings": len(blockers),
        },
        "declarations": {
            "raw_predictor_files_opened": True,
            "full_file_bytes_read_for_sha256": True,
            "HDF5_header_metadata_read": True,
            "scientific_array_values_read": False,
            "coordinate_array_values_read": False,
            "target_values_read": False,
            "formal_test_targets_read": False,
            "scientific_resolution_changed": False,
            "files_moved_or_deleted": False,
        },
        "artifacts": artifacts,
    }
    manifest_path = output_dir / "netcdf_header_audit_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_path = output_dir / "netcdf_header_audit_report.md"
    report_path.write_text(
        "\n".join(
            [
                "# SPVA-Ag v2 Environmental NetCDF Header Audit",
                "",
                f"- Status: `{manifest['status']}`",
                f"- Selected files: `{len(selected_rows)}`",
                f"- Hash-verified headers: `{len(file_headers)}`",
                f"- Verified bytes: `{manifest['counts']['verified_bytes']}`",
                f"- Variables described: `{len(variable_rows)}`",
                f"- Critical/Important findings: `{len(blockers)}`",
                "",
                "This audit read every selected file byte only to recompute SHA-256,",
                "then read HDF5/NetCDF metadata. It did not index coordinate or",
                "scientific arrays and did not read any target or formal-test value.",
                "The grid was not coarsened. WOA23 monthly temperature/salinity",
                "support ends at 1500 m and annual environmental support ends at",
                "5500 m; deeper product cells remain blocked pending a new source or",
                "a separately preregistered extrapolation sensitivity.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "manifest": manifest_path,
        "report": report_path,
        "headers": headers_path,
        "variables": variables_path,
        "groups": group_path,
        "constraints": constraint_path,
        "findings": finding_path,
    }


def run_netcdf_header_audit(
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
    config = load_header_audit_config(config_path)
    source_alias = str(config["source_root_alias"])
    root_aliases = load_root_aliases(root_aliases_path, source_alias)
    source_map_rows, _ = validate_source_registry_authority(
        registry_dir=source_registry_dir,
        registry_config_path=source_registry_config_path,
        inventory_fingerprint=str(inventory_manifest["inventory_fingerprint"]),
    )
    selected_rows, selection_findings = select_candidate_files(
        source_map_rows=source_map_rows,
        config=config,
    )
    file_headers, variable_rows, header_findings = audit_selected_files(
        selected_rows=selected_rows,
        inventory_rows=inventory_rows,
        config=config,
        source_root=root_aliases[source_alias],
    )
    return write_header_audit_bundle(
        output_dir=output_dir,
        repo_root=repo_root,
        config_path=config_path,
        registry_manifest_path=source_registry_dir / "source_registry_manifest.json",
        inventory_manifest=inventory_manifest,
        config=config,
        selected_rows=selected_rows,
        file_headers=file_headers,
        variable_rows=variable_rows,
        findings=[*selection_findings, *header_findings],
    )


__all__ = [
    "NetCDFHeaderAuditError",
    "audit_selected_files",
    "extract_hdf5_netcdf_header",
    "load_header_audit_config",
    "load_root_aliases",
    "run_netcdf_header_audit",
    "select_candidate_files",
    "validate_header_against_group",
    "validate_source_registry_authority",
    "write_header_audit_bundle",
]
