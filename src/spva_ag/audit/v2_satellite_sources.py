"""Hash-bound, header-only audit for registered satellite predictor sources."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import h5py
import yaml

from spva_ag.audit.v1_consumer_map import validate_fullhash_inventory_authority
from spva_ag.audit.v2_netcdf_headers import validate_source_registry_authority


MONTHLY_NAME = re.compile(
    r"^(?P<mission>[^.]+)\.(?P<start>[0-9]{8})_(?P<end>[0-9]{8})\."
    r"L3m\.MO\.(?P<suite>[^.]+)(?:\.(?P<version_tag>V[0-9_]+))?\."
    r"(?P<variable>[^.]+)\.(?P<resolution>[^.]+)\.nc$"
)
DAILY_NAME = re.compile(
    r"^(?P<mission>[^.]+)\.(?P<start>[0-9]{8})\.L3m\.DAY\."
    r"(?P<suite>[^.]+)\.(?P<variable>[^.]+)\."
    r"(?P<resolution>[^.]+)\.nc$"
)
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


class SatelliteSourceAuditError(ValueError):
    """Raised when the satellite structure authority is malformed."""


def file_sha256(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_attr(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict")
    if hasattr(value, "item"):
        scalar = value.item()
        if isinstance(scalar, bytes):
            return scalar.decode("utf-8", errors="strict")
        return str(scalar)
    return str(value)


def load_satellite_audit_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise SatelliteSourceAuditError("unsupported satellite-audit schema")
    if payload.get("target_values_may_be_read") is not False:
        raise SatelliteSourceAuditError("target-read declaration must be false")
    if payload.get("coordinate_or_scientific_arrays_may_be_indexed") is not False:
        raise SatelliteSourceAuditError("array-index declaration must be false")
    if payload.get("scientific_resolution_may_be_changed") is not False:
        raise SatelliteSourceAuditError("resolution-change declaration must be false")
    sources = payload.get("sources")
    if not isinstance(sources, list) or len(sources) != 24:
        raise SatelliteSourceAuditError("satellite audit must define 24 sources")
    source_ids = [str(source.get("source_id", "")) for source in sources]
    if not all(source_ids) or len(source_ids) != len(set(source_ids)):
        raise SatelliteSourceAuditError("satellite source IDs must be nonempty and unique")
    if set(payload.get("forbidden_target_adjacent_source_ids") or []) != {
        "modis_aqua_l3m_iop_adg443_uvae_2022"
    }:
        raise SatelliteSourceAuditError("target-adjacent source set was changed")
    zero_paths = payload.get("expected_zero_byte_paths")
    if not isinstance(zero_paths, list) or len(zero_paths) != 2:
        raise SatelliteSourceAuditError("exactly two zero-byte paths are required")
    return payload


def _load_root_alias(path: Path, alias: str) -> Path:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or alias not in payload:
        raise SatelliteSourceAuditError(f"root alias is unavailable: {alias}")
    root = Path(str(payload[alias])).resolve()
    if not root.is_dir():
        raise SatelliteSourceAuditError(f"resolved root does not exist: {alias}")
    return root


def _month_keys(start: str, end: str) -> set[str]:
    year, month = (int(part) for part in start.split("-"))
    end_year, end_month = (int(part) for part in end.split("-"))
    values: set[str] = set()
    while (year, month) <= (end_year, end_month):
        values.add(f"{year:04d}-{month:02d}")
        month += 1
        if month == 13:
            year += 1
            month = 1
    return values


def _finding(
    *, source_id: str, relative_path: str, kind: str, detail: str = ""
) -> dict[str, str]:
    return {
        "severity": "Critical",
        "kind": kind,
        "source_id": source_id,
        "relative_path": relative_path,
        "detail": detail,
    }


def _parse_filename(filename: str, period: str) -> dict[str, str] | None:
    match = (MONTHLY_NAME if period == "MO" else DAILY_NAME).fullmatch(filename)
    return match.groupdict() if match else None


def _header_structure(path: Path) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    attributes: dict[str, str] = {}
    datasets: dict[str, dict[str, object]] = {}
    with h5py.File(path, "r") as handle:
        for name in (
            "identifier_product_doi",
            "instrument",
            "license",
            "platform",
            "processing_version",
            "product_name",
            "time_coverage_end",
            "time_coverage_start",
        ):
            if name in handle.attrs:
                attributes[name] = _normalize_attr(handle.attrs[name])

        def visitor(name: str, item: object) -> None:
            if isinstance(item, h5py.Dataset):
                datasets[name] = {
                    "shape": [int(value) for value in item.shape],
                    "dtype": str(item.dtype),
                    "chunks": (
                        [int(value) for value in item.chunks]
                        if item.chunks is not None
                        else None
                    ),
                    "compression": item.compression,
                }

        handle.visititems(visitor)
    return attributes, datasets


def _validate_parsed_name(
    *,
    spec: Mapping[str, object],
    parsed: Mapping[str, str | None],
    relative_path: str,
) -> list[dict[str, str]]:
    source_id = str(spec["source_id"])
    findings: list[dict[str, str]] = []
    expected = {
        "mission": str(spec["mission"]),
        "suite": str(spec["suite"]),
        "resolution": str(spec["resolution"]),
        "version_tag": str(spec.get("filename_version_tag") or ""),
    }
    for field, expected_value in expected.items():
        actual = str(parsed.get(field) or "")
        if actual != expected_value:
            findings.append(
                _finding(
                    source_id=source_id,
                    relative_path=relative_path,
                    kind="filename_contract_mismatch",
                    detail=f"{field}:expected={expected_value};actual={actual}",
                )
            )
    if str(parsed.get("variable") or "") not in {
        str(value) for value in spec["variables"]
    }:
        findings.append(
            _finding(
                source_id=source_id,
                relative_path=relative_path,
                kind="filename_variable_not_registered",
                detail=str(parsed.get("variable") or ""),
            )
        )
    return findings


def _validate_header(
    *,
    config: Mapping[str, object],
    spec: Mapping[str, object],
    filename: str,
    relative_path: str,
    parsed: Mapping[str, str | None],
    attributes: Mapping[str, str],
    datasets: Mapping[str, Mapping[str, object]],
) -> list[dict[str, str]]:
    source_id = str(spec["source_id"])
    findings: list[dict[str, str]] = []
    expected_attributes = {
        "instrument": str(spec["instrument"]),
        "license": str(config["required_license"]),
        "platform": str(spec["platform"]),
        "product_name": filename,
    }
    for name, expected in expected_attributes.items():
        if attributes.get(name) != expected:
            findings.append(
                _finding(
                    source_id=source_id,
                    relative_path=relative_path,
                    kind="header_attribute_mismatch",
                    detail=f"{name}:expected={expected};actual={attributes.get(name)}",
                )
            )
    version = attributes.get("processing_version")
    if version not in {str(value) for value in spec["processing_versions"]}:
        findings.append(
            _finding(
                source_id=source_id,
                relative_path=relative_path,
                kind="processing_version_not_registered",
                detail=str(version),
            )
        )
    expected_doi = spec.get("expected_header_doi")
    actual_doi = attributes.get("identifier_product_doi")
    if actual_doi is None:
        if spec.get("header_doi_may_be_missing") is not True:
            findings.append(
                _finding(
                    source_id=source_id,
                    relative_path=relative_path,
                    kind="required_header_doi_missing",
                )
            )
    elif expected_doi is None or actual_doi != str(expected_doi):
        findings.append(
            _finding(
                source_id=source_id,
                relative_path=relative_path,
                kind="header_doi_mismatch",
                detail=f"expected={expected_doi};actual={actual_doi}",
            )
        )
    grid_shape = [int(value) for value in spec["grid_shape"]]
    expected_dataset_shapes = {
        "lat": [grid_shape[0]],
        "lon": [grid_shape[1]],
    }
    variable = str(parsed.get("variable") or "")
    primary = str(spec.get("primary_dataset_override") or variable)
    expected_dataset_shapes[primary] = [
        int(value) for value in spec.get("primary_shape", grid_shape)
    ]
    if "wavelength_shape" in spec:
        expected_dataset_shapes["wavelength"] = [
            int(value) for value in spec["wavelength_shape"]
        ]
    for name, shape in (spec.get("additional_required_datasets") or {}).items():
        expected_dataset_shapes[str(name)] = [int(value) for value in shape]
    for name, expected_shape in expected_dataset_shapes.items():
        dataset = datasets.get(name)
        if dataset is None:
            findings.append(
                _finding(
                    source_id=source_id,
                    relative_path=relative_path,
                    kind="required_dataset_missing",
                    detail=name,
                )
            )
        elif dataset["shape"] != expected_shape:
            findings.append(
                _finding(
                    source_id=source_id,
                    relative_path=relative_path,
                    kind="dataset_shape_mismatch",
                    detail=f"{name}:expected={expected_shape};actual={dataset['shape']}",
                )
            )
    return findings


def audit_satellite_files(
    *,
    config: Mapping[str, object],
    source_map_rows: Sequence[Mapping[str, str]],
    inventory_rows: Sequence[Mapping[str, object]],
    source_root: Path,
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, str]],
]:
    specs = {str(spec["source_id"]): spec for spec in config["sources"]}
    selected = [row for row in source_map_rows if row.get("source_id") in specs]
    grouped: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in selected:
        grouped[str(row["source_id"])].append(row)
    inventory_index = {
        (str(row["root_alias"]), str(row["relative_path"])): row
        for row in inventory_rows
    }
    findings: list[dict[str, str]] = []
    file_rows: list[dict[str, object]] = []
    parsed_by_source: dict[str, list[dict[str, str | None]]] = defaultdict(list)
    versions_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    dois_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    zero_paths_seen: set[str] = set()
    resolved_root = source_root.resolve()
    alias = str(config["source_root_alias"])
    chunk_bytes = int(config["hash_chunk_bytes"])

    for source_id, rows in grouped.items():
        spec = specs[source_id]
        required_disposition = spec.get("required_file_disposition")
        for row in sorted(rows, key=lambda item: str(item["relative_path"])):
            relative = str(row["relative_path"])
            inventory_row = inventory_index.get((alias, relative))
            if inventory_row is None or (
                str(inventory_row.get("sha256")) != str(row.get("sha256"))
                or int(inventory_row.get("bytes", -1)) != int(row.get("bytes", -2))
            ):
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path=relative,
                        kind="source_map_inventory_disagreement",
                    )
                )
                continue
            if required_disposition is not None and (
                row.get("file_disposition") != required_disposition
            ):
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path=relative,
                        kind="forbidden_source_disposition_mismatch",
                        detail=str(row.get("file_disposition")),
                    )
                )
            local_path = resolved_root.joinpath(*PurePosixPath(relative).parts).resolve()
            if not local_path.is_relative_to(resolved_root) or not local_path.is_file():
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path=relative,
                        kind="local_file_missing_or_outside_root",
                    )
                )
                continue
            current_bytes = local_path.stat().st_size
            if current_bytes != int(row["bytes"]):
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path=relative,
                        kind="local_file_size_changed",
                    )
                )
                continue
            filename = PurePosixPath(relative).name
            parsed = _parse_filename(filename, str(spec["period"]))
            if parsed is None:
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path=relative,
                        kind="filename_not_parseable",
                    )
                )
                continue
            parsed_by_source[source_id].append(parsed)
            findings.extend(
                _validate_parsed_name(
                    spec=spec,
                    parsed=parsed,
                    relative_path=relative,
                )
            )
            if current_bytes == 0:
                zero_paths_seen.add(relative)
                if row.get("file_disposition") != "excluded_corrupt_or_empty":
                    findings.append(
                        _finding(
                            source_id=source_id,
                            relative_path=relative,
                            kind="zero_byte_file_not_excluded",
                        )
                    )
                if str(row.get("sha256")) != EMPTY_SHA256:
                    findings.append(
                        _finding(
                            source_id=source_id,
                            relative_path=relative,
                            kind="zero_byte_inventory_hash_mismatch",
                        )
                    )
                file_rows.append(
                    {
                        "source_id": source_id,
                        "root_alias": alias,
                        "relative_path": relative,
                        "bytes": 0,
                        "sha256": str(row["sha256"]),
                        "file_disposition": str(row["file_disposition"]),
                        "header_status": "excluded_zero_byte",
                    }
                )
                continue
            with local_path.open("rb") as handle:
                magic = handle.read(8)
            if magic != b"\x89HDF\r\n\x1a\n":
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path=relative,
                        kind="container_magic_mismatch",
                    )
                )
                continue
            current_sha = (
                file_sha256(local_path, chunk_bytes)
                if config.get("rehash_current_files") is True
                else str(row["sha256"])
            )
            if current_sha != str(row["sha256"]):
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path=relative,
                        kind="local_file_hash_changed",
                    )
                )
                continue
            try:
                attributes, datasets = _header_structure(local_path)
            except (OSError, RuntimeError, UnicodeError, ValueError) as exc:
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path=relative,
                        kind="header_open_failed",
                        detail=type(exc).__name__,
                    )
                )
                continue
            findings.extend(
                _validate_header(
                    config=config,
                    spec=spec,
                    filename=filename,
                    relative_path=relative,
                    parsed=parsed,
                    attributes=attributes,
                    datasets=datasets,
                )
            )
            version = attributes.get("processing_version", "missing")
            doi = attributes.get("identifier_product_doi", "missing")
            versions_by_source[source_id][version] += 1
            dois_by_source[source_id][doi] += 1
            variable = str(parsed.get("variable") or "")
            primary = str(spec.get("primary_dataset_override") or variable)
            file_rows.append(
                {
                    "source_id": source_id,
                    "root_alias": alias,
                    "relative_path": relative,
                    "bytes": current_bytes,
                    "sha256": current_sha,
                    "file_disposition": str(row["file_disposition"]),
                    "header_status": "opened_structure_only",
                    "processing_version": version,
                    "identifier_product_doi": doi,
                    "period_start": str(parsed.get("start") or ""),
                    "period_end": str(parsed.get("end") or ""),
                    "filename_variable": variable,
                    "primary_dataset": primary,
                    "primary_shape": json.dumps(
                        (datasets.get(primary) or {}).get("shape"),
                        separators=(",", ":"),
                    ),
                    "primary_dtype": str((datasets.get(primary) or {}).get("dtype", "")),
                }
            )

    expected_zero_paths = {str(path) for path in config["expected_zero_byte_paths"]}
    if zero_paths_seen != expected_zero_paths:
        findings.append(
            _finding(
                source_id="all_satellite_sources",
                relative_path="",
                kind="zero_byte_path_set_mismatch",
                detail=json.dumps(
                    {
                        "expected": sorted(expected_zero_paths),
                        "actual": sorted(zero_paths_seen),
                    },
                    sort_keys=True,
                ),
            )
        )

    summary_rows: list[dict[str, object]] = []
    for source_id, spec in specs.items():
        rows = grouped.get(source_id, [])
        parsed_rows = parsed_by_source.get(source_id, [])
        candidate_count = sum(
            row.get("file_disposition") == "retained_pending_source_approval"
            for row in rows
        )
        actual_counts = {
            "file_count": len(rows),
            "candidate_count": candidate_count,
            "bytes": sum(int(row.get("bytes", 0)) for row in rows),
        }
        expected_counts = {
            "file_count": int(spec["expected_file_count"]),
            "candidate_count": int(spec["expected_candidate_count"]),
            "bytes": int(spec["expected_bytes"]),
        }
        for name, actual in actual_counts.items():
            if actual != expected_counts[name]:
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path="",
                        kind="source_aggregate_count_mismatch",
                        detail=(
                            f"{name}:expected={expected_counts[name]};actual={actual}"
                        ),
                    )
                )
        expected_versions = Counter(
            {str(key): int(value) for key, value in spec["processing_versions"].items()}
        )
        if versions_by_source[source_id] != expected_versions:
            findings.append(
                _finding(
                    source_id=source_id,
                    relative_path="",
                    kind="processing_version_distribution_mismatch",
                    detail=(
                        f"expected={dict(expected_versions)};"
                        f"actual={dict(versions_by_source[source_id])}"
                    ),
                )
            )
        variables = {str(row.get("variable") or "") for row in parsed_rows}
        months = {
            f"{str(row.get('start') or '')[:4]}-{str(row.get('start') or '')[4:6]}"
            for row in parsed_rows
        }
        if "coverage" in spec:
            coverage = spec["coverage"]
            expected_months = _month_keys(
                str(coverage["start_month"]), str(coverage["end_month"])
            ) - {str(value) for value in coverage.get("missing_months", [])}
            if months != expected_months:
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path="",
                        kind="monthly_coverage_mismatch",
                        detail=(
                            f"missing={sorted(expected_months - months)};"
                            f"extra={sorted(months - expected_months)}"
                        ),
                    )
                )
            expected_pairs = {
                (month, variable)
                for month in expected_months
                for variable in {str(value) for value in spec["variables"]}
            }
            actual_pairs = {
                (
                    f"{str(row.get('start') or '')[:4]}-"
                    f"{str(row.get('start') or '')[4:6]}",
                    str(row.get("variable") or ""),
                )
                for row in parsed_rows
            }
            if actual_pairs != expected_pairs:
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path="",
                        kind="month_variable_cartesian_mismatch",
                    )
                )
        else:
            dates = sorted(str(row.get("start") or "") for row in parsed_rows)
            expected_range = spec["selected_date_range"]
            actual_range = (
                f"{dates[0][:4]}-{dates[0][4:6]}-{dates[0][6:8]}" if dates else "",
                f"{dates[-1][:4]}-{dates[-1][4:6]}-{dates[-1][6:8]}" if dates else "",
            )
            if actual_range != (str(expected_range["first"]), str(expected_range["last"])):
                findings.append(
                    _finding(
                        source_id=source_id,
                        relative_path="",
                        kind="selected_daily_date_range_mismatch",
                        detail=str(actual_range),
                    )
                )
        summary_rows.append(
            {
                "source_id": source_id,
                "file_count": actual_counts["file_count"],
                "candidate_file_count": actual_counts["candidate_count"],
                "excluded_file_count": (
                    actual_counts["file_count"] - actual_counts["candidate_count"]
                ),
                "bytes": actual_counts["bytes"],
                "header_opened_file_count": sum(
                    row["source_id"] == source_id
                    and row["header_status"] == "opened_structure_only"
                    for row in file_rows
                ),
                "zero_byte_file_count": sum(
                    row["source_id"] == source_id
                    and row["header_status"] == "excluded_zero_byte"
                    for row in file_rows
                ),
                "processing_version_counts": json.dumps(
                    dict(sorted(versions_by_source[source_id].items())),
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "header_doi_counts": json.dumps(
                    dict(sorted(dois_by_source[source_id].items())),
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "filename_variables": ";".join(sorted(variables)),
                "first_period_start": min(
                    (str(row.get("start") or "") for row in parsed_rows),
                    default="",
                ),
                "last_period_start": max(
                    (str(row.get("start") or "") for row in parsed_rows),
                    default="",
                ),
                "selection_lineage_status": str(
                    spec.get("selection_lineage_status", "not_applicable")
                ),
                "doi_reconciliation_status": str(
                    spec.get("doi_reconciliation_status", "not_applicable")
                ),
                "approved_for_modeling": False,
            }
        )
    return file_rows, summary_rows, findings


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    fields = sorted({str(key) for row in rows for key in row})
    if not fields:
        fields = ["severity", "kind", "source_id", "relative_path", "detail"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def run_satellite_source_structure_audit(
    *,
    config_path: Path,
    inventory_path: Path,
    inventory_manifest_path: Path,
    source_registry_dir: Path,
    source_registry_config_path: Path,
    root_aliases_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    config = load_satellite_audit_config(config_path)
    inventory_rows, inventory_manifest = validate_fullhash_inventory_authority(
        inventory_path=inventory_path,
        manifest_path=inventory_manifest_path,
    )
    inventory_fingerprint = str(inventory_manifest["inventory_fingerprint"])
    source_map_rows, registry_manifest = validate_source_registry_authority(
        registry_dir=source_registry_dir,
        registry_config_path=source_registry_config_path,
        inventory_fingerprint=inventory_fingerprint,
    )
    source_root = _load_root_alias(
        root_aliases_path,
        str(config["source_root_alias"]),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    file_rows, summaries, findings = audit_satellite_files(
        config=config,
        source_map_rows=source_map_rows,
        inventory_rows=inventory_rows,
        source_root=source_root,
    )
    files_path = output_dir / "satellite_file_structure.jsonl"
    summary_path = output_dir / "satellite_source_structure_summary.csv"
    findings_path = output_dir / "findings.csv"
    _write_jsonl(files_path, file_rows)
    _write_csv(summary_path, summaries)
    _write_csv(findings_path, findings)
    artifacts = {
        "file_structure": {
            "path": files_path.name,
            "sha256": file_sha256(files_path),
        },
        "source_summary": {
            "path": summary_path.name,
            "sha256": file_sha256(summary_path),
        },
        "findings": {
            "path": findings_path.name,
            "sha256": file_sha256(findings_path),
        },
    }
    critical_or_important = sum(
        finding["severity"] in {"Critical", "Important"} for finding in findings
    )
    manifest = {
        "schema_version": 1,
        "audit_id": config["audit_id"],
        "status": "passed_structure_only" if critical_or_important == 0 else "blocked",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "inventory_fingerprint": inventory_fingerprint,
        "config_sha256": file_sha256(config_path),
        "implementation_sha256": file_sha256(Path(__file__)),
        "source_registry_manifest_sha256": file_sha256(
            source_registry_dir / "source_registry_manifest.json"
        ),
        "source_registry_audit_id": registry_manifest["audit_id"],
        "counts": {
            "source_records": len(summaries),
            "parent_files": len(file_rows),
            "parent_bytes": sum(int(row["bytes"]) for row in file_rows),
            "header_opened_files": sum(
                row["header_status"] == "opened_structure_only" for row in file_rows
            ),
            "zero_byte_files": sum(
                row["header_status"] == "excluded_zero_byte" for row in file_rows
            ),
            "findings": len(findings),
            "critical_or_important_findings": critical_or_important,
        },
        "declarations": {
            "all_selected_parent_bytes_rehashed": config["rehash_current_files"] is True,
            "container_and_HDF5_metadata_opened": True,
            "coordinate_or_scientific_arrays_indexed": False,
            "target_values_read": False,
            "formal_test_values_read": False,
            "files_moved_or_deleted": False,
            "scientific_resolution_changed": False,
            "source_approved_for_modeling": False,
            "target_adjacent_adg443_used_as_predictor_or_validation_input": False,
        },
        "artifacts": artifacts,
    }
    manifest_path = output_dir / "satellite_structure_audit_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "manifest": manifest_path,
        "file_structure": files_path,
        "source_summary": summary_path,
        "findings": findings_path,
    }


__all__ = [
    "SatelliteSourceAuditError",
    "audit_satellite_files",
    "load_satellite_audit_config",
    "run_satellite_source_structure_audit",
]
