"""Coordinate-value and storage-encoding audit for registered satellite files."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
import yaml


class SatelliteCoordinateEncodingError(RuntimeError):
    """Raised when a coordinate/encoding audit authority is malformed."""


def _sha256(path: Path, *, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise SatelliteCoordinateEncodingError(f"invalid schema: {path.name}")
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SatelliteCoordinateEncodingError(f"invalid JSON object: {path.name}")
    return payload


def _scalar_attr(dataset: h5py.Dataset, name: str) -> Any:
    if name not in dataset.attrs:
        return None
    value = dataset.attrs[name]
    array = np.asarray(value)
    if array.size != 1:
        return array.tolist()
    scalar = array.reshape(-1)[0]
    if isinstance(scalar, bytes):
        return scalar.decode("utf-8", errors="strict")
    if isinstance(scalar, np.generic):
        return scalar.item()
    return scalar


def _same(actual: Any, expected: Any) -> bool:
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return False
        return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12)
    return actual == expected


def _grid_signature(latitude: np.ndarray, longitude: np.ndarray) -> str:
    digest = hashlib.sha256()
    for values in (latitude, longitude):
        digest.update(str(values.dtype).encode("ascii"))
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _finding(
    code: str,
    detail: str,
    *,
    source_id: str,
    relative_path: str,
    severity: str = "Important",
) -> dict[str, str]:
    return {
        "severity": severity,
        "code": code,
        "source_id": source_id,
        "relative_path": relative_path,
        "detail": detail,
    }


def _check_encoding(
    dataset: h5py.Dataset,
    contract: Mapping[str, Any],
    *,
    source_id: str,
    relative_path: str,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    findings: list[dict[str, str]] = []
    observed = {
        "dtype": str(dataset.dtype),
        "fill_value": _scalar_attr(dataset, "_FillValue"),
        "valid_min": _scalar_attr(dataset, "valid_min"),
        "valid_max": _scalar_attr(dataset, "valid_max"),
        "scale_factor": _scalar_attr(dataset, "scale_factor"),
        "add_offset": _scalar_attr(dataset, "add_offset"),
        "units": _scalar_attr(dataset, "units"),
        "long_name": _scalar_attr(dataset, "long_name"),
        "standard_name": _scalar_attr(dataset, "standard_name"),
    }
    for key in ("dtype", "fill_value", "valid_min", "valid_max", "scale_factor", "add_offset"):
        if key in contract and not _same(observed[key], contract[key]):
            findings.append(
                _finding(
                    "primary_encoding_mismatch",
                    f"{key}:expected={contract[key]!r};actual={observed[key]!r}",
                    source_id=source_id,
                    relative_path=relative_path,
                )
            )
    allowed_units = {str(item) for item in contract["units_allowed"]}
    if observed["units"] not in allowed_units:
        findings.append(
            _finding(
                "primary_units_mismatch",
                f"expected_one_of={sorted(allowed_units)!r};actual={observed['units']!r}",
                source_id=source_id,
                relative_path=relative_path,
            )
        )
    prefix = str(contract["long_name_prefix"])
    if not isinstance(observed["long_name"], str) or not observed["long_name"].startswith(prefix):
        findings.append(
            _finding(
                "primary_long_name_mismatch",
                f"expected_prefix={prefix!r};actual={observed['long_name']!r}",
                source_id=source_id,
                relative_path=relative_path,
            )
        )
    if "standard_name" in contract and observed["standard_name"] != contract["standard_name"]:
        findings.append(
            _finding(
                "primary_standard_name_mismatch",
                f"expected={contract['standard_name']!r};actual={observed['standard_name']!r}",
                source_id=source_id,
                relative_path=relative_path,
            )
        )
    observed["canonical_units"] = str(contract["canonical_units"])
    observed["unit_conversion_factor"] = float(contract.get("unit_conversion_factor", 1.0))
    return observed, findings


def run_satellite_coordinate_encoding_audit(
    *,
    config_path: Path,
    structure_config_path: Path,
    structure_dir: Path,
    root_aliases_path: Path,
    output_dir: Path,
    implementation_path: Path,
) -> dict[str, Any]:
    config = _load_yaml(config_path)
    required_switches = {
        "rehash_current_parent_files": True,
        "target_values_may_be_read": False,
        "scientific_array_values_may_be_read": False,
        "coordinate_array_values_may_be_read": True,
        "scientific_resolution_may_be_changed": False,
        "canonical_grid_mapping_may_aggregate_or_resample": False,
    }
    for name, required in required_switches.items():
        if config.get(name) is not required:
            raise SatelliteCoordinateEncodingError(
                f"unsafe coordinate/encoding audit switch: {name}"
            )
    hash_chunk_bytes = config.get("hash_chunk_bytes")
    if (
        not isinstance(hash_chunk_bytes, int)
        or isinstance(hash_chunk_bytes, bool)
        or hash_chunk_bytes < 1024 * 1024
    ):
        raise SatelliteCoordinateEncodingError("invalid hash_chunk_bytes")
    structure_config = _load_yaml(structure_config_path)
    structure_manifest_path = structure_dir / "satellite_structure_audit_manifest.json"
    structure_manifest = _load_json(structure_manifest_path)
    file_structure_path = structure_dir / str(
        structure_manifest["artifacts"]["file_structure"]["path"]
    )
    if _sha256(structure_config_path) != config["expected_structure_config_sha256"]:
        raise SatelliteCoordinateEncodingError("tracked structure config hash mismatch")
    expected_file_hash = str(config["expected_file_structure_sha256"])
    if structure_manifest["artifacts"]["file_structure"]["sha256"] != expected_file_hash:
        raise SatelliteCoordinateEncodingError("structure manifest file-table hash mismatch")
    if _sha256(file_structure_path) != expected_file_hash:
        raise SatelliteCoordinateEncodingError("structure file-table bytes changed")
    if structure_manifest.get("status") != "passed_structure_only":
        raise SatelliteCoordinateEncodingError("structure authority did not pass")

    aliases = _load_json(root_aliases_path)
    root_alias = str(config["source_root_alias"])
    if root_alias not in aliases:
        raise SatelliteCoordinateEncodingError("source root alias is unresolved")
    source_root = Path(str(aliases[root_alias])).resolve()
    source_specs = {str(item["source_id"]): item for item in structure_config["sources"]}
    contracts = config["encoding_contracts"]

    source_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with file_structure_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            source_rows[str(row["source_id"])].append(row)
    if set(source_rows) != set(source_specs):
        raise SatelliteCoordinateEncodingError("source sets differ from structure config")

    findings: list[dict[str, str]] = []
    file_results: list[dict[str, Any]] = []
    parent_results: list[dict[str, Any]] = []
    opened = 0
    zero_bytes = 0
    rehashed_files = 0
    rehashed_bytes = 0
    for source_id in sorted(source_rows):
        spec = source_specs[source_id]
        suite = str(spec["suite"])
        if suite not in contracts:
            raise SatelliteCoordinateEncodingError(f"missing encoding contract: {suite}")
        encoding_contract = contracts[suite]
        resolution = str(spec["resolution"])
        coordinate_contract = config["coordinate_contracts"][resolution]
        allowed_signatures = set(
            config.get("source_grid_signature_overrides", {}).get(
                source_id, coordinate_contract["allowed_grid_signatures"]
            )
        )
        for authority_row in sorted(source_rows[source_id], key=lambda item: item["relative_path"]):
            relative_path = str(authority_row["relative_path"])
            path = (source_root / relative_path).resolve()
            try:
                path.relative_to(source_root)
            except ValueError as exc:
                raise SatelliteCoordinateEncodingError("source path escaped root") from exc
            current_bytes = path.stat().st_size
            current_sha256 = _sha256(path, chunk_bytes=hash_chunk_bytes)
            rehashed_files += 1
            rehashed_bytes += current_bytes
            expected_bytes = int(authority_row["bytes"])
            expected_sha256 = str(authority_row["sha256"])
            parent_matches = (
                current_bytes == expected_bytes and current_sha256 == expected_sha256
            )
            parent_results.append(
                {
                    "source_id": source_id,
                    "relative_path": relative_path,
                    "bytes": current_bytes,
                    "sha256": current_sha256,
                    "matches_structure_authority": parent_matches,
                }
            )
            if not parent_matches:
                findings.append(
                    _finding(
                        "parent_content_drift",
                        (
                            f"expected_bytes={expected_bytes};actual_bytes={current_bytes};"
                            f"expected_sha256={expected_sha256};actual_sha256={current_sha256}"
                        ),
                        source_id=source_id,
                        relative_path=relative_path,
                        severity="Critical",
                    )
                )
                continue
            status = str(authority_row["header_status"])
            if status == "excluded_zero_byte":
                zero_bytes += 1
                continue
            if status != "opened_structure_only":
                findings.append(
                    _finding(
                        "unexpected_structure_status",
                        status,
                        source_id=source_id,
                        relative_path=relative_path,
                    )
                )
                continue
            primary_name = str(authority_row["primary_dataset"])
            with h5py.File(path, "r") as handle:
                latitude = np.asarray(handle["lat"][...])
                longitude = np.asarray(handle["lon"][...])
                expected_shape = tuple(int(value) for value in coordinate_contract["shape"])
                if (latitude.size, longitude.size) != expected_shape:
                    findings.append(
                        _finding(
                            "coordinate_shape_mismatch",
                            f"expected={expected_shape};actual={(latitude.size, longitude.size)}",
                            source_id=source_id,
                            relative_path=relative_path,
                        )
                    )
                expected_latitude = 90.0 - (
                    np.arange(latitude.size, dtype=np.float64) + 0.5
                ) * 180.0 / latitude.size
                expected_longitude = -180.0 + (
                    np.arange(longitude.size, dtype=np.float64) + 0.5
                ) * 360.0 / longitude.size
                latitude_error = float(
                    np.max(np.abs(latitude.astype(np.float64) - expected_latitude))
                )
                longitude_error = float(
                    np.max(np.abs(longitude.astype(np.float64) - expected_longitude))
                )
                tolerance = float(coordinate_contract["maximum_absolute_centre_error_degrees"])
                signature = _grid_signature(latitude, longitude)
                if signature not in allowed_signatures:
                    findings.append(
                        _finding(
                            "unapproved_grid_signature",
                            signature,
                            source_id=source_id,
                            relative_path=relative_path,
                        )
                    )
                if latitude_error > tolerance or longitude_error > tolerance:
                    findings.append(
                        _finding(
                            "coordinate_centre_error_exceeded",
                            f"latitude={latitude_error};longitude={longitude_error};limit={tolerance}",
                            source_id=source_id,
                            relative_path=relative_path,
                        )
                    )
                if not np.all(np.diff(latitude) < 0) or not np.all(np.diff(longitude) > 0):
                    findings.append(
                        _finding(
                            "coordinate_monotonicity_failed",
                            "latitude must decrease and longitude must increase",
                            source_id=source_id,
                            relative_path=relative_path,
                        )
                    )
                for coordinate_name, expected_units in (
                    ("lat", coordinate_contract["latitude_units"]),
                    ("lon", coordinate_contract["longitude_units"]),
                ):
                    actual_units = _scalar_attr(handle[coordinate_name], "units")
                    if actual_units != expected_units:
                        findings.append(
                            _finding(
                                "coordinate_units_mismatch",
                                f"{coordinate_name}:expected={expected_units};actual={actual_units}",
                                source_id=source_id,
                                relative_path=relative_path,
                            )
                        )
                primary = handle[primary_name]
                observed_encoding, encoding_findings = _check_encoding(
                    primary,
                    encoding_contract,
                    source_id=source_id,
                    relative_path=relative_path,
                )
                findings.extend(encoding_findings)
                quality_contract = encoding_contract.get("quality_dataset")
                if quality_contract:
                    quality_name = str(quality_contract["name"])
                    if quality_name not in handle:
                        findings.append(
                            _finding(
                                "quality_dataset_missing",
                                quality_name,
                                source_id=source_id,
                                relative_path=relative_path,
                            )
                        )
                    else:
                        quality = handle[quality_name]
                        for key, attr_name in (
                            ("dtype", None),
                            ("fill_value", "_FillValue"),
                            ("valid_min", "valid_min"),
                            ("valid_max", "valid_max"),
                        ):
                            actual = str(quality.dtype) if attr_name is None else _scalar_attr(quality, attr_name)
                            if not _same(actual, quality_contract[key]):
                                findings.append(
                                    _finding(
                                        "quality_encoding_mismatch",
                                        f"{key}:expected={quality_contract[key]!r};actual={actual!r}",
                                        source_id=source_id,
                                        relative_path=relative_path,
                                    )
                                )
                wavelength_contract = config.get("wavelength_contracts", {}).get(source_id)
                wavelength_signature = "not_applicable"
                if wavelength_contract:
                    wavelength = handle[str(wavelength_contract["dataset"])]
                    wavelength_values = np.asarray(wavelength[...])
                    wavelength_signature = hashlib.sha256(
                        wavelength_values.tobytes(order="C")
                    ).hexdigest()
                    if str(wavelength.dtype) != wavelength_contract["dtype"]:
                        findings.append(
                            _finding(
                                "wavelength_dtype_mismatch",
                                str(wavelength.dtype),
                                source_id=source_id,
                                relative_path=relative_path,
                            )
                        )
                    if _scalar_attr(wavelength, "units") != wavelength_contract["units"]:
                        findings.append(
                            _finding(
                                "wavelength_units_mismatch",
                                str(_scalar_attr(wavelength, "units")),
                                source_id=source_id,
                                relative_path=relative_path,
                            )
                        )
                    if wavelength_values.tolist() != wavelength_contract["values"]:
                        findings.append(
                            _finding(
                                "wavelength_values_mismatch",
                                wavelength_signature,
                                source_id=source_id,
                                relative_path=relative_path,
                            )
                        )
                if encoding_contract.get("required_disposition") and authority_row["file_disposition"] != encoding_contract["required_disposition"]:
                    findings.append(
                        _finding(
                            "forbidden_source_disposition_mismatch",
                            str(authority_row["file_disposition"]),
                            source_id=source_id,
                            relative_path=relative_path,
                            severity="Critical",
                        )
                    )
                file_results.append(
                    {
                        "source_id": source_id,
                        "relative_path": relative_path,
                        "parent_bytes": current_bytes,
                        "parent_sha256": current_sha256,
                        "primary_dataset": primary_name,
                        "grid_signature": signature,
                        "latitude_max_abs_centre_error_degrees": latitude_error,
                        "longitude_max_abs_centre_error_degrees": longitude_error,
                        "primary_dtype": observed_encoding["dtype"],
                        "declared_units": observed_encoding["units"],
                        "canonical_units": observed_encoding["canonical_units"],
                        "unit_conversion_factor": observed_encoding["unit_conversion_factor"],
                        "wavelength_signature": wavelength_signature,
                    }
                )
                opened += 1

    if opened != int(config["expected_opened_files"]):
        findings.append(
            _finding(
                "opened_file_count_mismatch",
                f"expected={config['expected_opened_files']};actual={opened}",
                source_id="all_satellite_sources",
                relative_path="",
                severity="Critical",
            )
        )
    if zero_bytes != int(config["expected_zero_byte_files"]):
        findings.append(
            _finding(
                "zero_byte_count_mismatch",
                f"expected={config['expected_zero_byte_files']};actual={zero_bytes}",
                source_id="all_satellite_sources",
                relative_path="",
                severity="Critical",
            )
        )
    expected_parent_files = int(structure_manifest["counts"]["parent_files"])
    expected_parent_bytes = int(structure_manifest["counts"]["parent_bytes"])
    if rehashed_files != expected_parent_files or rehashed_bytes != expected_parent_bytes:
        findings.append(
            _finding(
                "parent_rehash_totals_mismatch",
                (
                    f"expected_files={expected_parent_files};actual_files={rehashed_files};"
                    f"expected_bytes={expected_parent_bytes};actual_bytes={rehashed_bytes}"
                ),
                source_id="all_satellite_sources",
                relative_path="",
                severity="Critical",
            )
        )

    summaries: list[dict[str, Any]] = []
    for source_id in sorted(source_rows):
        rows = [row for row in file_results if row["source_id"] == source_id]
        summaries.append(
            {
                "source_id": source_id,
                "opened_files": len(rows),
                "grid_signature_counts": json.dumps(
                    Counter(row["grid_signature"] for row in rows), sort_keys=True
                ),
                "declared_unit_counts": json.dumps(
                    Counter(row["declared_units"] for row in rows), sort_keys=True
                ),
                "maximum_latitude_error_degrees": max(
                    (row["latitude_max_abs_centre_error_degrees"] for row in rows),
                    default=0.0,
                ),
                "maximum_longitude_error_degrees": max(
                    (row["longitude_max_abs_centre_error_degrees"] for row in rows),
                    default=0.0,
                ),
                "wavelength_signature_counts": json.dumps(
                    Counter(
                        row["wavelength_signature"]
                        for row in rows
                        if row["wavelength_signature"] != "not_applicable"
                    ),
                    sort_keys=True,
                ),
                "approved_for_scientific_value_scan": False,
                "approved_for_modeling": False,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    file_results_path = output_dir / "satellite_file_coordinate_encoding.jsonl"
    parent_results_path = output_dir / "satellite_parent_content_verification.jsonl"
    summary_path = output_dir / "satellite_coordinate_encoding_summary.csv"
    findings_path = output_dir / "findings.csv"
    _write_jsonl(file_results_path, file_results)
    _write_jsonl(parent_results_path, parent_results)
    _write_csv(
        summary_path,
        summaries,
        [
            "source_id",
            "opened_files",
            "grid_signature_counts",
            "declared_unit_counts",
            "maximum_latitude_error_degrees",
            "maximum_longitude_error_degrees",
            "wavelength_signature_counts",
            "approved_for_scientific_value_scan",
            "approved_for_modeling",
        ],
    )
    _write_csv(
        findings_path,
        findings,
        ["severity", "code", "source_id", "relative_path", "detail"],
    )
    blockers = sum(item["severity"] in {"Critical", "Important"} for item in findings)
    manifest = {
        "schema_version": 1,
        "audit_id": str(config["audit_id"]),
        "status": "passed_coordinate_and_encoding_only" if blockers == 0 else "blocked",
        "config_sha256": _sha256(config_path),
        "implementation_sha256": _sha256(implementation_path),
        "structure_authority": {
            "audit_id": structure_manifest["audit_id"],
            "config_sha256": structure_manifest["config_sha256"],
            "file_structure_sha256": expected_file_hash,
            "inventory_fingerprint": structure_manifest["inventory_fingerprint"],
        },
        "counts": {
            "source_records": len(summaries),
            "parent_files_rehashed": rehashed_files,
            "parent_bytes_rehashed": rehashed_bytes,
            "coordinate_and_encoding_opened_files": opened,
            "zero_byte_files_not_opened": zero_bytes,
            "findings": len(findings),
            "critical_or_important_findings": blockers,
        },
        "declarations": {
            "all_parent_files_rehashed_against_structure_authority": True,
            "coordinate_arrays_read_at_native_resolution": True,
            "pace_wavelength_arrays_read": True,
            "scientific_array_values_read": False,
            "quality_flag_array_values_read": False,
            "target_values_read": False,
            "formal_test_values_read": False,
            "files_moved_or_deleted": False,
            "scientific_resolution_changed": False,
            "coordinate_normalization_aggregates_or_resamples": False,
            "source_approved_for_scientific_value_scan": False,
            "source_approved_for_modeling": False,
            "target_adjacent_adg443_used_as_predictor_or_validation_input": False,
        },
        "artifacts": {
            "parent_content_verification": {
                "path": parent_results_path.name,
                "sha256": _sha256(parent_results_path),
            },
            "file_coordinate_encoding": {
                "path": file_results_path.name,
                "sha256": _sha256(file_results_path),
            },
            "source_summary": {"path": summary_path.name, "sha256": _sha256(summary_path)},
            "findings": {"path": findings_path.name, "sha256": _sha256(findings_path)},
        },
    }
    manifest_path = output_dir / "satellite_coordinate_encoding_manifest.json"
    _write_json(manifest_path, manifest)
    return manifest


__all__ = ["SatelliteCoordinateEncodingError", "run_satellite_coordinate_encoding_audit"]
