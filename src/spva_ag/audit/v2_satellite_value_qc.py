"""Full native-cell value and declared-QC scan for eligible satellite sources."""

from __future__ import annotations

import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping

import h5py
import numpy as np
import yaml


class SatelliteValueQCAuditError(RuntimeError):
    """Raised when the value/QC authority or execution boundary is invalid."""


def _sha256(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SatelliteValueQCAuditError(f"invalid JSON object: {path.name}")
    return payload


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise SatelliteValueQCAuditError(f"invalid YAML authority: {path.name}")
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


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _finding(
    severity: str,
    code: str,
    source_id: str,
    relative_path: str,
    detail: str,
) -> dict[str, str]:
    return {
        "severity": severity,
        "code": code,
        "source_id": source_id,
        "relative_path": relative_path,
        "detail": detail,
    }


def _scan_task(task: dict[str, Any]) -> dict[str, Any]:
    path = Path(task.pop("absolute_path"))
    source_id = str(task["source_id"])
    relative_path = str(task["relative_path"])
    current_bytes = path.stat().st_size
    current_sha256 = _sha256(path, int(task["hash_chunk_bytes"]))
    if (
        current_bytes != int(task["parent_bytes"])
        or current_sha256 != str(task["parent_sha256"])
    ):
        return {
            "source_id": source_id,
            "relative_path": relative_path,
            "parent_bytes": current_bytes,
            "parent_sha256": current_sha256,
            "scientific_cells": 0,
            "band_rows": [],
            "quality_rows": [],
            "findings": [
                _finding(
                    "Critical",
                    "parent_content_drift",
                    source_id,
                    relative_path,
                    "current size or SHA-256 differs from coordinate authority",
                )
            ],
        }

    findings: list[dict[str, str]] = []
    band_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    try:
        with h5py.File(path, "r") as handle:
            dataset = handle[str(task["primary_dataset"])]
            if dataset.ndim not in {2, 3}:
                raise SatelliteValueQCAuditError("scientific dataset must be 2D or 3D")
            band_count = 1 if dataset.ndim == 2 else int(dataset.shape[-1])
            wavelengths = task.get("wavelength_values")
            if dataset.ndim == 3:
                if not isinstance(wavelengths, list) or len(wavelengths) != band_count:
                    raise SatelliteValueQCAuditError("3D wavelength authority mismatch")
            else:
                wavelengths = [None]

            total = np.zeros(band_count, dtype=np.int64)
            fill_count = np.zeros(band_count, dtype=np.int64)
            nonfinite_count = np.zeros(band_count, dtype=np.int64)
            below_count = np.zeros(band_count, dtype=np.int64)
            above_count = np.zeros(band_count, dtype=np.int64)
            valid_count = np.zeros(band_count, dtype=np.int64)
            negative_beyond_half_step_count = np.zeros(band_count, dtype=np.int64)
            raw_min = np.full(band_count, np.inf, dtype=np.float64)
            raw_max = np.full(band_count, -np.inf, dtype=np.float64)

            fill_value = task["fill_value"]
            valid_min = task["valid_min"]
            valid_max = task["valid_max"]
            scale = float(task.get("scale_factor", 1.0))
            offset = float(task.get("add_offset", 0.0))
            if scale <= 0:
                raise SatelliteValueQCAuditError("non-positive scale factor is unsupported")
            integer_storage = np.issubdtype(dataset.dtype, np.integer)
            decoded_zero_tolerance = scale / 2.0 if integer_storage else 0.0
            negative_threshold = (-offset - decoded_zero_tolerance) / scale
            block_rows = int(
                task["row_block_2d"] if dataset.ndim == 2 else task["row_block_3d"]
            )

            quality = None
            quality_contract = task.get("quality_contract")
            quality_counts = {str(level): 0 for level in range(6)}
            quality_joint_valid = {str(level): 0 for level in range(6)}
            quality_fill_count = 0
            quality_invalid_count = 0
            quality_total = 0
            if quality_contract:
                quality = handle[str(quality_contract["name"])]
                if quality.shape != dataset.shape:
                    raise SatelliteValueQCAuditError("quality/scientific shape mismatch")

            for start in range(0, int(dataset.shape[0]), block_rows):
                stop = min(start + block_rows, int(dataset.shape[0]))
                values = np.asarray(dataset[start:stop, ...])
                if dataset.ndim == 2:
                    values = values[..., np.newaxis]
                finite = np.isfinite(values)
                fill = values == fill_value
                base = finite & ~fill
                below = base & (values < valid_min)
                above = base & (values > valid_max)
                valid = base & ~below & ~above
                axes = (0, 1)
                cells_per_band = int(values.shape[0] * values.shape[1])
                total += cells_per_band
                fill_count += np.count_nonzero(fill, axis=axes)
                nonfinite_count += np.count_nonzero(~finite, axis=axes)
                below_count += np.count_nonzero(below, axis=axes)
                above_count += np.count_nonzero(above, axis=axes)
                valid_count += np.count_nonzero(valid, axis=axes)
                negative_beyond_half_step_count += np.count_nonzero(
                    valid & (values < negative_threshold), axis=axes
                )
                block_min = np.min(
                    np.where(valid, values, np.inf), axis=axes
                ).astype(np.float64)
                block_max = np.max(
                    np.where(valid, values, -np.inf), axis=axes
                ).astype(np.float64)
                raw_min = np.minimum(raw_min, block_min)
                raw_max = np.maximum(raw_max, block_max)

                if quality is not None:
                    quality_values = np.asarray(quality[start:stop, ...])
                    quality_total += int(quality_values.size)
                    quality_fill = quality_values == quality_contract["fill_value"]
                    quality_fill_count += int(np.count_nonzero(quality_fill))
                    known_count = 0
                    scientific_valid = valid[..., 0]
                    for level in range(6):
                        level_mask = quality_values == level
                        count = int(np.count_nonzero(level_mask))
                        quality_counts[str(level)] += count
                        quality_joint_valid[str(level)] += int(
                            np.count_nonzero(level_mask & scientific_valid)
                        )
                        known_count += count
                    quality_invalid_count += int(
                        quality_values.size - np.count_nonzero(quality_fill) - known_count
                    )

            for band_index in range(band_count):
                has_valid = int(valid_count[band_index]) > 0
                minimum = float(raw_min[band_index]) if has_valid else None
                maximum = float(raw_max[band_index]) if has_valid else None
                decoded_minimum = minimum * scale + offset if minimum is not None else None
                decoded_maximum = maximum * scale + offset if maximum is not None else None
                if (
                    decoded_minimum is not None
                    and abs(decoded_minimum) <= decoded_zero_tolerance
                ):
                    decoded_minimum = 0.0
                if (
                    decoded_maximum is not None
                    and abs(decoded_maximum) <= decoded_zero_tolerance
                ):
                    decoded_maximum = 0.0
                band_rows.append(
                    {
                        "source_id": source_id,
                        "relative_path": relative_path,
                        "parent_bytes": current_bytes,
                        "parent_sha256": current_sha256,
                        "primary_dataset": str(task["primary_dataset"]),
                        "band_index": band_index,
                        "wavelength_nm": wavelengths[band_index],
                        "total_cells": int(total[band_index]),
                        "fill_count": int(fill_count[band_index]),
                        "nonfinite_count": int(nonfinite_count[band_index]),
                        "below_declared_valid_count": int(below_count[band_index]),
                        "above_declared_valid_count": int(above_count[band_index]),
                        "valid_count": int(valid_count[band_index]),
                        "decoded_negative_beyond_half_step_count": int(
                            negative_beyond_half_step_count[band_index]
                        ),
                        "stored_valid_minimum": minimum,
                        "stored_valid_maximum": maximum,
                        "decoded_valid_minimum": decoded_minimum,
                        "decoded_valid_maximum": decoded_maximum,
                        "decoded_zero_tolerance": decoded_zero_tolerance,
                        "canonical_units": str(task["canonical_units"]),
                    }
                )
            if quality is not None:
                quality_rows.append(
                    {
                        "source_id": source_id,
                        "relative_path": relative_path,
                        "parent_sha256": current_sha256,
                        "quality_dataset": str(quality_contract["name"]),
                        "total_cells": quality_total,
                        "fill_count": quality_fill_count,
                        "invalid_other_count": quality_invalid_count,
                        "level_counts": quality_counts,
                        "scientific_valid_by_level": quality_joint_valid,
                    }
                )
                if quality_invalid_count:
                    findings.append(
                        _finding(
                            "Important",
                            "quality_value_outside_declared_encoding",
                            source_id,
                            relative_path,
                            f"invalid_other_count={quality_invalid_count}",
                        )
                    )
    except Exception as exc:  # pragma: no cover - defensive boundary
        findings.append(
            _finding(
                "Critical",
                "scientific_value_scan_failed",
                source_id,
                relative_path,
                type(exc).__name__,
            )
        )
        band_rows = []
        quality_rows = []

    return {
        "source_id": source_id,
        "relative_path": relative_path,
        "parent_bytes": current_bytes,
        "parent_sha256": current_sha256,
        "scientific_cells": sum(row["total_cells"] for row in band_rows),
        "band_rows": band_rows,
        "quality_rows": quality_rows,
        "findings": findings,
    }


def _validate_read_boundary(config: Mapping[str, Any]) -> None:
    boundary = config.get("read_boundary", {})
    required = {
        "rehash_selected_parent_files": True,
        "scientific_array_values_may_be_read": True,
        "quality_array_values_may_be_read": True,
        "coordinate_arrays_may_be_read": False,
        "target_values_may_be_read": False,
        "formal_test_values_may_be_read": False,
        "excluded_source_values_may_be_read": False,
        "sampling_allowed": False,
        "every_native_cell_and_band_required": True,
        "scientific_resolution_may_be_changed": False,
        "files_may_be_moved_or_deleted": False,
    }
    for name, expected in required.items():
        if boundary.get(name) is not expected:
            raise SatelliteValueQCAuditError(f"unsafe value/QC read boundary: {name}")
    if boundary.get("allowed_quality_datasets") != ["qual_sst"]:
        raise SatelliteValueQCAuditError("quality dataset allowlist changed")
    required_exclusions = {
        "modis_aqua_l3m_daily_rrs443_uvae_subset_2022": (
            "pending_target_independent_selection_lineage"
        ),
        "modis_aqua_l3m_daily_rrs555_uvae_subset_2022": (
            "pending_target_independent_selection_lineage"
        ),
        "modis_aqua_l3m_iop_adg443_uvae_2022": "forbidden_target_adjacent_predictor",
    }
    if config.get("eligibility", {}).get("excluded_sources") != required_exclusions:
        raise SatelliteValueQCAuditError("value/QC source exclusions changed")
    if config.get("status_after_pass") != "passed_full_value_and_declared_qc_scan_only":
        raise SatelliteValueQCAuditError("value/QC pass status changed")
    if config.get("approved_for_modeling_after_pass") is not False:
        raise SatelliteValueQCAuditError("value/QC scan cannot approve modeling")
    required_decoding = {
        "fill_and_valid_range_applied_in_stored_value_space": True,
        "scale_and_offset_applied_after_valid_mask": True,
        "values_outside_declared_range_are_invalid_not_outliers": True,
        "model_residual_or_target_based_filtering_allowed": False,
        "retain_per_file_per_band_counts": True,
        "retain_negative_beyond_half_quantization_step_counts": True,
        "packed_integer_decoded_zero_tolerance": "half_quantization_step",
        "retain_minimum_and_maximum_for_valid_values": True,
        "require_exact_count_reconciliation": True,
    }
    decoding = config.get("decoding", {})
    for name, expected in required_decoding.items():
        if decoding.get(name) != expected:
            raise SatelliteValueQCAuditError(f"value/QC decoding contract changed: {name}")
    if (
        config.get("execution_defaults", {}).get(
            "execution_fields_do_not_change_scientific_coverage"
        )
        is not True
    ):
        raise SatelliteValueQCAuditError("execution/scientific boundary changed")


def run_satellite_value_qc_audit(
    *,
    config_path: Path,
    coordinate_config_path: Path,
    coordinate_dir: Path,
    structure_config_path: Path,
    root_aliases_path: Path,
    output_dir: Path,
    implementation_path: Path,
    workers: int | None = None,
    row_block_2d: int | None = None,
    row_block_3d: int | None = None,
) -> dict[str, Any]:
    config = _load_yaml(config_path)
    coordinate_config = _load_yaml(coordinate_config_path)
    structure_config = _load_yaml(structure_config_path)
    _validate_read_boundary(config)
    authority = config["authority"]
    if _sha256(coordinate_config_path) != authority["coordinate_encoding_config_sha256"]:
        raise SatelliteValueQCAuditError("coordinate config hash mismatch")
    coordinate_manifest_path = coordinate_dir / "satellite_coordinate_encoding_manifest.json"
    if _sha256(coordinate_manifest_path) != authority["coordinate_encoding_manifest_sha256"]:
        raise SatelliteValueQCAuditError("coordinate manifest hash mismatch")
    coordinate_manifest = _load_json(coordinate_manifest_path)
    if coordinate_manifest.get("status") != "passed_coordinate_and_encoding_only":
        raise SatelliteValueQCAuditError("coordinate audit did not pass")
    expected_structure_config_sha256 = str(
        coordinate_manifest["structure_authority"]["config_sha256"]
    )
    if _sha256(structure_config_path) != expected_structure_config_sha256:
        raise SatelliteValueQCAuditError("structure config hash mismatch")
    for name, expected_hash in (
        ("parent_content_verification", authority["parent_content_verification_sha256"]),
        ("file_coordinate_encoding", authority["file_coordinate_encoding_sha256"]),
    ):
        record = coordinate_manifest["artifacts"][name]
        artifact_path = coordinate_dir / str(record["path"])
        if record["sha256"] != expected_hash or _sha256(artifact_path) != expected_hash:
            raise SatelliteValueQCAuditError(f"coordinate artifact hash mismatch: {name}")

    aliases = _load_json(root_aliases_path)
    root_alias = str(config["source_root_alias"])
    if root_alias not in aliases:
        raise SatelliteValueQCAuditError("source root alias is unresolved")
    source_root = Path(str(aliases[root_alias])).resolve()
    source_specs = {str(item["source_id"]): item for item in structure_config["sources"]}
    parent_path = coordinate_dir / coordinate_manifest["artifacts"][
        "parent_content_verification"
    ]["path"]
    coordinate_path = coordinate_dir / coordinate_manifest["artifacts"][
        "file_coordinate_encoding"
    ]["path"]
    parent_rows = [json.loads(line) for line in parent_path.open(encoding="utf-8")]
    coordinate_rows = [json.loads(line) for line in coordinate_path.open(encoding="utf-8")]
    parent_map = {
        (str(row["source_id"]), str(row["relative_path"])): row for row in parent_rows
    }
    if len(parent_map) != len(parent_rows):
        raise SatelliteValueQCAuditError("duplicate parent authority key")
    excluded = set(config["eligibility"]["excluded_sources"])
    selected_rows = [row for row in coordinate_rows if row["source_id"] not in excluded]
    excluded_nonempty = [row for row in coordinate_rows if row["source_id"] in excluded]
    excluded_zero = [
        row
        for row in parent_rows
        if row["source_id"] in excluded and int(row["bytes"]) == 0
    ]
    eligibility = config["eligibility"]
    if len(selected_rows) != int(eligibility["expected_selected_parent_files"]):
        raise SatelliteValueQCAuditError("selected file count mismatch")
    if len(excluded_nonempty) != int(eligibility["expected_excluded_nonempty_files"]):
        raise SatelliteValueQCAuditError("excluded nonempty count mismatch")
    if len(excluded_zero) != int(eligibility["expected_excluded_zero_byte_files"]):
        raise SatelliteValueQCAuditError("excluded zero-byte count mismatch")
    selected_sources = {str(row["source_id"]) for row in selected_rows}
    if len(selected_sources) != int(eligibility["expected_selected_source_records"]):
        raise SatelliteValueQCAuditError("selected source count mismatch")

    defaults = config["execution_defaults"]
    actual_workers = int(workers if workers is not None else defaults["workers"])
    actual_block_2d = int(
        row_block_2d if row_block_2d is not None else defaults["row_block_2d"]
    )
    actual_block_3d = int(
        row_block_3d if row_block_3d is not None else defaults["row_block_3d"]
    )
    if not 1 <= actual_workers <= 16:
        raise SatelliteValueQCAuditError("workers must be within [1, 16]")
    if actual_block_2d < 1 or actual_block_3d < 1:
        raise SatelliteValueQCAuditError("row blocks must be positive")

    tasks: list[dict[str, Any]] = []
    selected_parent_bytes = 0
    for row in sorted(selected_rows, key=lambda item: (item["source_id"], item["relative_path"])):
        source_id = str(row["source_id"])
        key = (source_id, str(row["relative_path"]))
        parent = parent_map[key]
        if not parent["matches_structure_authority"]:
            raise SatelliteValueQCAuditError("unmatched parent authority row")
        selected_parent_bytes += int(parent["bytes"])
        source_spec = source_specs[source_id]
        encoding = coordinate_config["encoding_contracts"][source_spec["suite"]]
        path = (source_root / str(row["relative_path"])).resolve()
        try:
            path.relative_to(source_root)
        except ValueError as exc:
            raise SatelliteValueQCAuditError("selected path escaped source root") from exc
        wavelength_contract = coordinate_config.get("wavelength_contracts", {}).get(
            source_id
        )
        tasks.append(
            {
                "absolute_path": str(path),
                "source_id": source_id,
                "relative_path": str(row["relative_path"]),
                "parent_bytes": int(parent["bytes"]),
                "parent_sha256": str(parent["sha256"]),
                "primary_dataset": str(row["primary_dataset"]),
                "fill_value": encoding["fill_value"],
                "valid_min": encoding["valid_min"],
                "valid_max": encoding["valid_max"],
                "scale_factor": encoding.get("scale_factor", 1.0),
                "add_offset": encoding.get("add_offset", 0.0),
                "canonical_units": encoding["canonical_units"],
                "quality_contract": encoding.get("quality_dataset"),
                "wavelength_values": (
                    wavelength_contract["values"] if wavelength_contract else None
                ),
                "hash_chunk_bytes": int(defaults["hash_chunk_bytes"]),
                "row_block_2d": actual_block_2d,
                "row_block_3d": actual_block_3d,
            }
        )
    if selected_parent_bytes != int(eligibility["expected_selected_parent_bytes"]):
        raise SatelliteValueQCAuditError("selected parent-byte count mismatch")

    if actual_workers == 1:
        results = [_scan_task(dict(task)) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=actual_workers) as executor:
            results = list(executor.map(_scan_task, (dict(task) for task in tasks)))
    results.sort(key=lambda item: (item["source_id"], item["relative_path"]))
    band_rows = [row for result in results for row in result["band_rows"]]
    quality_rows = [row for result in results for row in result["quality_rows"]]
    findings = [row for result in results for row in result["findings"]]
    rehashed_files = len(results)
    rehashed_bytes = sum(int(result["parent_bytes"]) for result in results)
    scientific_cells = sum(int(result["scientific_cells"]) for result in results)
    quality_cells = sum(int(row["total_cells"]) for row in quality_rows)
    if rehashed_files != int(eligibility["expected_selected_parent_files"]):
        findings.append(
            _finding("Critical", "rehash_file_count_mismatch", "all", "", str(rehashed_files))
        )
    if rehashed_bytes != int(eligibility["expected_selected_parent_bytes"]):
        findings.append(
            _finding("Critical", "rehash_byte_count_mismatch", "all", "", str(rehashed_bytes))
        )
    if scientific_cells != int(eligibility["expected_scientific_cells"]):
        findings.append(
            _finding("Critical", "scientific_cell_count_mismatch", "all", "", str(scientific_cells))
        )
    if len(quality_rows) != int(eligibility["expected_sst_quality_files"]):
        findings.append(
            _finding(
                "Critical",
                "sst_quality_file_count_mismatch",
                "all",
                "",
                str(len(quality_rows)),
            )
        )
    if quality_cells != int(eligibility["expected_sst_quality_cells"]):
        findings.append(
            _finding(
                "Critical",
                "sst_quality_cell_count_mismatch",
                "all",
                "",
                str(quality_cells),
            )
        )
    for row in band_rows:
        reconciled = sum(
            int(row[name])
            for name in (
                "fill_count",
                "nonfinite_count",
                "below_declared_valid_count",
                "above_declared_valid_count",
                "valid_count",
            )
        )
        if reconciled != int(row["total_cells"]):
            findings.append(
                _finding(
                    "Critical",
                    "band_count_reconciliation_failed",
                    str(row["source_id"]),
                    str(row["relative_path"]),
                    f"band_index={row['band_index']}",
                )
            )

    aggregate: dict[tuple[Any, ...], dict[str, Any]] = {}
    count_fields = (
        "total_cells",
        "fill_count",
        "nonfinite_count",
        "below_declared_valid_count",
        "above_declared_valid_count",
        "valid_count",
        "decoded_negative_beyond_half_step_count",
    )
    for row in band_rows:
        key = (
            row["source_id"],
            row["primary_dataset"],
            row["band_index"],
            row["wavelength_nm"],
            row["canonical_units"],
        )
        if key not in aggregate:
            aggregate[key] = {
                "source_id": key[0],
                "primary_dataset": key[1],
                "band_index": key[2],
                "wavelength_nm": key[3],
                "canonical_units": key[4],
                "file_count": 0,
                **{name: 0 for name in count_fields},
                "decoded_valid_minimum": None,
                "decoded_valid_maximum": None,
            }
        target = aggregate[key]
        target["file_count"] += 1
        for name in count_fields:
            target[name] += int(row[name])
        if row["decoded_valid_minimum"] is not None:
            target["decoded_valid_minimum"] = (
                row["decoded_valid_minimum"]
                if target["decoded_valid_minimum"] is None
                else min(target["decoded_valid_minimum"], row["decoded_valid_minimum"])
            )
            target["decoded_valid_maximum"] = (
                row["decoded_valid_maximum"]
                if target["decoded_valid_maximum"] is None
                else max(target["decoded_valid_maximum"], row["decoded_valid_maximum"])
            )
    summary_rows = [aggregate[key] for key in sorted(aggregate, key=lambda item: tuple(str(x) for x in item))]

    output_dir.mkdir(parents=True, exist_ok=True)
    band_path = output_dir / "satellite_file_band_value_statistics.jsonl"
    quality_path = output_dir / "satellite_sst_quality_statistics.jsonl"
    summary_path = output_dir / "satellite_source_band_value_summary.csv"
    findings_path = output_dir / "findings.csv"
    _write_jsonl(band_path, band_rows)
    _write_jsonl(quality_path, quality_rows)
    summary_fields = [
        "source_id",
        "primary_dataset",
        "band_index",
        "wavelength_nm",
        "canonical_units",
        "file_count",
        *count_fields,
        "decoded_valid_minimum",
        "decoded_valid_maximum",
    ]
    _write_csv(summary_path, summary_rows, summary_fields)
    _write_csv(
        findings_path,
        findings,
        ["severity", "code", "source_id", "relative_path", "detail"],
    )
    blockers = sum(row["severity"] in {"Critical", "Important"} for row in findings)
    manifest = {
        "schema_version": 1,
        "audit_id": str(config["audit_id"]),
        "status": str(config["status_after_pass"]) if blockers == 0 else "blocked",
        "config_sha256": _sha256(config_path),
        "implementation_sha256": _sha256(implementation_path),
        "coordinate_authority": {
            "manifest_sha256": authority["coordinate_encoding_manifest_sha256"],
            "structure_config_sha256": expected_structure_config_sha256,
            "parent_content_verification_sha256": authority[
                "parent_content_verification_sha256"
            ],
            "file_coordinate_encoding_sha256": authority[
                "file_coordinate_encoding_sha256"
            ],
        },
        "execution": {
            "workers": actual_workers,
            "row_block_2d": actual_block_2d,
            "row_block_3d": actual_block_3d,
            "hash_chunk_bytes": int(defaults["hash_chunk_bytes"]),
            "scientific_coverage_changed": False,
        },
        "counts": {
            "selected_source_records": len(selected_sources),
            "selected_parent_files_rehashed": rehashed_files,
            "selected_parent_bytes_rehashed": rehashed_bytes,
            "scientific_cells_scanned": scientific_cells,
            "file_band_rows": len(band_rows),
            "sst_quality_file_rows": len(quality_rows),
            "sst_quality_cells_scanned": quality_cells,
            "excluded_nonempty_files_not_read": len(excluded_nonempty),
            "excluded_zero_byte_files_not_read": len(excluded_zero),
            "findings": len(findings),
            "critical_or_important_findings": blockers,
        },
        "declarations": {
            "every_selected_parent_rehashed": True,
            "every_selected_native_scientific_cell_and_band_read": scientific_cells
            == int(eligibility["expected_scientific_cells"]),
            "sst_quality_array_values_read": quality_cells
            == int(eligibility["expected_sst_quality_cells"]),
            "coordinate_array_values_read": False,
            "excluded_source_values_read": False,
            "target_values_read": False,
            "formal_test_values_read": False,
            "files_moved_or_deleted": False,
            "scientific_resolution_changed": False,
            "source_approved_for_modeling": bool(config["approved_for_modeling_after_pass"]),
        },
        "artifacts": {
            "file_band_statistics": {"path": band_path.name, "sha256": _sha256(band_path)},
            "sst_quality_statistics": {
                "path": quality_path.name,
                "sha256": _sha256(quality_path),
            },
            "source_band_summary": {
                "path": summary_path.name,
                "sha256": _sha256(summary_path),
            },
            "findings": {"path": findings_path.name, "sha256": _sha256(findings_path)},
        },
    }
    _write_json(output_dir / "satellite_value_qc_manifest.json", manifest)
    return manifest


__all__ = ["SatelliteValueQCAuditError", "run_satellite_value_qc_audit"]
