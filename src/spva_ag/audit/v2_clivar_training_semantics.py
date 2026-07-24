"""Bind private CLIVAR spectra to verified SeaBASS ``ag`` semantics.

This authority performs the one affected-parent scan needed to put the private
CLIVAR workbook into an internal-provisional training view.  It persists only
metadata and keyed, non-reversible fingerprints; raw target values remain in
the ignored local model view.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from openpyxl import load_workbook

from spva_ag.audit.v2_sample_audit_core import (
    canonical_scalar,
    json_sha,
    keyed_canonical_value_hmac_sha256,
    sha256_path,
)
from spva_ag.audit.v2_sample_batch_engine import parse_seabass_header


class ClivarTrainingSemanticsError(RuntimeError):
    """Raised when the CLIVAR training-semantics bridge cannot fail closed."""


def _load_yaml(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ClivarTrainingSemanticsError("CLIVAR semantics config is not a mapping")
    return payload


def _verify_manifest(path: Path, expected_sha256: str) -> Mapping[str, Any]:
    if not path.is_file() or sha256_path(path) != expected_sha256:
        raise ClivarTrainingSemanticsError(f"manifest hash mismatch: {path.name}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ClivarTrainingSemanticsError("authority manifest is not an object")
    return payload


def _artifact(
    root: Path,
    manifest: Mapping[str, Any],
    name: str,
    expected_sha256: str,
) -> Path:
    artifacts = manifest.get("artifacts")
    record = artifacts.get(name) if isinstance(artifacts, Mapping) else None
    if not isinstance(record, Mapping):
        raise ClivarTrainingSemanticsError(f"authority artifact absent: {name}")
    relative = Path(str(record.get("path") or ""))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ClivarTrainingSemanticsError(f"unsafe authority artifact: {name}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ClivarTrainingSemanticsError(f"authority artifact missing: {name}")
    if sha256_path(path) != expected_sha256 or str(record.get("sha256")) != expected_sha256:
        raise ClivarTrainingSemanticsError(f"authority artifact hash drifted: {name}")
    return path


def _header_sha256(values: list[Any]) -> str:
    normalized = []
    for value in values:
        if value is None:
            normalized.append("")
        elif isinstance(value, (int, float)) and float(value).is_integer():
            normalized.append(str(int(value)))
        else:
            normalized.append(str(value).strip())
    return json_sha(normalized)


def _finite_numeric(value: Any, sentinels: set[float]) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number in sentinels:
        return None
    return number


def _route_prefix(filename: str) -> str:
    return filename.split("_", 1)[0].upper()


def _artifact_record(path: Path, frame: pd.DataFrame, grain: str) -> dict[str, Any]:
    return {
        "path": path.name,
        "sha256": sha256_path(path),
        "bytes": path.stat().st_size,
        "row_count": len(frame),
        "format": "parquet",
        "schema_fields": list(frame.columns),
        "schema_sha256": json_sha(list(frame.columns)),
        "grain": grain,
        "storage_class": "ignored_local_private_authority",
    }


def _sample_payload(row: Mapping[str, Any]) -> list[Any]:
    return [
        row.get("campaign_raw", "CLIVAR"),
        row.get("cruise_or_line_raw", ""),
        row.get("experiment_raw", "CLIVAR"),
        row.get("station_raw", ""),
        row.get("cast_raw", ""),
        row.get("profile_raw", ""),
        row.get("filename_raw", ""),
        row.get("datetime", ""),
        row.get("latitude", ""),
        row.get("longitude", ""),
        row.get("depth_m", ""),
    ]


def build_clivar_training_semantics_authority(
    *,
    config_path: Path,
    clivar_lineage_root: Path,
    overlap_root: Path,
    source_registry_root: Path,
    fingerprint_root: Path,
    raw_root: Path,
    value_digest_key_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Publish a fresh CLIVAR semantics/fingerprint/overlap authority."""

    config = _load_yaml(config_path)
    if int(config.get("schema_version", -1)) != 1:
        raise ClivarTrainingSemanticsError("unsupported CLIVAR semantics schema")
    lineage_cfg = config["clivar_lineage_authority"]
    overlap_cfg = config["overlap_authority"]
    registry_cfg = config["source_registry_authority"]
    fingerprint_cfg = config["unified_fingerprint_authority"]
    workbook_cfg = config["workbook"]
    expected = config["expected"]

    lineage_manifest_path = clivar_lineage_root / str(lineage_cfg["manifest"])
    lineage_manifest = _verify_manifest(
        lineage_manifest_path, str(lineage_cfg["manifest_sha256"])
    )
    observation_lineage_path = _artifact(
        clivar_lineage_root,
        lineage_manifest,
        str(lineage_cfg["observations_artifact"]),
        str(lineage_cfg["observations_sha256"]),
    )
    near_clusters_path = _artifact(
        clivar_lineage_root,
        lineage_manifest,
        str(lineage_cfg["near_clusters_artifact"]),
        str(lineage_cfg["near_clusters_sha256"]),
    )
    _artifact(
        clivar_lineage_root,
        lineage_manifest,
        str(lineage_cfg["workbook_structure_artifact"]),
        str(lineage_cfg["workbook_structure_sha256"]),
    )

    overlap_manifest_path = overlap_root / str(overlap_cfg["manifest"])
    overlap_manifest = _verify_manifest(
        overlap_manifest_path, str(overlap_cfg["manifest_sha256"])
    )
    overlap_path = _artifact(
        overlap_root,
        overlap_manifest,
        str(overlap_cfg["candidates_artifact"]),
        str(overlap_cfg["candidates_sha256"]),
    )

    registry_manifest_path = source_registry_root / str(registry_cfg["manifest"])
    registry_manifest = _verify_manifest(
        registry_manifest_path, str(registry_cfg["manifest_sha256"])
    )
    file_map_path = _artifact(
        source_registry_root,
        registry_manifest,
        str(registry_cfg["file_map_artifact"]),
        str(registry_cfg["file_map_sha256"]),
    )

    fingerprint_manifest_path = fingerprint_root / str(fingerprint_cfg["manifest"])
    fingerprint_manifest = _verify_manifest(
        fingerprint_manifest_path, str(fingerprint_cfg["manifest_sha256"])
    )
    fingerprint_observations_path = _artifact(
        fingerprint_root,
        fingerprint_manifest,
        str(fingerprint_cfg["observations_artifact"]),
        str(fingerprint_cfg["observations_sha256"]),
    )
    key = value_digest_key_path.read_bytes()
    if len(key) != 32 or sha256_path(value_digest_key_path) != str(
        fingerprint_cfg["value_digest_key_sha256"]
    ):
        raise ClivarTrainingSemanticsError("unified fingerprint key identity drifted")

    relative_workbook = Path(str(workbook_cfg["relative_path"]))
    if relative_workbook.is_absolute() or ".." in relative_workbook.parts:
        raise ClivarTrainingSemanticsError("unsafe CLIVAR workbook relative path")
    workbook_path = (raw_root / relative_workbook).resolve()
    if not workbook_path.is_relative_to(raw_root.resolve()):
        raise ClivarTrainingSemanticsError("CLIVAR workbook escapes raw root")
    if (
        not workbook_path.is_file()
        or workbook_path.stat().st_size != int(workbook_cfg["bytes"])
        or sha256_path(workbook_path) != str(workbook_cfg["sha256"])
    ):
        raise ClivarTrainingSemanticsError("CLIVAR workbook identity drifted")

    lineage_rows: dict[int, dict[str, Any]] = {}
    with observation_lineage_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            excel_row = int(row["excel_row"])
            if excel_row in lineage_rows:
                raise ClivarTrainingSemanticsError("CLIVAR lineage row is duplicated")
            lineage_rows[excel_row] = row
    if len(lineage_rows) != int(expected["records"]):
        raise ClivarTrainingSemanticsError("CLIVAR lineage record count drifted")

    overlaps = pd.read_json(overlap_path, lines=True)
    if (
        len(overlaps) != int(expected["overlap_rows"])
        or overlaps["left_excel_row"].duplicated().any()
        or overlaps["right_relative_path"].duplicated().any()
    ):
        raise ClivarTrainingSemanticsError("CLIVAR overlap row contract drifted")
    right_paths = set(overlaps["right_relative_path"].astype(str))

    file_map = pd.read_csv(
        file_map_path,
        usecols=["source_id", "relative_path", "bytes", "sha256"],
    )
    file_map = file_map.loc[
        file_map["source_id"].eq("seabass_local_archive")
        & file_map["relative_path"].isin(right_paths)
    ].copy()
    if len(file_map) != len(right_paths) or file_map["relative_path"].duplicated().any():
        raise ClivarTrainingSemanticsError("SeaBASS overlap parent registry is incomplete")
    file_sha = file_map.set_index("relative_path")["sha256"].astype(str).to_dict()

    public_observations = pd.read_parquet(
        fingerprint_observations_path,
        columns=[
            "observation_id_sha256",
            "source_id",
            "source_relative_path",
            "exact_spectrum_fingerprint_hmac_sha256",
        ],
    )
    public_observations = public_observations.loc[
        public_observations["source_id"].eq("seabass_local_archive")
        & public_observations["source_relative_path"].isin(right_paths)
    ].copy()
    if (
        len(public_observations) != len(right_paths)
        or public_observations["source_relative_path"].duplicated().any()
    ):
        raise ClivarTrainingSemanticsError(
            "SeaBASS overlap observation projection is not one-to-one"
        )
    right_observation = public_observations.set_index("source_relative_path")

    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        sheet = workbook[str(workbook_cfg["sheet"])]
        iterator = sheet.iter_rows(values_only=True)
        headers = list(next(iterator))
        if _header_sha256(headers) != str(workbook_cfg["header_sha256"]):
            raise ClivarTrainingSemanticsError("CLIVAR workbook header drifted")
        wavelength_columns = [
            (index, int(value))
            for index, value in enumerate(headers)
            if isinstance(value, (int, float))
            and float(value).is_integer()
            and int(workbook_cfg["wavelength_min_nm"])
            <= int(value)
            <= int(workbook_cfg["wavelength_max_nm"])
        ]
        if [wave for _, wave in wavelength_columns] != list(
            range(
                int(workbook_cfg["wavelength_min_nm"]),
                int(workbook_cfg["wavelength_max_nm"]) + 1,
            )
        ):
            raise ClivarTrainingSemanticsError("CLIVAR wavelength block drifted")

        sentinels = {-999.0, -9999.0, -99999.0}
        normalized_rows: list[dict[str, Any]] = []
        target_positive_cells = 0
        target_nonpositive_or_missing = 0
        for excel_row, values in enumerate(iterator, start=2):
            lineage = lineage_rows.get(excel_row)
            if lineage is None:
                raise ClivarTrainingSemanticsError("workbook row lacks frozen lineage")
            spectrum_payload: list[list[str]] = []
            positive_target = 0
            for index, wavelength in wavelength_columns:
                number = _finite_numeric(values[index], sentinels)
                if number is None:
                    if wavelength <= 500:
                        target_nonpositive_or_missing += 1
                    continue
                spectrum_payload.append(
                    [canonical_scalar(float(wavelength)), canonical_scalar(number)]
                )
                if wavelength <= 500:
                    if number > 0:
                        positive_target += 1
                        target_positive_cells += 1
                    else:
                        target_nonpositive_or_missing += 1
            normalized_rows.append(
                {
                    "observation_id_sha256": str(lineage["observation_id_sha256"]),
                    "source_id": str(workbook_cfg["source_id"]),
                    "source_relative_path": str(workbook_cfg["relative_path"]),
                    "source_sha256": str(workbook_cfg["sha256"]),
                    "source_locator": f"Sheet1!{excel_row}",
                    "excel_row": excel_row,
                    "filename": str(lineage["filename_raw"]),
                    "route_prefix": _route_prefix(str(lineage["filename_raw"])),
                    "exact_sample_fingerprint_hmac_sha256": (
                        keyed_canonical_value_hmac_sha256(key, _sample_payload(lineage))
                    ),
                    "exact_spectrum_fingerprint_hmac_sha256": (
                        keyed_canonical_value_hmac_sha256(key, spectrum_payload)
                    ),
                    "observed_cell_count": len(spectrum_payload),
                    "positive_target_cell_count": positive_target,
                    "target_semantics_id": "normalized_napierian_m_inverse_identity",
                }
            )
    finally:
        workbook.close()

    normalized = pd.DataFrame(normalized_rows)
    if len(normalized) != int(expected["records"]):
        raise ClivarTrainingSemanticsError("CLIVAR workbook row count drifted")
    if normalized["observation_id_sha256"].duplicated().any():
        raise ClivarTrainingSemanticsError("CLIVAR observation IDs are duplicated")
    if target_positive_cells != int(expected["positive_target_cells_275_500"]):
        raise ClivarTrainingSemanticsError("CLIVAR positive target-cell count drifted")
    if target_nonpositive_or_missing != int(
        expected["nonpositive_or_missing_target_cells_275_500"]
    ):
        raise ClivarTrainingSemanticsError("CLIVAR masked target-cell count drifted")
    unique_spectra = normalized["exact_spectrum_fingerprint_hmac_sha256"].nunique()
    if unique_spectra != int(expected["unique_exact_spectra"]):
        raise ClivarTrainingSemanticsError("CLIVAR exact-spectrum count drifted")
    if len(normalized) - unique_spectra != int(
        expected["internal_exact_spectrum_removed_multiplicity"]
    ):
        raise ClivarTrainingSemanticsError("CLIVAR exact multiplicity drifted")

    normalized_by_excel = normalized.set_index("excel_row")
    projection_rows: list[dict[str, Any]] = []
    header_counts: Counter[str] = Counter()
    unit_counts: Counter[str] = Counter()
    doi_counts: Counter[str] = Counter()
    cruise_counts: Counter[str] = Counter()
    for overlap in overlaps.to_dict("records"):
        left_excel_row = int(overlap["left_excel_row"])
        left = normalized_by_excel.loc[left_excel_row]
        right_path = str(overlap["right_relative_path"])
        source_path = (raw_root / Path(right_path)).resolve()
        if not source_path.is_relative_to(raw_root.resolve()):
            raise ClivarTrainingSemanticsError("SeaBASS overlap parent escapes raw root")
        if not source_path.is_file() or sha256_path(source_path) != file_sha[right_path]:
            raise ClivarTrainingSemanticsError("SeaBASS overlap parent hash drifted")
        with source_path.open("rb") as stream:
            header, _ = parse_seabass_header(stream)
        fields = [part.strip().casefold() for part in str(header.get("fields", "")).split(",")]
        units = [part.strip().casefold() for part in str(header.get("units", "")).split(",")]
        if "wavelength" not in fields or "ag" not in fields:
            raise ClivarTrainingSemanticsError("SeaBASS CLIVAR field identity drifted")
        ag_index = fields.index("ag")
        if ag_index >= len(units) or units[ag_index] not in {"m-1", "1/m", "m^-1"}:
            raise ClivarTrainingSemanticsError("SeaBASS CLIVAR ag unit drifted")
        doi = str(header.get("identifier_product_doi", ""))
        if doi != str(config["semantics"]["official_dataset_doi"]):
            raise ClivarTrainingSemanticsError("SeaBASS CLIVAR DOI drifted")
        right = right_observation.loc[right_path]
        exact_match = str(left["exact_spectrum_fingerprint_hmac_sha256"]) == str(
            right["exact_spectrum_fingerprint_hmac_sha256"]
        )
        header_counts[",".join(fields)] += 1
        unit_counts[",".join(units)] += 1
        doi_counts[doi] += 1
        cruise_counts[str(header.get("cruise", ""))] += 1
        projection_rows.append(
            {
                "left_excel_row": left_excel_row,
                "left_observation_id_sha256": str(left["observation_id_sha256"]),
                "left_exact_spectrum_fingerprint_hmac_sha256": str(
                    left["exact_spectrum_fingerprint_hmac_sha256"]
                ),
                "right_relative_path": right_path,
                "right_observation_id_sha256": str(right["observation_id_sha256"]),
                "right_exact_spectrum_fingerprint_hmac_sha256": str(
                    right["exact_spectrum_fingerprint_hmac_sha256"]
                ),
                "exact_normalized_spectrum_match": exact_match,
                "seabass_fields": ",".join(fields),
                "seabass_units": ",".join(units),
                "seabass_doi": doi,
                "seabass_cruise": str(header.get("cruise", "")),
            }
        )
    projection = pd.DataFrame(projection_rows)
    if len(projection) != int(expected["matched_headers_ag_m_inverse"]):
        raise ClivarTrainingSemanticsError("CLIVAR semantics projection count drifted")
    if set(normalized["route_prefix"]) != set(map(str.upper, expected["route_prefixes"])):
        raise ClivarTrainingSemanticsError("CLIVAR workbook route set drifted")
    bridged_prefixes = set(
        normalized_by_excel.loc[projection["left_excel_row"], "route_prefix"].astype(str)
    )
    if bridged_prefixes != set(map(str.upper, expected["route_prefixes"])):
        raise ClivarTrainingSemanticsError("CLIVAR semantics bridge misses a route")
    if set(cruise_counts) != set(map(str, expected["matched_seabass_cruises"])):
        raise ClivarTrainingSemanticsError("CLIVAR SeaBASS cruise coverage drifted")
    exact_overlap_matches = int(projection["exact_normalized_spectrum_match"].sum())
    distinct_overlap_spectra = int(
        (~projection["exact_normalized_spectrum_match"]).sum()
    )
    if exact_overlap_matches != int(
        expected["overlap_exact_normalized_spectrum_matches"]
    ) or distinct_overlap_spectra != int(
        expected["overlap_distinct_normalized_spectra"]
    ):
        raise ClivarTrainingSemanticsError("CLIVAR normalized overlap evidence drifted")

    near_rows: list[dict[str, Any]] = []
    with near_clusters_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            excel_rows = list(map(int, json.loads(row["member_excel_rows"])))
            near_rows.append(
                {
                    "component_id": str(row["cluster_id_sha256"]),
                    "members": [
                        str(normalized_by_excel.loc[value, "observation_id_sha256"])
                        for value in excel_rows
                    ],
                }
            )
    near = pd.DataFrame(near_rows)
    if len(near) != int(expected["near_components"]):
        raise ClivarTrainingSemanticsError("CLIVAR near-component count drifted")

    summary = {
        "schema_version": 1,
        "source_id": str(workbook_cfg["source_id"]),
        "source_version": str(workbook_cfg["source_version"]),
        "workbook_sha256": str(workbook_cfg["sha256"]),
        "target_identity": str(config["semantics"]["target_identity"]),
        "normalized_unit": str(config["semantics"]["normalized_unit"]),
        "napierian_decadic_semantics": str(
            config["semantics"]["napierian_decadic_semantics"]
        ),
        "pathlength_conversion": str(config["semantics"]["pathlength_conversion"]),
        "transform": str(config["semantics"]["transform"]),
        "official_dataset_doi": str(config["semantics"]["official_dataset_doi"]),
        "records": len(normalized),
        "unique_exact_spectra": unique_spectra,
        "internal_exact_spectrum_removed_multiplicity": len(normalized) - unique_spectra,
        "positive_target_cells_275_500": target_positive_cells,
        "masked_nonpositive_or_missing_target_cells_275_500": target_nonpositive_or_missing,
        "overlap_rows": len(projection),
        "overlap_exact_normalized_spectrum_matches": exact_overlap_matches,
        "overlap_distinct_normalized_spectra": distinct_overlap_spectra,
        "matched_headers_all_ag_m_inverse": True,
        "all_workbook_route_prefixes_have_hash_bound_seabass_bridge": True,
        "seabass_field_header_counts": dict(sorted(header_counts.items())),
        "seabass_unit_header_counts": dict(sorted(unit_counts.items())),
        "seabass_cruise_counts": dict(sorted(cruise_counts.items())),
        "seabass_doi_counts": dict(sorted(doi_counts.items())),
        "scientific_decision": (
            "uniform workbook wavelength block is treated as already-reported "
            "SeaBASS CLIVAR ag in Napierian m^-1; identity transform; protocol "
            "details remain unknown and nonblocking for internal provisional use"
        ),
        "release_status": "internal_provisional_permission_pending_not_publication_authoritative",
    }

    if output_root.exists():
        raise ClivarTrainingSemanticsError("output authority exists; overwrite refused")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
    )
    try:
        normalized_path = staging / "clivar_normalized_fingerprints.parquet"
        projection_path = staging / "clivar_seabass_overlap_projection.parquet"
        near_path = staging / "clivar_near_components.parquet"
        summary_path = staging / "clivar_training_semantics_summary.json"
        pq.write_table(
            pa.Table.from_pandas(normalized, preserve_index=False),
            normalized_path,
            compression="zstd",
        )
        pq.write_table(
            pa.Table.from_pandas(projection, preserve_index=False),
            projection_path,
            compression="zstd",
        )
        pq.write_table(
            pa.Table.from_pandas(near, preserve_index=False),
            near_path,
            compression="zstd",
        )
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        artifacts = {
            "normalized_fingerprints": _artifact_record(
                normalized_path, normalized, "private_clivar_normalized_spectrum_fingerprint"
            ),
            "overlap_projection": _artifact_record(
                projection_path, projection, "clivar_seabass_row_level_overlap_projection"
            ),
            "near_components": _artifact_record(
                near_path, near, "private_clivar_near_overlap_component"
            ),
            "semantics_summary": {
                "path": summary_path.name,
                "sha256": sha256_path(summary_path),
                "bytes": summary_path.stat().st_size,
                "format": "json",
                "row_count": 1,
                "grain": "clivar_source_semantics_decision",
                "storage_class": "ignored_local_private_authority",
            },
        }
        manifest = {
            "schema_version": 1,
            "artifact_id": str(config["artifact_id"]),
            "status": "completed_clivar_internal_provisional_training_semantics",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_sha256": sha256_path(config_path),
            "parents": {
                "clivar_lineage_manifest_sha256": sha256_path(lineage_manifest_path),
                "overlap_manifest_sha256": sha256_path(overlap_manifest_path),
                "source_registry_manifest_sha256": sha256_path(registry_manifest_path),
                "unified_fingerprint_manifest_sha256": sha256_path(
                    fingerprint_manifest_path
                ),
                "workbook_sha256": sha256_path(workbook_path),
                "value_digest_key_sha256": sha256_path(value_digest_key_path),
            },
            "semantics": dict(config["semantics"]),
            "counts": {
                "records": len(normalized),
                "unique_exact_spectra": unique_spectra,
                "internal_exact_spectrum_removed_multiplicity": len(normalized)
                - unique_spectra,
                "positive_target_cells_275_500": target_positive_cells,
                "masked_target_cells_275_500": target_nonpositive_or_missing,
                "overlap_rows": len(projection),
                "overlap_exact_normalized_spectrum_matches": exact_overlap_matches,
                "overlap_distinct_normalized_spectra": distinct_overlap_spectra,
                "near_components": len(near),
            },
            "checks": {
                "workbook_hash_and_header_verified": True,
                "all_matched_seabass_headers_declare_ag_m_inverse": True,
                "all_workbook_route_prefixes_have_hash_bound_seabass_bridge": True,
                "unified_hmac_fingerprint_contract_reused": True,
                "overlap_projection_is_one_to_one": True,
                "raw_target_values_written": False,
                "target_derived_covariates_created": False,
                "protocol_unknown_is_nonblocking": True,
                "formal_publication_release": False,
                "training_started": False,
                "e16_evaluator_allowed": False,
                "e23_calibration_allowed": False,
            },
            "artifacts": artifacts,
        }
        manifest_path = staging / "clivar_training_semantics_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "PUBLICATION_COMMIT.json").write_text(
            json.dumps(
                {
                    "status": "committed",
                    "manifest": manifest_path.name,
                    "manifest_sha256": sha256_path(manifest_path),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_root)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


__all__ = [
    "ClivarTrainingSemanticsError",
    "build_clivar_training_semantics_authority",
]
