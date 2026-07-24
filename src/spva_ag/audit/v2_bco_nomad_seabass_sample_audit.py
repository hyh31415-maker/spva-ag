"""Unified sample-level audit for BCO-DMO, NOMAD, and SeaBASS candidates."""

from __future__ import annotations

import csv
import copy
import hashlib
import hmac
import io
import json
import math
import os
import re
import sqlite3
import tempfile
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from spva_ag.audit.v2_sample_audit_core import (
    canonical_scalar,
    deterministic_near_duplicate_pairs,
    json_sha,
    sha256_path,
)
from spva_ag.audit.v2_sample_batch_engine import (
    bounded_parallel_map,
    open_verified_source,
    parse_seabass_header,
    publish_fresh_declared_tree,
    validate_repo_external_path,
)


AUDIT_SCHEMA_VERSION = 2


# SeaBASS long-form files may contain more than one observation in a single
# file.  Only fields with observation-level semantics belong in the grouping
# key; wavelength-varying target/QC fields must not split an observation.
# Names are case-folded before comparison.
SEABASS_LONG_OBSERVATION_FIELDS = frozenset(
    {
        "bats_station",
        "bats_station_latitude",
        "bats_station_longitude",
        "bottle",
        "btl_iso_datetime_utc",
        "campaign",
        "cast",
        "cast_geotrc",
        "cruise",
        "cruise_id",
        "date",
        "depth",
        "depth_geotrc_ctd",
        "east_longitude",
        "event",
        "experiment",
        "experiment_date",
        "experiment_name",
        "lat",
        "latitude",
        "location_id",
        "lon",
        "longitude",
        "measurement_depth",
        "north_latitude",
        "pressure",
        "profile",
        "program",
        "project",
        "sample",
        "sample_bottle_geotrc",
        "sample_date",
        "sample_depth_m",
        "sample_geotrc",
        "sample_no",
        "sta_name",
        "start_date",
        "start_time",
        "station",
        "station_geotrc",
        "tank_id",
        "time",
        "time_gmt",
    }
)


class BcoNomadSeabassSampleAuditError(RuntimeError):
    """Raised when the unified sample audit fails closed."""


@dataclass(frozen=True)
class ParentAuthority:
    source_id: str
    source_version: str
    relative_path: str
    size: int
    sha256: str
    adapter: str
    source_config: Mapping[str, Any]
    metadata_only: bool = False


@dataclass
class FileAuditResult:
    parent: dict[str, Any]
    observations: list[dict[str, Any]]
    exclusions: list[dict[str, Any]]
    row_fingerprints: list[dict[str, Any]]


OBSERVATION_FIELDS = [
    "observation_index",
    "observation_id_sha256",
    "source_id",
    "source_version",
    "source_relative_path",
    "source_sha256",
    "archive_member",
    "source_locator",
    "campaign",
    "cruise",
    "experiment",
    "station",
    "cast",
    "profile",
    "sample_identity",
    "datetime_utc",
    "datetime_precision",
    "latitude",
    "longitude",
    "coordinate_precision",
    "depth_m",
    "depth_semantics",
    "wavelength_min_nm",
    "wavelength_max_nm",
    "wavelength_count",
    "target_grid_cell_count",
    "wavelength_support_sha256",
    "raw_unit",
    "normalized_unit",
    "napierian_decadic_semantics",
    "measurement",
    "filtration",
    "blank_correction",
    "baseline_correction",
    "observed_cell_count",
    "positive_cell_count",
    "zero_cell_count",
    "negative_cell_count",
    "missing_cell_count",
    "invalid_cell_count",
    "qc_disposition",
    "qc_reasons_json",
    "exact_sample_fingerprint_hmac_sha256",
    "exact_spectrum_fingerprint_hmac_sha256",
    "approved_for_modeling",
    "candidate_model_view",
]
EXCLUSION_FIELDS = [
    "source_id",
    "source_relative_path",
    "source_sha256",
    "archive_member",
    "source_locator",
    "observation_id_sha256",
    "wavelength_locator",
    "reason",
    "classification",
]
ROW_FINGERPRINT_FIELDS = [
    "source_id",
    "source_relative_path",
    "source_sha256",
    "archive_member",
    "source_locator",
    "observation_id_sha256",
    "row_fingerprint_hmac_sha256",
]
PARENT_FIELDS = [
    "source_id",
    "source_version",
    "relative_path",
    "bytes",
    "sha256",
    "adapter",
    "scan_status",
    "observation_count",
    "observed_cell_count",
    "positive_cell_count",
    "excluded_cell_count",
    "quarantined_observation_count",
    "accepted_observation_count",
]


def _schema(fields: Sequence[str]) -> pa.Schema:
    integer = {
        "observation_index",
        "wavelength_count",
        "target_grid_cell_count",
        "observed_cell_count",
        "positive_cell_count",
        "zero_cell_count",
        "negative_cell_count",
        "missing_cell_count",
        "invalid_cell_count",
        "bytes",
        "observation_count",
        "excluded_cell_count",
        "quarantined_observation_count",
        "accepted_observation_count",
    }
    floating = {
        "latitude",
        "longitude",
        "depth_m",
        "wavelength_min_nm",
        "wavelength_max_nm",
    }
    boolean = {"approved_for_modeling", "candidate_model_view"}
    return pa.schema(
        [
            pa.field(
                field,
                pa.int64()
                if field in integer
                else pa.float64()
                if field in floating
                else pa.bool_()
                if field in boolean
                else pa.string(),
            )
            for field in fields
        ]
    )


class _ParquetSink:
    def __init__(self, path: Path, fields: Sequence[str], compression: str) -> None:
        self.path = path
        self.fields = list(fields)
        self.schema = _schema(fields)
        self.writer = pq.ParquetWriter(path, self.schema, compression=compression)
        self.row_count = 0

    def write(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        normalized = [{field: row.get(field) for field in self.fields} for row in rows]
        self.writer.write_table(pa.Table.from_pylist(normalized, schema=self.schema))
        self.row_count += len(rows)

    def close(self) -> None:
        self.writer.close()


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise BcoNomadSeabassSampleAuditError("audit config is not a mapping")
    if "extends" not in payload:
        return payload
    if set(payload) != {"schema_version", "extends", "overrides"}:
        raise BcoNomadSeabassSampleAuditError(
            "versioned audit overlay contains unexpected keys"
        )
    extension = payload.get("extends")
    overrides = payload.get("overrides")
    if not isinstance(extension, Mapping) or not isinstance(overrides, Mapping):
        raise BcoNomadSeabassSampleAuditError("audit overlay is invalid")
    filename = str(extension.get("file", ""))
    if Path(filename).name != filename or not filename.endswith(".yaml"):
        raise BcoNomadSeabassSampleAuditError("audit base config path is unsafe")
    base_path = path.parent / filename
    expected_sha256 = str(extension.get("sha256", ""))
    if not base_path.is_file() or sha256_path(base_path) != expected_sha256:
        raise BcoNomadSeabassSampleAuditError("audit base config hash mismatch")
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if not isinstance(base, dict) or "extends" in base:
        raise BcoNomadSeabassSampleAuditError("audit base config is invalid")

    def merge(current: Mapping[str, Any], changes: Mapping[str, Any]) -> dict[str, Any]:
        result = copy.deepcopy(dict(current))
        for key, value in changes.items():
            if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
                result[key] = merge(result[key], value)
            else:
                result[key] = copy.deepcopy(value)
        return result

    merged = merge(base, overrides)
    if merged.get("schema_version") != payload.get("schema_version"):
        raise BcoNomadSeabassSampleAuditError("audit overlay schema drifted")
    merged["_config_lineage"] = {
        "mode": "hash_bound_overlay",
        "base_file": filename,
        "base_sha256": expected_sha256,
    }
    return merged


def _validate_long_form_grouping_policy(config: Mapping[str, Any]) -> None:
    expected = {
        "status": "enabled",
        "unit_of_observation": (
            "unique_recognized_row_metadata_tuple_within_long_form_file"
        ),
        "recognized_identity_field_count": len(SEABASS_LONG_OBSERVATION_FIELDS),
        "recognized_identity_fields_sha256": json_sha(
            sorted(SEABASS_LONG_OBSERVATION_FIELDS)
        ),
        "row_metadata_overrides_header_fallback": True,
        "wavelength_and_target_excluded_from_identity": True,
        "multiple_groups_materialized_as_distinct_observations": True,
        "no_recognized_row_identity_preserves_single_technical_replicate_group": True,
    }
    policy = (config.get("qc") or {}).get(
        "seabass_long_form_observation_grouping"
    )
    if policy != expected:
        raise BcoNomadSeabassSampleAuditError(
            "SeaBASS long-form observation grouping policy drifted"
        )


def _sha_record(path: Path, *, row_count: int, fields: Sequence[str]) -> dict[str, Any]:
    return {
        "path": path.name,
        "sha256": sha256_path(path),
        "bytes": path.stat().st_size,
        "row_count": row_count,
        "schema_fields": list(fields),
        "schema_sha256": json_sha(list(fields)),
    }


def _write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
            count += 1
    return count


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), sort_keys=True, ensure_ascii=False) + "\n")
            count += 1
    return count


def _write_nested_parquet(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    schema: pa.Schema,
    *,
    compression: str,
) -> int:
    pq.write_table(
        pa.Table.from_pylist([dict(row) for row in rows], schema=schema),
        path,
        compression=compression,
    )
    return len(rows)


def _verified_parent_path(local_root: Path, spec: Mapping[str, Any], name: str) -> Path:
    root = local_root / str(spec["relative_dir"])
    path = root / str(spec[name])
    expected = str(spec[f"{name}_sha256"])
    if not path.is_file() or sha256_path(path) != expected:
        raise BcoNomadSeabassSampleAuditError(f"parent authority mismatch: {name}")
    return path


def _verify_parent_authorities(config: Mapping[str, Any], local_root: Path) -> None:
    for parent in config["parent_authorities"].values():
        _verified_parent_path(local_root, parent, "manifest")
        for key in parent:
            if key in {"relative_dir", "manifest", "manifest_sha256"} or key.endswith(
                "_sha256"
            ):
                continue
            if f"{key}_sha256" in parent:
                _verified_parent_path(local_root, parent, key)


def _source_configs(config: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = {str(row["source_id"]): row for row in config["sources"]}
    expected = {
        "bco_dmo_3291",
        "bco_dmo_3296",
        "bco_dmo_3869",
        "bco_dmo_820932",
        "bco_dmo_908572",
        "bco_dmo_921060",
        "bco_dmo_927300",
        "nomad_seabass_v2a",
        "seabass_local_archive",
    }
    if set(rows) != expected:
        raise BcoNomadSeabassSampleAuditError("source scope changed")
    return rows


def _load_parent_map(
    config: Mapping[str, Any], local_root: Path
) -> tuple[list[ParentAuthority], list[dict[str, str]]]:
    registry = config["parent_authorities"]["source_registry"]
    path = _verified_parent_path(local_root, registry, "source_file_map")
    sources = _source_configs(config)
    authorities: list[ParentAuthority] = []
    metadata_rows: list[dict[str, str]] = []
    metadata_paths = set(config["input_contract"]["metadata_only_relative_paths"])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            source_id = row["source_id"]
            if source_id not in sources:
                continue
            metadata_only = row["relative_path"] in metadata_paths
            authority = ParentAuthority(
                source_id=source_id,
                source_version=str(sources[source_id]["source_version"]),
                relative_path=row["relative_path"],
                size=int(row["bytes"]),
                sha256=row["sha256"],
                adapter=str(sources[source_id]["adapter"]),
                source_config=sources[source_id],
                metadata_only=metadata_only,
            )
            authorities.append(authority)
            if metadata_only:
                metadata_rows.append(row)
    expected_count = int(config["input_contract"]["expected_parent_files"])
    expected_bytes = int(config["input_contract"]["expected_parent_bytes"])
    if len(authorities) != expected_count or sum(row.size for row in authorities) != expected_bytes:
        raise BcoNomadSeabassSampleAuditError("parent file count/bytes do not reconcile")
    counts = Counter(row.source_id for row in authorities)
    sizes = Counter()
    for row in authorities:
        sizes[row.source_id] += row.size
    for source_id, source in sources.items():
        if (
            counts[source_id] != int(source["expected_parent_files"])
            or sizes[source_id] != int(source["expected_parent_bytes"])
        ):
            raise BcoNomadSeabassSampleAuditError(
                f"source file authority does not reconcile: {source_id}"
            )
    return authorities, metadata_rows


def _load_seabass_metadata(config: Mapping[str, Any], local_root: Path) -> dict[str, dict[str, Any]]:
    spec = config["parent_authorities"]["seabass_metadata"]
    path = _verified_parent_path(local_root, spec, "file_metadata")
    result: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            result[str(row["relative_path"])] = row
    if len(result) != int(config["input_contract"]["seabass_target_files"]):
        raise BcoNomadSeabassSampleAuditError("SeaBASS metadata coverage changed")
    return result


def _load_archive_members(config: Mapping[str, Any], local_root: Path) -> dict[str, dict[str, Any]]:
    spec = config["parent_authorities"]["target_structure"]
    path = _verified_parent_path(local_root, spec, "archive_members")
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("source_id") == "bco_dmo_820932":
                result[str(row["member_path"])] = row
    if len(result) != 1479:
        raise BcoNomadSeabassSampleAuditError("archive member authority changed")
    return result


def _verified_reuse_authority(
    config: Mapping[str, Any], local_root: Path, key_sha256: str
) -> tuple[Path, dict[str, Any]]:
    spec = config["reuse_authority"]
    root = local_root / str(spec["relative_dir"])
    manifest_path = root / str(spec["manifest"])
    if sha256_path(manifest_path) != str(spec["manifest_sha256"]):
        raise BcoNomadSeabassSampleAuditError("reuse authority manifest mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != spec["required_status"]
        or manifest.get("value_digest_key_sha256")
        != spec["required_value_digest_key_sha256"]
        or key_sha256 != spec["required_value_digest_key_sha256"]
        or manifest.get("approved_for_modeling") is not False
        or manifest.get("raw_target_values_persisted") is not False
    ):
        raise BcoNomadSeabassSampleAuditError("reuse authority policy mismatch")
    for artifact in manifest.get("artifacts", {}).values():
        path = root / str(artifact["path"])
        if (
            not path.is_file()
            or path.stat().st_size != int(artifact["bytes"])
            or sha256_path(path) != artifact["sha256"]
        ):
            raise BcoNomadSeabassSampleAuditError("reuse authority artifact mismatch")
    return root, manifest


def _filtered_parquet_batches(
    path: Path,
    *,
    fields: Sequence[str],
    source_ids: set[str],
    excluded_relative_paths: set[str] | None = None,
    batch_size: int = 100_000,
) -> Iterable[list[dict[str, Any]]]:
    parquet = pq.ParquetFile(path)
    try:
        if parquet.schema_arrow.names != list(fields):
            raise BcoNomadSeabassSampleAuditError("reuse Parquet schema drifted")
        excluded = excluded_relative_paths or set()
        path_field = (
            "source_relative_path"
            if "source_relative_path" in fields
            else "relative_path"
        )
        for batch in parquet.iter_batches(batch_size=batch_size):
            rows = [
                row
                for row in batch.to_pylist()
                if str(row.get("source_id")) in source_ids
                and str(row.get(path_field)) not in excluded
            ]
            if rows:
                yield rows
    finally:
        parquet.close()


def _partial_rescan_paths(
    reuse_root: Path,
    reuse_manifest: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> set[str]:
    if "explicit_relative_paths" in spec:
        raw_paths = spec.get("explicit_relative_paths")
        if not isinstance(raw_paths, list) or any(
            not isinstance(value, str) for value in raw_paths
        ):
            raise BcoNomadSeabassSampleAuditError(
                "explicit partial-rescan paths are invalid"
            )
        ordered = sorted(raw_paths)
        paths = set(ordered)
        if len(paths) != len(ordered) or any(
            Path(value).is_absolute()
            or ".." in Path(value).parts
            or not value.startswith("seabass/")
            for value in ordered
        ):
            raise BcoNomadSeabassSampleAuditError(
                "explicit partial-rescan path set is unsafe"
            )
        if (
            len(paths) != int(spec.get("expected_parent_files", -1))
            or json_sha({"relative_paths": ordered})
            != str(spec.get("relative_paths_sha256", ""))
        ):
            raise BcoNomadSeabassSampleAuditError(
                "explicit partial-rescan authority changed"
            )
        return paths
    path = reuse_root / str(reuse_manifest["artifacts"]["cell_exclusions"]["path"])
    parquet = pq.ParquetFile(path)
    paths: set[str] = set()
    trigger_count = 0
    try:
        for batch in parquet.iter_batches(
            columns=["source_id", "source_relative_path", "reason"],
            batch_size=250_000,
        ):
            for row in batch.to_pylist():
                if (
                    row["source_id"] == spec["source_id"]
                    and row["reason"] == spec["trigger_exclusion_reason"]
                ):
                    trigger_count += 1
                    paths.add(str(row["source_relative_path"]))
    finally:
        parquet.close()
    if (
        len(paths) != int(spec["expected_parent_files"])
        or trigger_count != int(spec["expected_trigger_exclusion_rows"])
    ):
        raise BcoNomadSeabassSampleAuditError(
            "partial rescan trigger authority changed"
        )
    return paths


def _private_digest_key(local_root: Path, config: Mapping[str, Any]) -> tuple[bytes, str]:
    relative = Path(str(config["runtime"]["value_digest_key_relative_path"]))
    path = validate_repo_external_path(
        repo_root=Path(config["_repo_root"]),
        local_root=local_root,
        candidate=local_root / relative,
        allowed_relative_root=Path("v2/private_evidence"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        descriptor = os.open(path, flags, 0o600)
        try:
            os.write(descriptor, os.urandom(32))
        finally:
            os.close(descriptor)
    details = path.lstat()
    if not path.is_file() or path.is_symlink() or details.st_nlink != 1:
        raise BcoNomadSeabassSampleAuditError("value digest key is unsafe")
    key = path.read_bytes()
    if len(key) != 32:
        raise BcoNomadSeabassSampleAuditError("value digest key length changed")
    return key, hashlib.sha256(key).hexdigest()


def _hmac(key: bytes, value: Any) -> str:
    payload = canonical_scalar(value).encode("utf-8")
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _number(value: Any) -> float | None:
    text = _clean(value)
    if not text:
        return None
    text = re.sub(r"\[[^\]]*\]$", "", text).strip()
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _target_class(value: Any, missing_tokens: set[str]) -> tuple[float | None, str, list[str]]:
    text = _clean(value)
    if text.casefold() in missing_tokens:
        return None, "missing", ["missing_or_sentinel_target"]
    try:
        number = float(text)
    except ValueError:
        return None, "parse_failure", ["target_parse_failure"]
    if not math.isfinite(number):
        return None, "nonfinite", ["nonfinite_target"]
    if number < 0:
        return number, "negative", ["negative_target_not_clipped"]
    if number == 0:
        return number, "zero", ["zero_target_not_log_eligible"]
    return number, "positive", []


def _iso_datetime(date: Any, time: Any = "") -> tuple[str, str]:
    date_text = _clean(date)
    time_text = _clean(time)
    if not date_text:
        return "", "unavailable"
    candidates = []
    if "T" in date_text:
        candidates.append((date_text.replace("Z", "+00:00"), "second"))
    compact_date = re.sub(r"[^0-9]", "", date_text)[:8]
    compact_time = re.sub(r"[^0-9]", "", time_text)
    if len(compact_date) == 8:
        if len(compact_time) >= 6:
            candidates.append((compact_date + compact_time[:6], "second"))
        elif len(compact_time) >= 4:
            candidates.append((compact_date + compact_time[:4], "minute"))
        candidates.append((compact_date, "date"))
    formats = {14: "%Y%m%d%H%M%S", 12: "%Y%m%d%H%M", 8: "%Y%m%d"}
    for candidate, precision in candidates:
        try:
            if len(candidate) in formats:
                stamp = datetime.strptime(candidate, formats[len(candidate)]).replace(
                    tzinfo=timezone.utc
                )
            else:
                stamp = datetime.fromisoformat(candidate)
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                stamp = stamp.astimezone(timezone.utc)
            return stamp.isoformat(), precision
        except ValueError:
            continue
    return "", "parse_failure"


def _metadata_value(row: Mapping[str, Any], names: Sequence[str]) -> str:
    lower = {str(key).casefold(): value for key, value in row.items()}
    for name in names:
        value = _clean(lower.get(name.casefold(), ""))
        if value:
            return value
    return ""


def _observation_metadata(
    source_id: str,
    row: Mapping[str, Any],
    *,
    header: Mapping[str, Any] | None = None,
    file_metadata: Mapping[str, Any] | None = None,
    depth_override: float | None = None,
) -> dict[str, Any]:
    combined = dict(header or {})
    combined.update(row)
    file_metadata = file_metadata or {}
    campaign = _metadata_value(combined, ["campaign", "program", "project"])
    cruise = _metadata_value(combined, ["cruise", "cruise_id"])
    experiment = _metadata_value(combined, ["experiment", "Experiment_Name"])
    if not cruise:
        cruise = _clean(file_metadata.get("cruise"))
    if not experiment:
        experiment = _clean(file_metadata.get("experiment"))
    station = _metadata_value(
        combined, ["station", "Sta_name", "station_GEOTRC", "BATS_station"]
    )
    cast = _metadata_value(combined, ["cast", "cast_GEOTRC", "event"])
    profile = _metadata_value(combined, ["profile", "Location_ID", "Tank_ID"])
    sample = _metadata_value(
        combined,
        ["sample", "Sample_no", "sample_GEOTRC", "sample_bottle_GEOTRC", "bottle"],
    )
    date = _metadata_value(
        combined,
        ["BTL_ISO_DateTime_UTC", "Sample_date", "date", "start_date", "Experiment_date", "Start_date"],
    )
    time = _metadata_value(combined, ["time", "time_gmt", "start_time"])
    stamp, precision = _iso_datetime(date, time)
    latitude = _number(
        _metadata_value(combined, ["lat", "latitude", "BATS_station_Latitude", "north_latitude"])
    )
    longitude = _number(
        _metadata_value(combined, ["lon", "longitude", "BATS_station_Longitude", "east_longitude"])
    )
    depth = depth_override
    if depth is None:
        depth = _number(
            _metadata_value(
                combined,
                ["depth", "Sample_depth_m", "depth_GEOTRC_CTD", "measurement_depth", "pressure"],
            )
        )
    return {
        "campaign": campaign,
        "cruise": cruise,
        "experiment": experiment,
        "station": station,
        "cast": cast,
        "profile": profile,
        "sample_identity": sample,
        "datetime_utc": stamp,
        "datetime_precision": precision,
        "latitude": latitude,
        "longitude": longitude,
        "coordinate_precision": "provider_text_preserved_numeric_projection"
        if latitude is not None and longitude is not None
        else "unavailable",
        "depth_m": depth,
        "depth_semantics": "provider_depth_m_no_pressure_conversion"
        if depth is not None
        else "unavailable",
    }


def _finalize_observation(
    *,
    authority: ParentAuthority,
    key: bytes,
    locator: str,
    member: str,
    metadata: Mapping[str, Any],
    cells: Sequence[tuple[float, float, str, str]],
    counts: Counter[str],
    extra_reasons: Iterable[str],
) -> dict[str, Any]:
    source = authority.source_config
    reasons = set(str(reason) for reason in source.get("source_quarantine_reasons", []))
    reasons.update(str(reason) for reason in extra_reasons)
    valid = sorted((wavelength, value) for wavelength, value, _, _ in cells)
    supports = [wavelength for wavelength, _ in valid]
    target_min = 275.0
    target_max = 500.0
    target_cells = [(w, v) for w, v in valid if target_min <= w <= target_max]
    positive_target_cells = [(w, v) for w, v in target_cells if v > 0]
    if not positive_target_cells:
        reasons.add("target_range_has_no_positive_observed_cell")
    duplicates = len(supports) - len(set(supports))
    if duplicates:
        reasons.add("duplicate_wavelength_support")
    unique_supports = sorted(set(supports))
    if len(unique_supports) > 2:
        diffs = [round(b - a, 9) for a, b in zip(unique_supports, unique_supports[1:])]
        if len(set(diffs)) > 1:
            reasons.add("nonregular_wavelength_support")
    identity_payload = {
        "source_id": authority.source_id,
        "relative_path": authority.relative_path,
        "archive_member": member,
        "locator": locator,
        "metadata": {field: metadata.get(field) for field in sorted(metadata)},
    }
    observation_id = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    sample_fields = [
        metadata.get(field, "")
        for field in [
            "campaign",
            "cruise",
            "experiment",
            "station",
            "cast",
            "profile",
            "sample_identity",
            "datetime_utc",
            "latitude",
            "longitude",
            "depth_m",
        ]
    ]
    spectrum_payload = [
        [canonical_scalar(wavelength), canonical_scalar(value)]
        for wavelength, value in valid
    ]
    disposition = "excluded" if not positive_target_cells else "quarantined" if reasons else "accepted"
    return {
        "observation_index": None,
        "observation_id_sha256": observation_id,
        "source_id": authority.source_id,
        "source_version": authority.source_version,
        "source_relative_path": authority.relative_path,
        "source_sha256": authority.sha256,
        "archive_member": member,
        "source_locator": locator,
        **metadata,
        "wavelength_min_nm": min(unique_supports) if unique_supports else None,
        "wavelength_max_nm": max(unique_supports) if unique_supports else None,
        "wavelength_count": len(unique_supports),
        "target_grid_cell_count": len(target_cells),
        "wavelength_support_sha256": hashlib.sha256(
            json.dumps([canonical_scalar(value) for value in unique_supports]).encode("utf-8")
        ).hexdigest(),
        "raw_unit": str(source.get("raw_unit", source.get("unit_policy", "unavailable"))),
        "normalized_unit": str(source.get("normalized_unit", "per_file_header_governed")),
        "napierian_decadic_semantics": str(
            source.get("napierian_decadic_semantics", "per_file_protocol_unresolved")
        ),
        "measurement": str(source.get("measurement", "per_file_header_or_protocol")),
        "filtration": str(source.get("filtration", "per_file_protocol_unresolved")),
        "blank_correction": str(source.get("blank_correction", "per_file_protocol_unresolved")),
        "baseline_correction": str(source.get("baseline_correction", "per_file_protocol_unresolved")),
        "observed_cell_count": len(valid),
        "positive_cell_count": counts["positive"],
        "zero_cell_count": counts["zero"],
        "negative_cell_count": counts["negative"],
        "missing_cell_count": counts["missing"],
        "invalid_cell_count": counts["parse_failure"] + counts["nonfinite"],
        "qc_disposition": disposition,
        "qc_reasons_json": json.dumps(sorted(reasons)),
        "exact_sample_fingerprint_hmac_sha256": _hmac(key, sample_fields),
        "exact_spectrum_fingerprint_hmac_sha256": _hmac(key, spectrum_payload),
        "approved_for_modeling": False,
        "candidate_model_view": False,
    }


def _append_cell(
    *,
    raw_value: Any,
    raw_wavelength: Any,
    locator: str,
    wavelength_locator: str,
    missing_tokens: set[str],
    cells: list[tuple[float, float, str, str]],
    counts: Counter[str],
    exclusions: list[dict[str, Any]],
    base: Mapping[str, Any],
) -> None:
    wavelength = _number(raw_wavelength)
    value, classification, reasons = _target_class(raw_value, missing_tokens)
    counts[classification] += 1
    if wavelength is None:
        reasons = [*reasons, "wavelength_parse_failure"]
    if wavelength is not None and value is not None:
        cells.append((wavelength, value, locator, wavelength_locator))
    for reason in reasons:
        exclusions.append(
            {
                **base,
                "source_locator": locator,
                "observation_id_sha256": "",
                "wavelength_locator": wavelength_locator,
                "reason": reason,
                "classification": classification,
            }
        )


def _row_fingerprint(
    authority: ParentAuthority,
    key: bytes,
    *,
    locator: str,
    member: str,
    values: Sequence[Any],
) -> dict[str, Any]:
    return {
        "source_id": authority.source_id,
        "source_relative_path": authority.relative_path,
        "source_sha256": authority.sha256,
        "archive_member": member,
        "source_locator": locator,
        "observation_id_sha256": "",
        "row_fingerprint_hmac_sha256": _hmac(key, list(values)),
    }


def _parse_bco_long(
    authority: ParentAuthority,
    stream: BinaryIO,
    key: bytes,
    missing_tokens: set[str],
) -> FileAuditResult:
    source = authority.source_config
    wrapper = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    try:
        reader = csv.DictReader(wrapper)
        if reader.fieldnames is None:
            raise BcoNomadSeabassSampleAuditError("BCO CSV header is missing")
        wavelength_field = str(source["wavelength_field"])
        target_field = str(source["target_field"])
        required = {*source["identity_fields"], wavelength_field, target_field}
        if not required.issubset(reader.fieldnames):
            raise BcoNomadSeabassSampleAuditError("BCO CSV field signature drifted")
        groups: dict[tuple[str, ...], dict[str, Any]] = {}
        row_fingerprints = []
        exclusions: list[dict[str, Any]] = []
        base = {
            "source_id": authority.source_id,
            "source_relative_path": authority.relative_path,
            "source_sha256": authority.sha256,
            "archive_member": "",
        }
        identity_fields = list(source["identity_fields"])
        for line_number, row in enumerate(reader, start=2):
            locator = f"csv_row={line_number}"
            row_fingerprints.append(
                _row_fingerprint(
                    authority,
                    key,
                    locator=locator,
                    member="",
                    values=[row.get(field, "") for field in reader.fieldnames],
                )
            )
            group_key = tuple(_clean(row.get(field)) for field in identity_fields)
            group = groups.setdefault(
                group_key,
                {
                    "row": dict(row),
                    "cells": [],
                    "counts": Counter(),
                    "first": line_number,
                    "last": line_number,
                },
            )
            group["last"] = line_number
            _append_cell(
                raw_value=row.get(target_field),
                raw_wavelength=row.get(wavelength_field),
                locator=locator,
                wavelength_locator=f"column={target_field};wavelength_column={wavelength_field}",
                missing_tokens=missing_tokens,
                cells=group["cells"],
                counts=group["counts"],
                exclusions=exclusions,
                base=base,
            )
        observations = []
        for group in groups.values():
            locator = f"csv_rows={group['first']}:{group['last']}"
            metadata = _observation_metadata(authority.source_id, group["row"])
            observations.append(
                _finalize_observation(
                    authority=authority,
                    key=key,
                    locator=locator,
                    member="",
                    metadata=metadata,
                    cells=group["cells"],
                    counts=group["counts"],
                    extra_reasons=[],
                )
            )
        return _result(authority, observations, exclusions, row_fingerprints)
    finally:
        wrapper.detach()


def _parse_bco_3291(
    authority: ParentAuthority,
    stream: BinaryIO,
    key: bytes,
    missing_tokens: set[str],
) -> FileAuditResult:
    source = authority.source_config
    pattern = re.compile(str(source["target_field_pattern"]))
    wrapper = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    try:
        reader = csv.DictReader(wrapper)
        fields = reader.fieldnames or []
        targets = [(field, float(pattern.match(field).group("depth"))) for field in fields if pattern.match(field)]
        if not targets or str(source["wavelength_field"]) not in fields:
            raise BcoNomadSeabassSampleAuditError("BCO 3291 field signature drifted")
        metadata_fields = ["event", "station", "date", "time", "lon", "lat", "Pmax"]
        groups: dict[tuple[str, ...], dict[str, Any]] = {}
        exclusions = []
        rows = []
        base = {
            "source_id": authority.source_id,
            "source_relative_path": authority.relative_path,
            "source_sha256": authority.sha256,
            "archive_member": "",
        }
        for line_number, row in enumerate(reader, start=2):
            locator = f"csv_row={line_number}"
            rows.append(_row_fingerprint(authority, key, locator=locator, member="", values=[row.get(field, "") for field in fields]))
            if _number(row.get(source["wavelength_field"])) is None:
                for field, _ in targets:
                    exclusions.append(
                        {
                            **base,
                            "source_locator": locator,
                            "observation_id_sha256": "",
                            "wavelength_locator": f"column={field}",
                            "reason": (
                                "non_spectral_target_derived_summary_row_excluded"
                            ),
                            "classification": "non_target_summary_row",
                        }
                    )
                continue
            metadata_key = tuple(_clean(row.get(field)) for field in metadata_fields)
            for field, _ in targets:
                group = groups.setdefault(
                    (*metadata_key, field),
                    {
                        "field": field,
                        "cells": [],
                        "counts": Counter(),
                        "row": {},
                        "first": line_number,
                        "last": line_number,
                    },
                )
                group["row"] = dict(row)
                group["last"] = line_number
                _append_cell(
                    raw_value=row.get(field),
                    raw_wavelength=row.get(source["wavelength_field"]),
                    locator=locator,
                    wavelength_locator=f"column={field}",
                    missing_tokens=missing_tokens,
                    cells=group["cells"],
                    counts=group["counts"],
                    exclusions=exclusions,
                    base=base,
                )
        observations = []
        depth_by_field = dict(targets)
        for group in groups.values():
            field = group["field"]
            depth = depth_by_field[field]
            metadata = _observation_metadata(authority.source_id, group["row"], depth_override=depth)
            observations.append(
                _finalize_observation(
                    authority=authority,
                    key=key,
                    locator=f"csv_rows={group['first']}:{group['last']};column={field}",
                    member="",
                    metadata=metadata,
                    cells=group["cells"],
                    counts=group["counts"],
                    extra_reasons=[],
                )
            )
        return _result(authority, observations, exclusions, rows)
    finally:
        wrapper.detach()


def _parse_bco_921060(
    authority: ParentAuthority,
    stream: BinaryIO,
    key: bytes,
    missing_tokens: set[str],
) -> FileAuditResult:
    pattern = re.compile(str(authority.source_config["target_field_pattern"]))
    wrapper = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    try:
        reader = csv.DictReader(wrapper)
        fields = reader.fieldnames or []
        targets = [(field, float(pattern.match(field).group("wavelength"))) for field in fields if pattern.match(field)]
        if len(targets) != 551:
            raise BcoNomadSeabassSampleAuditError("BCO 921060 wavelength columns drifted")
        observations = []
        exclusions = []
        row_fingerprints = []
        base = {
            "source_id": authority.source_id,
            "source_relative_path": authority.relative_path,
            "source_sha256": authority.sha256,
            "archive_member": "",
        }
        for line_number, row in enumerate(reader, start=2):
            locator = f"csv_row={line_number}"
            row_fingerprints.append(_row_fingerprint(authority, key, locator=locator, member="", values=[row.get(field, "") for field in fields]))
            cells: list[tuple[float, float, str, str]] = []
            counts: Counter[str] = Counter()
            for field, wavelength in targets:
                _append_cell(
                    raw_value=row.get(field),
                    raw_wavelength=wavelength,
                    locator=locator,
                    wavelength_locator=f"column={field}",
                    missing_tokens=missing_tokens,
                    cells=cells,
                    counts=counts,
                    exclusions=exclusions,
                    base=base,
                )
            metadata = _observation_metadata(authority.source_id, row)
            observations.append(
                _finalize_observation(
                    authority=authority,
                    key=key,
                    locator=locator,
                    member="",
                    metadata=metadata,
                    cells=cells,
                    counts=counts,
                    extra_reasons=[],
                )
            )
        return _result(authority, observations, exclusions, row_fingerprints)
    finally:
        wrapper.detach()


def _spectrasuite_rows(payload: bytes) -> list[tuple[int, str, str]]:
    text = payload.decode("utf-8-sig", errors="strict")
    lines = text.splitlines()
    marker = next(
        (
            index
            for index, line in enumerate(lines)
            if re.search(r"Begin(?: Processed)? Spectral Data", line)
        ),
        None,
    )
    if marker is None:
        raise BcoNomadSeabassSampleAuditError("SpectraSuite data marker is missing")
    rows = []
    for index, line in enumerate(lines[marker + 1 :], start=marker + 2):
        if re.search(r"End(?: Processed)? Spectral Data", line):
            break
        parts = re.split(r"[\t, ]+", line.strip())
        if len(parts) >= 2:
            rows.append((index, parts[0], parts[1]))
    if not rows:
        raise BcoNomadSeabassSampleAuditError("SpectraSuite spectrum is empty")
    return rows


def _parse_bco_820932(
    authority: ParentAuthority,
    stream: BinaryIO,
    key: bytes,
    missing_tokens: set[str],
    archive_members: Mapping[str, Mapping[str, Any]],
) -> FileAuditResult:
    observations = []
    exclusions = []
    fingerprints = []
    base = {
        "source_id": authority.source_id,
        "source_relative_path": authority.relative_path,
        "source_sha256": authority.sha256,
    }
    with zipfile.ZipFile(stream) as archive:
        names = set(archive.namelist())
        if names != set(archive_members):
            raise BcoNomadSeabassSampleAuditError("ZIP member inventory drifted")
        for name in sorted(names):
            frozen = archive_members[name]
            kind = frozen["member_kind"]
            if kind == "candidate_text_spectrum_headerless":
                exclusions.append(
                    {
                        **base,
                        "archive_member": name,
                        "source_locator": "archive_member",
                        "observation_id_sha256": "",
                        "wavelength_locator": "",
                        "reason": "registered_headerless_spectrum_quarantined_without_target_parse",
                        "classification": "archive_member_quarantine",
                    }
                )
                continue
            if kind != "candidate_text_spectrum_headered":
                continue
            payload = archive.read(name)
            if len(payload) != int(frozen["bytes"]) or hashlib.sha256(payload).hexdigest() != frozen["sha256"]:
                raise BcoNomadSeabassSampleAuditError("ZIP member authority mismatch")
            rows = _spectrasuite_rows(payload)
            cells: list[tuple[float, float, str, str]] = []
            counts: Counter[str] = Counter()
            for line_number, wavelength, value in rows:
                locator = f"member_line={line_number}"
                fingerprints.append(_row_fingerprint(authority, key, locator=locator, member=name, values=[wavelength, value]))
                _append_cell(
                    raw_value=value,
                    raw_wavelength=wavelength,
                    locator=locator,
                    wavelength_locator="SpectraSuite_column=1",
                    missing_tokens=missing_tokens,
                    cells=cells,
                    counts=counts,
                    exclusions=exclusions,
                    base={**base, "archive_member": name},
                )
            metadata = _observation_metadata(authority.source_id, {"station": Path(name).parent.name, "sample": Path(name).stem})
            observations.append(
                _finalize_observation(
                    authority=authority,
                    key=key,
                    locator=f"archive_member={name}",
                    member=name,
                    metadata=metadata,
                    cells=cells,
                    counts=counts,
                    extra_reasons=["archive_member_filename_identity_pending_protocol_mapping"],
                )
            )
    return _result(authority, observations, exclusions, fingerprints)


def _seabass_delimiter(value: str) -> str | None:
    normalized = value.strip().casefold()
    if normalized in {"comma", ","}:
        return ","
    if normalized in {"tab", "\\t"}:
        return "\t"
    if normalized in {"space", "whitespace"}:
        return None
    raise BcoNomadSeabassSampleAuditError("SeaBASS delimiter is unsupported")


def _parse_seabass(
    authority: ParentAuthority,
    stream: BinaryIO,
    key: bytes,
    missing_tokens: set[str],
    file_metadata: Mapping[str, Any],
) -> FileAuditResult:
    header, header_bytes = parse_seabass_header(stream)
    fields = [part.strip() for part in header.get("fields", "").split(",") if part.strip()]
    units_text = header.get("units", "")
    units = [part.strip() for part in units_text.split(",")] if units_text else []
    if units_text.strip() and units_text.strip() == header.get("missing", "").strip():
        units = []
    if not fields:
        raise BcoNomadSeabassSampleAuditError("SeaBASS fields are missing")
    if units and len(units) != len(fields):
        raise BcoNomadSeabassSampleAuditError("SeaBASS fields/units alignment failed")
    delimiter = _seabass_delimiter(header.get("delimiter", "comma"))
    missing = header.get("missing", "")
    file_missing = set(missing_tokens)
    if missing:
        file_missing.add(missing.strip().casefold())
    text = io.TextIOWrapper(stream, encoding="utf-8", newline="")
    try:
        raw_rows = csv.reader(text, delimiter=delimiter) if delimiter else None
        data_rows: list[list[str]] = []
        if raw_rows is None:
            for line in text:
                if line.strip():
                    data_rows.append(line.split())
        else:
            data_rows.extend(row for row in raw_rows if row)
    finally:
        text.detach()
    lower = [field.casefold() for field in fields]
    long_target_index = lower.index("ag") if "ag" in lower else None
    wavelength_index = lower.index("wavelength") if "wavelength" in lower else None
    wide_targets = [
        (index, float(match.group(1)))
        for index, field in enumerate(lower)
        if (match := re.fullmatch(r"ag([0-9]+(?:\.[0-9]+)?)", field))
    ]
    if long_target_index is None and not wide_targets:
        raise BcoNomadSeabassSampleAuditError("SeaBASS ag target field is absent")
    if long_target_index is not None and wavelength_index is None:
        raise BcoNomadSeabassSampleAuditError("SeaBASS long ag lacks wavelength field")
    base = {
        "source_id": authority.source_id,
        "source_relative_path": authority.relative_path,
        "source_sha256": authority.sha256,
        "archive_member": "",
    }
    exclusions = []
    fingerprints = []
    observations = []
    unit_reasons = []
    if not units:
        unit_reasons.append("target_unit_array_unavailable")
    else:
        indexes = [long_target_index] if long_target_index is not None else [i for i, _ in wide_targets]
        target_units = {units[index].casefold().replace(" ", "") for index in indexes}
        if not target_units.issubset({"1/m", "m-1", "m^-1", "1/meter", "1/meters"}):
            unit_reasons.append("target_unit_not_verified_m_inverse")
    if long_target_index is not None:
        identity_indexes = [
            index
            for index, field in enumerate(lower)
            if field in SEABASS_LONG_OBSERVATION_FIELDS
        ]
        groups: dict[tuple[str, ...], dict[str, Any]] = {}
        for data_index, values in enumerate(data_rows, start=1):
            locator = f"header_end_byte={header_bytes};data_row={data_index}"
            fingerprints.append(_row_fingerprint(authority, key, locator=locator, member="", values=values))
            if len(values) > len(fields) and all(
                not _clean(value) for value in values[len(fields) :]
            ):
                values = values[: len(fields)]
            if len(values) != len(fields):
                exclusions.append({**base, "source_locator": locator, "observation_id_sha256": "", "wavelength_locator": "", "reason": "SeaBASS_row_field_count_mismatch", "classification": "parse_failure"})
                continue
            identity = tuple(_clean(values[index]) for index in identity_indexes)
            group = groups.setdefault(
                identity,
                {
                    "row": {fields[index]: values[index] for index in identity_indexes},
                    "cells": [],
                    "counts": Counter(),
                    "first": data_index,
                    "last": data_index,
                },
            )
            group["last"] = data_index
            _append_cell(
                raw_value=values[long_target_index],
                raw_wavelength=values[wavelength_index],
                locator=locator,
                wavelength_locator=f"field={fields[long_target_index]};wavelength_field={fields[wavelength_index]}",
                missing_tokens=file_missing,
                cells=group["cells"],
                counts=group["counts"],
                exclusions=exclusions,
                base=base,
            )
        multiple_groups = len(groups) > 1
        for identity, group in groups.items():
            if multiple_groups:
                identity_sha256 = hashlib.sha256(
                    json.dumps(
                        {
                            fields[index]: identity[position]
                            for position, index in enumerate(identity_indexes)
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                locator = (
                    f"header_end_byte={header_bytes};"
                    f"data_rows={group['first']}:{group['last']};"
                    f"row_identity_sha256={identity_sha256}"
                )
            else:
                locator = (
                    f"header_end_byte={header_bytes};data_rows=1:{len(data_rows)}"
                )
            metadata = _observation_metadata(
                authority.source_id,
                group["row"],
                header=header,
                file_metadata=file_metadata,
            )
            observations.append(
                _finalize_observation(
                    authority=authority,
                    key=key,
                    locator=locator,
                    member="",
                    metadata=metadata,
                    cells=group["cells"],
                    counts=group["counts"],
                    extra_reasons=unit_reasons,
                )
            )
    else:
        metadata_indexes = [index for index in range(len(fields)) if index not in {i for i, _ in wide_targets}]
        for data_index, values in enumerate(data_rows, start=1):
            locator = f"header_end_byte={header_bytes};data_row={data_index}"
            fingerprints.append(_row_fingerprint(authority, key, locator=locator, member="", values=values))
            if len(values) > len(fields) and all(
                not _clean(value) for value in values[len(fields) :]
            ):
                values = values[: len(fields)]
            if len(values) != len(fields):
                exclusions.append({**base, "source_locator": locator, "observation_id_sha256": "", "wavelength_locator": "", "reason": "SeaBASS_row_field_count_mismatch", "classification": "parse_failure"})
                continue
            cells = []
            counts: Counter[str] = Counter()
            for index, wavelength in wide_targets:
                _append_cell(
                    raw_value=values[index],
                    raw_wavelength=wavelength,
                    locator=locator,
                    wavelength_locator=f"field={fields[index]}",
                    missing_tokens=file_missing,
                    cells=cells,
                    counts=counts,
                    exclusions=exclusions,
                    base=base,
                )
            row = {fields[index]: values[index] for index in metadata_indexes}
            metadata = _observation_metadata(authority.source_id, row, header=header, file_metadata=file_metadata)
            observations.append(
                _finalize_observation(
                    authority=authority,
                    key=key,
                    locator=locator,
                    member="",
                    metadata=metadata,
                    cells=cells,
                    counts=counts,
                    extra_reasons=unit_reasons,
                )
            )
    return _result(authority, observations, exclusions, fingerprints)


def _result(
    authority: ParentAuthority,
    observations: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
    row_fingerprints: list[dict[str, Any]],
) -> FileAuditResult:
    parent = {
        "source_id": authority.source_id,
        "source_version": authority.source_version,
        "relative_path": authority.relative_path,
        "bytes": authority.size,
        "sha256": authority.sha256,
        "adapter": authority.adapter,
        "scan_status": "same_handle_authority_verified_and_target_scanned_once",
        "observation_count": len(observations),
        "observed_cell_count": sum(int(row["observed_cell_count"]) for row in observations),
        "positive_cell_count": sum(int(row["positive_cell_count"]) for row in observations),
        "excluded_cell_count": len(exclusions),
        "quarantined_observation_count": sum(row["qc_disposition"] == "quarantined" for row in observations),
        "accepted_observation_count": sum(row["qc_disposition"] == "accepted" for row in observations),
    }
    return FileAuditResult(parent, observations, exclusions, row_fingerprints)


def _scan_parent(
    authority: ParentAuthority,
    *,
    source_root: Path,
    key: bytes,
    missing_tokens: set[str],
    seabass_metadata: Mapping[str, Mapping[str, Any]],
    archive_members: Mapping[str, Mapping[str, Any]],
) -> FileAuditResult:
    with open_verified_source(
        source_root=source_root,
        relative_path=authority.relative_path,
        expected_bytes=authority.size,
        expected_sha256=authority.sha256,
    ) as verified:
        if authority.adapter == "bco_long_csv":
            return _parse_bco_long(authority, verified.stream, key, missing_tokens)
        if authority.adapter == "bco_3291_wide_depth":
            return _parse_bco_3291(authority, verified.stream, key, missing_tokens)
        if authority.adapter == "bco_921060_wide_absorbance":
            return _parse_bco_921060(authority, verified.stream, key, missing_tokens)
        if authority.adapter == "bco_820932_spectrasuite_zip":
            return _parse_bco_820932(
                authority, verified.stream, key, missing_tokens, archive_members
            )
        if authority.adapter == "seabass_file":
            return _parse_seabass(
                authority,
                verified.stream,
                key,
                missing_tokens,
                seabass_metadata.get(authority.relative_path, {}),
            )
    raise BcoNomadSeabassSampleAuditError("unknown source adapter")


def _artifact_schema(path: Path) -> tuple[int, list[str]]:
    parquet = pq.ParquetFile(path)
    try:
        return parquet.metadata.num_rows, parquet.schema_arrow.names
    finally:
        parquet.close()


def _source_summary(observations: Sequence[Mapping[str, Any]], parents: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_source_obs: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_source_parents: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in observations:
        by_source_obs[str(row["source_id"])].append(row)
    for row in parents:
        by_source_parents[str(row["source_id"])].append(row)
    result = []
    for source_id in sorted(by_source_parents):
        obs = by_source_obs[source_id]
        parent = by_source_parents[source_id]
        distinct = {
            field: len({str(row[field]) for row in obs if row.get(field)})
            for field in ["campaign", "cruise", "station", "cast", "profile", "sample_identity"]
        }
        result.append(
            {
                "source_id": source_id,
                "parent_files": len(parent),
                "parent_bytes": sum(int(row["bytes"]) for row in parent),
                "scanned_parent_files": sum(row["scan_status"].startswith("same_handle") for row in parent),
                "metadata_only_files": sum(row["scan_status"] == "metadata_only_excluded_before_target_pool" for row in parent),
                "campaign_count": distinct["campaign"],
                "cruise_count": distinct["cruise"],
                "station_count": distinct["station"],
                "cast_count": distinct["cast"],
                "profile_count": distinct["profile"],
                "sample_count": distinct["sample_identity"],
                "sample_identity_group_count": len(
                    {str(row["exact_sample_fingerprint_hmac_sha256"]) for row in obs}
                ),
                "spectrum_count": len(obs),
                "observed_target_cells": sum(int(row["target_grid_cell_count"]) for row in obs),
                "positive_observed_cells_all_wavelengths": sum(
                    int(row["positive_cell_count"]) for row in obs
                ),
                "accepted_spectra": sum(row["qc_disposition"] == "accepted" for row in obs),
                "excluded_spectra": sum(row["qc_disposition"] == "excluded" for row in obs),
                "quarantined_spectra": sum(row["qc_disposition"] == "quarantined" for row in obs),
                "maximum_depth_m": max((row["depth_m"] for row in obs if row["depth_m"] is not None), default=""),
                "deep_spectra_ge_1000m": sum(row["depth_m"] is not None and row["depth_m"] >= 1000 for row in obs),
                "wavelength_min_nm": min((row["wavelength_min_nm"] for row in obs if row["wavelength_min_nm"] is not None), default=""),
                "wavelength_max_nm": max((row["wavelength_max_nm"] for row in obs if row["wavelength_max_nm"] is not None), default=""),
                "approved_for_modeling": False,
            }
        )
    return result


def _duplicate_authority(
    *,
    observations: Sequence[Mapping[str, Any]],
    parents: Sequence[Mapping[str, Any]],
    sqlite_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    clusters = []
    file_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    spectrum_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    sample_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in parents:
        file_groups[str(row["sha256"])].append(row)
    for row in observations:
        spectrum_groups[str(row["exact_spectrum_fingerprint_hmac_sha256"])].append(row)
        sample_groups[str(row["exact_sample_fingerprint_hmac_sha256"])].append(row)
    for kind, groups, locator in [
        ("exact_file", file_groups, "relative_path"),
        ("exact_spectrum", spectrum_groups, "observation_id_sha256"),
        ("exact_sample", sample_groups, "observation_id_sha256"),
    ]:
        for digest, members in sorted(groups.items()):
            if len(members) < 2:
                continue
            member_values = sorted(str(row[locator]) for row in members)
            clusters.append(
                {
                    "cluster_id_sha256": hashlib.sha256((kind + digest).encode()).hexdigest(),
                    "kind": kind,
                    "member_count": len(members),
                    "members": member_values,
                    "cross_source": len({str(row["source_id"]) for row in members}) > 1,
                }
            )
    connection = sqlite3.connect(sqlite_path)
    try:
        connection.execute("CREATE INDEX row_digest_idx ON row_fp(digest)")
        for digest, count, source_count in connection.execute(
            "SELECT digest, COUNT(*), COUNT(DISTINCT source_id) "
            "FROM row_fp GROUP BY digest HAVING COUNT(*) > 1"
        ):
            members = [row[0] for row in connection.execute("SELECT locator FROM row_fp WHERE digest=? ORDER BY locator", (digest,))]
            clusters.append(
                {
                    "cluster_id_sha256": hashlib.sha256(("exact_row" + digest).encode()).hexdigest(),
                    "kind": "exact_row",
                    "member_count": count,
                    "members": members,
                    "cross_source": source_count > 1,
                }
            )
    finally:
        connection.close()
    near_input = []
    by_index = {}
    for index, row in enumerate(observations):
        eligible_time = row.get("datetime_precision") in {"minute", "second"}
        projected = {
            "locator": index,
            "datetime": row.get("datetime_utc") if eligible_time else "",
            "latitude": row.get("latitude"),
            "longitude": row.get("longitude"),
            "depth": row.get("depth_m"),
        }
        near_input.append(projected)
        by_index[index] = row
    edges = deterministic_near_duplicate_pairs(
        near_input,
        locator_field="locator",
        datetime_field="datetime",
        latitude_field="latitude",
        longitude_field="longitude",
        depth_field="depth",
        time_seconds=300,
        distance_km=1.0,
        depth_absolute=1.0,
        depth_relative_fraction=0.01,
    )
    parent: dict[int, int] = {}

    def find(item: int) -> int:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            smaller, larger = sorted([left_root, right_root])
            parent[larger] = smaller

    filtered_edge_count = 0
    identity_fields = ["campaign", "cruise", "experiment", "station", "cast", "profile", "sample_identity"]
    for edge in edges:
        left = by_index[edge["left_locator"]]
        right = by_index[edge["right_locator"]]
        if left["wavelength_support_sha256"] != right["wavelength_support_sha256"]:
            continue
        if any(left.get(field) and right.get(field) and left[field] != right[field] for field in identity_fields):
            continue
        filtered_edge_count += 1
        union(int(edge["left_locator"]), int(edge["right_locator"]))
    groups: dict[int, list[int]] = defaultdict(list)
    for item in sorted(parent):
        groups[find(item)].append(item)
    near_components = []
    for members in groups.values():
        if len(members) < 2:
            continue
        observation_ids = sorted(
            str(by_index[member]["observation_id_sha256"]) for member in members
        )
        source_ids = sorted({str(by_index[member]["source_id"]) for member in members})
        near_components.append(
            {
                "component_id_sha256": hashlib.sha256(
                    json.dumps(observation_ids).encode()
                ).hexdigest(),
                "member_count": len(observation_ids),
                "members": observation_ids,
                "source_ids": source_ids,
                "cross_source": len(source_ids) > 1,
                "status": "candidate_near_duplicate_not_final_split_authority",
            }
        )
    clusters.sort(key=lambda row: (row["kind"], row["cluster_id_sha256"]))
    near_components.sort(key=lambda row: row["component_id_sha256"])
    return clusters, near_components, filtered_edge_count


def run_bco_nomad_seabass_sample_audit(
    *,
    config_path: Path,
    root_aliases_path: Path,
    local_root: Path,
    output_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    config = _load_yaml(config_path)
    config["_repo_root"] = str(repo_root.resolve(strict=True))
    if config.get("schema_version") != AUDIT_SCHEMA_VERSION:
        raise BcoNomadSeabassSampleAuditError("unsupported audit schema")
    _validate_long_form_grouping_policy(config)
    _verify_parent_authorities(config, local_root)
    aliases = json.loads(root_aliases_path.read_text(encoding="utf-8"))
    source_root = Path(str(aliases[config["source_root_alias"]]))
    authorities, metadata_rows = _load_parent_map(config, local_root)
    seabass_metadata = _load_seabass_metadata(config, local_root)
    archive_members = _load_archive_members(config, local_root)
    key, key_sha = _private_digest_key(local_root, config)
    reuse_root, reuse_manifest = _verified_reuse_authority(
        config, local_root, key_sha
    )
    partial_rescan_paths = _partial_rescan_paths(
        reuse_root,
        reuse_manifest,
        config["reuse_authority"]["partial_rescan"],
    )
    rescan_sources = {str(value) for value in config["reuse_authority"]["rescan_sources"]}
    reused_sources = {str(value) for value in config["reuse_authority"]["reused_sources"]}
    if rescan_sources & reused_sources or rescan_sources | reused_sources != set(
        _source_configs(config)
    ):
        raise BcoNomadSeabassSampleAuditError("reuse/rescan source partition changed")
    missing_tokens = {
        str(value).casefold() for value in config["qc"]["missing_tokens"]
    }
    output = validate_repo_external_path(
        repo_root=repo_root,
        local_root=local_root,
        candidate=output_dir,
        allowed_relative_root=Path("v2/audits"),
    )
    if output.exists():
        raise BcoNomadSeabassSampleAuditError("refusing to overwrite audit output")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    compression = str(config["runtime"]["parquet_compression"])
    observation_sink = _ParquetSink(staging / "observations.parquet", OBSERVATION_FIELDS, compression)
    exclusion_sink = _ParquetSink(staging / "cell_exclusions.parquet", EXCLUSION_FIELDS, compression)
    row_sink = _ParquetSink(staging / "row_fingerprints.parquet", ROW_FINGERPRINT_FIELDS, compression)
    parent_sink = _ParquetSink(staging / "parent_file_audit.parquet", PARENT_FIELDS, compression)
    sqlite_path = staging / "row_duplicate_work.sqlite"
    connection = sqlite3.connect(sqlite_path)
    connection.execute(
        "CREATE TABLE row_fp (digest TEXT NOT NULL, source_id TEXT NOT NULL, "
        "locator TEXT NOT NULL)"
    )
    observations: list[dict[str, Any]] = []
    parents: list[dict[str, Any]] = []
    try:
        for rows in _filtered_parquet_batches(
            reuse_root / reuse_manifest["artifacts"]["observations"]["path"],
            fields=OBSERVATION_FIELDS,
            source_ids=reused_sources,
            excluded_relative_paths=partial_rescan_paths,
        ):
            for row in rows:
                row["observation_index"] = len(observations)
                observations.append(row)
            observation_sink.write(rows)
        for rows in _filtered_parquet_batches(
            reuse_root / reuse_manifest["artifacts"]["cell_exclusions"]["path"],
            fields=EXCLUSION_FIELDS,
            source_ids=reused_sources,
            excluded_relative_paths=partial_rescan_paths,
        ):
            exclusion_sink.write(rows)
        for rows in _filtered_parquet_batches(
            reuse_root / reuse_manifest["artifacts"]["row_fingerprints"]["path"],
            fields=ROW_FINGERPRINT_FIELDS,
            source_ids=reused_sources,
            excluded_relative_paths=partial_rescan_paths,
        ):
            row_sink.write(rows)
            connection.executemany(
                "INSERT INTO row_fp(digest, source_id, locator) VALUES (?, ?, ?)",
                [
                    (
                        row["row_fingerprint_hmac_sha256"],
                        row["source_id"],
                        "|".join(
                            [
                                row["source_id"],
                                row["source_relative_path"],
                                row["archive_member"],
                                row["source_locator"],
                            ]
                        ),
                    )
                    for row in rows
                ],
            )
        for rows in _filtered_parquet_batches(
            reuse_root / reuse_manifest["artifacts"]["parent_file_audit"]["path"],
            fields=PARENT_FIELDS,
            source_ids=reused_sources,
            excluded_relative_paths=partial_rescan_paths,
        ):
            parents.extend(rows)
            parent_sink.write(rows)
        target_authorities = [
            row
            for row in authorities
            if not row.metadata_only
            and (
                row.source_id in rescan_sources
                or row.relative_path in partial_rescan_paths
            )
        ]
        if len(target_authorities) != sum(
            (
                row.source_id in rescan_sources
                or row.relative_path in partial_rescan_paths
            )
            and not row.metadata_only
            for row in authorities
        ):
            raise BcoNomadSeabassSampleAuditError("target rescan scope changed")

        def worker(authority: ParentAuthority) -> FileAuditResult:
            return _scan_parent(
                authority,
                source_root=source_root,
                key=key,
                missing_tokens=missing_tokens,
                seabass_metadata=seabass_metadata,
                archive_members=archive_members,
            )

        for _, result in bounded_parallel_map(
            worker,
            target_authorities,
            max_workers=int(config["runtime"]["seabass_workers"]),
            max_in_flight=int(config["runtime"]["maximum_in_flight"]),
        ):
            start = len(observations)
            for offset, observation in enumerate(result.observations):
                observation["observation_index"] = start + offset
            observations.extend(result.observations)
            parents.append(result.parent)
            observation_sink.write(result.observations)
            exclusion_sink.write(result.exclusions)
            row_sink.write(result.row_fingerprints)
            parent_sink.write([result.parent])
            connection.executemany(
                "INSERT INTO row_fp(digest, source_id, locator) VALUES (?, ?, ?)",
                [
                    (
                        row["row_fingerprint_hmac_sha256"],
                        row["source_id"],
                        "|".join(
                            [
                                row["source_id"],
                                row["source_relative_path"],
                                row["archive_member"],
                                row["source_locator"],
                            ]
                        ),
                    )
                    for row in result.row_fingerprints
                ],
            )
        connection.commit()
        observation_sink.close()
        exclusion_sink.close()
        row_sink.close()
        parent_sink.close()
        connection.close()
        clusters, near_components, near_edge_count = _duplicate_authority(
            observations=observations, parents=parents, sqlite_path=sqlite_path
        )
        sqlite_path.unlink()
        duplicate_schema = pa.schema(
            [
                pa.field("cluster_id_sha256", pa.string()),
                pa.field("kind", pa.string()),
                pa.field("member_count", pa.int64()),
                pa.field("members", pa.list_(pa.string())),
                pa.field("cross_source", pa.bool_()),
            ]
        )
        near_schema = pa.schema(
            [
                pa.field("component_id_sha256", pa.string()),
                pa.field("member_count", pa.int64()),
                pa.field("members", pa.list_(pa.string())),
                pa.field("source_ids", pa.list_(pa.string())),
                pa.field("cross_source", pa.bool_()),
                pa.field("status", pa.string()),
            ]
        )
        duplicate_count = _write_nested_parquet(
            staging / "duplicate_clusters.parquet",
            clusters,
            duplicate_schema,
            compression=compression,
        )
        near_count = _write_nested_parquet(
            staging / "near_duplicate_components.parquet",
            near_components,
            near_schema,
            compression=compression,
        )
        component_fields = ["component_id_sha256", "source_count", "members", "status", "formal_split_authority", "cross_partition_allowed"]
        component_rows = []
        for component in config["candidate_leakage_components"]:
            members = sorted(component["members"])
            component_rows.append(
                {
                    "component_id_sha256": hashlib.sha256(json.dumps(members).encode()).hexdigest(),
                    "source_count": len(members),
                    "members": json.dumps(members),
                    "status": component["status"],
                    "formal_split_authority": False,
                    "cross_partition_allowed": False,
                }
            )
        component_count = _write_csv(staging / "candidate_leakage_components.csv", component_fields, component_rows)
        summary_fields = [
            "source_id", "parent_files", "parent_bytes", "scanned_parent_files", "metadata_only_files",
            "campaign_count", "cruise_count", "station_count", "cast_count", "profile_count",
            "sample_count", "sample_identity_group_count", "spectrum_count", "observed_target_cells",
            "positive_observed_cells_all_wavelengths", "accepted_spectra", "excluded_spectra", "quarantined_spectra",
            "maximum_depth_m", "deep_spectra_ge_1000m", "wavelength_min_nm", "wavelength_max_nm",
            "approved_for_modeling",
        ]
        summaries = _source_summary(observations, parents)
        summary_count = _write_csv(staging / "source_summary.csv", summary_fields, summaries)
        finding_fields = ["severity", "kind", "source_id", "relative_path", "detail"]
        finding_count = _write_csv(staging / "findings.csv", finding_fields, [])
        exclusion_summary_fields = ["source_id", "classification", "reason", "cell_count"]
        exclusion_counts: Counter[tuple[str, str, str]] = Counter()
        exclusion_parquet = pq.ParquetFile(staging / "cell_exclusions.parquet")
        for batch in exclusion_parquet.iter_batches(
            columns=["source_id", "classification", "reason"],
            batch_size=250_000,
        ):
            projection = batch.to_pydict()
            for item in zip(
                projection["source_id"],
                projection["classification"],
                projection["reason"],
            ):
                exclusion_counts[tuple(str(value) for value in item)] += 1
        exclusion_parquet.close()
        exclusion_summary_count = _write_csv(
            staging / "exclusion_summary.csv",
            exclusion_summary_fields,
            [
                {
                    "source_id": key[0],
                    "classification": key[1],
                    "reason": key[2],
                    "cell_count": count,
                }
                for key, count in sorted(exclusion_counts.items())
            ],
        )
        artifacts = {}
        for name, fields in [
            ("observations.parquet", OBSERVATION_FIELDS),
            ("cell_exclusions.parquet", EXCLUSION_FIELDS),
            ("row_fingerprints.parquet", ROW_FINGERPRINT_FIELDS),
            ("parent_file_audit.parquet", PARENT_FIELDS),
        ]:
            count, observed_fields = _artifact_schema(staging / name)
            if observed_fields != list(fields):
                raise BcoNomadSeabassSampleAuditError("Parquet schema drifted")
            artifacts[name.removesuffix(".parquet")] = _sha_record(staging / name, row_count=count, fields=fields)
        for name, count, fields in [
            ("duplicate_clusters.parquet", duplicate_count, duplicate_schema.names),
            ("near_duplicate_components.parquet", near_count, near_schema.names),
            ("candidate_leakage_components.csv", component_count, component_fields),
            ("source_summary.csv", summary_count, summary_fields),
            ("exclusion_summary.csv", exclusion_summary_count, exclusion_summary_fields),
            ("findings.csv", finding_count, finding_fields),
        ]:
            artifacts[name.rsplit(".", 1)[0]] = _sha_record(staging / name, row_count=count, fields=fields)
        total_parent_bytes = sum(int(row["bytes"]) for row in parents)
        expected_parent_identities = {
            (row.source_id, row.relative_path): (row.sha256, row.size)
            for row in authorities
        }
        observed_parent_identities = {
            (str(row["source_id"]), str(row["relative_path"])): (
                str(row["sha256"]),
                int(row["bytes"]),
            )
            for row in parents
        }
        if observed_parent_identities != expected_parent_identities:
            raise BcoNomadSeabassSampleAuditError(
                "reused/current parent identities do not reconcile"
            )
        if len(parents) != int(config["input_contract"]["expected_parent_files"]) or total_parent_bytes != int(config["input_contract"]["expected_parent_bytes"]):
            raise BcoNomadSeabassSampleAuditError("final parent reconciliation failed")
        if sum(int(row["spectrum_count"]) for row in summaries) != len(observations):
            raise BcoNomadSeabassSampleAuditError("source/observation reconciliation failed")
        manifest = {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "audit_id": config["audit_id"],
            "status": "passed_sample_lineage_qc_duplicate_candidate_authority_only",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "config_sha256": sha256_path(config_path),
            "config_lineage": config.get("_config_lineage", {}),
            "implementation_sha256": sha256_path(Path(__file__)),
            "batch_engine_sha256": sha256_path(Path(__file__).with_name("v2_sample_batch_engine.py")),
            "core_implementation_sha256": sha256_path(Path(__file__).with_name("v2_sample_audit_core.py")),
            "value_digest_key_sha256": key_sha,
            "reuse_authority_manifest_sha256": config["reuse_authority"][
                "manifest_sha256"
            ],
            "reused_source_count": len(reused_sources),
            "partial_rescan_parent_files": len(partial_rescan_paths),
            "reused_target_parent_files": sum(
                row["source_id"] in reused_sources
                and row["scan_status"].startswith("same_handle")
                for row in parents
            ),
            "current_run_target_parent_reads": len(target_authorities),
            "parent_files": len(parents),
            "parent_bytes": total_parent_bytes,
            "target_scanned_parent_files": sum(row["scan_status"].startswith("same_handle") for row in parents),
            "metadata_only_unopened_files": len(metadata_rows),
            "spectrum_count": len(observations),
            "observed_target_cells": sum(int(row["target_grid_cell_count"]) for row in observations),
            "positive_observed_cells_all_wavelengths": sum(
                int(row["positive_cell_count"]) for row in observations
            ),
            "accepted_spectra": sum(row["qc_disposition"] == "accepted" for row in observations),
            "excluded_spectra": sum(row["qc_disposition"] == "excluded" for row in observations),
            "quarantined_spectra": sum(row["qc_disposition"] == "quarantined" for row in observations),
            "exact_duplicate_clusters": duplicate_count,
            "near_duplicate_edges": near_edge_count,
            "near_duplicate_components": near_count,
            "formal_split_authority": False,
            "approved_for_modeling": False,
            "training_allowed": False,
            "e16_evaluator_run": False,
            "e23_calibration_run": False,
            "raw_target_values_persisted": False,
            "artifacts": artifacts,
        }
        manifest_path = staging / "sample_audit_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        artifact_names = [record["path"] for record in artifacts.values()]
        publish_fresh_declared_tree(
            staging=staging,
            output_dir=output,
            manifest_name=manifest_path.name,
            artifact_names=artifact_names,
            repo_root=repo_root,
            local_root=local_root,
        )
        return manifest
    except Exception:
        try:
            connection.close()
        except Exception:
            pass
        for sink in [observation_sink, exclusion_sink, row_sink, parent_sink]:
            try:
                sink.close()
            except Exception:
                pass
        if staging.exists():
            import shutil

            shutil.rmtree(staging, ignore_errors=True)
        raise


__all__ = [
    "BcoNomadSeabassSampleAuditError",
    "run_bco_nomad_seabass_sample_audit",
]
