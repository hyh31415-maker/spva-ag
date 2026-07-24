"""Hash-bound PANGAEA sample lineage and structural target-QC audit.

The audit is deliberately narrower than target harmonization.  It opens only
PANGAEA parents already frozen by the v2 target-structure authority, records
raw row and target-cell locators, and emits value classifications and digests
without serializing raw target values.  It does not approve a source, create a
split, evaluate a model, or inspect an E16 target.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterable, Mapping, Sequence

import yaml


class PangaeaSampleLineageError(RuntimeError):
    """Raised when an authority, gate, source file, or reconciliation is unsafe."""


@dataclass(frozen=True)
class TargetField:
    """One PANGAEA field that explicitly declares a CDOM absorption value."""

    index: int
    name: str
    wavelength_nm: float | None
    role: str


def _sha256(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _target_structure_json_sha(payload: Any) -> str:
    """Match the JSON serialization used by the frozen target-structure audit."""

    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise PangaeaSampleLineageError(f"invalid YAML authority: {path.name}")
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PangaeaSampleLineageError(f"invalid JSON authority: {path.name}")
    return payload


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PangaeaSampleLineageError(
                    f"invalid JSONL authority at {path.name}:{line_number}"
                ) from exc
            if not isinstance(payload, dict):
                raise PangaeaSampleLineageError(
                    f"non-object JSONL authority at {path.name}:{line_number}"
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
            stream.write(
                json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _artifact_path(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    key: str,
    basename: str,
    expected_sha256: str,
) -> Path:
    metadata = manifest.get("artifacts", {}).get(key, {})
    if metadata.get("path") != basename or metadata.get("sha256") != expected_sha256:
        raise PangaeaSampleLineageError(f"{key} manifest authority changed")
    path = root / basename
    if _sha256(path) != expected_sha256:
        raise PangaeaSampleLineageError(f"{key} bytes changed")
    return path


def _validate_gate(config: Mapping[str, Any]) -> None:
    gate = config.get("target_access_gate")
    required_gate = {
        "target_values_may_be_read": True,
        "raw_target_values_may_be_persisted": False,
        "scope_is_existing_pangaea_candidate_targets_only": True,
        "e16_target_access_or_evaluation": False,
        "bco_dmo_927300_in_scope": False,
        "historical_v1_split_assignments_may_be_opened": False,
        "v2_formal_split_authority_may_be_created": False,
        "v2_formal_test_authority_exists": False,
        "approved_for_modeling_after_pass": False,
        "files_may_be_moved_or_deleted": False,
    }
    if not isinstance(gate, Mapping):
        raise PangaeaSampleLineageError("target access gate is missing")
    for key, expected in required_gate.items():
        if gate.get(key) is not expected:
            raise PangaeaSampleLineageError(f"unsafe target access gate: {key}")
    if gate.get("purpose") != "sample_lineage_units_structural_qc_and_exact_duplicates":
        raise PangaeaSampleLineageError("target access purpose changed")
    if config.get("provider") != "PANGAEA" or config.get("source_id_prefix") != "pangaea_":
        raise PangaeaSampleLineageError("audit scope is not exactly PANGAEA")
    if config.get("source_root_alias") != "source_raw":
        raise PangaeaSampleLineageError("source root alias changed")
    manifest_contract = config.get("manifest_contract")
    if not isinstance(manifest_contract, Mapping):
        raise PangaeaSampleLineageError("derived-artifact manifest contract is missing")
    required_manifest_contract = {
        "artifact_version": 1,
        "scope": "hash_bound_pangaea_candidate_target_sample_audit",
        "grain": "raw_record_spectrum_target_cell_and_source_aggregate",
        "storage_class": "ignored_local_authority",
        "retention_rule": "retain_non_destructively_until_explicit_reviewed_supersession",
        "reviewer_verdict_at_generation": "pending_independent_readonly_review",
        "supersession_status": "active_not_superseded",
    }
    for key, expected in required_manifest_contract.items():
        if manifest_contract.get(key) != expected:
            raise PangaeaSampleLineageError(f"unsafe manifest contract: {key}")
    replay_command = manifest_contract.get("replay_command")
    if (
        not isinstance(replay_command, list)
        or not replay_command
        or not all(isinstance(part, str) and part for part in replay_command)
        or "scripts/audit_v2_pangaea_sample_lineage.py" not in replay_command
        or replay_command[-2:]
        != ["--output-dir", "${FRESH_PANGAEA_SAMPLE_AUDIT_OUTPUT_DIR}"]
    ):
        raise PangaeaSampleLineageError("portable exact replay command is missing")
    parsing = config.get("parsing")
    if not isinstance(parsing, Mapping):
        raise PangaeaSampleLineageError("parsing contract is missing")
    for key, minimum, maximum in (
        ("hash_chunk_bytes", 64 * 1024, 64 * 1024 * 1024),
        ("maximum_header_lines", 1, 100_000),
        ("maximum_header_bytes", 1024, 16 * 1024 * 1024),
        ("maximum_record_bytes", 1024, 16 * 1024 * 1024),
        ("maximum_fields", 1, 10_000),
        ("minimum_duplicate_spectrum_cells", 1, 226),
        ("minimum_candidate_grid_cells", 1, 226),
    ):
        value = parsing.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise PangaeaSampleLineageError(f"invalid bounded parsing setting: {key}")
    target = config.get("target_grid")
    if target != {"minimum_nm": 275, "maximum_nm": 500, "step_nm": 1}:
        raise PangaeaSampleLineageError("target grid changed")
    unresolved = config.get("required_quarantine_reasons")
    required_reasons = {
        "local_snapshot_equivalence_unresolved",
        "local_retrieval_timestamp_unavailable",
        "bibliography_entry_pending",
        "napierian_decadic_semantics_unresolved",
        "measurement_protocol_unresolved",
        "filtration_protocol_unresolved",
        "blank_correction_unresolved",
        "baseline_correction_unresolved",
    }
    if not isinstance(unresolved, list) or set(map(str, unresolved)) != required_reasons:
        raise PangaeaSampleLineageError("required quarantine reason set changed")


def _load_authorities(
    *,
    config: Mapping[str, Any],
    target_structure_dir: Path,
    pangaea_metadata_dir: Path,
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, str]],
    dict[str, dict[str, str]],
    dict[str, str],
    dict[str, Any],
    dict[str, Any],
]:
    authority = config["authority"]
    structure_manifest_path = target_structure_dir / "target_structure_audit_manifest.json"
    if _sha256(structure_manifest_path) != authority["target_structure_manifest_sha256"]:
        raise PangaeaSampleLineageError("target structure manifest hash mismatch")
    structure_manifest = _load_json(structure_manifest_path)
    if structure_manifest.get("status") != "passed_structure_only":
        raise PangaeaSampleLineageError("target structure authority has unsafe status")
    if structure_manifest.get("implementation_sha256") != authority[
        "target_structure_implementation_sha256"
    ]:
        raise PangaeaSampleLineageError("target structure implementation changed")
    parent_path = _artifact_path(
        target_structure_dir,
        structure_manifest,
        key="parent_structure",
        basename="target_parent_structure.jsonl",
        expected_sha256=authority["target_parent_structure_sha256"],
    )
    structure_summary_path = _artifact_path(
        target_structure_dir,
        structure_manifest,
        key="source_summary",
        basename="target_source_structure_summary.csv",
        expected_sha256=authority["target_source_summary_sha256"],
    )

    metadata_manifest_path = pangaea_metadata_dir / "pangaea_metadata_audit_manifest.json"
    if _sha256(metadata_manifest_path) != authority["pangaea_metadata_manifest_sha256"]:
        raise PangaeaSampleLineageError("PANGAEA metadata manifest hash mismatch")
    metadata_manifest = _load_json(metadata_manifest_path)
    if metadata_manifest.get("status") != "verified_official_metadata_only":
        raise PangaeaSampleLineageError("PANGAEA metadata authority has unsafe status")
    if metadata_manifest.get("declarations", {}).get("approved_for_modeling") is not False:
        raise PangaeaSampleLineageError("PANGAEA metadata was prematurely approved")
    metadata_summary_path = _artifact_path(
        pangaea_metadata_dir,
        metadata_manifest,
        key="source_summary",
        basename="pangaea_official_metadata_summary.csv",
        expected_sha256=authority["pangaea_metadata_source_summary_sha256"],
    )
    component_path = _artifact_path(
        pangaea_metadata_dir,
        metadata_manifest,
        key="components",
        basename="pangaea_candidate_split_components.csv",
        expected_sha256=authority["pangaea_candidate_components_sha256"],
    )

    prefix = str(config["source_id_prefix"])
    parent_rows = [
        row for row in _read_jsonl(parent_path) if str(row.get("source_id", "")).startswith(prefix)
    ]
    structure_rows = {
        row["source_id"]: row
        for row in _read_csv(structure_summary_path)
        if row["source_id"].startswith(prefix)
    }
    metadata_rows = {row["source_id"]: row for row in _read_csv(metadata_summary_path)}
    expected_sources = int(config["expected"]["sources"])
    expected_files = int(config["expected"]["parent_files"])
    expected_bytes = int(config["expected"]["parent_bytes"])
    if (
        len(parent_rows) != expected_files
        or len(structure_rows) != expected_sources
        or len(metadata_rows) != expected_sources
    ):
        raise PangaeaSampleLineageError("PANGAEA source or parent count changed")
    source_sets = [set(structure_rows), set(metadata_rows), {row["source_id"] for row in parent_rows}]
    if not source_sets[0] or any(source_set != source_sets[0] for source_set in source_sets[1:]):
        raise PangaeaSampleLineageError("PANGAEA authority source sets do not reconcile")
    if sum(int(row["bytes"]) for row in parent_rows) != expected_bytes:
        raise PangaeaSampleLineageError("PANGAEA parent bytes changed")
    if any(
        row.get("file_format") != "pangaea_tsv"
        or row.get("matches_source_registry_authority") is not True
        or row.get("approved_for_modeling") is not False
        or row.get("blind_or_confirmatory_validation_authority") is not False
        or not str(row.get("relative_path", "")).startswith("external_spectra/pangaea/")
        for row in parent_rows
    ):
        raise PangaeaSampleLineageError("unsafe PANGAEA parent authority row")
    if any(
        row.get("provider") != "PANGAEA"
        or row.get("approved_for_modeling", "").casefold() != "false"
        or row.get("blind_or_confirmatory_validation_authority", "").casefold() != "false"
        for row in structure_rows.values()
    ):
        raise PangaeaSampleLineageError("unsafe target source summary row")
    if any(
        row.get("record_state") != "findable"
        or row.get("landing_publication_state") != "published"
        or row.get("provider_version", row.get("source_version"))
        != "provider_version_not_declared"
        or row.get("approved_for_modeling", "").casefold() != "false"
        or row.get("formal_split_authority", "").casefold() != "false"
        for row in metadata_rows.values()
    ):
        raise PangaeaSampleLineageError("unsafe official PANGAEA metadata row")

    components: dict[str, str] = {}
    for row in _read_csv(component_path):
        if (
            row.get("status") != "candidate_split_component_not_frozen"
            or row.get("formal_split_authority", "").casefold() != "false"
        ):
            raise PangaeaSampleLineageError("candidate component was promoted")
        members = json.loads(row["members"])
        if not isinstance(members, list) or not members:
            raise PangaeaSampleLineageError("invalid candidate component membership")
        for member in members:
            source_id = str(member)
            if source_id in components:
                raise PangaeaSampleLineageError("source appears in multiple components")
            components[source_id] = row["component_id_sha256"]
    if set(components) != source_sets[0]:
        raise PangaeaSampleLineageError("candidate components do not cover PANGAEA sources")
    return (
        sorted(parent_rows, key=lambda row: (row["source_id"], row["relative_path"])),
        structure_rows,
        metadata_rows,
        components,
        structure_manifest,
        metadata_manifest,
    )


def _is_reparse_or_symlink(path: Path, path_stat: os.stat_result) -> bool:
    file_attributes = int(getattr(path_stat, "st_file_attributes", 0))
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return path.is_symlink() or bool(file_attributes & reparse_flag)


def _resolve_registered_file(source_root: Path, relative_path: str) -> tuple[Path, os.stat_result]:
    pure = PurePosixPath(relative_path)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise PangaeaSampleLineageError(f"unsafe relative path: {relative_path}")
    root_stat = os.lstat(source_root)
    if _is_reparse_or_symlink(source_root, root_stat):
        raise PangaeaSampleLineageError("source root is a link or reparse point")
    current = source_root
    final_stat = root_stat
    for index, part in enumerate(pure.parts):
        current = current / part
        final_stat = os.lstat(current)
        if _is_reparse_or_symlink(current, final_stat):
            raise PangaeaSampleLineageError(
                f"registered PANGAEA component is a link or reparse point: {relative_path}"
            )
        is_final = index == len(pure.parts) - 1
        if not is_final and not stat.S_ISDIR(final_stat.st_mode):
            raise PangaeaSampleLineageError(f"registered parent is not a directory: {relative_path}")
    if not stat.S_ISREG(final_stat.st_mode):
        raise PangaeaSampleLineageError(f"registered path is not a regular file: {relative_path}")
    resolved = current.resolve(strict=True)
    try:
        resolved.relative_to(source_root.resolve(strict=True))
    except ValueError as exc:
        raise PangaeaSampleLineageError(
            f"registered path escaped source root: {relative_path}"
        ) from exc
    return current, final_stat


def _decode_line(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise AssertionError("latin-1 decoding cannot fail")


def _parse_tsv_line(raw: bytes) -> list[str]:
    text = _decode_line(raw.rstrip(b"\r\n"))
    try:
        return next(csv.reader([text], delimiter="\t", strict=True))
    except csv.Error as exc:
        raise PangaeaSampleLineageError("malformed PANGAEA TSV record") from exc


_WAVELENGTH_PATTERNS = (
    re.compile(r"(?i)^(?:a|ac)CDOM_(?P<value>\d{3}(?:\.\d+)?)\s+\[1/m\]"),
    re.compile(r"(?i)^(?:a|ac)CDOM\s+\[1/m\].*?(?:a|ac)CDOM\((?P<value>\d{3}(?:\.\d+)?)\)"),
    re.compile(r"(?i)^(?:a|ac)CDOM\s+\[1/m\]\s*\((?P<value>\d{3}(?:\.\d+)?)\s*nm\)"),
)


def _target_fields(fields: Sequence[str]) -> tuple[list[TargetField], int | None]:
    targets: list[TargetField] = []
    wavelength_field_index: int | None = None
    for index, field in enumerate(fields):
        if re.match(r"(?i)^Lambda\s*\[nm\]$", field.strip()):
            wavelength_field_index = index
        if not re.match(r"(?i)^(?:a|ac)CDOM(?:_|\s)", field.strip()):
            continue
        if "[1/m]" not in field:
            continue
        wavelength: float | None = None
        for pattern in _WAVELENGTH_PATTERNS:
            match = pattern.search(field)
            if match:
                wavelength = float(match.group("value"))
                break
        role = "forbidden_satellite_derived" if "satellite" in field.casefold() else "candidate_observed"
        targets.append(TargetField(index=index, name=field, wavelength_nm=wavelength, role=role))
    if any(target.wavelength_nm is None for target in targets):
        if len(targets) != 1 or wavelength_field_index is None:
            raise PangaeaSampleLineageError(
                "wavelength-free CDOM target field lacks one exact Lambda [nm] field"
            )
    return targets, wavelength_field_index


def _first_field(
    values: Mapping[str, str],
    *,
    exact: Sequence[str] = (),
    prefixes: Sequence[str] = (),
) -> str:
    for requested in exact:
        for name, raw in values.items():
            if name.strip().casefold() == requested.casefold() and raw.strip():
                return raw.strip()
    for prefix in prefixes:
        for name, raw in values.items():
            if name.strip().casefold().startswith(prefix.casefold()) and raw.strip():
                return raw.strip()
    return ""


def _identity(values: Mapping[str, str]) -> dict[str, str]:
    return {
        "campaign_raw": _first_field(
            values,
            exact=("Campaign", "Campaign ID", "Campaign identifier"),
            prefixes=("Campaign (", "Campaign ID (", "Campaign identifier ("),
        ),
        "cruise_raw": _first_field(
            values,
            exact=("Cruise", "Cruise ID", "Cruise identifier"),
            prefixes=("Cruise (", "Cruise ID (", "Cruise identifier ("),
        ),
        "expedition_raw": _first_field(
            values,
            exact=("Expedition", "Expedition ID", "Expedition identifier"),
            prefixes=("Expedition (", "Expedition ID (", "Expedition identifier ("),
        ),
        "experiment_raw": _first_field(
            values,
            exact=("Experiment", "Experiment ID", "Experiment identifier"),
            prefixes=("Experiment (", "Experiment ID (", "Experiment identifier ("),
        ),
        "event_raw": _first_field(values, exact=("Event",)),
        "event_secondary_raw": _first_field(values, exact=("Event 2",)),
        "station_raw": _first_field(values, exact=("Station",)),
        "cast_raw": _first_field(
            values,
            exact=("Cast", "Cast ID", "Cast identifier", "Cast number", "Cast no"),
            prefixes=("Cast (", "Cast ID (", "Cast identifier (", "Cast number ("),
        ),
        "profile_raw": _first_field(
            values,
            exact=(
                "Profile",
                "Profile ID",
                "Profile identifier",
                "Profile number",
                "Profile no",
            ),
            prefixes=(
                "Profile (",
                "Profile ID (",
                "Profile identifier (",
                "Profile number (",
            ),
        ),
        "sample_raw": _first_field(
            values,
            exact=("Sample ID", "Sample label", "ID"),
            prefixes=("Sample label (", "Ord No"),
        ),
        "datetime_raw": _first_field(values, exact=("Date/Time",), prefixes=("Date/Time (",)),
        "latitude_raw": _first_field(values, exact=("Latitude",)),
        "longitude_raw": _first_field(values, exact=("Longitude",)),
        "depth_raw": _first_field(values, exact=("Depth water [m]",)),
    }


def _parse_float(raw: str) -> tuple[float | None, str]:
    stripped = raw.strip()
    if not stripped:
        return None, "missing_empty"
    try:
        value = float(stripped)
    except ValueError:
        return None, "parse_failure"
    if not math.isfinite(value):
        return None, "non_finite"
    return value, "finite"


def _datetime_precision(raw: str) -> tuple[str, str]:
    stripped = raw.strip()
    if not stripped:
        return "", "missing"
    normalized = stripped.replace("Z", "+00:00")
    try:
        datetime.fromisoformat(normalized)
    except ValueError:
        return "", "unparsed"
    if "T" not in stripped and " " not in stripped:
        return stripped, "date"
    time_part = stripped.split("T", 1)[-1] if "T" in stripped else stripped.split(" ", 1)[-1]
    precision = "second" if time_part.count(":") >= 2 else "minute"
    return stripped, precision


def _normalized_observation_identity_key(
    identity: Mapping[str, str], *, include_source: str = ""
) -> str:
    payload = [
        include_source,
        identity["campaign_raw"].casefold(),
        identity["cruise_raw"].casefold(),
        identity["expedition_raw"].casefold(),
        identity["experiment_raw"].casefold(),
        identity["event_raw"].casefold(),
        identity["event_secondary_raw"].casefold(),
        identity["station_raw"].casefold(),
        identity["cast_raw"].casefold(),
        identity["profile_raw"].casefold(),
        identity["sample_raw"].casefold(),
        identity["datetime_raw"],
        identity["latitude_raw"],
        identity["longitude_raw"],
        identity["depth_raw"],
    ]
    if not any(payload[1:]):
        return ""
    return _json_sha(payload)


def _identity_availability(supplied: int, total: int) -> str:
    if supplied == 0:
        return "unavailable_no_explicit_field"
    if supplied == total:
        return "available_all_spectra"
    return "partially_available"


def _git_head(repository_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    head = result.stdout.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise PangaeaSampleLineageError("git HEAD is unavailable or malformed")
    return head


def _validate_output_location(
    output_dir: Path,
    *,
    source_root: Path,
    target_structure_dir: Path,
    pangaea_metadata_dir: Path,
) -> Path:
    if not output_dir.is_absolute():
        raise PangaeaSampleLineageError("output directory must be absolute")
    resolved_output = output_dir.resolve(strict=False)
    if resolved_output.exists():
        raise PangaeaSampleLineageError("output directory already exists; overwrite refused")
    for label, root in (
        ("source root", source_root),
        ("target-structure authority", target_structure_dir),
        ("PANGAEA metadata authority", pangaea_metadata_dir),
    ):
        resolved_root = root.resolve(strict=True)
        if resolved_output == resolved_root or resolved_root in resolved_output.parents:
            raise PangaeaSampleLineageError(f"output directory overlaps {label}")
        if resolved_output in resolved_root.parents:
            raise PangaeaSampleLineageError(f"output directory contains {label}")
    return resolved_output


def _cell_value(
    raw: str,
    *,
    possible_sentinels: set[str],
) -> tuple[float | None, str, list[str]]:
    stripped = raw.strip()
    if not stripped:
        return None, "missing", ["missing_empty"]
    if stripped in possible_sentinels:
        return None, "unresolved_possible_sentinel", ["unresolved_possible_sentinel"]
    try:
        value = float(stripped)
    except ValueError:
        return None, "parse_failure", ["target_value_parse_failure"]
    if not math.isfinite(value):
        return None, "non_finite", ["non_finite_target_value"]
    if value < 0:
        return value, "negative", ["negative_target_value_semantics_unresolved"]
    if value == 0:
        return value, "zero", ["zero_target_value_not_log_eligible"]
    return value, "positive", []


def _grid_state(wavelength: float, *, minimum: int, maximum: int, step: int) -> tuple[bool, bool]:
    in_scope = minimum <= wavelength <= maximum
    quotient = (wavelength - minimum) / step
    grid_aligned = in_scope and math.isclose(quotient, round(quotient), abs_tol=1.0e-9)
    return in_scope, grid_aligned


def _metadata_qc(identity: Mapping[str, str]) -> tuple[dict[str, Any], list[str]]:
    reasons: list[str] = []
    parsed_datetime, precision = _datetime_precision(identity["datetime_raw"])
    if precision == "missing":
        reasons.append("missing_datetime")
    elif precision == "unparsed":
        reasons.append("unparsed_datetime")
    latitude, latitude_state = _parse_float(identity["latitude_raw"])
    longitude, longitude_state = _parse_float(identity["longitude_raw"])
    depth, depth_state = _parse_float(identity["depth_raw"])
    if latitude_state != "finite":
        reasons.append("missing_or_invalid_latitude")
    elif latitude is not None and not -90 <= latitude <= 90:
        reasons.append("latitude_out_of_range")
    if longitude_state != "finite":
        reasons.append("missing_or_invalid_longitude")
    elif longitude is not None and not -180 <= longitude <= 180:
        reasons.append("longitude_out_of_range")
    if depth_state != "finite":
        reasons.append("missing_or_invalid_depth")
    elif depth is not None and depth < 0:
        reasons.append("negative_depth_semantics_unresolved")
    return (
        {
            "datetime": parsed_datetime,
            "datetime_precision": precision,
            "latitude": latitude,
            "longitude": longitude,
            "depth_m": depth,
        },
        reasons,
    )


def _hash_verified_stream(
    path: Path,
    link_stat: os.stat_result,
    *,
    expected_bytes: int,
    expected_sha256: str,
    chunk_bytes: int,
) -> BinaryIO:
    stream = path.open("rb")
    descriptor_before = os.fstat(stream.fileno())
    identity_before = (
        link_stat.st_dev,
        link_stat.st_ino,
        link_stat.st_size,
        link_stat.st_mtime_ns,
    )
    digest = hashlib.sha256()
    counted = 0
    for chunk in iter(lambda: stream.read(chunk_bytes), b""):
        digest.update(chunk)
        counted += len(chunk)
    descriptor_after = os.fstat(stream.fileno())
    identity_after = (
        descriptor_after.st_dev,
        descriptor_after.st_ino,
        descriptor_after.st_size,
        descriptor_after.st_mtime_ns,
    )
    path_after = os.lstat(path)
    path_identity_after = (
        path_after.st_dev,
        path_after.st_ino,
        path_after.st_size,
        path_after.st_mtime_ns,
    )
    if (
        counted != expected_bytes
        or descriptor_before.st_size != expected_bytes
        or digest.hexdigest() != expected_sha256
        or identity_before != identity_after
        or identity_before != path_identity_after
    ):
        stream.close()
        raise PangaeaSampleLineageError(f"parent authority mismatch before parse: {path.name}")
    stream.seek(0)
    return stream


def _parse_parent(
    row: Mapping[str, Any],
    *,
    source_root: Path,
    structure: Mapping[str, str],
    official: Mapping[str, str],
    component_id: str,
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    source_id = str(row["source_id"])
    relative_path = str(row["relative_path"])
    path, link_stat = _resolve_registered_file(source_root, relative_path)
    parsing = config["parsing"]
    stream = _hash_verified_stream(
        path,
        link_stat,
        expected_bytes=int(row["bytes"]),
        expected_sha256=str(row["sha256"]),
        chunk_bytes=int(parsing["hash_chunk_bytes"]),
    )
    header_lines: list[bytes] = []
    header_bytes = 0
    physical_line = 0
    ended = False
    try:
        while physical_line < int(parsing["maximum_header_lines"]):
            remaining = int(parsing["maximum_header_bytes"]) - header_bytes
            if remaining <= 0:
                break
            line = stream.readline(remaining + 1)
            if not line:
                break
            physical_line += 1
            header_bytes += len(line)
            header_lines.append(line)
            if b"*/" in line:
                ended = True
                break
        if not ended or header_bytes > int(parsing["maximum_header_bytes"]):
            raise PangaeaSampleLineageError(f"PANGAEA metadata boundary not found: {source_id}")
        header_line = stream.readline(int(parsing["maximum_record_bytes"]) + 1)
        physical_line += 1
        if not header_line or len(header_line) > int(parsing["maximum_record_bytes"]):
            raise PangaeaSampleLineageError(f"PANGAEA table header missing or oversized: {source_id}")
        fields = [field.strip() for field in _parse_tsv_line(header_line)]
        if len(fields) > int(parsing["maximum_fields"]) or any(not field for field in fields):
            raise PangaeaSampleLineageError(f"invalid PANGAEA field list: {source_id}")
        if len({field.casefold() for field in fields}) != len(fields):
            raise PangaeaSampleLineageError(f"duplicate PANGAEA fields: {source_id}")
        if _target_structure_json_sha(fields) != row["fields_sha256"]:
            raise PangaeaSampleLineageError(f"PANGAEA field authority changed: {source_id}")
        targets, wavelength_field_index = _target_fields(fields)
        raw_records: list[dict[str, Any]] = []
        raw_cell_rows: list[dict[str, Any]] = []
        wide_spectra: list[dict[str, Any]] = []
        long_groups: dict[str, dict[str, Any]] = {}
        possible_sentinels = set(map(str, parsing["possible_undeclared_sentinel_tokens"]))
        grid = config["target_grid"]
        while True:
            raw_line = stream.readline(int(parsing["maximum_record_bytes"]) + 1)
            if not raw_line:
                break
            physical_line += 1
            raw_line_sha256 = hashlib.sha256(raw_line).hexdigest()
            record: dict[str, Any] = {
                "source_id": source_id,
                "local_source_version": structure["source_version"],
                "provider_source_version": official["source_version"],
                "persistent_identifier": official["persistent_identifier"],
                "raw_relative_path": relative_path,
                "raw_file_sha256": row["sha256"],
                "archive_member": "",
                "raw_line_number": physical_line,
                "raw_line_sha256": raw_line_sha256,
                "candidate_split_component_id": component_id,
                "formal_split_authority": False,
            }
            if len(raw_line) > int(parsing["maximum_record_bytes"]):
                record.update({"parser_status": "record_byte_limit_exceeded", "identity": {}})
                raw_records.append(record)
                continue
            try:
                values = _parse_tsv_line(raw_line)
            except PangaeaSampleLineageError:
                record.update({"parser_status": "malformed_tsv", "identity": {}})
                raw_records.append(record)
                continue
            if len(values) != len(fields):
                record.update(
                    {
                        "parser_status": "field_count_mismatch",
                        "observed_field_count": len(values),
                        "expected_field_count": len(fields),
                        "identity": {},
                    }
                )
                raw_records.append(record)
                continue
            value_map = dict(zip(fields, values, strict=True))
            identity = _identity(value_map)
            metadata, metadata_reasons = _metadata_qc(identity)
            if not targets:
                metadata_reasons.append("no_recognized_cdom_target_field")
            record.update(
                {
                    "parser_status": "parsed",
                    "identity": identity,
                    "metadata_qc": metadata,
                    "metadata_reason_codes": sorted(metadata_reasons),
                    "provider_identity_key_sha256": _normalized_observation_identity_key(
                        identity, include_source=source_id
                    ),
                    "cross_source_observation_key_sha256": (
                        _normalized_observation_identity_key(identity)
                    ),
                }
            )
            raw_records.append(record)
            record_cells: list[dict[str, Any]] = []
            for target in targets:
                wavelength = target.wavelength_nm
                wavelength_status = "declared_in_target_field"
                if wavelength is None:
                    assert wavelength_field_index is not None
                    raw_wavelength = values[wavelength_field_index]
                    wavelength, state = _parse_float(raw_wavelength)
                    wavelength_status = (
                        "parsed_from_Lambda_nm" if state == "finite" else "wavelength_parse_failure"
                    )
                raw_value = values[target.index]
                parsed_value, value_status, reasons = _cell_value(
                    raw_value,
                    possible_sentinels=possible_sentinels,
                )
                if wavelength is None:
                    in_scope, grid_aligned = False, False
                    reasons.append("wavelength_parse_failure")
                else:
                    in_scope, grid_aligned = _grid_state(
                        wavelength,
                        minimum=int(grid["minimum_nm"]),
                        maximum=int(grid["maximum_nm"]),
                        step=int(grid["step_nm"]),
                    )
                    if not in_scope:
                        reasons.append("outside_target_wavelength_window")
                    elif not grid_aligned:
                        reasons.append("off_grid_wavelength_requires_harmonization_rule")
                if target.role != "candidate_observed":
                    reasons.append("satellite_derived_target_field_forbidden")
                structurally_candidate = (
                    target.role == "candidate_observed"
                    and parsed_value is not None
                    and value_status in {"negative", "zero", "positive"}
                    and in_scope
                    and grid_aligned
                )
                cell = {
                    "source_id": source_id,
                    "local_source_version": structure["source_version"],
                    "provider_source_version": official["source_version"],
                    "raw_relative_path": relative_path,
                    "raw_file_sha256": row["sha256"],
                    "archive_member": "",
                    "raw_line_number": physical_line,
                    "raw_field_index": target.index,
                    "raw_field_name": target.name,
                    "raw_token_sha256": hashlib.sha256(raw_value.encode("utf-8")).hexdigest(),
                    "wavelength_nm": wavelength,
                    "wavelength_status": wavelength_status,
                    "declared_unit": "1/m",
                    "canonical_unit": "m^-1",
                    "unit_conversion_factor": 1.0,
                    "napierian_decadic_semantics": "unresolved_not_provider_declared",
                    "target_role": target.role,
                    "value_status": value_status,
                    "in_target_window": in_scope,
                    "on_one_nm_grid": grid_aligned,
                    "structurally_candidate_before_source_quarantine": structurally_candidate,
                    "accepted_qc": False,
                    "reason_codes": sorted(set(reasons)),
                    "candidate_split_component_id": component_id,
                    "formal_split_authority": False,
                    "_parsed_value": parsed_value,
                }
                raw_cell_rows.append(cell)
                record_cells.append(cell)
            if targets and all(target.wavelength_nm is not None for target in targets):
                wide_spectra.append(
                    {
                        "identity": identity,
                        "metadata": metadata,
                        "metadata_reasons": metadata_reasons,
                        "line_numbers": [physical_line],
                        "raw_line_hashes": [raw_line_sha256],
                        "cells": record_cells,
                    }
                )
            elif targets:
                key = _normalized_observation_identity_key(
                    identity, include_source=source_id
                )
                if not key:
                    key = _json_sha([source_id, relative_path, physical_line])
                group = long_groups.setdefault(
                    key,
                    {
                        "identity": identity,
                        "metadata": metadata,
                        "metadata_reasons": metadata_reasons,
                        "line_numbers": [],
                        "raw_line_hashes": [],
                        "cells": [],
                    },
                )
                group["line_numbers"].append(physical_line)
                group["raw_line_hashes"].append(raw_line_sha256)
                group["cells"].extend(record_cells)
        spectra_raw = wide_spectra + list(long_groups.values())
        spectrum_rows: list[dict[str, Any]] = []
        required_quarantine = list(map(str, config["required_quarantine_reasons"]))
        for raw_spectrum in spectra_raw:
            cells = raw_spectrum["cells"]
            candidate_cells = [cell for cell in cells if cell["target_role"] == "candidate_observed"]
            finite_cells = [
                cell
                for cell in candidate_cells
                if cell["value_status"] in {"negative", "zero", "positive"}
                and cell["in_target_window"]
                and cell["on_one_nm_grid"]
            ]
            positive_cells = [cell for cell in finite_cells if cell["value_status"] == "positive"]
            declared_grid = {
                int(round(float(cell["wavelength_nm"])))
                for cell in candidate_cells
                if cell["wavelength_nm"] is not None
                and cell["in_target_window"]
                and cell["on_one_nm_grid"]
            }
            observed_grid = {
                int(round(float(cell["wavelength_nm"]))) for cell in finite_cells
            }
            reasons = set(required_quarantine) | set(raw_spectrum["metadata_reasons"])
            if len(positive_cells) < int(parsing["minimum_candidate_grid_cells"]):
                reasons.add("insufficient_positive_target_grid_cells")
            if len(declared_grid) < 226:
                reasons.add("declared_wavelength_support_gap")
            if len(observed_grid) < len(declared_grid):
                reasons.add("observed_wavelength_missingness")
            exact_spectrum_tuples = sorted(
                (
                    cell["wavelength_nm"],
                    cell["value_status"],
                    (
                        float(cell["_parsed_value"]).hex()
                        if cell["_parsed_value"] is not None
                        else cell["raw_token_sha256"]
                    ),
                    bool(cell["in_target_window"]),
                    bool(cell["on_one_nm_grid"]),
                )
                for cell in candidate_cells
            )
            spectrum_digest = (
                _json_sha(exact_spectrum_tuples)
                if len(finite_cells) >= int(parsing["minimum_duplicate_spectrum_cells"])
                else ""
            )
            line_numbers = sorted(raw_spectrum["line_numbers"])
            spectrum_id = _json_sha([source_id, relative_path, line_numbers])
            identity = raw_spectrum["identity"]
            spectrum_rows.append(
                {
                    "spectrum_id_sha256": spectrum_id,
                    "source_id": source_id,
                    "local_source_version": structure["source_version"],
                    "provider_source_version": official["source_version"],
                    "persistent_identifier": official["persistent_identifier"],
                    "raw_relative_path": relative_path,
                    "raw_file_sha256": row["sha256"],
                    "archive_member": "",
                    "raw_line_numbers": line_numbers,
                    "raw_line_set_sha256": _json_sha(raw_spectrum["raw_line_hashes"]),
                    **identity,
                    **raw_spectrum["metadata"],
                    "provider_identity_key_sha256": _normalized_observation_identity_key(
                        identity, include_source=source_id
                    ),
                    "cross_source_observation_key_sha256": (
                        _normalized_observation_identity_key(identity)
                    ),
                    "candidate_split_component_id": component_id,
                    "formal_split_authority": False,
                    "declared_wavelength_min_nm": (
                        min(float(cell["wavelength_nm"]) for cell in candidate_cells if cell["wavelength_nm"] is not None)
                        if any(cell["wavelength_nm"] is not None for cell in candidate_cells)
                        else None
                    ),
                    "declared_wavelength_max_nm": (
                        max(float(cell["wavelength_nm"]) for cell in candidate_cells if cell["wavelength_nm"] is not None)
                        if any(cell["wavelength_nm"] is not None for cell in candidate_cells)
                        else None
                    ),
                    "declared_target_cells": len(candidate_cells),
                    "declared_grid_support_cells": len(declared_grid),
                    "declared_grid_gap_cells": 226 - len(declared_grid),
                    "observed_finite_grid_cells": len(finite_cells),
                    "observed_positive_grid_cells": len(positive_cells),
                    "observed_grid_gap_cells": 226 - len(observed_grid),
                    "measurement_method": "unresolved_provider_header_not_normalized",
                    "filtration_method": "unresolved_provider_header_not_normalized",
                    "blank_correction": "unresolved_provider_header_not_normalized",
                    "baseline_correction": "unresolved_provider_header_not_normalized",
                    "declared_unit": "1/m",
                    "canonical_unit": "m^-1",
                    "napierian_decadic_semantics": "unresolved_not_provider_declared",
                    "exact_spectrum_sha256": spectrum_digest,
                    "exact_spectrum_duplicate_cluster_id": "",
                    "near_duplicate_status": "not_evaluated_in_this_substep",
                    "covariate_join_status": "not_evaluated_in_this_substep",
                    "qc_disposition": "quarantined_pending_source_and_semantic_resolution",
                    "accepted_qc": False,
                    "reason_codes": sorted(reasons),
                    "approved_for_modeling": False,
                }
            )
        for cell in raw_cell_rows:
            cell.pop("_parsed_value", None)
        return raw_records, spectrum_rows, raw_cell_rows, {
            "source_id": source_id,
            "parent_metadata_header_sha256": hashlib.sha256(b"".join(header_lines)).hexdigest(),
            "field_count": len(fields),
            "recognized_target_fields": len(targets),
            "long_format": bool(targets and any(target.wavelength_nm is None for target in targets)),
        }
    finally:
        stream.close()


def _assign_duplicate_clusters(
    raw_rows: list[dict[str, Any]],
    spectrum_rows: list[dict[str, Any]],
    parent_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []

    def register(
        kind: str,
        groups: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        source_field: str = "source_id",
    ) -> dict[str, str]:
        assignments: dict[str, str] = {}
        for digest, members in sorted(groups.items()):
            if not digest or len(members) < 2:
                continue
            cluster_id = _json_sha([kind, digest])
            sources = sorted({str(member[source_field]) for member in members})
            locator_payload = []
            for member in members:
                locator_payload.append(
                    [
                        member[source_field],
                        member.get("raw_relative_path", member.get("relative_path", "")),
                        member.get("raw_line_number", member.get("raw_line_numbers", [])),
                    ]
                )
            clusters.append(
                {
                    "cluster_type": kind,
                    "cluster_id_sha256": cluster_id,
                    "member_count": len(members),
                    "source_count": len(sources),
                    "source_ids": json.dumps(sources, separators=(",", ":")),
                    "cross_source": len(sources) > 1,
                    "member_locator_set_sha256": _json_sha(locator_payload),
                    "candidate_leakage_component_only": True,
                    "formal_split_authority": False,
                }
            )
            assignments[digest] = cluster_id
        return assignments

    raw_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        raw_groups[row["raw_line_sha256"]].append(row)
    raw_assignments = register("exact_raw_record", raw_groups)
    for row in raw_rows:
        row["exact_raw_record_duplicate_cluster_id"] = raw_assignments.get(
            row["raw_line_sha256"], ""
        )

    spectrum_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in spectrum_rows:
        spectrum_groups[row["exact_spectrum_sha256"]].append(row)
    spectrum_assignments = register("exact_spectrum", spectrum_groups)
    for row in spectrum_rows:
        row["exact_spectrum_duplicate_cluster_id"] = spectrum_assignments.get(
            row["exact_spectrum_sha256"], ""
        )

    parent_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in parent_rows:
        parent_groups[str(row["sha256"])].append(row)
    register("exact_parent_file", parent_groups)
    clusters.sort(key=lambda row: (row["cluster_type"], row["cluster_id_sha256"]))
    return clusters


def _build_summaries(
    *,
    parent_rows: Sequence[Mapping[str, Any]],
    structure_rows: Mapping[str, Mapping[str, str]],
    metadata_rows: Mapping[str, Mapping[str, str]],
    component_ids: Mapping[str, str],
    raw_rows: Sequence[Mapping[str, Any]],
    spectrum_rows: Sequence[Mapping[str, Any]],
    cell_rows: Sequence[Mapping[str, Any]],
    clusters: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    parent_by_source = {str(row["source_id"]): row for row in parent_rows}
    raw_by_source: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    spectra_by_source: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    cells_by_source: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        raw_by_source[str(row["source_id"])].append(row)
    for row in spectrum_rows:
        spectra_by_source[str(row["source_id"])].append(row)
    for row in cell_rows:
        cells_by_source[str(row["source_id"])].append(row)

    source_rows: list[dict[str, Any]] = []
    for source_id in sorted(metadata_rows):
        parent = parent_by_source[source_id]
        raws = raw_by_source[source_id]
        spectra = spectra_by_source[source_id]
        cells = cells_by_source[source_id]
        parsed_raws = [row for row in raws if row["parser_status"] == "parsed"]
        provider_identity_keys = {
            str(row["provider_identity_key_sha256"])
            for row in spectra
            if row["provider_identity_key_sha256"]
        }
        identity_statistics: dict[str, Any] = {}
        for dimension, fields in (
            ("campaign", ("campaign_raw",)),
            ("cruise", ("cruise_raw",)),
            ("expedition", ("expedition_raw",)),
            ("experiment", ("experiment_raw",)),
            ("event", ("event_raw", "event_secondary_raw")),
            ("station", ("station_raw",)),
            ("cast", ("cast_raw",)),
            ("profile", ("profile_raw",)),
            ("sample", ("sample_raw",)),
        ):
            supplied_values: list[str] = []
            supplied = 0
            for row in spectra:
                row_values = [
                    str(row[field]).strip().casefold()
                    for field in fields
                    if str(row[field]).strip()
                ]
                if row_values:
                    supplied += 1
                    supplied_values.extend(row_values)
            identity_statistics[f"{dimension}_id_supplied_spectra"] = supplied
            identity_statistics[f"source_partition_unique_{dimension}_ids"] = len(
                set(supplied_values)
            )
            identity_statistics[f"{dimension}_count_status"] = _identity_availability(
                supplied, len(spectra)
            )
        cluster_counts = Counter()
        for cluster in clusters:
            source_ids = set(json.loads(str(cluster["source_ids"])))
            if source_id in source_ids:
                cluster_counts[str(cluster["cluster_type"])] += 1
        source_rows.append(
            {
                "source_id": source_id,
                "provider": "PANGAEA",
                "local_source_version": structure_rows[source_id]["source_version"],
                "provider_source_version": metadata_rows[source_id]["source_version"],
                "persistent_identifier": metadata_rows[source_id]["persistent_identifier"],
                "license_or_terms": metadata_rows[source_id]["license_or_terms"],
                "citation_status": metadata_rows[source_id]["citation_status"],
                "parent_files": 1,
                "parent_bytes": int(parent["bytes"]),
                "raw_records": len(raws),
                "parsed_raw_records": len(parsed_raws),
                "parse_failed_raw_records": len(raws) - len(parsed_raws),
                "candidate_provider_identity_keys": len(provider_identity_keys),
                **identity_statistics,
                "spectra": len(spectra),
                "recognized_target_cells": len(cells),
                "candidate_observed_target_cells": sum(
                    row["target_role"] == "candidate_observed" for row in cells
                ),
                "observed_finite_grid_cells": sum(
                    row["target_role"] == "candidate_observed"
                    and row["value_status"] in {"negative", "zero", "positive"}
                    and bool(row["in_target_window"])
                    and bool(row["on_one_nm_grid"])
                    for row in cells
                ),
                "positive_grid_cells": sum(
                    row["target_role"] == "candidate_observed"
                    and row["value_status"] == "positive"
                    and bool(row["in_target_window"])
                    and bool(row["on_one_nm_grid"])
                    for row in cells
                ),
                "negative_grid_cells": sum(
                    row["target_role"] == "candidate_observed"
                    and row["value_status"] == "negative"
                    and bool(row["in_target_window"])
                    and bool(row["on_one_nm_grid"])
                    for row in cells
                ),
                "zero_grid_cells": sum(
                    row["target_role"] == "candidate_observed"
                    and row["value_status"] == "zero"
                    and bool(row["in_target_window"])
                    and bool(row["on_one_nm_grid"])
                    for row in cells
                ),
                "positive_target_cells": sum(row["value_status"] == "positive" for row in cells),
                "negative_target_cells": sum(row["value_status"] == "negative" for row in cells),
                "zero_target_cells": sum(row["value_status"] == "zero" for row in cells),
                "missing_target_cells": sum(row["value_status"] == "missing" for row in cells),
                "non_finite_target_cells": sum(row["value_status"] == "non_finite" for row in cells),
                "parse_failed_target_cells": sum(row["value_status"] == "parse_failure" for row in cells),
                "possible_sentinel_target_cells": sum(
                    row["value_status"] == "unresolved_possible_sentinel" for row in cells
                ),
                "off_grid_target_cells": sum(
                    bool(row["in_target_window"]) and not bool(row["on_one_nm_grid"])
                    for row in cells
                ),
                "forbidden_satellite_target_cells": sum(
                    row["target_role"] == "forbidden_satellite_derived" for row in cells
                ),
                "accepted_qc_spectra": 0,
                "accepted_qc_target_cells": 0,
                "quarantined_spectra": len(spectra),
                "raw_records_without_recognized_target_fields": sum(
                    "no_recognized_cdom_target_field" in row.get("metadata_reason_codes", [])
                    for row in raws
                ),
                "exact_parent_duplicate_clusters": cluster_counts["exact_parent_file"],
                "exact_raw_record_duplicate_clusters": cluster_counts["exact_raw_record"],
                "exact_spectrum_duplicate_clusters": cluster_counts["exact_spectrum"],
                "near_duplicate_clusters_status": "not_evaluated_in_this_substep",
                "covariate_join_coverage_status": "not_evaluated_in_this_substep",
                "candidate_split_component_id": component_ids[source_id],
                "formal_split_authority": False,
                "approved_for_modeling": False,
                "source_qc_disposition": (
                    "quarantined_no_recognized_cdom_target_fields"
                    if not cells
                    else "quarantined_pending_source_and_semantic_resolution"
                ),
            }
        )

    reason_counts: Counter[tuple[str, str, str]] = Counter()
    for row in raw_rows:
        if row["parser_status"] != "parsed":
            reason_counts[(str(row["source_id"]), "raw_record", str(row["parser_status"]))] += 1
        for reason in row.get("metadata_reason_codes", []):
            reason_counts[(str(row["source_id"]), "raw_record", str(reason))] += 1
    for row in spectrum_rows:
        for reason in row["reason_codes"]:
            reason_counts[(str(row["source_id"]), "spectrum", str(reason))] += 1
    for row in cell_rows:
        for reason in row["reason_codes"]:
            reason_counts[(str(row["source_id"]), "target_cell", str(reason))] += 1
    exclusion_rows = [
        {"source_id": source_id, "grain": grain, "reason_code": reason, "count": count}
        for (source_id, grain, reason), count in sorted(reason_counts.items())
    ]
    counts = {
        "sources": len(source_rows),
        "parent_files": len(parent_rows),
        "parent_bytes": sum(int(row["bytes"]) for row in parent_rows),
        "raw_records": len(raw_rows),
        "parsed_raw_records": sum(row["parser_status"] == "parsed" for row in raw_rows),
        "parse_failed_raw_records": sum(row["parser_status"] != "parsed" for row in raw_rows),
        "candidate_provider_identity_keys": sum(
            int(row["candidate_provider_identity_keys"]) for row in source_rows
        ),
        "campaign_id_supplied_spectra": sum(
            int(row["campaign_id_supplied_spectra"]) for row in source_rows
        ),
        "source_partition_unique_campaign_ids": sum(
            int(row["source_partition_unique_campaign_ids"]) for row in source_rows
        ),
        "cruise_id_supplied_spectra": sum(
            int(row["cruise_id_supplied_spectra"]) for row in source_rows
        ),
        "source_partition_unique_cruise_ids": sum(
            int(row["source_partition_unique_cruise_ids"])
            for row in source_rows
        ),
        "expedition_id_supplied_spectra": sum(
            int(row["expedition_id_supplied_spectra"]) for row in source_rows
        ),
        "source_partition_unique_expedition_ids": sum(
            int(row["source_partition_unique_expedition_ids"])
            for row in source_rows
        ),
        "experiment_id_supplied_spectra": sum(
            int(row["experiment_id_supplied_spectra"]) for row in source_rows
        ),
        "source_partition_unique_experiment_ids": sum(
            int(row["source_partition_unique_experiment_ids"])
            for row in source_rows
        ),
        "event_id_supplied_spectra": sum(
            int(row["event_id_supplied_spectra"]) for row in source_rows
        ),
        "source_partition_unique_event_ids": sum(
            int(row["source_partition_unique_event_ids"]) for row in source_rows
        ),
        "station_id_supplied_spectra": sum(
            int(row["station_id_supplied_spectra"]) for row in source_rows
        ),
        "source_partition_unique_station_ids": sum(
            int(row["source_partition_unique_station_ids"]) for row in source_rows
        ),
        "cast_id_supplied_spectra": sum(
            int(row["cast_id_supplied_spectra"]) for row in source_rows
        ),
        "source_partition_unique_cast_ids": sum(
            int(row["source_partition_unique_cast_ids"]) for row in source_rows
        ),
        "profile_id_supplied_spectra": sum(
            int(row["profile_id_supplied_spectra"]) for row in source_rows
        ),
        "source_partition_unique_profile_ids": sum(
            int(row["source_partition_unique_profile_ids"]) for row in source_rows
        ),
        "sample_id_supplied_spectra": sum(
            int(row["sample_id_supplied_spectra"]) for row in source_rows
        ),
        "source_partition_unique_sample_ids": sum(
            int(row["source_partition_unique_sample_ids"]) for row in source_rows
        ),
        "spectra": len(spectrum_rows),
        "recognized_target_cells": len(cell_rows),
        "candidate_observed_target_cells": sum(
            row["target_role"] == "candidate_observed" for row in cell_rows
        ),
        "observed_finite_grid_cells": sum(
            int(row["observed_finite_grid_cells"]) for row in source_rows
        ),
        "positive_grid_cells": sum(int(row["positive_grid_cells"]) for row in source_rows),
        "negative_grid_cells": sum(int(row["negative_grid_cells"]) for row in source_rows),
        "zero_grid_cells": sum(int(row["zero_grid_cells"]) for row in source_rows),
        "positive_target_cells": sum(int(row["positive_target_cells"]) for row in source_rows),
        "negative_target_cells": sum(int(row["negative_target_cells"]) for row in source_rows),
        "zero_target_cells": sum(int(row["zero_target_cells"]) for row in source_rows),
        "missing_target_cells": sum(int(row["missing_target_cells"]) for row in source_rows),
        "non_finite_target_cells": sum(
            int(row["non_finite_target_cells"]) for row in source_rows
        ),
        "parse_failed_target_cells": sum(
            int(row["parse_failed_target_cells"]) for row in source_rows
        ),
        "possible_sentinel_target_cells": sum(
            int(row["possible_sentinel_target_cells"]) for row in source_rows
        ),
        "off_grid_target_cells": sum(int(row["off_grid_target_cells"]) for row in source_rows),
        "forbidden_satellite_target_cells": sum(
            int(row["forbidden_satellite_target_cells"]) for row in source_rows
        ),
        "accepted_qc_spectra": 0,
        "accepted_qc_target_cells": 0,
        "quarantined_spectra": len(spectrum_rows),
        "raw_records_without_recognized_target_fields": sum(
            int(row["raw_records_without_recognized_target_fields"]) for row in source_rows
        ),
        "duplicate_clusters": len(clusters),
        "exact_parent_duplicate_clusters": sum(
            row["cluster_type"] == "exact_parent_file" for row in clusters
        ),
        "exact_raw_record_duplicate_clusters": sum(
            row["cluster_type"] == "exact_raw_record" for row in clusters
        ),
        "exact_spectrum_duplicate_clusters": sum(
            row["cluster_type"] == "exact_spectrum" for row in clusters
        ),
        "cross_source_duplicate_clusters": sum(bool(row["cross_source"]) for row in clusters),
        "exclusion_reason_rows": len(exclusion_rows),
    }
    numeric_fields = [
        "parent_files",
        "parent_bytes",
        "raw_records",
        "parsed_raw_records",
        "parse_failed_raw_records",
        "candidate_provider_identity_keys",
        "campaign_id_supplied_spectra",
        "source_partition_unique_campaign_ids",
        "cruise_id_supplied_spectra",
        "source_partition_unique_cruise_ids",
        "expedition_id_supplied_spectra",
        "source_partition_unique_expedition_ids",
        "experiment_id_supplied_spectra",
        "source_partition_unique_experiment_ids",
        "event_id_supplied_spectra",
        "source_partition_unique_event_ids",
        "station_id_supplied_spectra",
        "source_partition_unique_station_ids",
        "cast_id_supplied_spectra",
        "source_partition_unique_cast_ids",
        "profile_id_supplied_spectra",
        "source_partition_unique_profile_ids",
        "sample_id_supplied_spectra",
        "source_partition_unique_sample_ids",
        "spectra",
        "recognized_target_cells",
        "candidate_observed_target_cells",
        "observed_finite_grid_cells",
        "positive_grid_cells",
        "negative_grid_cells",
        "zero_grid_cells",
        "positive_target_cells",
        "negative_target_cells",
        "zero_target_cells",
        "missing_target_cells",
        "non_finite_target_cells",
        "parse_failed_target_cells",
        "possible_sentinel_target_cells",
        "off_grid_target_cells",
        "forbidden_satellite_target_cells",
        "accepted_qc_spectra",
        "accepted_qc_target_cells",
        "quarantined_spectra",
        "raw_records_without_recognized_target_fields",
    ]
    for field in numeric_fields:
        if sum(int(row[field]) for row in source_rows) != counts[field]:
            raise PangaeaSampleLineageError(f"source/global reconciliation failed: {field}")
    if counts["raw_records"] != (
        counts["parsed_raw_records"] + counts["parse_failed_raw_records"]
    ):
        raise PangaeaSampleLineageError("raw-record status reconciliation failed")
    if counts["recognized_target_cells"] != (
        counts["candidate_observed_target_cells"]
        + counts["forbidden_satellite_target_cells"]
    ):
        raise PangaeaSampleLineageError("target-role reconciliation failed")
    if counts["recognized_target_cells"] != sum(
        counts[field]
        for field in (
            "positive_target_cells",
            "negative_target_cells",
            "zero_target_cells",
            "missing_target_cells",
            "non_finite_target_cells",
            "parse_failed_target_cells",
            "possible_sentinel_target_cells",
        )
    ):
        raise PangaeaSampleLineageError("target-value status reconciliation failed")
    if counts["observed_finite_grid_cells"] != sum(
        counts[field]
        for field in ("positive_grid_cells", "negative_grid_cells", "zero_grid_cells")
    ):
        raise PangaeaSampleLineageError("finite target-grid reconciliation failed")
    return source_rows, exclusion_rows, counts


def run_pangaea_sample_lineage_audit(
    *,
    config_path: Path,
    target_structure_dir: Path,
    pangaea_metadata_dir: Path,
    root_aliases_path: Path,
    output_dir: Path,
    implementation_path: Path,
) -> dict[str, Any]:
    """Run the PANGAEA sample-lineage substep under the explicit value gate."""

    config = _load_yaml(config_path)
    _validate_gate(config)
    aliases = _load_json(root_aliases_path)
    alias = str(config["source_root_alias"])
    if alias not in aliases:
        raise PangaeaSampleLineageError("source root alias is unresolved")
    source_root = Path(str(aliases[alias]))
    if not source_root.is_absolute() or not source_root.is_dir():
        raise PangaeaSampleLineageError("source root alias is not an absolute directory")
    source_root = source_root.resolve(strict=True)
    output_dir = _validate_output_location(
        output_dir,
        source_root=source_root,
        target_structure_dir=target_structure_dir,
        pangaea_metadata_dir=pangaea_metadata_dir,
    )
    (
        parent_rows,
        structure_rows,
        metadata_rows,
        component_ids,
        structure_manifest,
        metadata_manifest,
    ) = _load_authorities(
        config=config,
        target_structure_dir=target_structure_dir,
        pangaea_metadata_dir=pangaea_metadata_dir,
    )

    raw_rows: list[dict[str, Any]] = []
    spectrum_rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []
    parent_parse_rows: list[dict[str, Any]] = []
    for parent in parent_rows:
        source_id = str(parent["source_id"])
        parsed_raws, parsed_spectra, parsed_cells, parsed_parent = _parse_parent(
            parent,
            source_root=source_root,
            structure=structure_rows[source_id],
            official=metadata_rows[source_id],
            component_id=component_ids[source_id],
            config=config,
        )
        raw_rows.extend(parsed_raws)
        spectrum_rows.extend(parsed_spectra)
        cell_rows.extend(parsed_cells)
        parent_parse_rows.append(parsed_parent)
    raw_rows.sort(key=lambda row: (row["source_id"], row["raw_relative_path"], row["raw_line_number"]))
    spectrum_rows.sort(key=lambda row: (row["source_id"], row["raw_relative_path"], row["raw_line_numbers"]))
    cell_rows.sort(
        key=lambda row: (
            row["source_id"],
            row["raw_relative_path"],
            row["raw_line_number"],
            row["raw_field_index"],
        )
    )
    clusters = _assign_duplicate_clusters(raw_rows, spectrum_rows, parent_rows)
    source_rows, exclusion_rows, counts = _build_summaries(
        parent_rows=parent_rows,
        structure_rows=structure_rows,
        metadata_rows=metadata_rows,
        component_ids=component_ids,
        raw_rows=raw_rows,
        spectrum_rows=spectrum_rows,
        cell_rows=cell_rows,
        clusters=clusters,
    )
    source_summary_rows_sha256 = _json_sha(source_rows)
    expected_results = config.get("expected_results")
    frozen = isinstance(expected_results, Mapping)
    if frozen:
        expected_counts = expected_results.get("counts")
        if expected_counts != counts:
            raise PangaeaSampleLineageError("frozen sample-audit counts changed")
        if expected_results.get("source_summary_rows_sha256") != source_summary_rows_sha256:
            raise PangaeaSampleLineageError("frozen per-source summary changed")

    source_fields = list(source_rows[0])
    exclusion_fields = ["source_id", "grain", "reason_code", "count"]
    duplicate_fields = [
        "cluster_type",
        "cluster_id_sha256",
        "member_count",
        "source_count",
        "source_ids",
        "cross_source",
        "member_locator_set_sha256",
        "candidate_leakage_component_only",
        "formal_split_authority",
    ]
    finding_fields = ["severity", "kind", "source_id", "detail"]

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.staging-",
            dir=output_dir.parent,
        )
    )
    try:
        paths = {
            "raw_record_lineage": staging_dir / "pangaea_raw_record_lineage.jsonl",
            "spectrum_lineage": staging_dir / "pangaea_spectrum_lineage.jsonl",
            "target_cell_qc": staging_dir / "pangaea_target_cell_qc.jsonl",
            "parent_parse_summary": staging_dir / "pangaea_parent_parse_summary.jsonl",
            "source_summary": staging_dir / "pangaea_sample_source_summary.csv",
            "exclusion_counts": staging_dir / "pangaea_exclusion_counts.csv",
            "duplicate_clusters": staging_dir / "pangaea_exact_duplicate_clusters.csv",
            "findings": staging_dir / "findings.csv",
            "manifest": staging_dir / "pangaea_sample_lineage_audit_manifest.json",
        }
        _write_jsonl(paths["raw_record_lineage"], raw_rows)
        _write_jsonl(paths["spectrum_lineage"], spectrum_rows)
        _write_jsonl(paths["target_cell_qc"], cell_rows)
        _write_jsonl(paths["parent_parse_summary"], parent_parse_rows)
        _write_csv(paths["source_summary"], source_rows, source_fields)
        _write_csv(paths["exclusion_counts"], exclusion_rows, exclusion_fields)
        _write_csv(paths["duplicate_clusters"], clusters, duplicate_fields)
        _write_csv(paths["findings"], [], finding_fields)

        row_sets: dict[str, Sequence[Mapping[str, Any]]] = {
            "raw_record_lineage": raw_rows,
            "spectrum_lineage": spectrum_rows,
            "target_cell_qc": cell_rows,
            "parent_parse_summary": parent_parse_rows,
            "source_summary": source_rows,
            "exclusion_counts": exclusion_rows,
            "duplicate_clusters": clusters,
            "findings": [],
        }
        schema_fields = {
            "raw_record_lineage": sorted(
                {field for row in raw_rows for field in row}
            ),
            "spectrum_lineage": sorted(
                {field for row in spectrum_rows for field in row}
            ),
            "target_cell_qc": sorted({field for row in cell_rows for field in row}),
            "parent_parse_summary": sorted(
                {field for row in parent_parse_rows for field in row}
            ),
            "source_summary": source_fields,
            "exclusion_counts": exclusion_fields,
            "duplicate_clusters": duplicate_fields,
            "findings": finding_fields,
        }
        grains = {
            "raw_record_lineage": "physical_raw_data_record",
            "spectrum_lineage": "reconstructed_candidate_spectrum",
            "target_cell_qc": "explicitly_recognized_target_field_cell",
            "parent_parse_summary": "hash_bound_parent_file",
            "source_summary": "registered_source",
            "exclusion_counts": "source_grain_reason_aggregate",
            "duplicate_clusters": "exact_duplicate_cluster",
            "findings": "audit_finding",
        }
        artifacts = {
            key: {
                "path": paths[key].name,
                "sha256": _sha256(paths[key]),
                "format": paths[key].suffix.removeprefix("."),
                "grain": grains[key],
                "schema_version": 1,
                "schema_fields": schema_fields[key],
                "schema_sha256": _json_sha(schema_fields[key]),
                "row_count": len(rows),
                "storage_class": config["manifest_contract"]["storage_class"],
                "retention_rule": config["manifest_contract"]["retention_rule"],
            }
            for key, rows in row_sets.items()
        }
        repository_root = implementation_path.resolve(strict=True).parents[3]
        cli_path = repository_root / "scripts" / "audit_v2_pangaea_sample_lineage.py"
        manifest = {
            "schema_version": 1,
            "artifact_id": config["audit_id"],
            "artifact_version": config["manifest_contract"]["artifact_version"],
            "scope": config["manifest_contract"]["scope"],
            "grain": config["manifest_contract"]["grain"],
            "status": (
                "completed_all_sources_quarantined"
                if frozen
                else "completed_counts_not_yet_frozen"
            ),
            "created_at_utc": datetime.now(timezone.utc).isoformat().replace(
                "+00:00", "Z"
            ),
            "replay_command": config["manifest_contract"]["replay_command"],
            "environment": {
                "python_implementation": platform.python_implementation(),
                "python_version": platform.python_version(),
                "platform_system": platform.system(),
                "platform_release": platform.release(),
                "machine": platform.machine(),
            },
            "code": {
                "git_head": _git_head(repository_root),
                "implementation_sha256": _sha256(implementation_path),
                "cli_sha256": _sha256(cli_path),
            },
            "config_sha256": _sha256(config_path),
            "ordered_parent_artifacts": [
                {
                    "role": key,
                    "sha256": str(config["authority"][key]),
                }
                for key in (
                    "target_structure_manifest_sha256",
                    "target_structure_implementation_sha256",
                    "target_parent_structure_sha256",
                    "target_source_summary_sha256",
                    "pangaea_metadata_manifest_sha256",
                    "pangaea_metadata_source_summary_sha256",
                    "pangaea_candidate_components_sha256",
                )
            ],
            "ordered_parent_files": [
                {
                    "source_id": str(row["source_id"]),
                    "relative_path": str(row["relative_path"]),
                    "bytes": int(row["bytes"]),
                    "sha256": str(row["sha256"]),
                }
                for row in parent_rows
            ],
            "target_structure_inventory_fingerprint": structure_manifest[
                "inventory_fingerprint"
            ],
            "pangaea_metadata_review_id": metadata_manifest["review_id"],
            "source_summary_rows_sha256": source_summary_rows_sha256,
            "counts": counts,
            "checks": {
                "target_access_gate": "passed",
                "authority_artifact_hashes": "passed",
                "parent_file_hash_size_identity": "passed",
                "provider_metadata_boundary_and_field_schema": "passed",
                "source_global_reconciliation": "passed",
                "value_role_and_grid_reconciliation": "passed",
                "expected_results_freeze": "passed" if frozen else "unavailable_not_frozen",
                "near_duplicate_evaluation": "unavailable_not_in_this_substep",
                "covariate_join_coverage": "unavailable_not_in_this_substep",
            },
            "declarations": {
                "target_parent_files_opened": True,
                "target_data_rows_parsed": True,
                "candidate_target_values_read": True,
                "raw_target_values_persisted": False,
                "raw_target_value_hashes_and_classifications_persisted": True,
                "e16_target_access_or_evaluation": False,
                "bco_dmo_927300_in_scope": False,
                "historical_v1_split_assignments_opened": False,
                "historical_v1_test_outcomes_used": False,
                "v2_formal_test_authority_exists": False,
                "v2_formal_split_authority_created": False,
                "candidate_grouping_components_inherited_not_promoted": True,
                "near_duplicates_evaluated": False,
                "covariate_join_coverage_evaluated": False,
                "files_moved_or_deleted": False,
                "scientific_resolution_changed": False,
                "approved_for_modeling": False,
                "all_sources_quarantined": True,
            },
            "storage_and_retention": {
                "storage_class": config["manifest_contract"]["storage_class"],
                "portable_root": "${SPVA_AG_LOCAL_ROOT}/v2/audits",
                "retention_rule": config["manifest_contract"]["retention_rule"],
                "raw_sources_modified": False,
            },
            "review": {
                "reviewer_verdict": config["manifest_contract"][
                    "reviewer_verdict_at_generation"
                ],
                "supersession_status": config["manifest_contract"][
                    "supersession_status"
                ],
            },
            "artifacts": artifacts,
        }
        _write_json(paths["manifest"], manifest)
        staging_dir.replace(output_dir)
        return manifest
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)


__all__ = ["PangaeaSampleLineageError", "run_pangaea_sample_lineage_audit"]
