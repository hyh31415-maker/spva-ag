"""Reconcile reviewed BCO-DMO, NOMAD, and SeaBASS source metadata."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import stat
from collections import Counter
from datetime import date
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


class BCONOMADSeaBASSMetadataAuditError(RuntimeError):
    """Raised when the official metadata overlay is unsafe or inconsistent."""


BCO_SOURCE_PATTERN = re.compile(r"^bco_dmo_([0-9]+)$")
KEY_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_:-]*$")
TARGET_MANIFEST_BASENAME = "target_structure_audit_manifest.json"
TARGET_SUMMARY_BASENAME = "target_source_structure_summary.csv"
SPECIAL_SOURCE_IDS = {"nomad_seabass_v2a", "seabass_local_archive"}
SEABASS_FAMILY_COLUMNS = (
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
)
SEABASS_GASEX_REQUIRED_FAMILY_ROW = {
    "family_id_sha256": (
        "611ee7b94049822d16798f0e706a3c5e7a7b916ba42b7b1b5924e663cb55b1db"
    ),
    "experiment": "GasEx",
    "cruise": "so-gasex",
    "file_count": "250",
    "bytes": "2876021",
}
BCO_IDENTITY_CONTRACTS: dict[str, dict[str, Any]] = {
    "bco_dmo_3291": {
        "official_version": "13 Jan 2010",
        "data_state": "validated_final_no_updates_expected",
        "scientific_data_state": "provider_validated_final",
        "responsible_creators": ["Richard L. Miller", "Christopher Buonassissi"],
        "source_family": "SO_GasEx_RB-08-02",
        "family_basis": "official_project_and_cruise",
    },
    "bco_dmo_3296": {
        "official_version": "21 June 2011",
        "data_state": "validated_final_updates_expected",
        "scientific_data_state": "provider_validated_final",
        "responsible_creators": [
            "Christopher Osburn",
            "Xu-Chen Wang",
            "Thomas Bianchi",
            "Robert F. Chen",
            "Paula Coble",
            "Eurico D'Sa",
            "George B. Gardner",
        ],
        "source_family": "GoMX_NACP_OCB_RB-07-05_PE07-32_PEJun2000",
        "family_basis": "official_project_and_cruises",
    },
    "bco_dmo_3869": {
        "official_version": "1",
        "data_state": "validated_final_no_updates_expected",
        "scientific_data_state": (
            "provider_notes_values_preliminary_and_absolute_magnitudes_suspect"
        ),
        "responsible_creators": ["Charles McClain", "Joaquin Chaves"],
        "source_family": "US_GEOTRACES_GA03_KN199-04",
        "family_basis": "official_project_and_cruise",
    },
    "bco_dmo_820932": {
        "official_version": "0",
        "data_state": "not_validated_preliminary_in_progress",
        "scientific_data_state": (
            "provider_preliminary_archive_with_pending_optical_table"
        ),
        "responsible_creators": ["William Miller", "Patricia M. Medeiros"],
        "source_family": "DORC_PhotoChem_MV1310",
        "family_basis": "official_project_and_cruise",
    },
    "bco_dmo_908572": {
        "official_version": "1",
        "data_state": "validated_final_no_updates_expected",
        "scientific_data_state": "provider_validated_final",
        "responsible_creators": [
            "Melanie R. Cohn",
            "Patricia M. Medeiros",
            "Scott M. Gifford",
        ],
        "source_family": "Bacterial_DOC_Sensor_Neuse_microcosms",
        "family_basis": "official_project_and_experiment",
    },
    "bco_dmo_921060": {
        "official_version": "1",
        "data_state": "validated_final_no_updates_expected",
        "scientific_data_state": "provider_validated_final",
        "responsible_creators": ["Jay Brandes"],
        "source_family": "MODIE_Gulf_of_Finland_mesocosm",
        "family_basis": "official_project_and_experiment",
    },
    "bco_dmo_927300": {
        "official_version": "1",
        "data_state": "validated_final_no_updates_expected",
        "scientific_data_state": "provider_validated_final",
        "responsible_creators": [
            "Jay Brandes",
            "William Miller",
            "Leanne Powers",
            "Aron Stubbins",
        ],
        "source_family": "MODIE_BATS_AE1707_AE1829_AE1820_AE1905",
        "family_basis": "official_project_and_cruises",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise BCONOMADSeaBASSMetadataAuditError(
            f"invalid YAML authority: {path.name}"
        )
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise BCONOMADSeaBASSMetadataAuditError(
            f"invalid JSON authority: {path.name}"
        )
    return payload


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def _is_reparse_or_symlink(path: Path, path_stat: os.stat_result) -> bool:
    file_attributes = int(getattr(path_stat, "st_file_attributes", 0))
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return path.is_symlink() or bool(file_attributes & reparse_flag)


def _read_verified_authority_file(
    *,
    root: Path,
    basename: str,
    expected_basename: str,
    expected_sha256: str,
    expected_bytes: int,
    maximum_bytes: int,
) -> bytes:
    if basename != expected_basename:
        raise BCONOMADSeaBASSMetadataAuditError(
            "non-canonical target authority basename"
        )
    root_stat = os.lstat(root)
    if not stat.S_ISDIR(root_stat.st_mode) or _is_reparse_or_symlink(root, root_stat):
        raise BCONOMADSeaBASSMetadataAuditError(
            "target-structure authority root is not a regular directory"
        )
    path = root / basename
    if expected_bytes < 1 or expected_bytes > maximum_bytes:
        raise BCONOMADSeaBASSMetadataAuditError(
            "invalid target authority byte contract"
        )
    path_stat_before = os.lstat(path)
    if (
        not stat.S_ISREG(path_stat_before.st_mode)
        or _is_reparse_or_symlink(path, path_stat_before)
        or path_stat_before.st_size != expected_bytes
        or path_stat_before.st_nlink != 1
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            "target-structure authority file is not a bounded regular file"
        )
    resolved_root = root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise BCONOMADSeaBASSMetadataAuditError(
            "target-structure authority path escaped its root"
        ) from exc
    identity_before = _identity(path_stat_before)
    with path.open("rb") as stream:
        descriptor_before = os.fstat(stream.fileno())
        path_stat_at_open = os.lstat(path)
        if (
            _identity(descriptor_before) != identity_before
            or _identity(path_stat_at_open) != identity_before
            or _is_reparse_or_symlink(path, path_stat_at_open)
            or descriptor_before.st_nlink != 1
            or path_stat_at_open.st_nlink != 1
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                "target-structure authority identity changed before read"
            )
        digest = hashlib.sha256()
        payload = bytearray()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            payload.extend(chunk)
            if len(payload) > maximum_bytes:
                raise BCONOMADSeaBASSMetadataAuditError(
                    "target-structure authority file exceeded its byte limit"
                )
        descriptor_after = os.fstat(stream.fileno())
    path_stat_after = os.lstat(path)
    if (
        _identity(descriptor_after) != _identity(descriptor_before)
        or _identity(path_stat_after) != identity_before
        or _is_reparse_or_symlink(path, path_stat_after)
        or descriptor_after.st_nlink != 1
        or path_stat_after.st_nlink != 1
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            "target-structure authority identity changed during read"
        )
    if digest.hexdigest() != expected_sha256:
        raise BCONOMADSeaBASSMetadataAuditError(
            f"target {expected_basename} hash mismatch"
        )
    return bytes(payload)


def _validate_safety(config: Mapping[str, Any]) -> None:
    required = {
        "target_values_may_be_read": False,
        "target_data_rows_may_be_parsed": False,
        "target_parent_files_may_be_opened": False,
        "approved_for_modeling": False,
        "files_may_be_moved_or_deleted": False,
        "formal_split_authority_created": False,
        "external_blind_authority_created": False,
        "network_access_during_validation": False,
    }
    for key, expected in required.items():
        if config.get(key) is not expected:
            raise BCONOMADSeaBASSMetadataAuditError(
                f"unsafe BCO/NOMAD/SeaBASS metadata switch: {key}"
            )
    if (
        config.get("authority_input_trust_model")
        != "local_non_adversarial_hash_pinned_evidence_roots"
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            "unsupported authority-root trust model"
        )
    expected_endpoints = {
        "bco_dmo_landing_template": "https://www.bco-dmo.org/dataset/{accession}",
        "bco_dmo_terms": "https://www.bco-dmo.org/policies/terms-of-use",
        "nomad_landing": "https://seabass.gsfc.nasa.gov/wiki/NOMAD",
        "nomad_versioned_file": (
            "https://seabass.gsfc.nasa.gov/wiki/NOMAD/"
            "nomad_seabass_v2.a_2008200.txt"
        ),
        "seabass_system": (
            "https://seabass.gsfc.nasa.gov/wiki/System_Description"
        ),
        "seabass_access_policy": (
            "https://seabass.gsfc.nasa.gov/wiki/Access_Policy"
        ),
    }
    endpoints = config.get("official_endpoints")
    if not isinstance(endpoints, Mapping) or any(
        endpoints.get(key) != value for key, value in expected_endpoints.items()
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            "official BCO/NOMAD/SeaBASS endpoints drifted"
        )


def _load_target_summary(
    *, config: Mapping[str, Any], target_structure_dir: Path
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    authority = config["target_structure_authority"]
    manifest_payload = _read_verified_authority_file(
        root=target_structure_dir,
        basename=str(authority["manifest_file"]),
        expected_basename=TARGET_MANIFEST_BASENAME,
        expected_sha256=str(authority["manifest_sha256"]),
        expected_bytes=int(authority["manifest_bytes"]),
        maximum_bytes=1024 * 1024,
    )
    summary_payload = _read_verified_authority_file(
        root=target_structure_dir,
        basename=str(authority["source_summary_file"]),
        expected_basename=TARGET_SUMMARY_BASENAME,
        expected_sha256=str(authority["source_summary_sha256"]),
        expected_bytes=int(authority["source_summary_bytes"]),
        maximum_bytes=16 * 1024 * 1024,
    )
    manifest = json.loads(manifest_payload.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise BCONOMADSeaBASSMetadataAuditError("invalid target manifest authority")
    if (
        manifest.get("audit_id") != authority["audit_id"]
        or manifest.get("status") != authority["status"]
        or manifest.get("config_sha256") != authority["config_sha256"]
        or manifest.get("artifacts", {}).get("source_summary", {}).get("sha256")
        != authority["source_summary_sha256"]
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            "target-structure authority semantics mismatch"
        )
    rows = list(csv.DictReader(io.StringIO(summary_payload.decode("utf-8-sig"))))
    return rows, manifest


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def _normalized_html_text(payload: bytes) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(payload.decode("utf-8", errors="strict"))
    return " ".join(unescape(" ".join(parser.parts)).split())


def _canonical_evidence_filename(
    *, source_id: str, evidence_role: str
) -> str:
    if BCO_SOURCE_PATTERN.fullmatch(source_id):
        if evidence_role != "official_dataset_landing":
            raise BCONOMADSeaBASSMetadataAuditError(
                "unexpected BCO-DMO evidence role"
            )
        return f"{source_id}_landing.html"
    fixed = {
        (
            "nomad_seabass_v2a",
            "official_dataset_landing_and_use_policy",
        ): "nomad_seabass_v2a_landing.html",
        (
            "seabass_local_archive",
            "official_system_description",
        ): "seabass_system_description.html",
        (
            "seabass_local_archive",
            "official_access_and_citation_policy",
        ): "seabass_access_policy.html",
    }
    try:
        return fixed[(source_id, evidence_role)]
    except KeyError as exc:
        raise BCONOMADSeaBASSMetadataAuditError(
            "unexpected official evidence source/role"
        ) from exc


def _canonical_evidence_url(
    *, config: Mapping[str, Any], source_id: str, evidence_role: str
) -> str:
    endpoints = config["official_endpoints"]
    match = BCO_SOURCE_PATTERN.fullmatch(source_id)
    if match is not None:
        if evidence_role != "official_dataset_landing":
            raise BCONOMADSeaBASSMetadataAuditError(
                "unexpected BCO-DMO evidence role"
            )
        return str(endpoints["bco_dmo_landing_template"]).format(
            accession=match.group(1)
        )
    fixed = {
        (
            "nomad_seabass_v2a",
            "official_dataset_landing_and_use_policy",
        ): str(endpoints["nomad_landing"]),
        (
            "seabass_local_archive",
            "official_system_description",
        ): str(endpoints["seabass_system"]),
        (
            "seabass_local_archive",
            "official_access_and_citation_policy",
        ): str(endpoints["seabass_access_policy"]),
    }
    try:
        return fixed[(source_id, evidence_role)]
    except KeyError as exc:
        raise BCONOMADSeaBASSMetadataAuditError(
            "unexpected official evidence source/role"
        ) from exc


def _canonical_capture_requests(config: Mapping[str, Any]) -> list[dict[str, str]]:
    requests: list[dict[str, str]] = []
    for record in config["records"]:
        source_id = str(record["source_id"])
        if not source_id.startswith("bco_dmo_"):
            continue
        role = "official_dataset_landing"
        requests.append(
            {
                "evidence_id": f"{source_id}_landing",
                "source_id": source_id,
                "evidence_role": role,
                "requested_url": _canonical_evidence_url(
                    config=config, source_id=source_id, evidence_role=role
                ),
                "file": _canonical_evidence_filename(
                    source_id=source_id, evidence_role=role
                ),
            }
        )
    for source_id, role, evidence_id in (
        (
            "nomad_seabass_v2a",
            "official_dataset_landing_and_use_policy",
            "nomad_seabass_v2a_landing",
        ),
        (
            "seabass_local_archive",
            "official_system_description",
            "seabass_local_archive_system",
        ),
        (
            "seabass_local_archive",
            "official_access_and_citation_policy",
            "seabass_local_archive_policy",
        ),
    ):
        requests.append(
            {
                "evidence_id": evidence_id,
                "source_id": source_id,
                "evidence_role": role,
                "requested_url": _canonical_evidence_url(
                    config=config, source_id=source_id, evidence_role=role
                ),
                "file": _canonical_evidence_filename(
                    source_id=source_id, evidence_role=role
                ),
            }
        )
    requests.sort(key=lambda row: row["evidence_id"])
    return requests


def _load_official_evidence(
    *, config: Mapping[str, Any], official_evidence_dir: Path
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    authority = config["official_evidence_authority"]
    manifest_payload = _read_verified_authority_file(
        root=official_evidence_dir,
        basename=str(authority["manifest_file"]),
        expected_basename="official_metadata_evidence_manifest.json",
        expected_sha256=str(authority["manifest_sha256"]),
        expected_bytes=int(authority["manifest_bytes"]),
        maximum_bytes=1024 * 1024,
    )
    manifest = json.loads(manifest_payload.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise BCONOMADSeaBASSMetadataAuditError(
            "invalid official evidence manifest"
        )
    if (
        manifest.get("capture_id") != authority["capture_id"]
        or manifest.get("captured_at_utc") != str(authority["captured_at_utc"])
        or manifest.get("capture_script_sha256")
        != authority["capture_script_sha256"]
        or manifest.get("capture_request_sha256")
        != authority["capture_request_sha256"]
        or manifest.get("capture_scope") != "official_metadata_pages_only"
        or manifest.get("target_files_requested") is not False
        or manifest.get("target_values_requested") is not False
        or manifest.get("network_access") is not True
        or manifest.get("capture_request_sha256")
        != _json_sha(_canonical_capture_requests(config))
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            "official evidence manifest semantics mismatch"
        )
    configured = authority.get("snapshots")
    captured = manifest.get("snapshots")
    if not isinstance(configured, list) or not isinstance(captured, list):
        raise BCONOMADSeaBASSMetadataAuditError(
            "official evidence snapshots are missing"
        )
    captured_by_id = {
        str(row.get("evidence_id", "")): row
        for row in captured
        if isinstance(row, Mapping)
    }
    if len(captured_by_id) != len(captured) or len(configured) != len(captured):
        raise BCONOMADSeaBASSMetadataAuditError(
            "official evidence snapshot count or identity mismatch"
        )
    texts: dict[str, dict[str, str]] = {}
    configured_ids: set[str] = set()
    for row in configured:
        if not isinstance(row, Mapping):
            raise BCONOMADSeaBASSMetadataAuditError(
                "non-object official evidence authority"
            )
        evidence_id = str(row.get("evidence_id", ""))
        source_id = str(row.get("source_id", ""))
        role = str(row.get("evidence_role", ""))
        basename = str(row.get("file", ""))
        if (
            not evidence_id
            or evidence_id in configured_ids
            or basename
            != _canonical_evidence_filename(source_id=source_id, evidence_role=role)
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                "invalid official evidence authority identity"
            )
        configured_ids.add(evidence_id)
        captured_row = captured_by_id.get(evidence_id)
        canonical_url = _canonical_evidence_url(
            config=config, source_id=source_id, evidence_role=role
        )
        shared_fields = (
            "source_id",
            "evidence_role",
            "file",
            "requested_url",
            "final_url",
            "bytes",
            "sha256",
        )
        if captured_row is None or any(
            captured_row.get(key) != row.get(key) for key in shared_fields
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                "official evidence manifest/config mismatch"
            )
        if (
            row.get("requested_url") != canonical_url
            or row.get("final_url") != canonical_url
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                "official evidence URL is not the canonical endpoint"
            )
        if (
            captured_row.get("http_status") != 200
            or captured_row.get("content_type") != "text/html"
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                "official evidence response status mismatch"
            )
        payload = _read_verified_authority_file(
            root=official_evidence_dir,
            basename=basename,
            expected_basename=_canonical_evidence_filename(
                source_id=source_id, evidence_role=role
            ),
            expected_sha256=str(row["sha256"]),
            expected_bytes=int(row["bytes"]),
            maximum_bytes=5 * 1024 * 1024,
        )
        source_texts = texts.setdefault(source_id, {})
        if role in source_texts:
            raise BCONOMADSeaBASSMetadataAuditError(
                "duplicate official evidence role"
            )
        source_texts[role] = _normalized_html_text(payload)
    if set(captured_by_id) != configured_ids:
        raise BCONOMADSeaBASSMetadataAuditError(
            "unregistered official evidence snapshot"
        )
    return texts, manifest


def _load_seabass_family_evidence(
    *, config: Mapping[str, Any], seabass_metadata_dir: Path
) -> dict[str, str]:
    authority = config["seabass_family_authority"]
    manifest_payload = _read_verified_authority_file(
        root=seabass_metadata_dir,
        basename=str(authority["manifest_file"]),
        expected_basename="seabass_metadata_audit_manifest.json",
        expected_sha256=str(authority["manifest_sha256"]),
        expected_bytes=int(authority["manifest_bytes"]),
        maximum_bytes=1024 * 1024,
    )
    families_payload = _read_verified_authority_file(
        root=seabass_metadata_dir,
        basename=str(authority["source_families_file"]),
        expected_basename="seabass_experiment_cruise_families.csv",
        expected_sha256=str(authority["source_families_sha256"]),
        expected_bytes=int(authority["source_families_bytes"]),
        maximum_bytes=16 * 1024 * 1024,
    )
    manifest = json.loads(manifest_payload.decode("utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("audit_id") != authority["audit_id"]
        or manifest.get("status") != authority["status"]
        or manifest.get("artifacts", {}).get("source_families", {}).get("path")
        != "seabass_experiment_cruise_families.csv"
        or manifest.get("artifacts", {}).get("source_families", {}).get("sha256")
        != authority["source_families_sha256"]
        or manifest.get("declarations", {}).get("target_values_read") is not False
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            "SeaBASS family authority semantics mismatch"
        )
    reader = csv.DictReader(io.StringIO(families_payload.decode("utf-8-sig")))
    if tuple(reader.fieldnames or ()) != SEABASS_FAMILY_COLUMNS:
        raise BCONOMADSeaBASSMetadataAuditError(
            "SeaBASS family authority schema mismatch"
        )
    rows = list(reader)
    configured_required = {
        str(key): str(value)
        for key, value in authority.get("required_family_row", {}).items()
    }
    if configured_required != SEABASS_GASEX_REQUIRED_FAMILY_ROW:
        raise BCONOMADSeaBASSMetadataAuditError(
            "required SeaBASS GasEx family contract drifted"
        )
    matches = [
        row
        for row in rows
        if all(
            str(row.get(key, "")) == value
            for key, value in SEABASS_GASEX_REQUIRED_FAMILY_ROW.items()
        )
    ]
    if len(matches) != 1:
        raise BCONOMADSeaBASSMetadataAuditError(
            "required SeaBASS GasEx family evidence is missing or ambiguous"
        )
    return matches[0]


def _require_clean_text(value: Any, *, label: str) -> str:
    text = str(value).strip()
    if not text or any(ord(character) < 32 for character in text):
        raise BCONOMADSeaBASSMetadataAuditError(f"invalid {label}")
    return text


def _iso_date(value: Any, *, label: str) -> str:
    text = str(value)
    try:
        parsed = date.fromisoformat(text)
    except ValueError as exc:
        raise BCONOMADSeaBASSMetadataAuditError(f"invalid {label}: {text}") from exc
    return parsed.isoformat()


def _validate_bco_identity(record: Mapping[str, Any], source_id: str) -> None:
    match = BCO_SOURCE_PATTERN.fullmatch(source_id)
    if match is None or record.get("provider") != "BCO-DMO":
        raise BCONOMADSeaBASSMetadataAuditError("invalid BCO-DMO source identity")
    accession = match.group(1)
    identifier_type = str(record.get("identifier_type", ""))
    identifier = str(record.get("persistent_identifier", ""))
    expected = {
        "BCO-DMO_LOD_URI": f"http://lod.bco-dmo.org/id/dataset/{accession}",
        "DOI": f"10.26008/1912/bco-dmo.{accession}.1",
    }
    if identifier_type not in expected or identifier != expected[identifier_type]:
        raise BCONOMADSeaBASSMetadataAuditError(
            f"BCO-DMO identifier mismatch for {source_id}"
        )
    if record.get("license_or_terms") != "CC-BY-4.0":
        raise BCONOMADSeaBASSMetadataAuditError(
            f"unexpected BCO-DMO license for {source_id}"
        )
    contract = BCO_IDENTITY_CONTRACTS.get(source_id)
    if contract is None or any(
        record.get(key) != value for key, value in contract.items()
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            f"BCO-DMO reviewed metadata contract drifted for {source_id}"
        )
    _iso_date(record.get("version_date"), label="BCO-DMO version date")


def _validate_special_identity(record: Mapping[str, Any], source_id: str) -> None:
    if source_id == "nomad_seabass_v2a":
        required = {
            "provider": "NASA_OBPG_NOMAD",
            "official_title": "NOMAD: NASA bio-Optical Marine Algorithm Dataset",
            "official_version": "2.a",
            "version_date": "2008-07-18",
            "identifier_type": "official_versioned_URL_no_dataset_DOI",
            "persistent_identifier": (
                "https://seabass.gsfc.nasa.gov/wiki/NOMAD/"
                "nomad_seabass_v2.a_2008200.txt"
            ),
            "citation_key": "WerdellBailey2005",
            "license_or_terms": "SeaBASS_Access_Policy_research_use_only",
            "citation_status": (
                "verified_existing_article_key_plus_contributor_and_SeaBASS_"
                "acknowledgment_required"
            ),
            "data_state": "current_download_label_on_official_NOMAD_page",
            "scientific_data_state": (
                "research_use_only_under_SeaBASS_access_policy"
            ),
            "responsible_creators": [
                "NASA Ocean Biology Processing Group",
                "individual data contributors",
            ],
            "source_family": "NASA_OBPG_NOMAD_compiled_SeaBASS_content",
            "family_basis": "official_NOMAD_page_declares_SeaBASS_source_content",
            "modeling_disposition": (
                "quarantined_pending_units_sentinel_resolution_sample_lineage_"
                "and_overlap_audit"
            ),
            "external_blind_disposition": "not_independent_of_SeaBASS_content",
        }
        if any(
            record.get(key) != value
            if isinstance(value, list)
            else str(record.get(key, "")) != value
            for key, value in required.items()
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                "NOMAD v2.a official identity mismatch"
            )
        _iso_date(record.get("version_date"), label="NOMAD version date")
        return
    if source_id == "seabass_local_archive":
        required = {
            "provider": "NASA_OBPG_SeaBASS",
            "official_title": (
                "SeaWiFS Bio-optical Archive and Storage System (SeaBASS) "
                "mixed local archive snapshot"
            ),
            "official_version": "dynamic_archive_no_single_version",
            "version_date": "not_available_for_local_snapshot",
            "identifier_type": (
                "mixed_experiment_DOIs_or_URLs_required_no_single_archive_identifier"
            ),
            "persistent_identifier": "https://seabass.gsfc.nasa.gov",
            "license_or_terms": (
                "SeaBASS_Access_Policy_no_single_CC_license_inferred"
            ),
            "citation_status": (
                "per_experiment_PI_DOI_or_URL_and_access_date_required"
            ),
            "data_state": "dynamic_archive_files_may_be_added_or_revised",
            "scientific_data_state": (
                "mixed_provider_submissions_requiring_per_experiment_mapping"
            ),
            "responsible_creators": ["original data contributors", "SeaBASS", "NASA"],
            "source_family": "SeaBASS_mixed_experiment_archive",
            "family_basis": "official_system_description_and_access_policy",
            "modeling_disposition": (
                "pending_experiment_PI_DOI_access_date_sample_lineage_units_"
                "qc_and_overlap_mapping"
            ),
            "external_blind_disposition": "not_a_single_independent_source",
        }
        if any(
            record.get(key) != value
            if isinstance(value, list)
            else str(record.get(key, "")) != value
            for key, value in required.items()
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                "SeaBASS mixed-archive identity mismatch"
            )
        return
    raise BCONOMADSeaBASSMetadataAuditError(f"unexpected special source: {source_id}")


def _evidence_contains(*, text: str, tokens: Sequence[str], label: str) -> None:
    normalized_tokens = [" ".join(token.split()) for token in tokens]
    missing = [token for token in normalized_tokens if token not in text]
    if missing:
        raise BCONOMADSeaBASSMetadataAuditError(
            f"official evidence does not support {label}: {missing[0]}"
        )


def _validate_official_evidence(
    *, config: Mapping[str, Any], evidence_texts: Mapping[str, Mapping[str, str]]
) -> None:
    records = config["records"]
    record_ids = {str(record["source_id"]) for record in records}
    if set(evidence_texts) != record_ids:
        raise BCONOMADSeaBASSMetadataAuditError(
            "official evidence does not cover the complete source set"
        )
    bco_state_tokens = {
        "bco_dmo_3291": "Validated Final no updates expected",
        "bco_dmo_3296": "Validated Final with updates expected",
        "bco_dmo_3869": "Validated Final no updates expected",
        "bco_dmo_820932": "This dataset has not been validated Preliminary and in progress",
        "bco_dmo_908572": "Validated Final no updates expected",
        "bco_dmo_921060": "Validated Final no updates expected",
        "bco_dmo_927300": "Validated Final no updates expected",
    }
    for record in records:
        source_id = str(record["source_id"])
        source_evidence = evidence_texts[source_id]
        if source_id.startswith("bco_dmo_"):
            if set(source_evidence) != {"official_dataset_landing"}:
                raise BCONOMADSeaBASSMetadataAuditError(
                    f"unexpected BCO-DMO evidence roles for {source_id}"
                )
            tokens = [
                str(record["official_title"]),
                f"Version {record['official_version']}",
                str(record["version_date"]),
                str(record["persistent_identifier"]),
                "CC-BY-4.0",
                bco_state_tokens[source_id],
                *[str(value) for value in record["responsible_creators"]],
            ]
            if source_id == "bco_dmo_3869":
                tokens.extend(
                    [
                        'CDOM data will be, unfortunately, sent as "preliminary"',
                        "absolute magnitudes are suspect",
                    ]
                )
            if source_id == "bco_dmo_820932":
                tokens.append("access to optical data table is pending")
            _evidence_contains(
                text=source_evidence["official_dataset_landing"],
                tokens=tokens,
                label=source_id,
            )
            continue
        if source_id == "nomad_seabass_v2a":
            if set(source_evidence) != {
                "official_dataset_landing_and_use_policy"
            }:
                raise BCONOMADSeaBASSMetadataAuditError(
                    "unexpected NOMAD evidence roles"
                )
            _evidence_contains(
                text=source_evidence["official_dataset_landing_and_use_policy"],
                tokens=[
                    "NOMAD: NASA bio-Optical Marine Algorithm Dataset",
                    "version 2.a",
                    "18 July, 2008",
                    "research uses only",
                    "compiled by the NASA Ocean Biology Processing Group",
                    "Source bio-optical data are available online via a suite of SeaBASS",
                    "ACKNOWLEDGE BOTH THE INDIVIDUAL DATA CONTRIBUTORS AND SEABASS",
                ],
                label=source_id,
            )
            continue
        if set(source_evidence) != {
            "official_system_description",
            "official_access_and_citation_policy",
        }:
            raise BCONOMADSeaBASSMetadataAuditError(
                "unexpected SeaBASS evidence roles"
            )
        _evidence_contains(
            text=source_evidence["official_system_description"],
            tokens=[
                "Ocean Biology Processing Group",
                "maintains a local repository",
                "relational database management system",
            ],
            label="SeaBASS system description",
        )
        _evidence_contains(
            text=source_evidence["official_access_and_citation_policy"],
            tokens=[
                "original data contributors and SeaBASS",
                "datasets are not necessarily static",
                "date accessed",
                "data files may be revised",
            ],
            label="SeaBASS access policy",
        )


def _validate_records(
    config: Mapping[str, Any], local_rows: Sequence[Mapping[str, str]]
) -> list[dict[str, Any]]:
    records = config.get("records")
    if not isinstance(records, list):
        raise BCONOMADSeaBASSMetadataAuditError("metadata records are missing")
    expected = config["expected_counts"]
    if len(records) != int(expected["sources"]):
        raise BCONOMADSeaBASSMetadataAuditError("metadata record count mismatch")
    requested_ids = {
        str(record.get("source_id", ""))
        for record in records
        if isinstance(record, Mapping)
    }
    if len(requested_ids) != len(records):
        raise BCONOMADSeaBASSMetadataAuditError("duplicate or invalid source record")
    selected_local_rows = [
        row
        for row in local_rows
        if str(row.get("source_id", "")) in requested_ids
    ]
    local_by_id = {
        str(row["source_id"]): row
        for row in selected_local_rows
    }
    if len(local_by_id) != len(selected_local_rows):
        raise BCONOMADSeaBASSMetadataAuditError(
            "duplicate frozen local source-summary row"
        )
    if set(local_by_id) != requested_ids:
        raise BCONOMADSeaBASSMetadataAuditError(
            "official overlay does not reconcile to the frozen local source set"
        )
    local_provider_expected = {
        **{source_id: "BCO-DMO" for source_id in requested_ids if source_id.startswith("bco_dmo_")},
        "nomad_seabass_v2a": "pending_verification",
        "seabass_local_archive": "SeaBASS",
    }
    normalized: list[dict[str, Any]] = []
    proposed_keys: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise BCONOMADSeaBASSMetadataAuditError("non-object source record")
        source_id = str(record.get("source_id", ""))
        if source_id.startswith("bco_dmo_"):
            _validate_bco_identity(record, source_id)
        elif source_id in SPECIAL_SOURCE_IDS:
            _validate_special_identity(record, source_id)
        else:
            raise BCONOMADSeaBASSMetadataAuditError(
                f"unexpected source identity: {source_id}"
            )
        title = _require_clean_text(record.get("official_title"), label="official title")
        creators = record.get("responsible_creators")
        if (
            not isinstance(creators, list)
            or not creators
            or any(
                not isinstance(value, str)
                or not _require_clean_text(value, label="creator")
                for value in creators
            )
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                f"invalid creator list for {source_id}"
            )
        proposed_key = str(record.get("proposed_bib_key", ""))
        if proposed_key:
            if KEY_PATTERN.fullmatch(proposed_key) is None or proposed_key in proposed_keys:
                raise BCONOMADSeaBASSMetadataAuditError(
                    "invalid or duplicate proposed BibTeX key"
                )
            proposed_keys.add(proposed_key)
        citation_key = str(record.get("citation_key", ""))
        if citation_key and KEY_PATTERN.fullmatch(citation_key) is None:
            raise BCONOMADSeaBASSMetadataAuditError("invalid active citation key")
        external_blind_disposition = _require_clean_text(
            record.get("external_blind_disposition"),
            label="external blind disposition",
        )
        if (
            source_id == "bco_dmo_927300"
            and external_blind_disposition
            != "permanently_excluded_from_E16_and_independent_external_evidence"
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                "BCO-DMO 927300 permanent E16 exclusion drifted"
            )
        modeling_disposition = _require_clean_text(
            record.get("modeling_disposition"), label="modeling disposition"
        )
        if (
            source_id == "bco_dmo_927300"
            and modeling_disposition
            != "quarantined_training_candidate_pending_sample_audit"
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                "BCO-DMO 927300 modeling role drifted"
            )
        incident_ids = record.get("incident_ids", [])
        if not isinstance(incident_ids, list) or any(
            not isinstance(value, str)
            or not _require_clean_text(value, label="incident id")
            for value in incident_ids
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                f"invalid incident IDs for {source_id}"
            )
        incident_authority_sha256 = str(
            record.get("incident_authority_config_sha256", "")
        )
        if source_id == "bco_dmo_820932":
            if incident_ids != [
                "preliminary_bco_820932_headerless_first_record_exposure_20260714"
            ] or incident_authority_sha256 != config["target_structure_authority"][
                "config_sha256"
            ]:
                raise BCONOMADSeaBASSMetadataAuditError(
                    "BCO-DMO 820932 incident authority drifted"
                )
        elif incident_ids or incident_authority_sha256:
            raise BCONOMADSeaBASSMetadataAuditError(
                f"unexpected incident authority for {source_id}"
            )
        local = local_by_id[source_id]
        integers = {
            key: int(record.get(key, -1))
            for key in (
                "parent_files",
                "parent_bytes",
                "metadata_only_files",
                "registered_header_anomalies",
                "registered_pre_final_target_access_incident_members",
            )
        }
        local_checks = {
            "parent_files": int(local["parent_files"]),
            "parent_bytes": int(local["parent_bytes"]),
            "metadata_only_files": int(local["metadata_only_files"]),
            "registered_header_anomalies": int(local["registered_header_anomalies"]),
            "registered_pre_final_target_access_incident_members": int(
                local["registered_pre_final_target_access_incident_members"]
            ),
        }
        if integers != local_checks or local["provider"] != local_provider_expected[source_id]:
            raise BCONOMADSeaBASSMetadataAuditError(
                f"local source accounting mismatch for {source_id}"
            )
        landing_page = (
            str(config["official_endpoints"]["bco_dmo_landing_template"]).format(
                accession=source_id.removeprefix("bco_dmo_")
            )
            if source_id.startswith("bco_dmo_")
            else str(
                config["official_endpoints"][
                    "nomad_landing"
                    if source_id == "nomad_seabass_v2a"
                    else "seabass_system"
                ]
            )
        )
        normalized.append(
            {
                "source_id": source_id,
                "provider": record["provider"],
                "official_title": title,
                "official_version": _require_clean_text(
                    record.get("official_version"), label="official version"
                ),
                "version_date": str(record["version_date"]),
                "identifier_type": _require_clean_text(
                    record.get("identifier_type"), label="identifier type"
                ),
                "persistent_identifier": _require_clean_text(
                    record.get("persistent_identifier"),
                    label="persistent identifier",
                ),
                "landing_page": landing_page,
                "data_state": _require_clean_text(record.get("data_state"), label="data state"),
                "scientific_data_state": _require_clean_text(
                    record.get("scientific_data_state"), label="scientific data state"
                ),
                "responsible_creators": json.dumps(creators, ensure_ascii=False),
                "license_or_terms": _require_clean_text(
                    record.get("license_or_terms"), label="license or terms"
                ),
                "citation_status": _require_clean_text(
                    record.get("citation_status"), label="citation status"
                ),
                "citation_key": citation_key,
                "proposed_bib_key": proposed_key,
                "source_family": _require_clean_text(
                    record.get("source_family"), label="source family"
                ),
                "family_basis": _require_clean_text(
                    record.get("family_basis"), label="family basis"
                ),
                **integers,
                "incident_ids": json.dumps(incident_ids),
                "incident_authority_config_sha256": incident_authority_sha256,
                "modeling_disposition": modeling_disposition,
                "external_blind_disposition": external_blind_disposition,
                "approved_for_modeling": False,
                "formal_split_authority": False,
            }
        )
    normalized.sort(key=lambda row: row["source_id"])
    actual = {
        "sources": len(normalized),
        "parent_files": sum(row["parent_files"] for row in normalized),
        "parent_bytes": sum(row["parent_bytes"] for row in normalized),
        "bco_dmo_sources": sum(row["provider"] == "BCO-DMO" for row in normalized),
        "bco_dmo_doi_sources": sum(
            row["provider"] == "BCO-DMO" and row["identifier_type"] == "DOI"
            for row in normalized
        ),
        "bco_dmo_lod_sources": sum(
            row["provider"] == "BCO-DMO"
            and row["identifier_type"] == "BCO-DMO_LOD_URI"
            for row in normalized
        ),
        "bco_dmo_cc_by_4_0_sources": sum(
            row["provider"] == "BCO-DMO"
            and row["license_or_terms"] == "CC-BY-4.0"
            for row in normalized
        ),
        "nomad_sources": sum(
            row["source_id"] == "nomad_seabass_v2a" for row in normalized
        ),
        "seabass_archive_sources": sum(
            row["source_id"] == "seabass_local_archive" for row in normalized
        ),
        "provider_version_declared_sources": sum(
            row["official_version"] != "dynamic_archive_no_single_version"
            for row in normalized
        ),
        "active_citation_key_sources": sum(bool(row["citation_key"]) for row in normalized),
        "bibliography_entries_added_in_this_step": 0,
        "metadata_only_files": sum(row["metadata_only_files"] for row in normalized),
        "registered_header_anomalies": sum(
            row["registered_header_anomalies"] for row in normalized
        ),
        "registered_pre_final_target_access_incident_members": sum(
            row["registered_pre_final_target_access_incident_members"]
            for row in normalized
        ),
        "e16_permanently_excluded_sources": sum(
            row["external_blind_disposition"]
            == "permanently_excluded_from_E16_and_independent_external_evidence"
            for row in normalized
        ),
    }
    if any(actual[key] != int(value) for key, value in expected.items()):
        raise BCONOMADSeaBASSMetadataAuditError(
            "BCO/NOMAD/SeaBASS aggregate contract mismatch"
        )
    return normalized


def _validate_relations_and_groups(
    config: Mapping[str, Any], source_rows: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    source_ids = {str(row["source_id"]) for row in source_rows}
    relations: list[dict[str, Any]] = []
    relation_pairs: set[frozenset[str]] = set()
    seen_relations: set[tuple[str, str, str]] = set()
    for relation in config.get("cross_source_relations", []):
        source_id = str(relation.get("source_id", ""))
        related_source_id = str(relation.get("related_source_id", ""))
        relation_type = _require_clean_text(
            relation.get("relation"), label="cross-source relation"
        )
        triple = (source_id, relation_type, related_source_id)
        if (
            source_id not in source_ids
            or related_source_id not in source_ids
            or source_id == related_source_id
            or triple in seen_relations
        ):
            raise BCONOMADSeaBASSMetadataAuditError("invalid cross-source relation")
        seen_relations.add(triple)
        relation_pairs.add(frozenset((source_id, related_source_id)))
        relations.append(
            {
                "source_id": source_id,
                "relation": relation_type,
                "related_source_id": related_source_id,
                "basis": _require_clean_text(
                    relation.get("basis"), label="relation basis"
                ),
                "split_separation_allowed": False,
                "formal_split_authority": False,
            }
        )
    required_relations = {
        (
            "nomad_seabass_v2a",
            "compiled_from_SeaBASS_source_content",
            "seabass_local_archive",
            "official_NOMAD_page",
        ),
        (
            "bco_dmo_3291",
            "same_SO_GasEx_cruise_family_present_in_SeaBASS",
            "seabass_local_archive",
            "official_project_cruise_and_frozen_SeaBASS_header_metadata",
        ),
    }
    configured_relations = {
        (
            str(row["source_id"]),
            str(row["relation"]),
            str(row["related_source_id"]),
            str(row["basis"]),
        )
        for row in relations
    }
    if (
        len(relations) != len(configured_relations)
        or configured_relations != required_relations
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            "required NOMAD/SeaBASS or SO-GasEx relation drifted"
        )
    groups: list[dict[str, Any]] = []
    group_ids: set[str] = set()
    group_pairs: set[frozenset[str]] = set()
    adjacency = {source_id: set() for source_id in source_ids}
    for group in config.get("mandatory_grouping_strata", []):
        group_id = _require_clean_text(group.get("group_id"), label="group id")
        members = [str(value) for value in group.get("members", [])]
        if (
            group_id in group_ids
            or len(members) < 2
            or len(members) != len(set(members))
            or not set(members).issubset(source_ids)
        ):
            raise BCONOMADSeaBASSMetadataAuditError(
                "invalid mandatory grouping stratum"
            )
        group_ids.add(group_id)
        for index, left in enumerate(members):
            for right in members[index + 1 :]:
                adjacency[left].add(right)
                adjacency[right].add(left)
                group_pairs.add(frozenset((left, right)))
        groups.append(
            {
                "group_id": group_id,
                "basis": _require_clean_text(
                    group.get("basis"), label="group basis"
                ),
                "member_count": len(members),
                "members": json.dumps(sorted(members)),
                "formal_split_authority": False,
                "separation_blocked_pending_sample_level_overlap_audit": True,
            }
        )
    required_groups = {
        (
            "nomad_seabass_content_family",
            "NOMAD_is_compiled_from_SeaBASS_source_content_and_is_not_independent",
            ("nomad_seabass_v2a", "seabass_local_archive"),
        ),
        (
            "sogasex_bco_seabass_family",
            (
                "BCO-DMO_3291_and_SeaBASS_contain_the_same_SO_GasEx_"
                "RB-08-02_source_family"
            ),
            ("bco_dmo_3291", "seabass_local_archive"),
        ),
        (
            "bco_927300_seabass_nomad_training_leakage_family",
            (
                "project_conservative_governance_requires_927300_SeaBASS_and_"
                "NOMAD_in_one_candidate_leakage_component_without_asserting_a_"
                "new_provider_relation"
            ),
            (
                "bco_dmo_927300",
                "nomad_seabass_v2a",
                "seabass_local_archive",
            ),
        ),
    }
    configured_groups = {
        (
            str(row["group_id"]),
            str(row["basis"]),
            tuple(json.loads(str(row["members"]))),
        )
        for row in groups
    }
    if len(groups) != len(configured_groups) or configured_groups != required_groups:
        raise BCONOMADSeaBASSMetadataAuditError(
            "required NOMAD/SeaBASS or SO-GasEx grouping drifted"
        )
    if not relation_pairs.issubset(group_pairs):
        raise BCONOMADSeaBASSMetadataAuditError(
            "cross-source relation lacks a mandatory grouping stratum"
        )
    components: list[dict[str, Any]] = []
    seen: set[str] = set()
    for start in sorted(source_ids):
        if start in seen:
            continue
        stack = [start]
        component: set[str] = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(sorted(adjacency[current] - component, reverse=True))
        seen.update(component)
        members = sorted(component)
        components.append(
            {
                "component_id_sha256": _json_sha(members),
                "source_count": len(members),
                "members": json.dumps(members),
                "status": "candidate_split_component_not_frozen",
                "formal_split_authority": False,
            }
        )
    relations.sort(
        key=lambda row: (
            row["source_id"],
            row["relation"],
            row["related_source_id"],
        )
    )
    groups.sort(key=lambda row: row["group_id"])
    components.sort(key=lambda row: (row["source_count"], row["members"]))
    return relations, groups, components


def _validate_e16(
    config: Mapping[str, Any],
    source_rows: Sequence[Mapping[str, Any]],
    component_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    governance = config.get("e16_governance")
    required = {
        "source_id": "bco_dmo_927300",
        "eligibility_status": (
            "permanently_excluded_from_E16_and_independent_external_evidence"
        ),
        "v2_training_candidate_status": (
            "quarantined_training_candidate_pending_sample_audit"
        ),
        "external_blind_or_independent_evidence_allowed": False,
        "e16_evaluator_may_be_built_or_run": False,
        "tested_hash_bound_sample_audit_gate_required_before_training_target_read": True,
        "eligible_nonduplicate_records_may_enter_candidate_model_view_after_sample_audit": True,
        "duplicate_or_semantically_unresolved_records_require_line_exclusion_or_quarantine": True,
        "required_candidate_leakage_component_members": [
            "bco_dmo_927300",
            "nomad_seabass_v2a",
            "seabass_local_archive",
        ],
        "formal_partition_separation_allowed": False,
        "e16_status": "waiting_for_genuinely_new_external_dataset",
        "current_metadata_audit_target_values_read": False,
    }
    if (
        not isinstance(governance, Mapping)
        or set(governance) != set(required)
        or any(governance.get(key) != value for key, value in required.items())
    ):
        raise BCONOMADSeaBASSMetadataAuditError("unsafe or incomplete E16 governance")
    source = next(
        (row for row in source_rows if row["source_id"] == "bco_dmo_927300"),
        None,
    )
    if (
        source is None
        or source["external_blind_disposition"]
        != governance["eligibility_status"]
        or source["modeling_disposition"]
        != governance["v2_training_candidate_status"]
        or source["approved_for_modeling"] is not False
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            "BCO-DMO 927300 source and E16 governance disagree"
        )
    required_members = set(governance["required_candidate_leakage_component_members"])
    matching_components = [
        row
        for row in component_rows
        if "bco_dmo_927300" in set(json.loads(str(row["members"])))
    ]
    if (
        len(matching_components) != 1
        or not required_members.issubset(
            set(json.loads(str(matching_components[0]["members"])))
        )
        or matching_components[0]["formal_split_authority"] is not False
    ):
        raise BCONOMADSeaBASSMetadataAuditError(
            "BCO-DMO 927300 candidate leakage component drifted"
        )
    return dict(governance)


def _provider_statistics(
    source_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    providers = sorted({str(row["provider"]) for row in source_rows})
    rows: list[dict[str, Any]] = []
    for provider in providers:
        selected = [row for row in source_rows if row["provider"] == provider]
        rows.append(
            {
                "provider": provider,
                "sources": len(selected),
                "parent_files": sum(int(row["parent_files"]) for row in selected),
                "parent_bytes": sum(int(row["parent_bytes"]) for row in selected),
                "metadata_only_files": sum(
                    int(row["metadata_only_files"]) for row in selected
                ),
                "registered_header_anomalies": sum(
                    int(row["registered_header_anomalies"]) for row in selected
                ),
                "registered_pre_final_target_access_incident_members": sum(
                    int(row["registered_pre_final_target_access_incident_members"])
                    for row in selected
                ),
                "approved_for_modeling_sources": 0,
            }
        )
    return rows


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_csv(
    path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def _spreadsheet_safe(value: Any) -> Any:
    if isinstance(value, str):
        candidate = value.lstrip(" \t\r\n")
        if candidate.startswith(("=", "+", "-", "@")):
            return "'" + value
    return value


def _safe_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: _spreadsheet_safe(value) for key, value in row.items()}
        for row in rows
    ]


def _write_artifacts(
    *,
    output_dir: Path,
    source_rows: Sequence[Mapping[str, Any]],
    statistic_rows: Sequence[Mapping[str, Any]],
    relation_rows: Sequence[Mapping[str, Any]],
    group_rows: Sequence[Mapping[str, Any]],
    component_rows: Sequence[Mapping[str, Any]],
    e16_governance: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> None:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.with_name(f".{output_dir.name}.staging-{os.getpid()}")
    if output_dir.exists() or staging.exists():
        raise BCONOMADSeaBASSMetadataAuditError(
            "refusing to overwrite metadata audit output"
        )
    staging.mkdir()
    try:
        paths = {
            "source_summary": (
                staging / "bco_nomad_seabass_official_metadata_summary.csv"
            ),
            "source_statistics": (
                staging / "bco_nomad_seabass_source_statistics.csv"
            ),
            "relations": staging / "bco_nomad_seabass_source_relations.csv",
            "groups": (
                staging / "bco_nomad_seabass_mandatory_grouping_strata.csv"
            ),
            "components": (
                staging / "bco_nomad_seabass_candidate_split_components.csv"
            ),
            "e16_governance": staging / "bco_927300_e16_governance.json",
            "findings": staging / "findings.csv",
            "manifest": (
                staging / "bco_nomad_seabass_metadata_audit_manifest.json"
            ),
        }
        for key, rows in (
            ("source_summary", source_rows),
            ("source_statistics", statistic_rows),
            ("relations", relation_rows),
            ("groups", group_rows),
            ("components", component_rows),
        ):
            safe = _safe_rows(rows)
            if not safe:
                raise BCONOMADSeaBASSMetadataAuditError(
                    f"required output table is empty: {key}"
                )
            _write_csv(paths[key], safe, list(safe[0]))
        _write_json(paths["e16_governance"], e16_governance)
        _write_csv(paths["findings"], [], ["severity", "kind", "detail"])
        artifacts = {
            key: {"path": path.name, "sha256": _sha256(path)}
            for key, path in paths.items()
            if key != "manifest"
        }
        _write_json(paths["manifest"], {**manifest, "artifacts": artifacts})
        staging.replace(output_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def run_bco_nomad_seabass_metadata_audit(
    *,
    config_path: Path,
    target_structure_dir: Path,
    official_evidence_dir: Path,
    seabass_metadata_dir: Path,
    output_dir: Path,
    implementation_path: Path,
) -> dict[str, Any]:
    """Validate official metadata without opening a candidate target parent."""

    config = _load_yaml(config_path)
    _validate_safety(config)
    local_rows, target_manifest = _load_target_summary(
        config=config, target_structure_dir=target_structure_dir
    )
    evidence_texts, evidence_manifest = _load_official_evidence(
        config=config, official_evidence_dir=official_evidence_dir
    )
    _load_seabass_family_evidence(
        config=config, seabass_metadata_dir=seabass_metadata_dir
    )
    _validate_official_evidence(config=config, evidence_texts=evidence_texts)
    source_rows = _validate_records(config, local_rows)
    relation_rows, group_rows, component_rows = _validate_relations_and_groups(
        config, source_rows
    )
    e16_governance = _validate_e16(config, source_rows, component_rows)
    statistic_rows = _provider_statistics(source_rows)
    component_sizes = Counter(int(row["source_count"]) for row in component_rows)
    manifest = {
        "schema_version": 1,
        "review_id": config["review_id"],
        "status": "verified_hash_bound_official_metadata_only",
        "config_sha256": _sha256(config_path),
        "implementation_sha256": _sha256(implementation_path),
        "target_structure_manifest_sha256": config["target_structure_authority"][
            "manifest_sha256"
        ],
        "target_source_summary_sha256": config["target_structure_authority"][
            "source_summary_sha256"
        ],
        "target_inventory_fingerprint": target_manifest["inventory_fingerprint"],
        "official_evidence_manifest_sha256": config["official_evidence_authority"][
            "manifest_sha256"
        ],
        "official_evidence_captured_at_utc": evidence_manifest["captured_at_utc"],
        "seabass_family_manifest_sha256": config["seabass_family_authority"][
            "manifest_sha256"
        ],
        "seabass_source_families_sha256": config["seabass_family_authority"][
            "source_families_sha256"
        ],
        "metadata_checked_at_utc": str(config["metadata_checked_at_utc"]),
        "counts": {
            **{key: int(value) for key, value in config["expected_counts"].items()},
            "provider_statistics_rows": len(statistic_rows),
            "official_evidence_snapshots": len(
                config["official_evidence_authority"]["snapshots"]
            ),
            "cross_source_relations": len(relation_rows),
            "mandatory_grouping_strata": len(group_rows),
            "candidate_split_components": len(component_rows),
            "multi_source_candidate_split_components": sum(
                int(row["source_count"]) > 1 for row in component_rows
            ),
            "component_size_distribution": dict(sorted(component_sizes.items())),
            "findings": 0,
            "blocking_findings": 0,
        },
        "declarations": {
            "official_identity_version_rights_and_family_metadata_reviewed": True,
            "official_web_evidence_snapshot_hashes_verified": True,
            "seabass_gasex_family_row_hash_authority_verified": True,
            "source_level_statistics_generated": True,
            "local_snapshot_equivalence_to_current_provider_content_proven": False,
            "local_retrieval_timestamps_complete": False,
            "bibliography_entries_added": False,
            "proposed_bib_keys_are_active_citation_keys": False,
            "nomad_and_seabass_treated_as_independent_sources": False,
            "e16_927300_external_blind_eligible": False,
            "e16_927300_independent_external_evidence_allowed": False,
            "e16_927300_evaluator_may_be_built_or_run": False,
            "bco_dmo_927300_v2_training_candidate_status": (
                "quarantined_training_candidate_pending_sample_audit"
            ),
            "bco_dmo_927300_training_target_read_requires_tested_hash_bound_sample_audit_gate": True,
            "bco_dmo_927300_seabass_nomad_candidate_component_frozen": True,
            "target_parent_files_opened": False,
            "target_data_rows_parsed": False,
            "target_values_read": False,
            "files_moved_or_deleted": False,
            "approved_for_modeling": False,
            "formal_split_authority_created": False,
            "external_blind_authority_created": False,
            "scientific_resolution_changed": False,
            "network_access_during_validation": False,
        },
        "unresolved_boundaries": list(config["unresolved_boundaries"]),
    }
    _write_artifacts(
        output_dir=output_dir,
        source_rows=source_rows,
        statistic_rows=statistic_rows,
        relation_rows=relation_rows,
        group_rows=group_rows,
        component_rows=component_rows,
        e16_governance=e16_governance,
        manifest=manifest,
    )
    return _load_json(output_dir / "bco_nomad_seabass_metadata_audit_manifest.json")


__all__ = [
    "BCONOMADSeaBASSMetadataAuditError",
    "run_bco_nomad_seabass_metadata_audit",
]
