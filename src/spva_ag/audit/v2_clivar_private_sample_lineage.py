"""Hash-bound private CLIVAR workbook gate and sample-lineage audit.

The module never serializes workbook target values.  It records private row and
cell locators, metadata, value classes, digests used for duplicate detection,
and aggregate reconciliation only in a fresh ignored/local authority root.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import re
import secrets
import shutil
import stat
import subprocess
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterable, Mapping, Sequence

import yaml
import pyarrow.parquet as pq
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from spva_ag.audit import v2_sample_audit_core as sample_core


class ClivarPrivateSampleAuditError(RuntimeError):
    """Raised when a private-source authority, gate, or reconciliation is unsafe."""


@dataclass
class VerifiedWorkbookGate:
    """Workbook and handle that survived the complete target-access gate."""

    handle: BinaryIO
    workbook: Any
    structure: dict[str, Any]
    source_path: Path
    stat_before: os.stat_result


_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_FORMULA_PREFIX = "="


def _sha256(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    return sample_core.sha256_path(path, chunk_bytes=chunk_bytes)


def _json_sha(payload: Any) -> str:
    return sample_core.json_sha(payload)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    fields: Sequence[str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ClivarPrivateSampleAuditError(f"invalid YAML authority: {path.name}")
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ClivarPrivateSampleAuditError(f"invalid JSON authority: {path.name}")
    return payload


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _exact_mapping(
    payload: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    label: str,
) -> None:
    if dict(payload) != dict(expected):
        raise ClivarPrivateSampleAuditError(f"{label} policy changed")


def _validate_config(config: Mapping[str, Any], *, mode: str) -> None:
    if config.get("source_id") != "clivar_doc_20220722":
        raise ClivarPrivateSampleAuditError("CLIVAR source scope changed")
    if config.get("source_root_alias") != "source_raw":
        raise ClivarPrivateSampleAuditError("CLIVAR source root alias changed")
    if config.get("workbook_relative_path") != ("clivar/Clivar_DOC_20220722.xlsx"):
        raise ClivarPrivateSampleAuditError("CLIVAR workbook path changed")
    if (
        config.get("workbook_bytes") != 34_409_480
        or config.get("workbook_sha256")
        != "b340dad0f212fcccfb1612e6ca0ea6e1bc44ea388dc790da5248f860efe28ef7"
    ):
        raise ClivarPrivateSampleAuditError("CLIVAR workbook identity changed")
    _exact_mapping(
        config.get("private_source_policy", {}),
        {
            "public_availability": False,
            "retrieval_method": "direct_private_transfer_from_provider",
            "persistent_identifier": "unavailable_private_dataset",
            "license_or_terms": (
                "private_research_use_permission_pending_hash_bound_evidence"
            ),
            "citation_or_acknowledgement": (
                "pending_provider_or_transfer_instructions"
            ),
            "modeling_disposition": (
                "quarantined_training_candidate_pending_sample_audit"
            ),
            "approved_for_modeling": False,
            "raw_data_public_release_allowed": False,
            "aggregate_reporting_requires_authorization": True,
        },
        label="private source",
    )
    _exact_mapping(
        config.get("target_access_gate", {}),
        {
            "purpose": (
                "private_candidate_sample_lineage_units_QC_duplicates_leakage_"
                "and_v1_reconciliation"
            ),
            "target_values_may_be_read_after_gate": True,
            "same_open_handle_size_and_sha256_required": True,
            "root_containment_required": True,
            "symlink_reparse_and_hardlink_rejected": True,
            "workbook_container_sheet_header_dimension_signature_required": True,
            "raw_target_values_may_be_persisted": False,
            "target_derived_predictors_may_be_persisted": False,
            "files_may_be_moved_deleted_or_modified": False,
            "formal_split_authority_may_be_created": False,
            "training_may_begin": False,
            "approved_for_modeling_after_pass": False,
            "e16_scope": False,
        },
        label="target access gate",
    )
    firewall = config.get("predictor_firewall", {})
    if firewall.get("permitted_role") != "target_observation_only" or set(
        firewall.get("forbidden_predictor_fields", [])
    ) != {
        "measured_absorption_spectra",
        "DOC",
        "ag275",
        "ag380",
        "S275-295",
        "S380-443",
        "any_absorption_summary",
        "any_spectral_slope",
        "any_target_derived_field",
    }:
        raise ClivarPrivateSampleAuditError("target-derived predictor firewall changed")
    if config.get("target_grid") != {
        "minimum_nm": 275,
        "maximum_nm": 500,
        "step_nm": 1,
        "expected_columns": 226,
        "interpolation_allowed": False,
        "extrapolation_allowed": False,
    }:
        raise ClivarPrivateSampleAuditError("CLIVAR target grid changed")
    overlap = config.get("overlap_authorities", {})
    if (
        set(overlap.get("required_component_members", []))
        != {
            "clivar_doc_20220722",
            "seabass_local_archive",
            "nomad_seabass_v2a",
            "bco_dmo_3291",
            "bco_dmo_927300",
        }
        or overlap.get("formal_split_authority") is not False
        or overlap.get("cross_formal_partition_allowed") is not False
    ):
        raise ClivarPrivateSampleAuditError("CLIVAR leakage component policy changed")
    evidence = config.get("private_evidence_contract", {})
    for key in (
        "email_body_may_be_tracked",
        "private_contact_details_may_be_tracked",
        "absolute_paths_may_be_tracked",
    ):
        if evidence.get(key) is not False:
            raise ClivarPrivateSampleAuditError(
                f"unsafe private evidence policy: {key}"
            )
    if (
        evidence.get("private_value_digest_key_name") != "private_value_digest_key.bin"
        or evidence.get("private_value_digest_key_bytes") != 32
    ):
        raise ClivarPrivateSampleAuditError("private target digest-key policy changed")
    key_sha = str(evidence.get("expected_private_value_digest_key_sha256", ""))
    if mode == "audit" and not re.fullmatch(r"[0-9a-f]{64}", key_sha):
        raise ClivarPrivateSampleAuditError("private target digest key is not frozen")
    if (
        mode == "probe"
        and key_sha != "pending_local_generation"
        and not re.fullmatch(r"[0-9a-f]{64}", key_sha)
    ):
        raise ClivarPrivateSampleAuditError(
            "private target digest key contract is invalid"
        )
    contract = config.get("workbook_contract", {})
    for key, expected in {
        "workbook_format": "xlsx_ooxml",
        "macro_content_allowed": False,
        "external_links_allowed": False,
        "encrypted_members_allowed": False,
        "maximum_member_uncompressed_bytes": 268_435_456,
        "maximum_total_uncompressed_bytes": 268_435_456,
        "maximum_compression_ratio": 1000,
        "expected_epoch": "1899-12-30 00:00:00",
        "expected_calculation_mode": "unavailable",
        "target_sheet_name": "Sheet1",
        "excluded_sheet_names": ["Sheet2"],
    }.items():
        if contract.get(key) != expected:
            raise ClivarPrivateSampleAuditError(f"workbook contract changed: {key}")
    _exact_mapping(
        contract.get("source_field_coordinates", {}),
        {
            "filename": "A",
            "date": "B",
            "time": "C",
            "station": "D",
            "latitude": "E",
            "longitude": "F",
            "primary_depth": "G",
            "bottle_primary": "H",
            "salinity_primary": "I",
            "cruise": "J",
            "bottle_secondary": "K",
            "pressure_auxiliary": "L",
            "depth_auxiliary": "M",
            "temperature": "N",
            "theta": "O",
            "salinity_secondary": "P",
        },
        label="workbook source field coordinates",
    )
    _exact_mapping(
        contract.get("duplicate_header_policy", {}),
        {
            "header": "depth",
            "primary_coordinate": "G",
            "auxiliary_coordinate": "M",
            "auxiliary_role": (
                "unresolved_matched_or_derived_depth_never_silently_substituted"
            ),
        },
        label="duplicate depth header",
    )
    _exact_mapping(
        contract.get("native_wavelength_support", {}),
        {
            "minimum_nm": 275,
            "maximum_nm": 729,
            "step_nm": 1,
            "expected_columns": 455,
            "first_column": "AC",
            "last_column": "RO",
        },
        label="native wavelength support",
    )
    expected_sheets = [
        {
            "name": "Sheet1",
            "state": "visible",
            "role": "target_data",
            "header_row": 1,
            "max_row": 7083,
            "max_column": 483,
            "dimension": "A1:RO7083",
            "headers_sha256": (
                "d9ad710c2e3cf4f3e47c000908773b31509a3b16273db3d22fb7fe8e600a34af"
            ),
            "blank_header_count": 0,
            "duplicate_header_count": 1,
        },
        {
            "name": "Sheet2",
            "state": "visible",
            "role": "excluded_non_target_support_sheet",
            "header_row": 1,
            "max_row": 7090,
            "max_column": 5,
            "dimension": "A1:E7090",
            "headers_sha256": (
                "b02b686cb0b9a6b1998ba9d0b816ca3d3bb04b56336f0d2a816c915ed53910fc"
            ),
            "blank_header_count": 0,
            "duplicate_header_count": 0,
        },
    ]
    if contract.get("sheets") != expected_sheets:
        raise ClivarPrivateSampleAuditError("frozen workbook sheet contract changed")
    if mode == "probe":
        if contract.get("status") not in {"probe_pending", "frozen_verified"}:
            raise ClivarPrivateSampleAuditError("workbook probe status changed")
    elif contract.get("status") != "frozen_verified":
        raise ClivarPrivateSampleAuditError("workbook contract is not frozen")


def _path_has_reparse_or_link(path: Path) -> bool:
    details = path.lstat()
    return stat.S_ISLNK(details.st_mode) or bool(
        getattr(details, "st_file_attributes", 0) & _REPARSE_POINT
    )


def _resolve_registered_file(
    *,
    root: Path,
    relative_path: str,
    reject_hardlink: bool = True,
) -> Path:
    pure = PurePosixPath(relative_path)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ClivarPrivateSampleAuditError("registered path is not portable")
    if _path_has_reparse_or_link(root):
        raise ClivarPrivateSampleAuditError("source root is a link or reparse point")
    root = root.resolve(strict=True)
    candidate = root.joinpath(*pure.parts)
    current = root
    for part in pure.parts:
        current = current / part
        if not current.exists():
            raise ClivarPrivateSampleAuditError("registered source file is missing")
        if _path_has_reparse_or_link(current):
            raise ClivarPrivateSampleAuditError(
                "registered source path contains a link or reparse point"
            )
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ClivarPrivateSampleAuditError("registered source escapes its root")
    details = resolved.stat()
    if not stat.S_ISREG(details.st_mode):
        raise ClivarPrivateSampleAuditError("registered source is not a regular file")
    if reject_hardlink and details.st_nlink != 1:
        raise ClivarPrivateSampleAuditError("registered source has multiple hard links")
    return resolved


def _validate_private_output_root(
    *,
    repo_root: Path,
    local_root: Path,
    output_dir: Path,
    source_path: Path,
) -> None:
    try:
        sample_core.validate_repo_external_subroot(
            repo_root=repo_root,
            local_root=local_root,
            path=output_dir,
            allowed_relative_root=Path("v2/audits"),
        )
    except sample_core.SampleAuditCoreError as exc:
        raise ClivarPrivateSampleAuditError(str(exc)) from exc
    repo = repo_root.resolve(strict=True)
    local = local_root.resolve(strict=True)
    audit_root = local / "v2" / "audits"
    output_parent = output_dir.parent.resolve(strict=True)
    if output_dir.exists():
        raise ClivarPrivateSampleAuditError(
            "refusing to overwrite existing audit output"
        )
    if not output_parent.is_relative_to(audit_root):
        raise ClivarPrivateSampleAuditError(
            "private CLIVAR output must stay under the ignored local audit root"
        )
    if output_dir.resolve(strict=False).is_relative_to(repo):
        raise ClivarPrivateSampleAuditError(
            "private CLIVAR output cannot enter the repo"
        )
    if (
        source_path.is_relative_to(output_dir.resolve(strict=False))
        or output_dir.resolve(strict=False) == source_path
    ):
        raise ClivarPrivateSampleAuditError(
            "CLIVAR output overlaps its immutable input"
        )
    current = audit_root
    relative_parent = output_parent.relative_to(audit_root)
    for part in relative_parent.parts:
        current = current / part
        if _path_has_reparse_or_link(current):
            raise ClivarPrivateSampleAuditError(
                "private output parent contains a link or reparse point"
            )


def _verify_ooxml_container(
    handle: BinaryIO,
    *,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    handle.seek(0)
    try:
        archive = zipfile.ZipFile(handle)
    except zipfile.BadZipFile as exc:
        raise ClivarPrivateSampleAuditError(
            "CLIVAR workbook is not valid OOXML"
        ) from exc
    infos = archive.infolist()
    names = [info.filename for info in infos]
    if len(names) != len(set(names)) or len({name.casefold() for name in names}) != len(
        names
    ):
        raise ClivarPrivateSampleAuditError("OOXML contains duplicate member names")
    total_uncompressed = 0
    for info in infos:
        pure = PurePosixPath(info.filename)
        if pure.is_absolute() or ".." in pure.parts or "\\" in info.filename:
            raise ClivarPrivateSampleAuditError("OOXML contains an unsafe member path")
        if info.flag_bits & 0x1:
            raise ClivarPrivateSampleAuditError("OOXML contains an encrypted member")
        if info.file_size > int(contract["maximum_member_uncompressed_bytes"]):
            raise ClivarPrivateSampleAuditError("OOXML member exceeds size limit")
        total_uncompressed += info.file_size
        ratio = info.file_size / max(info.compress_size, 1)
        if ratio > float(contract["maximum_compression_ratio"]):
            raise ClivarPrivateSampleAuditError(
                "OOXML member compression ratio is unsafe"
            )
    if total_uncompressed > int(contract["maximum_total_uncompressed_bytes"]):
        raise ClivarPrivateSampleAuditError("OOXML uncompressed size exceeds limit")
    lowered = {name.casefold() for name in names}
    macro = any(name.endswith("vbaproject.bin") for name in lowered)
    external_links = any(name.startswith("xl/externallinks/") for name in lowered)
    if macro and not contract.get("macro_content_allowed"):
        raise ClivarPrivateSampleAuditError("OOXML macro content is forbidden")
    if external_links and not contract.get("external_links_allowed"):
        raise ClivarPrivateSampleAuditError("OOXML external links are forbidden")
    archive.close()
    handle.seek(0)
    return {
        "member_count": len(infos),
        "total_uncompressed_bytes": total_uncompressed,
        "member_name_set_sha256": _json_sha(sorted(names)),
        "macro_content_present": macro,
        "external_links_present": external_links,
        "encrypted_members_present": False,
    }


def _header_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _inspect_workbook_structure(workbook: Any) -> dict[str, Any]:
    sheets: list[dict[str, Any]] = []
    for worksheet in workbook.worksheets:
        header_row = 1
        headers = [
            _header_value(cell.value)
            for cell in next(
                worksheet.iter_rows(
                    min_row=header_row,
                    max_row=header_row,
                    max_col=worksheet.max_column,
                )
            )
        ]
        blank_header_coordinates = [
            f"{get_column_letter(index)}{header_row}"
            for index, header in enumerate(headers, start=1)
            if not header
        ]
        header_counts = Counter(headers)
        duplicate_headers = sorted(
            header for header, count in header_counts.items() if header and count > 1
        )
        sheets.append(
            {
                "name": worksheet.title,
                "state": worksheet.sheet_state,
                "role": "target_data" if worksheet.title == "Sheet1" else "unassigned",
                "header_row": header_row,
                "max_row": worksheet.max_row,
                "max_column": worksheet.max_column,
                "dimension": worksheet.calculate_dimension(force=True),
                "headers": headers,
                "header_coordinates": [
                    f"{get_column_letter(index)}{header_row}"
                    for index in range(1, len(headers) + 1)
                ],
                "headers_sha256": _json_sha(headers),
                "blank_header_count": len(blank_header_coordinates),
                "blank_header_coordinates": blank_header_coordinates,
                "duplicate_header_count": len(duplicate_headers),
                "duplicate_headers": duplicate_headers,
            }
        )
    calculation = getattr(workbook, "calculation", None)
    calculation_mode = getattr(calculation, "calcMode", None) or "unavailable"
    return {
        "sheet_count": len(sheets),
        "sheet_order": [sheet["name"] for sheet in sheets],
        "epoch": str(workbook.epoch),
        "calculation_mode": str(calculation_mode),
        "sheets": sheets,
    }


def _validate_frozen_workbook_contract(
    structure: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    if structure.get("epoch") != contract.get("expected_epoch"):
        raise ClivarPrivateSampleAuditError("workbook epoch changed")
    if structure.get("calculation_mode") != contract.get("expected_calculation_mode"):
        raise ClivarPrivateSampleAuditError("workbook calculation mode changed")
    expected_sheets = contract.get("sheets")
    if not isinstance(expected_sheets, list) or not expected_sheets:
        raise ClivarPrivateSampleAuditError("frozen sheet contract is missing")
    actual = structure.get("sheets")
    if not isinstance(actual, list) or len(actual) != len(expected_sheets):
        raise ClivarPrivateSampleAuditError("workbook sheet set changed")
    for observed, expected in zip(actual, expected_sheets, strict=True):
        comparable = {
            key: observed.get(key)
            for key in (
                "name",
                "state",
                "header_row",
                "max_row",
                "max_column",
                "dimension",
                "headers_sha256",
                "blank_header_count",
                "duplicate_header_count",
            )
        }
        expected_comparable = {
            key: expected.get(key)
            for key in (
                "name",
                "state",
                "header_row",
                "max_row",
                "max_column",
                "dimension",
                "headers_sha256",
                "blank_header_count",
                "duplicate_header_count",
            )
        }
        if comparable != expected_comparable:
            raise ClivarPrivateSampleAuditError(
                "workbook sheet/header contract changed"
            )
        if expected.get("role") not in {
            "target_data",
            "excluded_non_target_support_sheet",
        }:
            raise ClivarPrivateSampleAuditError("workbook sheet role is not frozen")


def _open_verified_workbook(
    *,
    config: Mapping[str, Any],
    source_root: Path,
    validate_frozen_contract: bool,
) -> VerifiedWorkbookGate:
    source_path = _resolve_registered_file(
        root=source_root,
        relative_path=str(config["workbook_relative_path"]),
    )
    path_before = source_path.lstat()
    if (
        not stat.S_ISREG(path_before.st_mode)
        or path_before.st_nlink != 1
        or _path_has_reparse_or_link(source_path)
    ):
        raise ClivarPrivateSampleAuditError("registered workbook changed before open")
    handle = source_path.open("rb")
    try:
        stat_before = os.fstat(handle.fileno())
        path_at_open = source_path.lstat()
        if (
            _identity(stat_before) != _identity(path_before)
            or _identity(path_at_open) != _identity(path_before)
            or stat_before.st_nlink != 1
            or path_at_open.st_nlink != 1
            or _path_has_reparse_or_link(source_path)
        ):
            raise ClivarPrivateSampleAuditError("workbook identity changed at open")
        sample_core.verify_same_handle_sha_size(
            handle,
            expected_bytes=int(config["workbook_bytes"]),
            expected_sha256=str(config["workbook_sha256"]),
            error_type=ClivarPrivateSampleAuditError,
        )
        container = _verify_ooxml_container(
            handle,
            contract=config["workbook_contract"],
        )
        workbook = load_workbook(
            handle,
            read_only=True,
            data_only=False,
            keep_links=False,
        )
        structure = _inspect_workbook_structure(workbook)
        structure["container"] = container
        if validate_frozen_contract:
            _validate_frozen_workbook_contract(
                structure,
                config["workbook_contract"],
            )
        stat_after = os.fstat(handle.fileno())
        path_after = source_path.lstat()
        if (
            _identity(stat_before) != _identity(stat_after)
            or _identity(path_before) != _identity(path_after)
            or stat_after.st_nlink != 1
            or path_after.st_nlink != 1
            or _path_has_reparse_or_link(source_path)
        ):
            raise ClivarPrivateSampleAuditError("workbook identity changed during gate")
        return VerifiedWorkbookGate(
            handle=handle,
            workbook=workbook,
            structure=structure,
            source_path=source_path,
            stat_before=stat_before,
        )
    except Exception:
        handle.close()
        raise


def _close_gate(gate: VerifiedWorkbookGate) -> None:
    try:
        gate.workbook.close()
    finally:
        gate.handle.close()


def initialize_private_evidence_authority(
    *,
    config_path: Path,
    output_dir: Path,
    repo_root: Path,
    local_root: Path,
) -> dict[str, Any]:
    """Create a fresh local manifest that records the absence of permission evidence."""

    config = _load_yaml(config_path)
    _validate_config(config, mode="probe")
    try:
        sample_core.validate_repo_external_subroot(
            repo_root=repo_root,
            local_root=local_root,
            path=output_dir,
            allowed_relative_root=Path("v2/private_evidence"),
        )
    except sample_core.SampleAuditCoreError as exc:
        raise ClivarPrivateSampleAuditError(str(exc)) from exc
    if output_dir.exists():
        raise ClivarPrivateSampleAuditError("refusing to overwrite private evidence")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.staging-",
            dir=output_dir.parent,
        )
    )
    try:
        digest_key = secrets.token_bytes(32)
        digest_key_name = "private_value_digest_key.bin"
        (staging / digest_key_name).write_bytes(digest_key)
        payload = {
            "schema_version": 1,
            "source_id": "clivar_doc_20220722",
            "status": "pending_no_hash_bound_authorization_or_transfer_evidence",
            "evidence_records": [],
            "private_value_digest_key": {
                "path": digest_key_name,
                "bytes": len(digest_key),
                "sha256": hashlib.sha256(digest_key).hexdigest(),
                "purpose": (
                    "local_only_HMAC_for_nonreversible_private_target_duplicate_digests"
                ),
                "raw_key_may_be_tracked": False,
            },
            "declarations": {
                "provider_identity_verified_by_local_evidence": False,
                "provider_affiliation_formal_name_verified": False,
                "delivery_date_verified": False,
                "private_research_use_permission_verified": False,
                "citation_or_acknowledgement_instructions_verified": False,
                "email_body_stored": False,
                "private_contact_details_stored": False,
                "absolute_source_paths_stored": False,
                "absence_of_evidence_is_not_permission": True,
            },
            "retention": ("ignored_local_private_evidence_until_reviewed_supersession"),
        }
        _write_json(staging / "private_evidence_manifest.json", payload)
        if output_dir.exists():
            raise ClivarPrivateSampleAuditError(
                "private evidence appeared during publish"
            )
        staging.replace(output_dir)
        return payload
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def probe_clivar_workbook_contract(
    *,
    config_path: Path,
    root_aliases_path: Path,
    output_dir: Path,
    repo_root: Path,
    local_root: Path,
) -> dict[str, Any]:
    """Read only workbook structure and header cells after the complete file gate."""

    config = _load_yaml(config_path)
    _validate_config(config, mode="probe")
    aliases = _load_json(root_aliases_path)
    source_root = Path(str(aliases[config["source_root_alias"]]))
    gate = _open_verified_workbook(
        config=config,
        source_root=source_root,
        validate_frozen_contract=False,
    )
    try:
        _validate_private_output_root(
            repo_root=repo_root,
            local_root=local_root,
            output_dir=output_dir,
            source_path=gate.source_path,
        )
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output_dir.name}.staging-",
                dir=output_dir.parent,
            )
        )
        try:
            probe = {
                "schema_version": 1,
                "status": "metadata_only_workbook_contract_probe",
                "source_id": config["source_id"],
                "workbook_relative_path": config["workbook_relative_path"],
                "workbook_bytes": config["workbook_bytes"],
                "workbook_sha256": config["workbook_sha256"],
                "structure": gate.structure,
                "declarations": {
                    "target_data_rows_iterated": False,
                    "target_values_read": False,
                    "raw_target_values_persisted": False,
                    "files_modified_moved_or_deleted": False,
                },
            }
            _write_json(staging / "clivar_workbook_contract_probe.json", probe)
            if output_dir.exists():
                raise ClivarPrivateSampleAuditError(
                    "probe output appeared during publish"
                )
            staging.replace(output_dir)
            return probe
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    finally:
        _close_gate(gate)


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    row, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                )
            )
            stream.write("\n")


def _git_head(repo_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _dependency_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "openpyxl": __import__("openpyxl").__version__,
        "pyarrow": __import__("pyarrow").__version__,
        "pyyaml": str(yaml.__version__),
    }


def _identity(details: os.stat_result) -> tuple[int, int, int, int]:
    return (details.st_dev, details.st_ino, details.st_size, details.st_mtime_ns)


def _read_verified_file(
    root: Path,
    name: str,
    expected_sha256: str,
    *,
    maximum_bytes: int = 64 * 1024 * 1024,
) -> bytes:
    """Read a bounded, single-link authority file through one verified handle."""

    if Path(name).name != name:
        raise ClivarPrivateSampleAuditError("authority basename is not canonical")
    root_details = root.lstat()
    if not stat.S_ISDIR(root_details.st_mode) or _path_has_reparse_or_link(root):
        raise ClivarPrivateSampleAuditError("authority root is not a regular directory")
    path = root / name
    before = path.lstat()
    if (
        not stat.S_ISREG(before.st_mode)
        or _path_has_reparse_or_link(path)
        or before.st_nlink != 1
        or before.st_size > maximum_bytes
    ):
        raise ClivarPrivateSampleAuditError("authority is not a bounded regular file")
    resolved_root = root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    if not resolved_path.is_relative_to(resolved_root):
        raise ClivarPrivateSampleAuditError("authority escaped its root")
    with path.open("rb") as stream:
        descriptor_before = os.fstat(stream.fileno())
        if _identity(descriptor_before) != _identity(before):
            raise ClivarPrivateSampleAuditError("authority changed before read")
        digest = hashlib.sha256()
        payload = bytearray()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            payload.extend(chunk)
            if len(payload) > maximum_bytes:
                raise ClivarPrivateSampleAuditError("authority exceeded its byte limit")
        descriptor_after = os.fstat(stream.fileno())
    after = path.lstat()
    if (
        _identity(descriptor_before) != _identity(descriptor_after)
        or _identity(before) != _identity(after)
        or after.st_nlink != 1
        or _path_has_reparse_or_link(path)
    ):
        raise ClivarPrivateSampleAuditError("authority changed during read")
    if digest.hexdigest() != expected_sha256:
        raise ClivarPrivateSampleAuditError(f"authority hash mismatch: {name}")
    return bytes(payload)


def _json_from_verified(payload: bytes, *, label: str) -> dict[str, Any]:
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ClivarPrivateSampleAuditError(f"invalid JSON authority: {label}") from exc
    if not isinstance(parsed, dict):
        raise ClivarPrivateSampleAuditError(f"invalid JSON authority: {label}")
    return parsed


def _csv_from_verified(payload: bytes, *, label: str) -> list[dict[str, str]]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ClivarPrivateSampleAuditError(f"invalid CSV authority: {label}") from exc
    return [dict(row) for row in csv.DictReader(text.splitlines())]


def _jsonl_from_verified(payload: bytes, *, label: str) -> list[dict[str, Any]]:
    try:
        lines = payload.decode("utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ClivarPrivateSampleAuditError(
            f"invalid JSONL authority: {label}"
        ) from exc
    if not all(isinstance(row, dict) for row in rows):
        raise ClivarPrivateSampleAuditError(f"invalid JSONL authority: {label}")
    return rows


def _load_parent_authorities(
    *,
    config: Mapping[str, Any],
    source_registry_dir: Path,
    target_structure_dir: Path,
    seabass_metadata_dir: Path,
    bco_metadata_dir: Path,
    pangaea_sample_dir: Path,
    private_evidence_dir: Path,
    repo_root: Path,
    local_root: Path,
) -> dict[str, Any]:
    source_authority = config["source_registry_authority"]
    source_manifest_payload = _read_verified_file(
        source_registry_dir,
        "source_registry_manifest.json",
        str(source_authority["manifest_sha256"]),
    )
    source_manifest = _json_from_verified(
        source_manifest_payload, label="source registry manifest"
    )
    if (
        source_manifest.get("audit_id") != source_authority["audit_id"]
        or source_manifest.get("registry_sha256") != source_authority["config_sha256"]
        or source_manifest.get("declarations", {}).get("target_values_read")
        is not False
    ):
        raise ClivarPrivateSampleAuditError("source registry authority drifted")
    summary_rows = _csv_from_verified(
        _read_verified_file(
            source_registry_dir,
            "source_summary.csv",
            str(source_authority["source_summary_sha256"]),
        ),
        label="source summary",
    )
    file_rows = _csv_from_verified(
        _read_verified_file(
            source_registry_dir,
            "source_file_map.csv",
            str(source_authority["source_file_map_sha256"]),
        ),
        label="source file map",
    )
    clivar_sources = [
        row for row in summary_rows if row["source_id"] == config["source_id"]
    ]
    clivar_files = [row for row in file_rows if row["source_id"] == config["source_id"]]
    if len(clivar_sources) != 1 or len(clivar_files) != 1:
        raise ClivarPrivateSampleAuditError("CLIVAR registry cardinality changed")
    source = clivar_sources[0]
    parent = clivar_files[0]
    expected_source = {
        "source_version": config["source_version"],
        "provider": "Norm Carlson",
        "data_role": "candidate_target",
        "target_audit_route": "dedicated_clivar_private_sample_lineage",
        "persistent_identifier": "unavailable_private_dataset",
        "license_or_terms": (
            "private_research_use_permission_pending_hash_bound_evidence"
        ),
        "citation_status": "pending_provider_or_transfer_instructions",
        "owner_decision": "quarantined_training_candidate_pending_sample_audit",
        "approved_for_modeling": "False",
    }
    for key, expected in expected_source.items():
        if source.get(key) != expected:
            raise ClivarPrivateSampleAuditError(f"CLIVAR registry field drifted: {key}")
    if (
        parent.get("relative_path") != config["workbook_relative_path"]
        or int(parent.get("bytes", -1)) != int(config["workbook_bytes"])
        or parent.get("sha256") != config["workbook_sha256"]
    ):
        raise ClivarPrivateSampleAuditError("CLIVAR registry parent identity drifted")

    target_authority = config["generic_target_delegation_authority"]
    target_manifest = _json_from_verified(
        _read_verified_file(
            target_structure_dir,
            "target_structure_audit_manifest.json",
            str(target_authority["manifest_sha256"]),
        ),
        label="generic target delegation manifest",
    )
    if (
        target_manifest.get("audit_id") != target_authority["audit_id"]
        or target_manifest.get("config_sha256") != target_authority["config_sha256"]
        or target_manifest.get("implementation_sha256")
        != target_authority["implementation_sha256"]
        or target_manifest.get("counts", {}).get("delegated_candidate_target_sources")
        != 1
        or target_manifest.get("declarations", {}).get(
            "delegated_candidate_targets_require_separate_hash_bound_audits"
        )
        is not True
    ):
        raise ClivarPrivateSampleAuditError(
            "generic target delegation authority drifted"
        )

    evidence_contract = config["private_evidence_contract"]
    try:
        sample_core.validate_repo_external_subroot(
            repo_root=repo_root,
            local_root=local_root,
            path=private_evidence_dir,
            allowed_relative_root=Path("v2/private_evidence"),
        )
    except sample_core.SampleAuditCoreError as exc:
        raise ClivarPrivateSampleAuditError(str(exc)) from exc
    evidence = _json_from_verified(
        _read_verified_file(
            private_evidence_dir,
            str(evidence_contract["manifest_name"]),
            str(evidence_contract["expected_manifest_sha256"]),
        ),
        label="private evidence manifest",
    )
    declarations = evidence.get("declarations", {})
    digest_key_record = evidence.get("private_value_digest_key", {})
    if (
        evidence.get("source_id") != config["source_id"]
        or evidence.get("status")
        != "pending_no_hash_bound_authorization_or_transfer_evidence"
        or evidence.get("evidence_records") != []
        or declarations.get("private_research_use_permission_verified") is not False
        or declarations.get("email_body_stored") is not False
        or declarations.get("private_contact_details_stored") is not False
        or declarations.get("absolute_source_paths_stored") is not False
        or digest_key_record.get("path")
        != evidence_contract["private_value_digest_key_name"]
        or digest_key_record.get("bytes")
        != evidence_contract["private_value_digest_key_bytes"]
        or digest_key_record.get("sha256")
        != evidence_contract["expected_private_value_digest_key_sha256"]
        or digest_key_record.get("raw_key_may_be_tracked") is not False
    ):
        raise ClivarPrivateSampleAuditError("private evidence boundary drifted")
    digest_key = _read_verified_file(
        private_evidence_dir,
        str(evidence_contract["private_value_digest_key_name"]),
        str(evidence_contract["expected_private_value_digest_key_sha256"]),
        maximum_bytes=32,
    )
    if len(digest_key) != 32:
        raise ClivarPrivateSampleAuditError("private target digest key length changed")

    seabass_authority = config["overlap_authorities"]["seabass_metadata"]
    seabass_manifest = _json_from_verified(
        _read_verified_file(
            seabass_metadata_dir,
            "seabass_metadata_audit_manifest.json",
            str(seabass_authority["manifest_sha256"]),
        ),
        label="SeaBASS metadata manifest",
    )
    family_rows = _csv_from_verified(
        _read_verified_file(
            seabass_metadata_dir,
            "seabass_experiment_cruise_families.csv",
            str(seabass_authority["source_families_sha256"]),
        ),
        label="SeaBASS experiment/cruise families",
    )
    if seabass_manifest.get("audit_id") != seabass_authority["audit_id"]:
        raise ClivarPrivateSampleAuditError("SeaBASS overlap authority drifted")

    bco_authority = config["overlap_authorities"]["bco_nomad_seabass_components"]
    bco_manifest = _json_from_verified(
        _read_verified_file(
            bco_metadata_dir,
            "bco_nomad_seabass_metadata_audit_manifest.json",
            str(bco_authority["manifest_sha256"]),
        ),
        label="BCO/NOMAD/SeaBASS metadata manifest",
    )
    component_rows = _csv_from_verified(
        _read_verified_file(
            bco_metadata_dir,
            "bco_nomad_seabass_candidate_split_components.csv",
            str(bco_authority["components_sha256"]),
        ),
        label="BCO/NOMAD/SeaBASS components",
    )
    if bco_manifest.get("review_id") != bco_authority["audit_id"]:
        raise ClivarPrivateSampleAuditError("BCO component authority drifted")

    pangaea_authority = config["overlap_authorities"]["pangaea_sample_lineage"]
    pangaea_manifest = _json_from_verified(
        _read_verified_file(
            pangaea_sample_dir,
            "pangaea_sample_lineage_audit_manifest.json",
            str(pangaea_authority["manifest_sha256"]),
        ),
        label="PANGAEA sample-lineage manifest",
    )
    pangaea_spectra = _jsonl_from_verified(
        _read_verified_file(
            pangaea_sample_dir,
            "pangaea_spectrum_lineage.jsonl",
            str(pangaea_authority["spectrum_lineage_sha256"]),
            maximum_bytes=32 * 1024 * 1024,
        ),
        label="PANGAEA spectrum lineage",
    )
    spectrum_artifact = pangaea_manifest.get("artifacts", {}).get(
        "spectrum_lineage", {}
    )
    if (
        pangaea_manifest.get("artifact_id") != pangaea_authority["audit_id"]
        or spectrum_artifact.get("sha256")
        != pangaea_authority["spectrum_lineage_sha256"]
        or spectrum_artifact.get("row_count") != len(pangaea_spectra)
        or pangaea_manifest.get("declarations", {}).get("approved_for_modeling")
        is not False
    ):
        raise ClivarPrivateSampleAuditError("PANGAEA sample authority drifted")
    candidate = []
    for row in component_rows:
        members = set(json.loads(row["members"]))
        if {"seabass_local_archive", "nomad_seabass_v2a"}.issubset(members):
            candidate.append(members)
    if len(candidate) != 1:
        raise ClivarPrivateSampleAuditError(
            "CLIVAR parent leakage component is ambiguous"
        )
    members = sorted(candidate[0] | {str(config["source_id"])})
    if not set(config["overlap_authorities"]["required_component_members"]).issubset(
        members
    ):
        raise ClivarPrivateSampleAuditError(
            "required CLIVAR component members are absent"
        )
    component = {
        "component_id_sha256": _json_sha(members),
        "source_count": len(members),
        "members": json.dumps(members, separators=(",", ":")),
        "status": "conservative_candidate_leakage_component_not_formal_split_authority",
        "evidence_basis": (
            "private_CLIVAR_workbook_plus_SeaBASS_CLIVAR_families_and_inherited_"
            "NOMAD_BCO_component"
        ),
        "formal_split_authority": False,
        "cross_formal_partition_allowed": False,
    }
    clivar_family_rows = [
        row for row in family_rows if row.get("experiment") == "CLIVAR"
    ]
    if not clivar_family_rows:
        raise ClivarPrivateSampleAuditError("SeaBASS CLIVAR families disappeared")
    seabass_file_rows = [
        row
        for row in file_rows
        if row["source_id"] == "seabass_local_archive"
        and row["relative_path"]
        .casefold()
        .startswith("seabass/files/ucsb/crseo/clivar/")
    ]
    if not seabass_file_rows:
        raise ClivarPrivateSampleAuditError(
            "SeaBASS UCSB/CRSEO/CLIVAR family disappeared"
        )
    return {
        "source_manifest": source_manifest,
        "source": source,
        "parent": parent,
        "target_manifest": target_manifest,
        "private_evidence": evidence,
        "private_value_digest_key": digest_key,
        "seabass_manifest": seabass_manifest,
        "clivar_family_rows": clivar_family_rows,
        "seabass_clivar_file_rows": seabass_file_rows,
        "bco_manifest": bco_manifest,
        "pangaea_manifest": pangaea_manifest,
        "pangaea_spectra": pangaea_spectra,
        "candidate_component": component,
    }


def _canonical_scalar(value: Any) -> str:
    return sample_core.canonical_scalar(value)


def _display_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, float) and math.isfinite(value):
        return format(value, ".15g")
    return str(value).strip()


def _numeric_value(
    value: Any,
    *,
    missing_tokens: set[str],
    sentinels: set[float],
) -> tuple[float | None, str, list[str]]:
    return sample_core.classify_numeric_target(
        value,
        missing_tokens=missing_tokens,
        sentinels=sentinels,
        formula_prefix=_FORMULA_PREFIX,
    )


def _finite_metadata_number(
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> tuple[float | None, str]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, "missing"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, "parse_failure"
    if not math.isfinite(number):
        return None, "non_finite"
    if minimum is not None and number < minimum:
        return None, "out_of_range"
    if maximum is not None and number > maximum:
        return None, "out_of_range"
    return number, "finite"


def _combine_datetime(date_value: Any, time_value: Any) -> tuple[str, str]:
    parsed_date: date | None = None
    parsed_time: time | None = None
    if isinstance(date_value, datetime):
        parsed_date = date_value.date()
        parsed_time = date_value.time()
    elif isinstance(date_value, date):
        parsed_date = date_value
    else:
        token = _display_scalar(date_value)
        digits = re.sub(r"[^0-9]", "", token)
        if len(digits) == 8:
            try:
                parsed_date = datetime.strptime(digits, "%Y%m%d").date()
            except ValueError:
                parsed_date = None
        if parsed_date is None and token:
            try:
                parsed_date = datetime.fromisoformat(token).date()
            except ValueError:
                pass
    if isinstance(time_value, datetime):
        parsed_time = time_value.time()
    elif isinstance(time_value, time):
        parsed_time = time_value
    elif isinstance(time_value, (int, float)) and 0 <= float(time_value) < 1:
        seconds = round(float(time_value) * 86400) % 86400
        parsed_time = time(seconds // 3600, (seconds % 3600) // 60, seconds % 60)
    else:
        token = _display_scalar(time_value)
        digits = re.sub(r"[^0-9]", "", token)
        for fmt in ("%H%M%S", "%H%M"):
            if len(digits) == len(datetime.now().strftime(fmt)):
                try:
                    parsed_time = datetime.strptime(digits, fmt).time()
                    break
                except ValueError:
                    pass
        if parsed_time is None and token:
            try:
                parsed_time = time.fromisoformat(token)
            except ValueError:
                pass
    if parsed_date is None:
        return "", "unavailable_date_missing_or_unparseable"
    if parsed_time is None:
        return parsed_date.isoformat(), "date_only_time_missing_or_unparseable"
    return datetime.combine(
        parsed_date, parsed_time
    ).isoformat(), "second_or_source_precision_timezone_unavailable"


def _safe_key(parts: Mapping[str, Any]) -> str:
    normalized = {
        str(field): str(value).strip().casefold()
        for field, value in sorted(parts.items())
    }
    return _json_sha(normalized) if any(normalized.values()) else ""


def _field_lineage(
    structure: Mapping[str, Any], config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    sheet = next(row for row in structure["sheets"] if row["name"] == "Sheet1")
    rows: list[dict[str, Any]] = []
    coordinate_roles = {
        "A": ("sample_filename", "metadata_identity"),
        "B": ("observation_date", "metadata_datetime"),
        "C": ("observation_time", "metadata_datetime"),
        "D": ("station", "metadata_grouping"),
        "E": ("latitude", "metadata_geolocation"),
        "F": ("longitude", "metadata_geolocation"),
        "G": ("primary_depth", "metadata_depth_no_conversion"),
        "H": ("bottle_primary", "metadata_sample_identity"),
        "I": ("salinity_primary", "metadata_environmental_not_predictor_authority"),
        "J": ("cruise_line", "metadata_grouping"),
        "K": ("bottle_secondary", "metadata_sample_identity_unresolved_relation"),
        "L": ("pressure_auxiliary", "metadata_pressure_no_depth_conversion"),
        "M": (
            "depth_auxiliary",
            "unresolved_auxiliary_depth_never_silently_substituted",
        ),
        "N": ("temperature", "metadata_environmental_not_predictor_authority"),
        "O": ("theta", "metadata_environmental_not_predictor_authority"),
        "P": ("salinity_secondary", "metadata_environmental_not_predictor_authority"),
    }
    diagnostic = set(config["workbook_contract"]["diagnostic_target_derived_fields"])
    for index, header in enumerate(sheet["headers"], start=1):
        column = get_column_letter(index)
        try:
            wavelength = int(header)
        except ValueError:
            wavelength = None
        if wavelength is not None and 275 <= wavelength <= 500:
            canonical, role = "ag_wavelength", "candidate_target_observation_only"
        elif wavelength is not None:
            canonical, role = (
                "ag_wavelength",
                "out_of_candidate_window_target_observation_only",
            )
        elif header in diagnostic or column in {
            "Q",
            "R",
            "S",
            "T",
            "U",
            "V",
            "W",
            "X",
            "Y",
            "Z",
            "AA",
            "AB",
        }:
            canonical, role = header, "target_derived_diagnostic_forbidden_predictor"
        else:
            canonical, role = coordinate_roles.get(
                column, (header, "unresolved_non_target_field")
            )
        rows.append(
            {
                "source_id": config["source_id"],
                "source_version": config["source_version"],
                "sheet": "Sheet1",
                "header_coordinate": f"{column}1",
                "column_index": index,
                "raw_field_name": header,
                "canonical_field": canonical,
                "field_role": role,
                "wavelength_nm": wavelength if wavelength is not None else "",
                "original_unit": "unavailable_not_declared_in_workbook_header",
                "normalized_unit": "unavailable_no_unit_conversion_performed",
                "conversion_rule": "identity_no_conversion_or_not_applicable",
                "predictor_eligible": False,
                "raw_target_values_persisted": False,
            }
        )
    return rows


def _duplicate_clusters(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    specs = [
        sample_core.ExactDuplicateSpec(
            "exact_canonicalized_excel_row", "canonicalized_excel_row_sha256"
        ),
        sample_core.ExactDuplicateSpec(
            "exact_physical_sample_identity", "sample_identity_key_sha256"
        ),
        sample_core.ExactDuplicateSpec(
            "exact_candidate_spectrum", "exact_candidate_spectrum_sha256"
        ),
    ]
    clusters, assignments = sample_core.build_exact_duplicate_clusters(
        observations,
        specs=specs,
        locator_field="excel_row",
        locator_namespace="Sheet1",
    )
    for cluster in clusters:
        cluster["member_excel_rows"] = cluster.pop("member_locators")
    for row in observations:
        for spec in specs:
            digest = str(row.get(spec.digest_field, ""))
            cluster_id = assignments.get((spec.cluster_type, digest))
            if cluster_id:
                row.setdefault("duplicate_cluster_ids", []).append(cluster_id)
    return clusters


def _near_duplicate_edges(
    observations: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    tolerance = config["duplicate_audit"]
    seconds_limit = float(tolerance["near_time_seconds"])
    distance_limit = float(tolerance["near_distance_km"])
    absolute_depth = float(tolerance["near_depth_absolute_m"])
    relative_depth = float(tolerance["near_depth_relative_fraction"])
    eligible = [
        row
        for row in observations
        if row.get("datetime_precision_and_timezone_status")
        == "second_or_source_precision_timezone_unavailable"
    ]
    pairs = sample_core.deterministic_near_duplicate_pairs(
        eligible,
        locator_field="excel_row",
        datetime_field="datetime",
        latitude_field="latitude",
        longitude_field="longitude",
        depth_field="depth_m",
        time_seconds=seconds_limit,
        distance_km=distance_limit,
        depth_absolute=absolute_depth,
        depth_relative_fraction=relative_depth,
    )
    edges: list[dict[str, Any]] = []
    for pair in pairs:
        left = int(pair.pop("left_locator"))
        right = int(pair.pop("right_locator"))
        edges.append(
            {
                "edge_id_sha256": _json_sha(["near_duplicate", left, right]),
                "left_sheet": "Sheet1",
                "left_excel_row": left,
                "right_sheet": "Sheet1",
                "right_excel_row": right,
                **pair,
                "wavelength_support_relation": "same_frozen_275_729_header_support",
                "candidate_review_only": True,
                "automatic_exclusion": False,
                "formal_split_authority": False,
            }
        )
    edges.sort(key=lambda row: (row["left_excel_row"], row["right_excel_row"]))
    return edges


def _near_duplicate_clusters(
    edges: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    components = sample_core.connected_components_from_pairs(
        edges,
        left_field="left_excel_row",
        right_field="right_excel_row",
    )
    rows = []
    for members in components:
        rows.append(
            {
                "cluster_type": "near_time_space_depth_wavelength_candidate",
                "cluster_id_sha256": _json_sha(["near_duplicate", members]),
                "member_count": len(members),
                "member_excel_rows": json.dumps(members, separators=(",", ":")),
                "member_locator_set_sha256": _json_sha(
                    [["Sheet1", member] for member in members]
                ),
                "candidate_leakage_review_only": True,
                "automatic_exclusion": False,
                "formal_split_authority": False,
            }
        )
    return rows


def _cross_source_overlap_candidates(
    *,
    observations: Sequence[Mapping[str, Any]],
    seabass_file_rows: Sequence[Mapping[str, Any]],
    pangaea_spectra: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    basename_paths: dict[str, list[str]] = {}
    for row in seabass_file_rows:
        path = str(row["relative_path"])
        basename_paths.setdefault(PurePosixPath(path).name.casefold(), []).append(path)
    for observation in observations:
        filename = str(observation["filename_raw"])
        for path in sorted(basename_paths.get(filename.casefold(), [])):
            candidates.append(
                {
                    "candidate_id_sha256": _json_sha(
                        ["seabass_exact_basename", observation["excel_row"], path]
                    ),
                    "left_source_id": "clivar_doc_20220722",
                    "left_locator": f"Sheet1!{observation['excel_row']}",
                    "right_source_id": "seabass_local_archive",
                    "right_locator": path,
                    "match_basis": "exact_casefolded_filename_basename",
                    "time_delta_seconds": "",
                    "distance_km": "",
                    "depth_delta_m": "",
                    "wavelength_support_relation": "pending_row_level_SeaBASS_parse",
                    "automatic_exclusion": False,
                    "candidate_review_only": True,
                    "formal_split_authority": False,
                }
            )

    summary = [
        {
            "overlap_scope": "SeaBASS UCSB/CRSEO/clivar exact basename candidates",
            "authority_spectra_or_files": len(seabass_file_rows),
            "candidate_pairs": sum(
                row["right_source_id"] == "seabass_local_archive" for row in candidates
            ),
            "exact_identifier_matches": "",
            "status": "evaluated_candidate_pairs_not_automatic_duplicates",
        },
        {
            "overlap_scope": "PANGAEA r5 sample-lineage authority",
            "authority_spectra_or_files": len(pangaea_spectra),
            "candidate_pairs": "",
            "exact_identifier_matches": "",
            "status": (
                "unavailable_no_hash_bound_comparable_cross_source_sample_"
                "identity_and_clivar_timezone_semantics_unresolved"
            ),
        },
        {
            "overlap_scope": "BCO-DMO/NOMAD sample-level overlap",
            "authority_spectra_or_files": "",
            "candidate_pairs": "",
            "exact_identifier_matches": "",
            "status": (
                "unavailable_no_hash_bound_sample_lineage_in_current_parent_"
                "authority_conservative_source_component_applied"
            ),
        },
    ]
    candidates.sort(
        key=lambda row: (
            str(row["right_source_id"]),
            str(row["left_locator"]),
            str(row["right_locator"]),
        )
    )
    return candidates, summary


def _verify_v1_evidence(
    config: Mapping[str, Any],
    aliases: Mapping[str, Any],
    *,
    repo_root: Path,
    local_root: Path,
) -> tuple[list[dict[str, Any]], Path, Path, Path, dict[str, Any]]:
    verified: list[dict[str, Any]] = []
    clivar_parquet: Path | None = None
    combined_parquet: Path | None = None
    model_view_parquet: Path | None = None
    manifests: dict[str, dict[str, Any]] = {}
    cache_root = local_root / "v2" / "cache" / "v1_reconciliation_inputs"
    for item in config["historical_reconciliation_anchors"]["v1_evidence"]:
        alias = str(item["root_alias"])
        if alias not in aliases:
            raise ClivarPrivateSampleAuditError("v1 evidence root alias is unresolved")
        path = _resolve_registered_file(
            root=Path(str(aliases[alias])),
            relative_path=str(item["relative_path"]),
        )
        try:
            cached_path = sample_core.materialize_verified_input(
                source_path=path,
                expected_sha256=str(item["sha256"]),
                cache_root=cache_root,
                repo_root=repo_root,
                local_root=local_root,
                error_type=ClivarPrivateSampleAuditError,
            )
        except sample_core.SampleAuditCoreError as exc:
            raise ClivarPrivateSampleAuditError(str(exc)) from exc
        verified.append(
            {
                "role": "historical_reconciliation_only_not_v2_raw_authority",
                "root_alias": alias,
                "relative_path": item["relative_path"],
                "sha256": item["sha256"],
                "bytes": cached_path.stat().st_size,
                "verified_immutable_cache_role": (
                    "same_handle_hashed_copy_before_reconciliation_parse"
                ),
            }
        )
        if item["relative_path"].endswith("/clivar_doc_20220722_samples.parquet"):
            clivar_parquet = cached_path
        if item["relative_path"].endswith(
            "/samples_master_plus_clivar_doc_20220722.parquet"
        ):
            combined_parquet = cached_path
        if item["relative_path"].endswith(
            "/model_views/window_275_500_augmented/samples.parquet"
        ):
            model_view_parquet = cached_path
        if item["relative_path"].endswith(".json"):
            manifests[str(item["relative_path"])] = _load_json(cached_path)
    if clivar_parquet is None or combined_parquet is None or model_view_parquet is None:
        raise ClivarPrivateSampleAuditError("v1 sample evidence is incomplete")
    inventory = manifests.get("clivar_doc_20220722/augmented_inventory_manifest.json")
    model = manifests.get(
        "clivar_doc_20220722/model_views/window_275_500_augmented/manifest.json"
    )
    anchors = config["historical_reconciliation_anchors"]
    if inventory is None or model is None:
        raise ClivarPrivateSampleAuditError("v1 machine manifests are incomplete")
    machine_fields = {
        "base_samples": inventory.get("base_sample_count"),
        "clivar_delta_samples": inventory.get("new_sample_count"),
        "combined_samples": inventory.get("combined_sample_count"),
        "base_model_view_samples_275_500": model.get("base_sample_count"),
        "augmented_model_view_samples_275_500": model.get("combined_sample_count"),
        "clivar_positive_observed_cells_275_500": model.get(
            "delta_mask_positive_cells"
        ),
        "clivar_nonpositive_or_missing_cells_275_500": model.get(
            "delta_nonpositive_or_missing_cells_in_window"
        ),
    }
    for field, value in machine_fields.items():
        if value != anchors[field]:
            raise ClivarPrivateSampleAuditError(
                f"v1 machine manifest and anchor disagree: {field}"
            )
    if (
        model.get("values_columns") != 226
        or model.get("mask_columns") != 226
        or model.get("wavelength_min_nm") != 275
        or model.get("wavelength_max_nm") != 500
    ):
        raise ClivarPrivateSampleAuditError("v1 model-view grid contract drifted")
    return (
        verified,
        clivar_parquet,
        combined_parquet,
        model_view_parquet,
        machine_fields,
    )


def _v1_row_reconciliation(
    *,
    clivar_parquet: Path,
    combined_parquet: Path,
    model_view_parquet: Path,
    observations: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    columns = ["sample_id", "source_file", "source_record_id"]
    table = pq.read_table(clivar_parquet, columns=columns)
    rows = table.to_pylist()
    raw_by_ordinal = {
        int(row["data_row_ordinal"]): str(row["filename_raw"]) for row in observations
    }
    matched = 0
    mismatched = 0
    missing_or_invalid_locator = 0
    locator_counts: Counter[str] = Counter()
    sample_counts: Counter[str] = Counter()
    for row in rows:
        locator = str(row.get("source_record_id") or "")
        locator_counts[locator] += 1
        sample_counts[str(row.get("sample_id") or "")] += 1
        match = re.fullmatch(r"row_(\d{5})", locator)
        if match is None:
            missing_or_invalid_locator += 1
            continue
        ordinal = int(match.group(1))
        filename = str(row.get("source_file") or "").rsplit("::", maxsplit=1)[-1]
        if ordinal in raw_by_ordinal and filename == raw_by_ordinal[ordinal]:
            matched += 1
        else:
            mismatched += 1
    combined = pq.read_table(combined_parquet, columns=["sample_id", "source"])
    combined_rows = combined.to_pylist()
    clivar_combined = [
        row
        for row in combined_rows
        if str(row.get("source") or "") == "seabass_clivar_doc20220722"
        or str(row.get("sample_id") or "").startswith("seabass_clivar_doc20220722::")
    ]
    model_view = pq.ParquetFile(model_view_parquet)
    return {
        "v1_clivar_rows": table.num_rows,
        "v1_clivar_unique_source_record_ids": len(locator_counts),
        "v1_clivar_duplicate_source_record_id_rows": sum(
            count - 1 for count in locator_counts.values() if count > 1
        ),
        "v1_clivar_unique_sample_ids": len(sample_counts),
        "v1_clivar_duplicate_sample_id_rows": sum(
            count - 1 for count in sample_counts.values() if count > 1
        ),
        "raw_workbook_rows_matched_one_to_one_by_ordinal_and_filename": matched,
        "raw_workbook_rows_mismatched_by_ordinal_or_filename": mismatched,
        "v1_rows_with_missing_or_invalid_raw_locator": missing_or_invalid_locator,
        "v1_combined_rows": combined.num_rows,
        "v1_combined_clivar_rows_by_source_or_sample_prefix": len(clivar_combined),
        "v1_augmented_model_view_rows": model_view.metadata.num_rows,
        "authority_role": "historical_reconciliation_only_not_v2_raw_authority",
    }


def _depth_distribution(
    observations: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    bins = [
        ("0_to_lt_200_m", 0.0, 200.0),
        ("200_to_lt_1000_m", 200.0, 1000.0),
        ("1000_to_lt_2000_m", 1000.0, 2000.0),
        ("2000_to_lt_4000_m", 2000.0, 4000.0),
        ("ge_4000_m", 4000.0, math.inf),
    ]
    values = [float(row["depth_m"]) for row in observations if row["depth_m"] != ""]
    rows = [
        {
            "metric": label,
            "minimum_inclusive_m": minimum,
            "maximum_exclusive_m": "" if math.isinf(maximum) else maximum,
            "spectrum_count": sum(minimum <= value < maximum for value in values),
            "value_m": "",
        }
        for label, minimum, maximum in bins
    ]
    rows.extend(
        [
            {
                "metric": "missing_or_invalid",
                "minimum_inclusive_m": "",
                "maximum_exclusive_m": "",
                "spectrum_count": len(observations) - len(values),
                "value_m": "",
            },
            {
                "metric": "summary_maximum_depth_m",
                "minimum_inclusive_m": "",
                "maximum_exclusive_m": "",
                "spectrum_count": "",
                "value_m": max(values) if values else "",
            },
        ]
    )
    return rows


def _artifact(
    *,
    path: Path,
    row_count: int,
    grain: str,
    schema_fields: Sequence[str],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    return sample_core.build_artifact_record(
        path=path,
        row_count=row_count,
        grain=grain,
        schema_fields=schema_fields,
        storage_class=config["manifest_contract"]["storage_class"],
        retention_rule=config["manifest_contract"]["retention_rule"],
    )


def _parse_sheet1(
    *,
    gate: VerifiedWorkbookGate,
    config: Mapping[str, Any],
    staging: Path,
    component_id: str,
    seabass_basenames: set[str],
    private_digest_key: bytes,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    Counter[str],
    Counter[tuple[str, str]],
    list[dict[str, Any]],
]:
    worksheet = gate.workbook[config["workbook_contract"]["target_sheet_name"]]
    headers = gate.structure["sheets"][0]["headers"]
    target_columns: list[tuple[int, int, str]] = []
    native_columns: list[tuple[int, int, str]] = []
    for index, header in enumerate(headers, start=1):
        try:
            wavelength = int(header)
        except ValueError:
            continue
        coordinate = get_column_letter(index)
        if 275 <= wavelength <= 729:
            native_columns.append((index, wavelength, coordinate))
        if 275 <= wavelength <= 500:
            target_columns.append((index, wavelength, coordinate))
    if [item[1] for item in native_columns] != list(range(275, 730)):
        raise ClivarPrivateSampleAuditError("native wavelength support drifted")
    if [item[1] for item in target_columns] != list(range(275, 501)):
        raise ClivarPrivateSampleAuditError("candidate wavelength support drifted")

    missing_tokens = {
        str(token).strip().casefold() for token in config["qc"]["missing_tokens"]
    }
    sentinels = {float(value) for value in config["qc"]["numeric_sentinels"]}
    source_quarantine = list(map(str, config["qc"]["source_level_quarantine_reasons"]))
    cell_counts: Counter[str] = Counter()
    reason_counts: Counter[tuple[str, str]] = Counter()
    wavelength_counts: dict[int, Counter[str]] = {
        wavelength: Counter() for _, wavelength, _ in target_columns
    }
    observations: list[dict[str, Any]] = []
    spectra: list[dict[str, Any]] = []
    cell_path = staging / "clivar_target_cell_qc.jsonl.gz"
    with (
        cell_path.open("xb") as binary_stream,
        gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=binary_stream,
            compresslevel=6,
            mtime=0,
        ) as gzip_binary,
        io.TextIOWrapper(gzip_binary, encoding="utf-8", newline="\n") as cell_stream,
    ):
        for data_ordinal, cells in enumerate(
            worksheet.iter_rows(min_row=2, max_row=worksheet.max_row), start=1
        ):
            excel_row = data_ordinal + 1
            values = [cell.value for cell in cells]
            filename = _display_scalar(values[0])
            station = _display_scalar(values[3])
            cruise = _display_scalar(values[9])
            bottle_primary = _display_scalar(values[7])
            bottle_secondary = _display_scalar(values[10])
            latitude, latitude_status = _finite_metadata_number(
                values[4], minimum=-90, maximum=90
            )
            longitude, longitude_status = _finite_metadata_number(
                values[5], minimum=-180, maximum=180
            )
            depth, depth_status = _finite_metadata_number(values[6], minimum=0)
            pressure, pressure_status = _finite_metadata_number(values[11], minimum=0)
            auxiliary_depth, auxiliary_depth_status = _finite_metadata_number(
                values[12], minimum=0
            )
            datetime_text, datetime_status = _combine_datetime(values[1], values[2])
            metadata_reasons: list[str] = []
            for field, status in (
                ("filename", "finite" if filename else "missing"),
                ("cruise", "finite" if cruise else "missing"),
                ("station", "finite" if station else "missing"),
                ("latitude", latitude_status),
                ("longitude", longitude_status),
                ("primary_depth", depth_status),
                ("datetime", "finite" if datetime_text else "missing"),
            ):
                if status != "finite":
                    metadata_reasons.append(f"{field}_{status}")
            if pressure_status == "finite":
                metadata_reasons.append("pressure_present_but_not_converted_to_depth")
            if auxiliary_depth_status == "finite":
                metadata_reasons.append(
                    "duplicate_depth_header_auxiliary_value_not_silently_substituted"
                )

            spectrum_tokens: list[list[Any]] = []
            native_finite = 0
            native_positive = 0
            target_positive = 0
            target_finite = 0
            target_missing_or_invalid = 0
            for index, wavelength, coordinate in native_columns:
                value = values[index - 1]
                parsed, status, _ = _numeric_value(
                    value, missing_tokens=missing_tokens, sentinels=sentinels
                )
                if status in {"negative", "zero", "positive"}:
                    native_finite += 1
                if status == "positive":
                    native_positive += 1
                if wavelength <= 500:
                    reasons = _numeric_value(
                        value, missing_tokens=missing_tokens, sentinels=sentinels
                    )[2]
                    if status == "positive":
                        disposition = "quarantined"
                        target_positive += 1
                        reasons = sorted(set(reasons + source_quarantine))
                    else:
                        disposition = "excluded"
                    if status in {"negative", "zero", "positive"}:
                        target_finite += 1
                    else:
                        target_missing_or_invalid += 1
                    digest_input = parsed if parsed is not None else value
                    value_digest = sample_core.keyed_canonical_value_hmac_sha256(
                        private_digest_key, digest_input
                    )
                    cell = {
                        "source_id": config["source_id"],
                        "source_version": config["source_version"],
                        "raw_workbook_relative_path": config["workbook_relative_path"],
                        "raw_workbook_sha256": config["workbook_sha256"],
                        "sheet": "Sheet1",
                        "excel_row": excel_row,
                        "cell_coordinate": f"{coordinate}{excel_row}",
                        "raw_field_name": str(wavelength),
                        "wavelength_nm": wavelength,
                        "keyed_canonicalized_excel_cell_value_hmac_sha256": value_digest,
                        "value_status": status,
                        "original_unit": "unavailable_not_declared_in_workbook_header",
                        "normalized_unit": "unavailable_no_unit_conversion_performed",
                        "napierian_decadic_semantics": (
                            "unresolved_pending_hash_bound_private_source_evidence"
                        ),
                        "measurement_protocol": (
                            "unresolved_pending_hash_bound_private_source_evidence"
                        ),
                        "filtration_protocol": (
                            "unresolved_pending_hash_bound_private_source_evidence"
                        ),
                        "blank_correction": (
                            "unresolved_pending_hash_bound_private_source_evidence"
                        ),
                        "baseline_correction": (
                            "unresolved_pending_hash_bound_private_source_evidence"
                        ),
                        "qc_disposition": disposition,
                        "accepted_qc": False,
                        "reason_codes": reasons,
                        "candidate_leakage_component_id": component_id,
                        "formal_split_authority": False,
                    }
                    cell_stream.write(
                        json.dumps(
                            cell,
                            sort_keys=True,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    )
                    cell_stream.write("\n")
                    cell_counts[status] += 1
                    cell_counts[f"disposition_{disposition}"] += 1
                    wavelength_counts[wavelength][status] += 1
                    wavelength_counts[wavelength][f"disposition_{disposition}"] += 1
                    for reason in reasons:
                        reason_counts[("target_cell", reason)] += 1
                    spectrum_tokens.append([wavelength, status, value_digest])
            row_digest = sample_core.keyed_canonical_value_hmac_sha256(
                private_digest_key,
                [_canonical_scalar(value) for value in values],
            )
            spectrum_digest = sample_core.keyed_canonical_value_hmac_sha256(
                private_digest_key, spectrum_tokens
            )
            sample_identity_key = _safe_key(
                {
                    "campaign": "CLIVAR",
                    "cruise": cruise,
                    "station": station,
                    "cast": "",
                    "profile": "",
                    "bottle": bottle_primary or bottle_secondary,
                    "datetime": datetime_text,
                    "depth_m": depth if depth is not None else "",
                }
            )
            source_record_key = _safe_key(
                {
                    "filename": filename,
                    "sheet": "Sheet1",
                    "excel_row": excel_row,
                }
            )
            profile_key = _safe_key(
                {"campaign": "CLIVAR", "cruise": cruise, "station": station}
            )
            observation = {
                "observation_id_sha256": _json_sha(
                    [config["source_id"], "Sheet1", excel_row]
                ),
                "source_id": config["source_id"],
                "source_version": config["source_version"],
                "raw_workbook_relative_path": config["workbook_relative_path"],
                "raw_workbook_sha256": config["workbook_sha256"],
                "archive_member": "",
                "sheet": "Sheet1",
                "excel_row": excel_row,
                "data_row_ordinal": data_ordinal,
                "raw_locator": f"Sheet1!{excel_row}",
                "filename_coordinate": f"A{excel_row}",
                "filename_raw": filename,
                "campaign_raw": "CLIVAR",
                "experiment_raw": "CLIVAR",
                "experiment_status": "project_lead_confirmed_program_label",
                "cruise_or_line_raw": cruise,
                "station_raw": station,
                "cast_raw": "",
                "profile_raw": "",
                "bottle_primary_raw": bottle_primary,
                "bottle_secondary_raw": bottle_secondary,
                "sample_identity_key_sha256": sample_identity_key,
                "source_record_identity_key_sha256": source_record_key,
                "profile_group_key_sha256": profile_key,
                "datetime": datetime_text,
                "datetime_precision_and_timezone_status": datetime_status,
                "latitude": latitude if latitude is not None else "",
                "latitude_status": latitude_status,
                "longitude": longitude if longitude is not None else "",
                "longitude_status": longitude_status,
                "depth_m": depth if depth is not None else "",
                "depth_status": depth_status,
                "depth_source_coordinate": f"G{excel_row}",
                "pressure_raw_parsed": pressure if pressure is not None else "",
                "pressure_status": pressure_status,
                "pressure_source_coordinate": f"L{excel_row}",
                "pressure_to_depth_conversion": "not_performed",
                "auxiliary_depth_raw_parsed": (
                    auxiliary_depth if auxiliary_depth is not None else ""
                ),
                "auxiliary_depth_status": auxiliary_depth_status,
                "auxiliary_depth_source_coordinate": f"M{excel_row}",
                "duplicate_depth_header_resolution": (
                    "G_primary_M_unresolved_auxiliary_never_silently_substituted"
                ),
                "canonicalized_excel_row_sha256": row_digest,
                "exact_candidate_spectrum_sha256": spectrum_digest,
                "native_wavelength_min_nm": 275,
                "native_wavelength_max_nm": 729,
                "native_wavelength_header_cells": 455,
                "native_finite_cells": native_finite,
                "native_positive_cells": native_positive,
                "candidate_wavelength_min_nm": 275,
                "candidate_wavelength_max_nm": 500,
                "candidate_declared_cells": 226,
                "candidate_finite_cells": target_finite,
                "candidate_positive_cells": target_positive,
                "candidate_missing_or_invalid_cells": target_missing_or_invalid,
                "original_unit": "unavailable_not_declared_in_workbook_header",
                "normalized_unit": "unavailable_no_unit_conversion_performed",
                "napierian_decadic_semantics": (
                    "unresolved_pending_hash_bound_private_source_evidence"
                ),
                "measurement_protocol": (
                    "unresolved_pending_hash_bound_private_source_evidence"
                ),
                "filtration_protocol": (
                    "unresolved_pending_hash_bound_private_source_evidence"
                ),
                "blank_correction": (
                    "unresolved_pending_hash_bound_private_source_evidence"
                ),
                "baseline_correction": (
                    "unresolved_pending_hash_bound_private_source_evidence"
                ),
                "metadata_reason_codes": sorted(set(metadata_reasons)),
                "candidate_leakage_component_id": component_id,
                "exact_seabass_clivar_filename_match": filename.casefold()
                in seabass_basenames,
                "duplicate_cluster_ids": [],
                "covariate_join_status": (
                    "unavailable_not_evaluated_no_hash_bound_covariate_authority"
                ),
                "qc_disposition": (
                    "quarantined_pending_private_permission_and_semantic_resolution"
                    if target_positive
                    else "excluded_no_positive_candidate_target_cells"
                ),
                "accepted_qc": False,
                "approved_for_modeling": False,
            }
            observation["reason_codes"] = sorted(
                set(metadata_reasons + source_quarantine)
                | ({"target_range_incomplete"} if target_finite < 226 else set())
                | (
                    {"no_positive_candidate_target_cells"}
                    if target_positive == 0
                    else set()
                )
            )
            for reason in observation["reason_codes"]:
                reason_counts[("spectrum", reason)] += 1
            observations.append(observation)
            spectra.append(dict(observation))
    wavelength_rows = []
    for wavelength in range(275, 501):
        counter = wavelength_counts[wavelength]
        wavelength_rows.append(
            {
                "wavelength_nm": wavelength,
                "declared_spectra": len(observations),
                "positive_cells": counter["positive"],
                "negative_cells": counter["negative"],
                "zero_cells": counter["zero"],
                "missing_cells": counter["missing"],
                "sentinel_cells": counter["sentinel"],
                "non_finite_cells": counter["non_finite"],
                "formula_cells": counter["formula"],
                "parse_failure_cells": counter["parse_failure"],
                "quarantined_cells": counter["disposition_quarantined"],
                "excluded_cells": counter["disposition_excluded"],
                "accepted_cells": 0,
            }
        )
    return observations, spectra, cell_counts, reason_counts, wavelength_rows


def run_clivar_private_sample_lineage_audit(
    *,
    config_path: Path,
    source_registry_dir: Path,
    target_structure_dir: Path,
    seabass_metadata_dir: Path,
    bco_metadata_dir: Path,
    pangaea_sample_dir: Path,
    private_evidence_dir: Path,
    root_aliases_path: Path,
    output_dir: Path,
    repo_root: Path,
    local_root: Path,
    implementation_path: Path,
) -> dict[str, Any]:
    """Audit the private CLIVAR candidate only after all file/authority gates pass."""

    config = _load_yaml(config_path)
    _validate_config(config, mode="audit")
    aliases = _load_json(root_aliases_path)
    alias = str(config["source_root_alias"])
    if alias not in aliases:
        raise ClivarPrivateSampleAuditError("source root alias is unresolved")
    source_root = Path(str(aliases[alias]))
    if not source_root.is_absolute() or not source_root.is_dir():
        raise ClivarPrivateSampleAuditError(
            "source root alias is not an absolute directory"
        )
    authorities = _load_parent_authorities(
        config=config,
        source_registry_dir=source_registry_dir,
        target_structure_dir=target_structure_dir,
        seabass_metadata_dir=seabass_metadata_dir,
        bco_metadata_dir=bco_metadata_dir,
        pangaea_sample_dir=pangaea_sample_dir,
        private_evidence_dir=private_evidence_dir,
        repo_root=repo_root,
        local_root=local_root,
    )
    (
        v1_evidence,
        v1_clivar_parquet,
        v1_combined_parquet,
        v1_model_view_parquet,
        v1_machine_fields,
    ) = _verify_v1_evidence(
        config,
        aliases,
        repo_root=repo_root,
        local_root=local_root,
    )
    gate = _open_verified_workbook(
        config=config,
        source_root=source_root,
        validate_frozen_contract=True,
    )
    try:
        _validate_private_output_root(
            repo_root=repo_root,
            local_root=local_root,
            output_dir=output_dir,
            source_path=gate.source_path,
        )
        core_path = Path(str(sample_core.__file__)).resolve(strict=True)
        cache_key_payload = {
            "raw_file_sha256": config["workbook_sha256"],
            "raw_file_bytes": config["workbook_bytes"],
            "source_id": config["source_id"],
            "source_version": config["source_version"],
            "audit_config_sha256": _sha256(config_path),
            "adapter_implementation_sha256": _sha256(implementation_path),
            "core_implementation_sha256": _sha256(core_path),
            "artifact_schema_version": config["manifest_contract"]["artifact_version"],
            "dependency_versions": _dependency_versions(),
        }
        cache_root = local_root / "v2" / "cache" / "v2_sample_audit"
        try:
            cached = sample_core.materialize_content_cache(
                cache_root=cache_root,
                cache_key_payload=cache_key_payload,
                output_dir=output_dir,
                manifest_name="clivar_private_sample_lineage_audit_manifest.json",
                repo_root=repo_root,
                local_root=local_root,
            )
        except sample_core.SampleAuditCoreError as exc:
            raise ClivarPrivateSampleAuditError(str(exc)) from exc
        if cached is not None:
            return cached
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output_dir.name}.staging-", dir=output_dir.parent
            )
        )
        try:
            component = authorities["candidate_component"]
            seabass_file_rows = authorities["seabass_clivar_file_rows"]
            seabass_basenames = {
                PurePosixPath(row["relative_path"]).name.casefold()
                for row in seabass_file_rows
            }
            field_rows = _field_lineage(gate.structure, config)
            observations, spectra, cell_counts, reason_counts, wavelength_rows = (
                _parse_sheet1(
                    gate=gate,
                    config=config,
                    staging=staging,
                    component_id=component["component_id_sha256"],
                    seabass_basenames=seabass_basenames,
                    private_digest_key=authorities["private_value_digest_key"],
                )
            )
            clusters = _duplicate_clusters(observations)
            near_edges = _near_duplicate_edges(observations, config)
            near_clusters = _near_duplicate_clusters(near_edges)
            cross_source_candidates, cross_source_summary = (
                _cross_source_overlap_candidates(
                    observations=observations,
                    seabass_file_rows=seabass_file_rows,
                    pangaea_spectra=authorities["pangaea_spectra"],
                )
            )
            for row in observations:
                row["duplicate_cluster_ids"] = json.dumps(
                    sorted(row["duplicate_cluster_ids"]), separators=(",", ":")
                )
            spectra = [dict(row) for row in observations]
            v1_relation = _v1_row_reconciliation(
                clivar_parquet=v1_clivar_parquet,
                combined_parquet=v1_combined_parquet,
                model_view_parquet=v1_model_view_parquet,
                observations=observations,
            )
            depth_rows = _depth_distribution(observations)
            exact_basename_matches = sum(
                bool(row["exact_seabass_clivar_filename_match"]) for row in observations
            )
            family_rows = authorities["clivar_family_rows"]
            overlap_rows = [
                {
                    "overlap_scope": "SeaBASS experiment=CLIVAR families",
                    "family_count": len(family_rows),
                    "file_count": sum(int(row["file_count"]) for row in family_rows),
                    "bytes": sum(int(row["bytes"]) for row in family_rows),
                    "workbook_filename_exact_matches": exact_basename_matches,
                    "match_semantics": "exact_casefolded_basename_candidate_only",
                    "automatic_duplicate_exclusion": False,
                    "formal_split_authority": False,
                },
                {
                    "overlap_scope": "SeaBASS UCSB/CRSEO/clivar registered file family",
                    "family_count": "",
                    "file_count": len(seabass_file_rows),
                    "bytes": sum(int(row["bytes"]) for row in seabass_file_rows),
                    "workbook_filename_exact_matches": exact_basename_matches,
                    "match_semantics": "exact_casefolded_basename_candidate_only",
                    "automatic_duplicate_exclusion": False,
                    "formal_split_authority": False,
                },
            ]
            status_fields = (
                "positive",
                "negative",
                "zero",
                "missing",
                "sentinel",
                "non_finite",
                "formula",
                "parse_failure",
            )
            total_cells = sum(cell_counts[field] for field in status_fields)
            positive_cells = cell_counts["positive"]
            nonpositive_or_missing = total_cells - positive_cells
            quarantined_spectra = sum(
                str(row["qc_disposition"]).startswith("quarantined")
                for row in observations
            )
            excluded_spectra = len(observations) - quarantined_spectra
            duplicate_counts = Counter(row["cluster_type"] for row in clusters)

            def unique(field: str) -> int:
                return len(
                    {
                        str(row[field]).strip().casefold()
                        for row in observations
                        if str(row[field]).strip()
                    }
                )

            source_summary = {
                "source_id": config["source_id"],
                "source_version": config["source_version"],
                "public_availability": False,
                "workbook_files": 1,
                "workbook_bytes": config["workbook_bytes"],
                "workbook_sheets": len(gate.structure["sheets"]),
                "target_data_sheets": 1,
                "excluded_non_target_support_sheets": 1,
                "cruise_or_line_count": unique("cruise_or_line_raw"),
                "station_count": unique("station_raw"),
                "cast_count": unique("cast_raw"),
                "profile_group_count": unique("profile_group_key_sha256"),
                "sample_identity_count": unique("sample_identity_key_sha256"),
                "spectra": len(observations),
                "declared_candidate_target_cells": total_cells,
                "positive_candidate_target_cells": positive_cells,
                "nonpositive_or_missing_candidate_target_cells": nonpositive_or_missing,
                "accepted_qc_spectra": 0,
                "excluded_spectra": excluded_spectra,
                "quarantined_spectra": quarantined_spectra,
                "accepted_qc_target_cells": 0,
                "excluded_target_cells": cell_counts["disposition_excluded"],
                "quarantined_target_cells": cell_counts["disposition_quarantined"],
                "exact_row_duplicate_clusters": duplicate_counts[
                    "exact_canonicalized_excel_row"
                ],
                "exact_sample_duplicate_clusters": duplicate_counts[
                    "exact_physical_sample_identity"
                ],
                "exact_spectrum_duplicate_clusters": duplicate_counts[
                    "exact_candidate_spectrum"
                ],
                "near_duplicate_candidate_edges": len(near_edges),
                "near_duplicate_candidate_clusters": len(near_clusters),
                "cross_source_duplicate_candidate_pairs": len(cross_source_candidates),
                "deep_spectra_ge_1000_m": sum(
                    row["depth_m"] != "" and float(row["depth_m"]) >= 1000
                    for row in observations
                ),
                "maximum_depth_m": max(
                    (
                        float(row["depth_m"])
                        for row in observations
                        if row["depth_m"] != ""
                    ),
                    default="",
                ),
                "native_wavelength_min_nm": 275,
                "native_wavelength_max_nm": 729,
                "candidate_wavelength_min_nm": 275,
                "candidate_wavelength_max_nm": 500,
                "covariate_join_coverage_status": (
                    "unavailable_not_evaluated_no_hash_bound_covariate_authority"
                ),
                "private_permission_status": (
                    "pending_no_hash_bound_authorization_or_transfer_evidence"
                ),
                "modeling_disposition": (
                    "quarantined_training_candidate_pending_sample_audit"
                ),
                "approved_for_modeling": False,
                "formal_split_authority": False,
            }
            counts = {
                "sources": 1,
                "workbook_files": 1,
                "workbook_sheets": len(gate.structure["sheets"]),
                "target_data_sheets": 1,
                "excluded_non_target_support_sheets": 1,
                "spectra": len(observations),
                "declared_candidate_target_cells": total_cells,
                **{
                    f"{field}_candidate_target_cells": cell_counts[field]
                    for field in status_fields
                },
                "accepted_qc_spectra": 0,
                "excluded_spectra": excluded_spectra,
                "quarantined_spectra": quarantined_spectra,
                "accepted_qc_target_cells": 0,
                "excluded_target_cells": cell_counts["disposition_excluded"],
                "quarantined_target_cells": cell_counts["disposition_quarantined"],
                "exact_duplicate_clusters": len(clusters),
                "exact_row_duplicate_clusters": source_summary[
                    "exact_row_duplicate_clusters"
                ],
                "exact_sample_duplicate_clusters": source_summary[
                    "exact_sample_duplicate_clusters"
                ],
                "exact_spectrum_duplicate_clusters": source_summary[
                    "exact_spectrum_duplicate_clusters"
                ],
                "near_duplicate_candidate_edges": len(near_edges),
                "near_duplicate_candidate_clusters": len(near_clusters),
                "cross_source_duplicate_candidate_pairs": len(cross_source_candidates),
                "seabass_clivar_exact_filename_matches": exact_basename_matches,
            }
            if total_cells != len(observations) * 226:
                raise ClivarPrivateSampleAuditError(
                    "spectrum/cell reconciliation failed"
                )
            if (
                total_cells
                != cell_counts["disposition_excluded"]
                + cell_counts["disposition_quarantined"]
            ):
                raise ClivarPrivateSampleAuditError(
                    "cell disposition reconciliation failed"
                )
            if len(observations) != quarantined_spectra + excluded_spectra:
                raise ClivarPrivateSampleAuditError(
                    "spectrum disposition reconciliation failed"
                )

            reconciliation = [
                (
                    "fresh_raw_clivar_spectra_vs_v1_delta",
                    v1_machine_fields["clivar_delta_samples"],
                    len(observations),
                ),
                (
                    "v1_derived_clivar_sample_parquet_rows",
                    v1_machine_fields["clivar_delta_samples"],
                    v1_relation["v1_clivar_rows"],
                ),
                (
                    "v1_derived_combined_sample_parquet_rows",
                    v1_machine_fields["combined_samples"],
                    v1_relation["v1_combined_rows"],
                ),
                (
                    "v1_derived_augmented_model_view_sample_rows",
                    v1_machine_fields["augmented_model_view_samples_275_500"],
                    v1_relation["v1_augmented_model_view_rows"],
                ),
                (
                    "fresh_raw_clivar_positive_cells_275_500",
                    v1_machine_fields["clivar_positive_observed_cells_275_500"],
                    positive_cells,
                ),
                (
                    "fresh_raw_clivar_nonpositive_or_missing_cells_275_500",
                    v1_machine_fields["clivar_nonpositive_or_missing_cells_275_500"],
                    nonpositive_or_missing,
                ),
                (
                    "fresh_raw_clivar_declared_cells_275_500",
                    int(v1_machine_fields["clivar_delta_samples"]) * 226,
                    total_cells,
                ),
            ]
            reconciliation_rows = [
                {
                    "metric": metric,
                    "historical_v1_anchor": expected,
                    "fresh_raw_workbook_audit": actual,
                    "difference_fresh_minus_anchor": actual - int(expected),
                    "status": "reproduced"
                    if actual == int(expected)
                    else "not_reproduced",
                    "authority_boundary": (
                        "v1_anchor_reconciliation_only_fresh_workbook_is_v2_raw_authority"
                    ),
                }
                for metric, expected, actual in reconciliation
            ]
            for key, value in v1_relation.items():
                if isinstance(value, int):
                    reconciliation_rows.append(
                        {
                            "metric": key,
                            "historical_v1_anchor": "",
                            "fresh_raw_workbook_audit": value,
                            "difference_fresh_minus_anchor": "",
                            "status": "machine_observed_reconciliation_evidence",
                            "authority_boundary": v1_relation["authority_role"],
                        }
                    )
            exclusion_rows = [
                {
                    "source_id": config["source_id"],
                    "grain": grain,
                    "reason_code": reason,
                    "count": count,
                }
                for (grain, reason), count in sorted(reason_counts.items())
            ]
            covariate_rows = [
                {
                    "source_id": config["source_id"],
                    "eligible_spectra": len(observations),
                    "evaluated_spectra": 0,
                    "matched_spectra": "",
                    "coverage_fraction": "",
                    "status": (
                        "unavailable_not_evaluated_no_hash_bound_covariate_authority"
                    ),
                }
            ]
            finding_rows: list[dict[str, Any]] = []

            paths = {
                "workbook_structure": staging / "clivar_workbook_structure.json",
                "field_lineage": staging / "clivar_field_lineage.csv",
                "observation_lineage": staging / "clivar_observation_lineage.jsonl",
                "spectrum_lineage": staging / "clivar_spectrum_lineage.jsonl",
                "target_cell_qc": staging / "clivar_target_cell_qc.jsonl.gz",
                "exclusion_counts": staging / "clivar_exclusion_counts.csv",
                "duplicate_clusters": staging / "clivar_exact_duplicate_clusters.csv",
                "near_duplicate_edges": staging / "clivar_near_duplicate_edges.jsonl",
                "near_duplicate_clusters": staging
                / "clivar_near_duplicate_clusters.csv",
                "cross_source_duplicate_candidates": staging
                / "clivar_cross_source_duplicate_candidates.jsonl",
                "cross_source_overlap_summary": staging
                / "clivar_cross_source_overlap_summary.csv",
                "depth_distribution": staging / "clivar_depth_distribution.csv",
                "wavelength_coverage": staging / "clivar_wavelength_coverage.csv",
                "covariate_join_coverage": staging
                / "clivar_covariate_join_coverage.csv",
                "v1_reconciliation": staging / "clivar_v1_reconciliation.csv",
                "candidate_leakage_components": staging
                / "clivar_candidate_leakage_components.csv",
                "seabass_overlap_summary": staging
                / "clivar_seabass_overlap_summary.csv",
                "source_summary": staging / "clivar_source_summary.csv",
                "findings": staging / "findings.csv",
                "manifest": staging
                / "clivar_private_sample_lineage_audit_manifest.json",
            }
            workbook_structure = {
                "schema_version": 1,
                "source_id": config["source_id"],
                "workbook_relative_path": config["workbook_relative_path"],
                "workbook_bytes": config["workbook_bytes"],
                "workbook_sha256": config["workbook_sha256"],
                "structure": gate.structure,
                "sheet_roles": {
                    "Sheet1": "target_data_rows_audited_after_gate",
                    "Sheet2": "excluded_non_target_support_sheet_rows_not_iterated",
                },
            }
            _write_json(paths["workbook_structure"], workbook_structure)
            _write_csv(paths["field_lineage"], field_rows, list(field_rows[0]))
            _write_jsonl(paths["observation_lineage"], observations)
            _write_jsonl(paths["spectrum_lineage"], spectra)
            _write_csv(
                paths["exclusion_counts"],
                exclusion_rows,
                ["source_id", "grain", "reason_code", "count"],
            )
            _write_csv(
                paths["duplicate_clusters"],
                clusters,
                [
                    "cluster_type",
                    "cluster_id_sha256",
                    "member_count",
                    "member_excel_rows",
                    "member_locator_set_sha256",
                    "candidate_leakage_review_only",
                    "automatic_exclusion",
                    "formal_split_authority",
                ],
            )
            _write_jsonl(paths["near_duplicate_edges"], near_edges)
            _write_csv(
                paths["near_duplicate_clusters"],
                near_clusters,
                [
                    "cluster_type",
                    "cluster_id_sha256",
                    "member_count",
                    "member_excel_rows",
                    "member_locator_set_sha256",
                    "candidate_leakage_review_only",
                    "automatic_exclusion",
                    "formal_split_authority",
                ],
            )
            _write_jsonl(
                paths["cross_source_duplicate_candidates"], cross_source_candidates
            )
            _write_csv(
                paths["cross_source_overlap_summary"],
                cross_source_summary,
                list(cross_source_summary[0]),
            )
            _write_csv(paths["depth_distribution"], depth_rows, list(depth_rows[0]))
            _write_csv(
                paths["wavelength_coverage"], wavelength_rows, list(wavelength_rows[0])
            )
            _write_csv(
                paths["covariate_join_coverage"],
                covariate_rows,
                list(covariate_rows[0]),
            )
            _write_csv(
                paths["v1_reconciliation"],
                reconciliation_rows,
                list(reconciliation_rows[0]),
            )
            _write_csv(
                paths["candidate_leakage_components"], [component], list(component)
            )
            _write_csv(
                paths["seabass_overlap_summary"], overlap_rows, list(overlap_rows[0])
            )
            _write_csv(paths["source_summary"], [source_summary], list(source_summary))
            _write_csv(paths["findings"], finding_rows, ["severity", "kind", "detail"])

            schemas = {
                "workbook_structure": [
                    "schema_version",
                    "source_id",
                    "workbook_relative_path",
                    "workbook_bytes",
                    "workbook_sha256",
                    "structure",
                    "sheet_roles",
                ],
                "field_lineage": list(field_rows[0]),
                "observation_lineage": list(observations[0]),
                "spectrum_lineage": list(spectra[0]),
                "target_cell_qc": [
                    "source_id",
                    "source_version",
                    "raw_workbook_relative_path",
                    "raw_workbook_sha256",
                    "sheet",
                    "excel_row",
                    "cell_coordinate",
                    "raw_field_name",
                    "wavelength_nm",
                    "keyed_canonicalized_excel_cell_value_hmac_sha256",
                    "value_status",
                    "original_unit",
                    "normalized_unit",
                    "napierian_decadic_semantics",
                    "measurement_protocol",
                    "filtration_protocol",
                    "blank_correction",
                    "baseline_correction",
                    "qc_disposition",
                    "accepted_qc",
                    "reason_codes",
                    "candidate_leakage_component_id",
                    "formal_split_authority",
                ],
                "exclusion_counts": ["source_id", "grain", "reason_code", "count"],
                "duplicate_clusters": [
                    "cluster_type",
                    "cluster_id_sha256",
                    "member_count",
                    "member_excel_rows",
                    "member_locator_set_sha256",
                    "candidate_leakage_review_only",
                    "automatic_exclusion",
                    "formal_split_authority",
                ],
                "near_duplicate_edges": list(near_edges[0])
                if near_edges
                else [
                    "edge_id_sha256",
                    "left_sheet",
                    "left_excel_row",
                    "right_sheet",
                    "right_excel_row",
                    "time_delta_seconds",
                    "distance_km",
                    "depth_delta_m",
                    "wavelength_support_relation",
                    "candidate_review_only",
                    "automatic_exclusion",
                    "formal_split_authority",
                ],
                "near_duplicate_clusters": [
                    "cluster_type",
                    "cluster_id_sha256",
                    "member_count",
                    "member_excel_rows",
                    "member_locator_set_sha256",
                    "candidate_leakage_review_only",
                    "automatic_exclusion",
                    "formal_split_authority",
                ],
                "cross_source_duplicate_candidates": (
                    list(cross_source_candidates[0])
                    if cross_source_candidates
                    else [
                        "candidate_id_sha256",
                        "left_source_id",
                        "left_locator",
                        "right_source_id",
                        "right_locator",
                        "match_basis",
                        "time_delta_seconds",
                        "distance_km",
                        "depth_delta_m",
                        "wavelength_support_relation",
                        "automatic_exclusion",
                        "candidate_review_only",
                        "formal_split_authority",
                    ]
                ),
                "cross_source_overlap_summary": list(cross_source_summary[0]),
                "depth_distribution": list(depth_rows[0]),
                "wavelength_coverage": list(wavelength_rows[0]),
                "covariate_join_coverage": list(covariate_rows[0]),
                "v1_reconciliation": list(reconciliation_rows[0]),
                "candidate_leakage_components": list(component),
                "seabass_overlap_summary": list(overlap_rows[0]),
                "source_summary": list(source_summary),
                "findings": ["severity", "kind", "detail"],
            }
            row_counts = {
                "workbook_structure": 1,
                "field_lineage": len(field_rows),
                "observation_lineage": len(observations),
                "spectrum_lineage": len(spectra),
                "target_cell_qc": total_cells,
                "exclusion_counts": len(exclusion_rows),
                "duplicate_clusters": len(clusters),
                "near_duplicate_edges": len(near_edges),
                "near_duplicate_clusters": len(near_clusters),
                "cross_source_duplicate_candidates": len(cross_source_candidates),
                "cross_source_overlap_summary": len(cross_source_summary),
                "depth_distribution": len(depth_rows),
                "wavelength_coverage": len(wavelength_rows),
                "covariate_join_coverage": len(covariate_rows),
                "v1_reconciliation": len(reconciliation_rows),
                "candidate_leakage_components": 1,
                "seabass_overlap_summary": len(overlap_rows),
                "source_summary": 1,
                "findings": 0,
            }
            grains = {
                "workbook_structure": "hash_bound_workbook",
                "field_lineage": "workbook_field",
                "observation_lineage": "workbook_observation_row",
                "spectrum_lineage": "candidate_spectrum",
                "target_cell_qc": "candidate_target_cell_without_raw_value",
                "exclusion_counts": "grain_reason_aggregate",
                "duplicate_clusters": "exact_duplicate_cluster",
                "near_duplicate_edges": "candidate_near_duplicate_pair",
                "near_duplicate_clusters": "candidate_near_duplicate_component",
                "cross_source_duplicate_candidates": (
                    "cross_source_candidate_duplicate_pair"
                ),
                "cross_source_overlap_summary": "cross_source_overlap_scope",
                "depth_distribution": "depth_bin_or_summary",
                "wavelength_coverage": "candidate_wavelength",
                "covariate_join_coverage": "source_join_status",
                "v1_reconciliation": "reconciliation_metric",
                "candidate_leakage_components": "candidate_connected_component",
                "seabass_overlap_summary": "overlap_scope",
                "source_summary": "registered_source",
                "findings": "audit_finding",
            }
            artifacts = {
                key: _artifact(
                    path=paths[key],
                    row_count=row_counts[key],
                    grain=grains[key],
                    schema_fields=schemas[key],
                    config=config,
                )
                for key in row_counts
            }
            source_summary_sha256 = _json_sha([source_summary])
            implementation = implementation_path.resolve(strict=True)
            cli_path = (
                repo_root / "scripts" / "audit_v2_clivar_private_sample_lineage.py"
            )
            manifest = {
                "schema_version": 1,
                "artifact_id": config["audit_id"],
                "artifact_version": config["manifest_contract"]["artifact_version"],
                "scope": config["manifest_contract"]["scope"],
                "grain": config["manifest_contract"]["grain"],
                "status": "completed_all_records_quarantined_or_excluded_hash_bound",
                "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "replay_command": config["manifest_contract"]["replay_command"],
                "environment": {
                    "python_implementation": platform.python_implementation(),
                    "python_version": platform.python_version(),
                    "platform_system": platform.system(),
                    "platform_release": platform.release(),
                    "machine": platform.machine(),
                    "openpyxl_version": __import__("openpyxl").__version__,
                    "pyarrow_version": __import__("pyarrow").__version__,
                    "pyyaml_version": str(yaml.__version__),
                },
                "code": {
                    "git_head": _git_head(repo_root),
                    "implementation_sha256": _sha256(implementation),
                    "cli_sha256": _sha256(cli_path),
                },
                "config_sha256": _sha256(config_path),
                "content_addressed_cache": {
                    "cache_schema_version": sample_core.CACHE_SCHEMA_VERSION,
                    "cache_key": sample_core.cache_key(cache_key_payload),
                    "cache_key_payload": cache_key_payload,
                    "formal_scan_for_this_payload": True,
                    "cache_hit_reuse_requires_all_artifact_size_and_sha256_checks": True,
                    "raw_target_values_cached": False,
                },
                "ordered_parent_artifacts": [
                    {
                        "role": "source_registry_manifest",
                        "sha256": config["source_registry_authority"][
                            "manifest_sha256"
                        ],
                    },
                    {
                        "role": "source_registry_source_file_map",
                        "sha256": config["source_registry_authority"][
                            "source_file_map_sha256"
                        ],
                    },
                    {
                        "role": "source_registry_source_summary",
                        "sha256": config["source_registry_authority"][
                            "source_summary_sha256"
                        ],
                    },
                    {
                        "role": "generic_target_delegation_manifest",
                        "sha256": config["generic_target_delegation_authority"][
                            "manifest_sha256"
                        ],
                    },
                    {
                        "role": "private_evidence_manifest",
                        "sha256": config["private_evidence_contract"][
                            "expected_manifest_sha256"
                        ],
                    },
                    {
                        "role": "seabass_metadata_manifest",
                        "sha256": config["overlap_authorities"]["seabass_metadata"][
                            "manifest_sha256"
                        ],
                    },
                    {
                        "role": "seabass_source_families",
                        "sha256": config["overlap_authorities"]["seabass_metadata"][
                            "source_families_sha256"
                        ],
                    },
                    {
                        "role": "bco_nomad_seabass_manifest",
                        "sha256": config["overlap_authorities"][
                            "bco_nomad_seabass_components"
                        ]["manifest_sha256"],
                    },
                    {
                        "role": "bco_nomad_seabass_components",
                        "sha256": config["overlap_authorities"][
                            "bco_nomad_seabass_components"
                        ]["components_sha256"],
                    },
                    {
                        "role": "pangaea_sample_lineage_manifest",
                        "sha256": config["overlap_authorities"][
                            "pangaea_sample_lineage"
                        ]["manifest_sha256"],
                    },
                    {
                        "role": "pangaea_spectrum_lineage",
                        "sha256": config["overlap_authorities"][
                            "pangaea_sample_lineage"
                        ]["spectrum_lineage_sha256"],
                    },
                    *v1_evidence,
                ],
                "ordered_parent_files": [
                    {
                        "source_id": config["source_id"],
                        "relative_path": config["workbook_relative_path"],
                        "bytes": config["workbook_bytes"],
                        "sha256": config["workbook_sha256"],
                    }
                ],
                "candidate_leakage_component": component,
                "source_summary_rows_sha256": source_summary_sha256,
                "v1_reconciliation_rows_sha256": _json_sha(reconciliation_rows),
                "counts": counts,
                "artifacts": artifacts,
                "checks": {
                    "target_access_gate": "passed",
                    "workbook_same_handle_size_sha_and_identity": "passed",
                    "workbook_container_sheet_header_dimension_signature": "passed",
                    "authority_artifact_hashes": "passed",
                    "private_permission_evidence": "unavailable_source_remains_quarantined",
                    "source_cell_spectrum_reconciliation": "passed",
                    "v1_historical_evidence_hashes_and_row_mapping": "passed",
                    "seabass_exact_basename_overlap_candidates": "passed",
                    "pangaea_sample_overlap": (
                        "unavailable_no_hash_bound_comparable_cross_source_"
                        "sample_identity_and_clivar_timezone_semantics_unresolved"
                    ),
                    "bco_nomad_sample_overlap": (
                        "unavailable_no_hash_bound_sample_lineage_in_parent_"
                        "authority_conservative_component_applied"
                    ),
                    "machine_statistics_frozen_by_manifest_and_artifact_hashes": "passed",
                    "covariate_join_coverage": "unavailable_not_evaluated_no_hash_bound_covariate_authority",
                },
                "declarations": {
                    "workbook_opened_after_complete_gate": True,
                    "sheet1_target_rows_parsed": True,
                    "sheet2_support_rows_parsed": False,
                    "ordinary_candidate_target_values_read": True,
                    "raw_target_values_persisted": False,
                    "keyed_nonreversible_target_HMACs_and_classes_persisted": True,
                    "unkeyed_cell_level_target_hashes_persisted": False,
                    "target_derived_predictors_created": False,
                    "private_email_body_or_contact_details_persisted": False,
                    "private_absolute_paths_persisted": False,
                    "v1_derived_parquet_role": "historical_reconciliation_only_not_v2_raw_authority",
                    "e16_scope": False,
                    "training_started": False,
                    "formal_split_authority_created": False,
                    "candidate_component_not_promoted_to_formal_split": True,
                    "files_moved_deleted_or_modified": False,
                    "scientific_resolution_changed": False,
                    "approved_for_modeling": False,
                    "all_records_quarantined_or_excluded": True,
                },
                "storage_and_retention": {
                    "storage_class": config["manifest_contract"]["storage_class"],
                    "portable_root": "${SPVA_AG_LOCAL_ROOT}/v2/audits",
                    "retention_rule": config["manifest_contract"]["retention_rule"],
                    "raw_sources_modified": False,
                },
                "review": {
                    "verdict": config["manifest_contract"][
                        "reviewer_verdict_at_generation"
                    ],
                    "supersession_status": config["manifest_contract"][
                        "supersession_status"
                    ],
                },
            }
            _write_json(paths["manifest"], manifest)
            try:
                sample_core.publish_content_cache(
                    source_dir=staging,
                    cache_root=cache_root,
                    cache_key_payload=cache_key_payload,
                    repo_root=repo_root,
                    local_root=local_root,
                    audit_manifest_name=(
                        "clivar_private_sample_lineage_audit_manifest.json"
                    ),
                )
                sample_core.publish_fresh_tree(
                    staging=staging,
                    output_dir=output_dir,
                    error_type=ClivarPrivateSampleAuditError,
                )
            except sample_core.SampleAuditCoreError as exc:
                raise ClivarPrivateSampleAuditError(str(exc)) from exc
            return manifest
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    finally:
        _close_gate(gate)
