"""Fail-closed validation for the manuscript evidence ledger."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

import yaml


class EvidenceLedgerError(ValueError):
    """Raised when a manuscript evidence ledger violates its contract."""


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_AUTHORITY_ID_RE = re.compile(r"^AUTH_[A-Z0-9_]+$")
_CLAIM_ID_RE = re.compile(r"^CLM_[A-Z0-9_]+$")
_BIB_KEY_RE = re.compile(r"@[A-Za-z]+\s*\{\s*([^,\s]+)")
_ALLOWED_AVAILABILITY = {"tracked", "local_only"}
_ALLOWED_EVIDENCE_CLASSES = {
    "confirmatory",
    "retrospective",
    "sensitivity",
    "diagnostic",
    "governance",
}
_ALLOWED_INTEGRATION = {"present", "planned"}
_ALLOWED_STATUS = {"supported", "unavailable", "pending_external"}
_ALLOWED_CONFIDENCE = {"high", "medium", "low"}
_FORBIDDEN_AUTHORITY_FRAGMENTS = (
    "E14_metric_aggregation_sensitivity/v1",
    "E15_seed_group_uncertainty/v1",
    "E20_postprocessing_fairness/v1",
    "E20_postprocessing_fairness/v2",
    "ag_pi_half_width",
    "with_intervals",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalized_text(value: str) -> str:
    return " ".join(value.split())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceLedgerError(message)


def _relative_posix_path(value: Any, *, field: str) -> str:
    _require(isinstance(value, str) and value, f"{field} must be a non-empty string")
    _require("\\" not in value and ":" not in value, f"{field} must be repository-relative POSIX")
    path = PurePosixPath(value)
    _require(not path.is_absolute() and ".." not in path.parts, f"{field} must stay inside repository")
    return value


def _bibliography_keys(path: Path) -> set[str]:
    _require(path.is_file(), f"bibliography not found: {path}")
    return set(_BIB_KEY_RE.findall(path.read_text(encoding="utf-8")))


def _is_git_tracked(project_root: Path, path_value: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(project_root), "ls-files", "--error-unmatch", "--", path_value],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def _validate_authorities(
    project_root: Path,
    payload: dict[str, Any],
    *,
    require_local_authorities: bool,
) -> dict[str, dict[str, Any]]:
    authorities = payload.get("authorities")
    _require(isinstance(authorities, dict) and authorities, "authorities must be a non-empty mapping")

    for authority_id, authority in authorities.items():
        _require(bool(_AUTHORITY_ID_RE.fullmatch(str(authority_id))), f"invalid authority id: {authority_id}")
        _require(isinstance(authority, dict), f"{authority_id} must be a mapping")
        path_value = _relative_posix_path(authority.get("path"), field=f"{authority_id}.path")
        _require(
            not any(fragment in path_value for fragment in _FORBIDDEN_AUTHORITY_FRAGMENTS),
            f"{authority_id} cites a superseded or forbidden authority",
        )
        availability = authority.get("availability")
        _require(
            availability in _ALLOWED_AVAILABILITY,
            f"{authority_id}.availability must be tracked or local_only",
        )
        _require(authority.get("status") == "current", f"{authority_id} is not current")
        expected_sha = authority.get("sha256")
        _require(
            isinstance(expected_sha, str) and bool(_SHA256_RE.fullmatch(expected_sha)),
            f"{authority_id}.sha256 must be lowercase SHA-256",
        )
        authority_path = project_root / PurePosixPath(path_value)
        if availability == "tracked":
            _require(authority_path.is_file(), f"tracked authority missing: {path_value}")
            _require(
                _is_git_tracked(project_root, path_value),
                f"tracked authority is not in the Git index: {path_value}",
            )
        if availability == "local_only" and require_local_authorities:
            _require(
                authority_path.is_file(),
                f"required local-only authority missing: {path_value}",
            )
        if authority_path.is_file():
            actual_sha = _sha256_file(authority_path)
            _require(
                actual_sha == expected_sha,
                f"SHA-256 mismatch for {authority_id}: expected {expected_sha}, got {actual_sha}",
            )
    return authorities


def _validate_claims(
    project_root: Path,
    payload: dict[str, Any],
    authorities: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    claims = payload.get("claims")
    _require(isinstance(claims, list) and claims, "claims must be a non-empty list")
    bibliography = payload.get("bibliography")
    _require(
        bibliography == "manuscript/references.bib",
        "bibliography must be manuscript/references.bib in bib-first mode",
    )
    bibliography_path = project_root / _relative_posix_path(bibliography, field="bibliography")
    known_citation_keys = _bibliography_keys(bibliography_path)
    seen_ids: set[str] = set()

    required_text_fields = (
        "exact_wording",
        "metric_definition",
        "aggregation",
        "support",
        "mandatory_caveat",
        "reviewer_limitation",
    )
    for claim in claims:
        _require(isinstance(claim, dict), "each claim must be a mapping")
        claim_id = claim.get("claim_id")
        _require(bool(_CLAIM_ID_RE.fullmatch(str(claim_id))), f"invalid claim id: {claim_id}")
        _require(claim_id not in seen_ids, f"duplicate claim id: {claim_id}")
        seen_ids.add(claim_id)
        for field in required_text_fields:
            _require(
                isinstance(claim.get(field), str) and bool(claim[field].strip()),
                f"{claim_id}.{field} must be a non-empty string",
            )
        _require(isinstance(claim.get("main_claim"), bool), f"{claim_id}.main_claim must be boolean")
        _require(
            claim.get("evidence_class") in _ALLOWED_EVIDENCE_CLASSES,
            f"{claim_id}.evidence_class is invalid",
        )
        _require(claim.get("status") in _ALLOWED_STATUS, f"{claim_id}.status is invalid")
        _require(
            claim.get("confidence") in _ALLOWED_CONFIDENCE,
            f"{claim_id}.confidence is invalid",
        )
        integration = claim.get("integration_status")
        _require(integration in _ALLOWED_INTEGRATION, f"{claim_id}.integration_status is invalid")
        authority_id = claim.get("authority_id")
        _require(
            isinstance(authority_id, str) and authority_id in authorities,
            f"{claim_id} must have exactly one authority_id",
        )
        row_keys = claim.get("row_keys")
        _require(
            isinstance(row_keys, list)
            and row_keys
            and all(isinstance(value, str) and value for value in row_keys),
            f"{claim_id}.row_keys must be a non-empty string list",
        )
        citation_keys = claim.get("citation_keys")
        _require(
            isinstance(citation_keys, list)
            and all(isinstance(value, str) and value for value in citation_keys),
            f"{claim_id}.citation_keys must be a string list",
        )
        unresolved = sorted(set(citation_keys) - known_citation_keys)
        _require(not unresolved, f"{claim_id} has unresolved citation key(s): {', '.join(unresolved)}")
        locations = claim.get("manuscript_locations")
        _require(isinstance(locations, list) and locations, f"{claim_id} needs manuscript_locations")
        wording_found = False
        for location in locations:
            _require(isinstance(location, dict), f"{claim_id} location must be a mapping")
            location_path_value = _relative_posix_path(
                location.get("path"), field=f"{claim_id}.manuscript_locations.path"
            )
            _require(
                isinstance(location.get("section"), str) and location["section"].strip(),
                f"{claim_id} location requires section",
            )
            location_path = project_root / PurePosixPath(location_path_value)
            _require(location_path.is_file(), f"{claim_id} manuscript location missing: {location_path_value}")
            if _normalized_text(claim["exact_wording"]) in _normalized_text(
                location_path.read_text(encoding="utf-8")
            ):
                wording_found = True
        if integration == "present":
            _require(wording_found, f"{claim_id} exact wording not found at a declared location")
    return claims


def load_and_validate_evidence_ledger(
    project_root: Path,
    ledger_path: Path,
    *,
    require_local_authorities: bool = False,
) -> dict[str, int]:
    """Load and validate the current evidence ledger, returning aggregate counts."""

    project_root = project_root.resolve()
    _require(ledger_path.is_file(), f"evidence ledger not found: {ledger_path}")
    payload = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
    _require(isinstance(payload, dict), "evidence ledger root must be a mapping")
    _require(payload.get("schema_version") == 1, "schema_version must be 1")
    authorities = _validate_authorities(
        project_root,
        payload,
        require_local_authorities=require_local_authorities,
    )
    claims = _validate_claims(project_root, payload, authorities)
    return {
        "schema_version": 1,
        "authority_count": len(authorities),
        "claim_count": len(claims),
        "main_claim_count": sum(bool(claim["main_claim"]) for claim in claims),
        "planned_integration_count": sum(
            claim["integration_status"] == "planned" for claim in claims
        ),
    }
