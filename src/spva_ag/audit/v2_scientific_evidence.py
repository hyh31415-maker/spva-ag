"""Freeze and validate official scientific evidence for v2 semantic closures."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pypdf
import yaml

from spva_ag.audit.v2_sample_audit_core import json_sha, sha256_path


class ScientificEvidenceError(RuntimeError):
    """Raised when a scientific evidence object or claim does not verify."""


def _config(path: Path) -> Mapping[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ScientificEvidenceError("scientific evidence config is not a mapping")
    return payload


def _normalized_text(value: str) -> str:
    return " ".join(value.replace("\u00ad", "").split()).casefold()


def _validate_claim(path: Path, claim: Mapping[str, Any]) -> str:
    kind = str(claim.get("validator") or "")
    required = list(map(str, claim.get("contains_all", ())))
    if not required:
        raise ScientificEvidenceError("claim validator has no required text")
    if kind == "utf8_contains_all":
        text = path.read_text(encoding="utf-8", errors="strict")
    elif kind == "pdf_page_contains_all":
        page_index = int(claim.get("pdf_page_index", -1))
        reader = pypdf.PdfReader(path)
        if page_index < 0 or page_index >= len(reader.pages):
            raise ScientificEvidenceError("claim PDF page is outside the document")
        text = reader.pages[page_index].extract_text() or ""
    else:
        raise ScientificEvidenceError(f"unsupported claim validator: {kind}")
    normalized = _normalized_text(text)
    missing = [item for item in required if _normalized_text(item) not in normalized]
    if missing:
        raise ScientificEvidenceError(
            f"evidence claim text is absent for {claim.get('claim_id')}: {missing}"
        )
    return json_sha(
        {
            "validator": kind,
            "pdf_page_index": claim.get("pdf_page_index"),
            "contains_all": required,
        }
    )


def build_scientific_evidence_authority(
    *,
    config_path: Path,
    download_cache: Path,
    inherited_authority_root: Path,
    supplemental_inherited_authority_root: Path | None = None,
    output_root: Path,
) -> dict[str, Any]:
    config = _config(config_path)
    if int(config.get("schema_version", -1)) != 1:
        raise ScientificEvidenceError("unsupported scientific evidence schema")
    objects = config.get("evidence_objects")
    claims = config.get("claim_bindings")
    closures = config.get("scientific_reason_closures")
    if not isinstance(objects, list) or not isinstance(claims, list) or not isinstance(closures, list):
        raise ScientificEvidenceError("scientific evidence config sections are incomplete")
    if output_root.exists():
        raise ScientificEvidenceError(f"refusing to overwrite authority: {output_root.name}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
    )
    object_records: dict[str, dict[str, Any]] = {}
    try:
        raw_dir = staging / "objects"
        raw_dir.mkdir()
        for item in objects:
            if not isinstance(item, Mapping):
                raise ScientificEvidenceError("evidence object is malformed")
            evidence_id = str(item.get("evidence_id") or "")
            filename = str(item.get("filename") or "")
            if (
                not evidence_id
                or Path(filename).name != filename
                or not filename
                or evidence_id in object_records
            ):
                raise ScientificEvidenceError("evidence object identity is unsafe")
            origin = str(item.get("origin") or "")
            if origin == "download_cache":
                source = download_cache / filename
            elif origin == "inherited_authority":
                relative = Path(str(item.get("inherited_relative_path") or ""))
                if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                    raise ScientificEvidenceError("inherited evidence path is unsafe")
                source = inherited_authority_root / relative
            elif origin == "supplemental_inherited_authority":
                relative = Path(str(item.get("inherited_relative_path") or ""))
                if (
                    supplemental_inherited_authority_root is None
                    or relative.is_absolute()
                    or ".." in relative.parts
                    or not relative.parts
                ):
                    raise ScientificEvidenceError(
                        "supplemental inherited evidence path is unsafe"
                    )
                source = supplemental_inherited_authority_root / relative
            else:
                raise ScientificEvidenceError("unknown evidence object origin")
            expected_sha = str(item.get("sha256") or "")
            expected_bytes = int(item.get("bytes", -1))
            if (
                not source.is_file()
                or source.stat().st_size != expected_bytes
                or sha256_path(source) != expected_sha
            ):
                raise ScientificEvidenceError(
                    f"evidence object identity mismatch: {evidence_id}"
                )
            target = raw_dir / filename
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            if sha256_path(target) != expected_sha:
                raise ScientificEvidenceError("copied evidence object hash mismatch")
            object_records[evidence_id] = {
                "evidence_id": evidence_id,
                "filename": f"objects/{filename}",
                "source_url": str(item.get("source_url") or ""),
                "retrieval_scope": str(item.get("retrieval_scope") or ""),
                "sha256": expected_sha,
                "bytes": expected_bytes,
            }

        claim_records = []
        for claim in claims:
            if not isinstance(claim, Mapping):
                raise ScientificEvidenceError("claim binding is malformed")
            evidence_id = str(claim.get("evidence_id") or "")
            record = object_records.get(evidence_id)
            if record is None:
                raise ScientificEvidenceError("claim references unknown evidence")
            claim_records.append(
                {
                    "claim_id": str(claim.get("claim_id") or ""),
                    "evidence_id": evidence_id,
                    "evidence_sha256": record["sha256"],
                    "selector": {
                        "validator": claim.get("validator"),
                        "pdf_page_index": claim.get("pdf_page_index"),
                    },
                    "assertion": str(claim.get("assertion") or ""),
                    "predicate_sha256": _validate_claim(
                        staging / str(record["filename"]), claim
                    ),
                }
            )
        claim_ids = {record["claim_id"] for record in claim_records}
        for closure in closures:
            if not isinstance(closure, Mapping):
                raise ScientificEvidenceError("scientific closure is malformed")
            evidence_ids = set(map(str, closure.get("evidence_ids", ())))
            if not evidence_ids or not evidence_ids <= claim_ids:
                raise ScientificEvidenceError("scientific closure lacks validated claims")

        objects_path = staging / "evidence_objects.jsonl"
        objects_path.write_text(
            "".join(
                json.dumps(record, sort_keys=True) + "\n"
                for record in sorted(object_records.values(), key=lambda row: row["evidence_id"])
            ),
            encoding="utf-8",
        )
        claims_path = staging / "claim_bindings.jsonl"
        claims_path.write_text(
            "".join(
                json.dumps(record, sort_keys=True) + "\n"
                for record in sorted(claim_records, key=lambda row: row["claim_id"])
            ),
            encoding="utf-8",
        )
        manifest = {
            "schema_version": 1,
            "artifact_id": str(config["artifact_id"]),
            "status": "completed_scientific_evidence_capture",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_sha256": sha256_path(config_path),
            "scientific_reason_closures": closures,
            "objects": sorted(object_records.values(), key=lambda row: row["evidence_id"]),
            "artifacts": {
                "evidence_objects": {
                    "path": objects_path.name,
                    "sha256": sha256_path(objects_path),
                    "bytes": objects_path.stat().st_size,
                    "row_count": len(object_records),
                },
                "claim_bindings": {
                    "path": claims_path.name,
                    "sha256": sha256_path(claims_path),
                    "bytes": claims_path.stat().st_size,
                    "row_count": len(claim_records),
                },
            },
            "checks": {
                "all_evidence_objects_hash_verified": True,
                "all_claim_predicates_machine_verified": True,
                "raw_target_parents_opened": False,
                "seabass_abs_ag_selected": False,
                "seabass_ag_materialization_transform": "identity_already_napierian_m_inverse",
            },
        }
        manifest_path = staging / "scientific_evidence_manifest.json"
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


__all__ = ["ScientificEvidenceError", "build_scientific_evidence_authority"]
