from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_INPUT_LABELS: tuple[str, ...] = (
    "feature_cube_manifest",
    "product_manifest",
    "base_product_manifest",
    "c0_product_manifest",
    "map_qa",
    "map_qa_summary",
    "figure_manifest",
    "validation_summary",
    "product_spec",
    "qc_spec",
    "uncertainty_spec",
    "release_gate_contract",
    "license_scope",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_csv(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _input_paths(inputs: dict[str, str | Path]) -> dict[str, Path]:
    return {name: Path(inputs[name]) for name in REQUIRED_INPUT_LABELS if name in inputs}


def _missing_package(
    *,
    output_dir: Path,
    product_candidate: str,
    command: str,
    missing: list[str],
    paths: dict[str, Path],
) -> dict[str, Path]:
    lines = [
        "# Release Decision Blocker Report",
        "",
        f"- product_candidate: {product_candidate}",
        f"- command: `{command}`",
    ]
    for name, path in paths.items():
        lines.append(f"- {name}: `{path.as_posix()}`")
    for blocker in missing:
        lines.append(f"- blocker: {blocker}")
    lines.extend(["", "Release-decision package cannot proceed until blockers are resolved.", ""])
    return {"blocker_report": _write_text(output_dir / "release_decision_blocker_report.md", "\n".join(lines))}


def _inventory(paths: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for name in REQUIRED_INPUT_LABELS:
        path = paths[name]
        exists = path.exists()
        rows.append(
            {
                "artifact_role": name,
                "path": path.as_posix(),
                "exists": bool(exists),
                "sha256": _sha256(path) if exists and path.is_file() else "unavailable",
                "storage_class": "local_generated" if path.as_posix().startswith("outputs/") else "tracked_contract",
            }
        )
    return pd.DataFrame(rows)


def _map_blockers(map_qa_path: Path) -> tuple[str, dict[str, float]]:
    frame = pd.read_csv(map_qa_path)
    blockers = sorted(
        {
            item
            for value in frame.get("release_blockers", pd.Series(dtype=object)).astype(str)
            for item in value.split("|")
            if item and item != "none" and item != "nan"
        }
    )
    metrics: dict[str, float] = {}
    for column in [
        "valid_ocean_fraction",
        "full_finite_spectrum_fraction",
        "negative_ag_fraction",
        "nonmonotonic_pair_fraction",
        "s275_295_negative_fraction",
        "s380_443_negative_fraction",
        "satellite_context_gap_fraction",
        "domain_validity_gap_fraction",
    ]:
        if column in frame:
            metrics[column] = float(pd.to_numeric(frame[column], errors="coerce").max())
    return ("|".join(blockers) if blockers else "none"), metrics


def _gate_row(product_candidate: str, map_blockers: str, metrics: dict[str, float]) -> dict[str, Any]:
    preview_blockers = [] if map_blockers == "none" else [f"map_qa:{map_blockers}"]
    public_blockers = [
        "license_citation_review_pending",
        "shape_correction_candidate_unavailable",
        "final_data_code_availability_pending",
    ]
    if preview_blockers:
        public_blockers.extend(preview_blockers)
    return {
        "product_candidate": product_candidate,
        "preview_status": "blocked" if preview_blockers else "preview_ready",
        "preview_blockers": "|".join(preview_blockers) if preview_blockers else "none",
        "public_release_status": "blocked",
        "public_release_blockers": "|".join(public_blockers),
        "valid_ocean_fraction": metrics.get("valid_ocean_fraction", float("nan")),
        "full_finite_spectrum_fraction": metrics.get("full_finite_spectrum_fraction", float("nan")),
        "negative_ag_fraction": metrics.get("negative_ag_fraction", float("nan")),
        "nonmonotonic_pair_fraction": metrics.get("nonmonotonic_pair_fraction", float("nan")),
        "s275_295_negative_fraction": metrics.get("s275_295_negative_fraction", float("nan")),
        "s380_443_negative_fraction": metrics.get("s380_443_negative_fraction", float("nan")),
        "satellite_context_gap_fraction": metrics.get("satellite_context_gap_fraction", float("nan")),
        "domain_validity_gap_fraction": metrics.get("domain_validity_gap_fraction", float("nan")),
        "strict_source_transfer_limitation": "strict PANGAEA remains a stress-test limitation",
        "decision_scope": "local_preview_gate_not_public_release_approval",
    }


def _release_report(product_candidate: str, gate: dict[str, Any], inventory: pd.DataFrame) -> str:
    lines = [
        "# Release Decision Package",
        "",
        f"- product_candidate: {product_candidate}",
        f"- preview_status: {gate['preview_status']}",
        f"- preview_blockers: {gate['preview_blockers']}",
        f"- public_release_status: {gate['public_release_status']}",
        f"- public_release_blockers: {gate['public_release_blockers']}",
        "",
        "This local report is not a public-release approval.",
        "",
        "## Preview Evidence",
        "",
        f"- valid_ocean_fraction: {gate['valid_ocean_fraction']}",
        f"- full_finite_spectrum_fraction: {gate['full_finite_spectrum_fraction']}",
        f"- negative_ag_fraction: {gate['negative_ag_fraction']}",
        f"- nonmonotonic_pair_fraction: {gate['nonmonotonic_pair_fraction']}",
        f"- S275-295 negative fraction: {gate['s275_295_negative_fraction']}",
        f"- S380-443 negative fraction: {gate['s380_443_negative_fraction']}",
        f"- satellite context gap fraction: {gate['satellite_context_gap_fraction']}",
        f"- domain validity gap fraction: {gate['domain_validity_gap_fraction']}",
        "",
        "## Public Release Blockers",
        "",
    ]
    for blocker in str(gate["public_release_blockers"]).split("|"):
        lines.append(f"- {blocker}")
    lines.extend(
        [
            "",
            "## Artifact Inventory",
            "",
            "```csv",
            inventory.to_csv(index=False).strip(),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _write_manifest(
    path: Path,
    *,
    product_candidate: str,
    command: str,
    gate_table: Path,
    artifact_inventory: Path,
    release_report: Path,
) -> Path:
    payload = {
        "product_candidate": product_candidate,
        "created_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "command": command,
        "gate_table": gate_table.as_posix(),
        "gate_table_sha256": _sha256(gate_table),
        "artifact_inventory": artifact_inventory.as_posix(),
        "artifact_inventory_sha256": _sha256(artifact_inventory),
        "release_report": release_report.as_posix(),
        "release_report_sha256": _sha256(release_report),
        "storage_rule": "Generated release-decision outputs remain under ignored local storage.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def build_release_decision_package(
    inputs: dict[str, str | Path],
    output_dir: str | Path,
    *,
    command: str,
    product_candidate: str,
) -> dict[str, Path]:
    output = Path(output_dir)
    paths = _input_paths(inputs)
    missing_keys = [f"{name}_missing" for name in REQUIRED_INPUT_LABELS if name not in paths]
    missing_files = [f"{name}_missing" for name, path in paths.items() if not path.exists()]
    if missing_keys or missing_files:
        return _missing_package(
            output_dir=output,
            product_candidate=product_candidate,
            command=command,
            missing=[*missing_keys, *missing_files],
            paths=paths,
        )

    inventory = _inventory(paths)
    map_blockers, metrics = _map_blockers(paths["map_qa"])
    gate = _gate_row(product_candidate, map_blockers, metrics)
    artifact_inventory = _write_csv(output / "release_artifact_inventory.csv", inventory)
    gate_table = _write_csv(output / "release_decision_gate.csv", pd.DataFrame([gate]))
    release_report = _write_text(
        output / "release_decision_report.md",
        _release_report(product_candidate, gate, inventory),
    )
    manifest = _write_manifest(
        output / "release_decision_manifest.json",
        product_candidate=product_candidate,
        command=command,
        gate_table=gate_table,
        artifact_inventory=artifact_inventory,
        release_report=release_report,
    )
    return {
        "artifact_inventory": artifact_inventory,
        "gate_table": gate_table,
        "manifest": manifest,
        "release_report": release_report,
    }


__all__ = ["build_release_decision_package"]
