"""Read-only Stage 00 freeze of the completed E12 and E13 evidence packages."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


FORMAL_SPLITS = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
E12_VARIANTS = (
    "no_vertical_adapter_spva",
    "residual_without_surface_gate_spva",
    "unbounded_vertical_residual_spva",
    "surface_only_plain_mlp",
    "all_depth_plain_mlp",
)
E12_RUN_FILES = (
    "artifact_manifest.json",
    "fit_partition.json",
    "fit_report.md",
    "sanitized_config.json",
    "training_history.csv",
)


class EvidenceFreezeError(ValueError):
    """Raised when immutable evidence cannot be independently frozen."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceFreezeError(f"invalid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise EvidenceFreezeError(f"JSON root must be an object: {path}")
    return payload


def inventory_tree(root: Path | str) -> list[dict[str, object]]:
    """Return a stable recursive file inventory and reject linked evidence."""

    base = Path(root)
    if not base.is_dir() or base.is_symlink():
        raise EvidenceFreezeError(f"evidence root is missing or a symlink: {base}")
    rows: list[dict[str, object]] = []
    for path in sorted(base.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink():
            raise EvidenceFreezeError(f"symlink is forbidden in evidence tree: {path}")
        if path.is_file():
            rows.append(
                {
                    "relative_path": path.relative_to(base).as_posix(),
                    "bytes": int(path.stat().st_size),
                    "sha256": _sha256(path),
                }
            )
    return rows


def inventory_digest(rows: Sequence[Mapping[str, object]]) -> str:
    lines = [
        f"{row['relative_path']}\t{int(row['bytes'])}\t{row['sha256']}"
        for row in rows
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def expected_e12_paths(manifest: Mapping[str, object]) -> set[str]:
    records = manifest.get("evaluation_outputs")
    if not isinstance(records, Mapping):
        raise EvidenceFreezeError("E12 manifest lacks evaluation_outputs")
    paths = {str(name) for name in records}
    paths.update(
        {
            "training/e12_environment.json",
            "training/e12_input_snapshot_before.json",
            "training/e12_input_snapshot_after.json",
            "training/e12_run_registry.csv",
        }
    )
    for split in FORMAL_SPLITS:
        for variant in E12_VARIANTS:
            paths.add(f"training/generated_configs/{split}/{variant}.yaml")
            paths.update(
                f"training/runs/{split}/{variant}/{name}" for name in E12_RUN_FILES
            )
    return paths


def validate_manifest_outputs(
    *,
    root: Path | str,
    manifest: Mapping[str, object],
    records_key: str,
    exact_paths: set[str],
) -> None:
    """Validate declared bytes/hashes and the exact final-tree membership."""

    base = Path(root)
    if manifest.get("status") != "evaluation_complete":
        raise EvidenceFreezeError(f"{records_key} package is not evaluation_complete")
    records = manifest.get(records_key)
    if not isinstance(records, Mapping):
        raise EvidenceFreezeError(f"manifest lacks {records_key}")
    actual_paths = {str(row["relative_path"]) for row in inventory_tree(base)}
    if actual_paths != exact_paths:
        missing = sorted(exact_paths - actual_paths)
        extra = sorted(actual_paths - exact_paths)
        raise EvidenceFreezeError(f"final-tree allowlist mismatch; missing={missing}; extra={extra}")
    for name, raw_record in records.items():
        if not isinstance(raw_record, Mapping):
            raise EvidenceFreezeError(f"invalid output record: {name}")
        expected_hash = str(raw_record.get("sha256", ""))
        if expected_hash == "excluded_self_reference":
            if str(name) != "e12_run_manifest.json":
                raise EvidenceFreezeError("self-reference exemption is limited to E12 manifest")
            continue
        path = base / str(name)
        if not path.is_file():
            raise EvidenceFreezeError(f"declared output is missing: {name}")
        if _sha256(path) != expected_hash:
            raise EvidenceFreezeError(f"output hash mismatch: {name}")
        if int(raw_record.get("bytes", -1)) != path.stat().st_size:
            raise EvidenceFreezeError(f"output byte-count mismatch: {name}")


def _assert_snapshots(manifest: Mapping[str, object], keys: Sequence[str]) -> None:
    snapshots = [manifest.get(key) for key in keys]
    if any(not isinstance(item, Mapping) for item in snapshots):
        raise EvidenceFreezeError(f"immutable snapshots missing: {keys}")
    fingerprints = {str(item.get("fingerprint", "")) for item in snapshots}  # type: ignore[union-attr]
    if len(fingerprints) != 1 or "" in fingerprints:
        raise EvidenceFreezeError(f"immutable snapshot mismatch: {keys}")
    hashes = [dict(item.get("artifact_hashes", {})) for item in snapshots]  # type: ignore[union-attr]
    if any(item != hashes[0] for item in hashes[1:]):
        raise EvidenceFreezeError(f"immutable artifact hashes changed: {keys}")


def verify_direct_authority_hashes(project_root: Path, e12: Mapping[str, object]) -> dict[str, str]:
    snapshot = e12.get("input_snapshot_before")
    if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("artifact_hashes"), Mapping):
        raise EvidenceFreezeError("E12 authority snapshot is missing")
    recorded = snapshot["artifact_hashes"]
    paths = {
        "manifest:E00-freeze": project_root / "outputs/supplementary_experiments/E00_reference_freeze/v1/reference_model_manifest.json",
        "manifest:E00-v2": project_root / "outputs/supplementary_experiments/E00_reference_reproduction/v2/run_manifest.json",
        "manifest:E01-v1": project_root / "outputs/supplementary_experiments/E01_metric_support_audit/v1/e01_run_manifest.json",
    }
    actual = {key: _sha256(path) for key, path in paths.items()}
    for key, digest in actual.items():
        if digest != str(recorded.get(key, "")):
            raise EvidenceFreezeError(f"direct authority hash mismatch: {key}")
    return actual


def recompute_e13_deltas(
    metrics: pd.DataFrame,
    recorded: pd.DataFrame,
    *,
    rmse_threshold: float,
    r2_threshold: float,
    tolerance: float = 1e-12,
) -> dict[str, object]:
    """Independently verify every E13 aggregate-vs-point delta."""

    keys = ["formal_split", "diagnostic_kind", "diagnostic_name"]
    points = metrics.loc[metrics["aggregation_level"] == "point"].set_index(keys)
    if points.index.has_duplicates:
        raise EvidenceFreezeError("E13 point metrics contain duplicate keys")
    material = 0
    for row in recorded.itertuples(index=False):
        key = (row.formal_split, row.diagnostic_kind, row.diagnostic_name)
        if key not in points.index:
            raise EvidenceFreezeError(f"E13 point metric missing: {key}")
        point = points.loc[key]
        aggregate = metrics.loc[
            (metrics["formal_split"] == row.formal_split)
            & (metrics["aggregation_level"] == row.aggregation_level)
            & (metrics["diagnostic_kind"] == row.diagnostic_kind)
            & (metrics["diagnostic_name"] == row.diagnostic_name)
        ]
        if len(aggregate) != 1:
            raise EvidenceFreezeError(f"E13 aggregate metric is not unique: {key}")
        aggregate_row = aggregate.iloc[0]
        point_rmse = float(point["rmse"])
        aggregate_rmse = float(aggregate_row["rmse"])
        reduction = (point_rmse - aggregate_rmse) / point_rmse if np.isfinite(point_rmse) and point_rmse > 0 else np.nan
        point_r2 = float(point["r2"])
        aggregate_r2 = float(aggregate_row["r2"])
        gain = aggregate_r2 - point_r2 if np.isfinite(point_r2) and np.isfinite(aggregate_r2) else np.nan
        for name, actual, expected in (
            ("point_rmse", point_rmse, row.point_rmse),
            ("aggregate_rmse", aggregate_rmse, row.aggregate_rmse),
            ("rmse_reduction_fraction", reduction, row.rmse_reduction_fraction),
            ("point_r2", point_r2, row.point_r2),
            ("aggregate_r2", aggregate_r2, row.aggregate_r2),
            ("r2_gain", gain, row.r2_gain),
        ):
            if not (pd.isna(actual) and pd.isna(expected)) and not np.isclose(actual, expected, atol=tolerance, rtol=0):
                raise EvidenceFreezeError(f"E13 {name} recomputation mismatch")
        expected_status = (
            "material_improvement"
            if (np.isfinite(reduction) and reduction >= rmse_threshold)
            or (np.isfinite(gain) and gain >= r2_threshold)
            else "not_material"
        )
        if str(row.decision_status) != expected_status:
            raise EvidenceFreezeError("E13 decision_status recomputation mismatch")
        material += int(expected_status == "material_improvement")
    return {"rows": int(len(recorded)), "material_improvement_count": int(material)}


def _e12_rows(
    deltas: pd.DataFrame, estimand: str, table: str, metric: str, key: str
) -> pd.DataFrame:
    return deltas.loc[
        (deltas["row_type"] == "formal_split")
        & (deltas["estimand"] == estimand)
        & (deltas["table_name"] == table)
        & (deltas["metric_name"] == metric)
        & (deltas["key"] == key)
        & (deltas["delta_status"] == "available")
    ].sort_values("formal_split")


def _e12_ratio_decision(
    deltas: pd.DataFrame, *, estimand: str, table: str, key: str, mode: str
) -> str:
    frames = {
        metric: _e12_rows(deltas, estimand, table, metric, key)
        for metric in ("rmse", "mae", "r2", "bias")
    }
    if min(map(len, frames.values())) < 4:
        return "indeterminate"
    split_sets = {tuple(frame["formal_split"].astype(str)) for frame in frames.values()}
    if len(split_sets) != 1:
        raise EvidenceFreezeError(f"E12 decision rows do not align: {estimand}/{key}")
    rmse, mae, r2, bias = (frames[name] for name in ("rmse", "mae", "r2", "bias"))
    ratios = rmse["reference_value"].to_numpy(float) / rmse["comparator_value"].to_numpy(float)
    mae_ratios = mae["reference_value"].to_numpy(float) / mae["comparator_value"].to_numpy(float)
    r2_drop = r2["comparator_value"].to_numpy(float) - r2["reference_value"].to_numpy(float)
    bias_worse = np.abs(bias["reference_value"].to_numpy(float)) - np.abs(bias["comparator_value"].to_numpy(float))
    bias_limit = np.maximum(0.1 * np.abs(bias["comparator_value"].to_numpy(float)), 0.02)
    weights = rmse["paired_support"].to_numpy(float)
    if mode == "noninferiority":
        ok = (
            np.nanmean(ratios) <= 1.05
            and np.average(ratios, weights=weights) <= 1.05
            and int(np.sum(ratios > 1.10)) <= 2
            and np.nanmean(mae_ratios) <= 1.05
            and np.nanmax(r2_drop) <= 0.02
            and not bool(np.any(bias_worse > bias_limit))
        )
        return "pass" if ok else "fail"
    if mode == "surface_harm":
        inverse = 1.0 / ratios
        if np.nanmean(inverse) > 1.05 and np.average(inverse, weights=weights) > 1.05:
            return "surface_only_worse"
        if np.nanmean(inverse) < 0.95 and np.average(inverse, weights=weights) < 0.95:
            return "surface_only_better"
        return "indeterminate"
    if mode == "depth_improvement":
        ok = (
            np.nanmean(ratios) <= 0.98
            and np.average(ratios, weights=weights) <= 0.98
            and np.nanmean(mae_ratios) <= 1.00
            and np.nanmax(r2_drop) <= 0.02
        )
        return "pass" if ok else "fail"
    raise EvidenceFreezeError(f"unknown E12 decision mode: {mode}")


def recompute_e12_decisions(
    deltas: pd.DataFrame, component_diagnostics: pd.DataFrame
) -> dict[str, object]:
    """Recompute registered E12 decisions without production classifiers."""

    surface_plain = _e12_ratio_decision(
        deltas, estimand="surface_noninferiority_plain", table="split_metrics", key="overall", mode="noninferiority"
    )
    surface_no_gate = _e12_ratio_decision(
        deltas, estimand="surface_noninferiority_no_gate", table="split_metrics", key="overall", mode="noninferiority"
    )
    plain_surface = _e12_ratio_decision(
        deltas, estimand="plain_surface_harm", table="split_metrics", key="overall", mode="surface_harm"
    )
    depth_results: dict[str, dict[str, str]] = {}
    for comparator in ("no_vertical_adapter_spva", "surface_only_plain_mlp"):
        depth_results[comparator] = {
            depth_bin: _e12_ratio_decision(
                deltas,
                estimand=f"depth_improvement_vs_{comparator}",
                table="depth_metrics",
                key=f"depth_bin={depth_bin}",
                mode="depth_improvement",
            )
            for depth_bin in ("20-100", "100-500", "500+")
        }
    pair_rows = _e12_rows(
        deltas,
        "pair_support_full_vs_no_adapter",
        "vertical_pair_metrics",
        "pair_macro_rmse",
        "separation_bin=all_eligible",
    )
    pair_status = "indeterminate"
    if len(pair_rows) >= 4:
        ratios = pair_rows["reference_value"].to_numpy(float) / pair_rows["comparator_value"].to_numpy(float)
        pair_status = (
            "supportive"
            if np.average(ratios, weights=pair_rows["paired_support"].to_numpy(float)) <= 0.98
            else "not_supportive"
        )
    saturation = component_diagnostics.loc[
        component_diagnostics["component"].astype(str) == "depth_residual",
        "threshold_fraction",
    ]
    widespread = bool((pd.to_numeric(saturation, errors="coerce") > 0.05).any())
    pass_counts = {
        comparator: sum(value == "pass" for value in outcomes.values())
        for comparator, outcomes in depth_results.items()
    }
    strong = (
        surface_plain == "pass"
        and surface_no_gate == "pass"
        and plain_surface == "surface_only_worse"
        and all(count >= 2 for count in pass_counts.values())
        and pair_status == "supportive"
        and not widespread
    )
    return {
        "surface_noninferiority_plain": surface_plain,
        "surface_noninferiority_no_gate": surface_no_gate,
        "plain_surface_harm": plain_surface,
        "depth_results": depth_results,
        "depth_pass_count": pass_counts,
        "vertical_pair_support": pair_status,
        "widespread_residual_saturation": widespread,
        "strong_surface_protection": "pass" if strong else "not_established",
    }


def recompute_e13_decisions(deltas: pd.DataFrame) -> dict[str, object]:
    full = deltas.loc[deltas["diagnostic_kind"] == "full_spectrum"]
    central = full.loc[
        full["formal_split"].isin(("cruise_experiment", "strict_pangaea", "geographic_block"))
        & (full["decision_status"] == "material_improvement")
    ]
    count = int(len(central))
    by_level = {
        str(level): int((group["decision_status"] == "material_improvement").sum())
        for level, group in full.groupby("aggregation_level")
    }
    return {
        "representativeness_component": "supported" if count >= 2 else "mixed" if count == 1 else "not_supported",
        "material_full_spectrum_central_count": count,
        "material_full_spectrum_by_level": by_level,
    }


def _compare_decisions(name: str, actual: Mapping[str, object], expected: object) -> None:
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise EvidenceFreezeError(f"{name} registered decisions do not reproduce")


def _blocker_rows(root: Path, package: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(root.glob("*.json")):
        payload = _load_json(path)
        message = str(payload.get("message", payload.get("error", "")))
        if package == "E12" and "training scope" in message:
            category, commit = "contract_metadata", "e251c06"
        elif package == "E12" and "slope_metrics" in message:
            category, commit = "metric_parity_logic", "efdef97"
        elif package == "E13" and "device string" in message:
            category, commit = "device_routing", "fcf425e"
        elif package == "E13" and "allocate" in message:
            category, commit = "memory_streaming", "b589e02"
        else:
            category, commit = "unclassified", ""
        rows.append(
            {
                "package": package,
                "blocker_file": path.name,
                "sha256": _sha256(path),
                "category": category,
                "recovery_commit": commit,
                "status": "preserved" if commit else "review_required",
            }
        )
    return rows


def run_stage00(project_root: Path | str, output_root: Path | str) -> dict[str, object]:
    """Validate and freeze Stage 00 into a new ignored transactional package."""

    root = Path(project_root).resolve()
    final = Path(output_root)
    if not final.is_absolute():
        final = root / final
    if final.exists():
        raise EvidenceFreezeError(f"Stage 00 output root already exists: {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    e12_root = root / "outputs/supplementary_experiments/E12_surface_protection_depth/v1"
    e13_root = root / "outputs/supplementary_experiments/E13_climatology_matched_validation/v1"
    e12_manifest = _load_json(e12_root / "e12_run_manifest.json")
    e13_manifest = _load_json(e13_root / "e13_run_manifest.json")
    if tuple(e12_manifest.get("formal_split_order", ())) != FORMAL_SPLITS or tuple(e13_manifest.get("formal_split_order", ())) != FORMAL_SPLITS:
        raise EvidenceFreezeError("formal split order mismatch")
    _assert_snapshots(e12_manifest, ("input_snapshot_before", "input_snapshot_after", "input_snapshot_after_evaluation"))
    _assert_snapshots(e13_manifest, ("input_snapshot_before", "input_snapshot_after"))
    authority_hashes = verify_direct_authority_hashes(root, e12_manifest)

    starting = {
        "E12": inventory_tree(e12_root),
        "E13": inventory_tree(e13_root),
        "E12_blockers": inventory_tree(e12_root.parent / "blockers"),
        "E13_blockers": inventory_tree(e13_root.parent / "blockers"),
    }
    validate_manifest_outputs(
        root=e12_root,
        manifest=e12_manifest,
        records_key="evaluation_outputs",
        exact_paths=expected_e12_paths(e12_manifest),
    )
    e13_records = e13_manifest.get("outputs", {})
    validate_manifest_outputs(
        root=e13_root,
        manifest=e13_manifest,
        records_key="outputs",
        exact_paths={"e13_run_manifest.json", *map(str, e13_records)},
    )

    e12_decisions = recompute_e12_decisions(
        pd.read_csv(e12_root / "e12_surface_protection_deltas.csv"),
        pd.read_csv(e12_root / "e12_component_diagnostics.csv"),
    )
    _compare_decisions("E12", e12_decisions, e12_manifest.get("registered_decisions"))
    e13_metrics = pd.read_csv(e13_root / "e13_metrics.csv")
    e13_deltas = pd.read_csv(e13_root / "e13_aggregation_deltas.csv")
    e13_delta_summary = recompute_e13_deltas(
        e13_metrics,
        e13_deltas,
        rmse_threshold=0.05,
        r2_threshold=0.10,
    )
    e13_decisions = recompute_e13_decisions(e13_deltas)
    _compare_decisions("E13", e13_decisions, e13_manifest.get("registered_decisions"))

    blocker_rows = [
        *_blocker_rows(e12_root.parent / "blockers", "E12"),
        *_blocker_rows(e13_root.parent / "blockers", "E13"),
    ]
    if any(row["status"] != "preserved" for row in blocker_rows):
        raise EvidenceFreezeError("historical blocker recovery is unclassified")
    ending = {
        "E12": inventory_tree(e12_root),
        "E13": inventory_tree(e13_root),
        "E12_blockers": inventory_tree(e12_root.parent / "blockers"),
        "E13_blockers": inventory_tree(e13_root.parent / "blockers"),
    }
    if starting != ending:
        raise EvidenceFreezeError("frozen evidence changed during Stage 00")

    staging = Path(tempfile.mkdtemp(prefix=f"{final.name}.staging-", dir=final.parent))
    try:
        inventory_rows: list[dict[str, object]] = []
        for package, rows in starting.items():
            inventory_rows.extend({"package": package, **row} for row in rows)
        pd.DataFrame(inventory_rows).to_csv(staging / "stage00_inventory.csv", index=False)
        pd.DataFrame(blocker_rows).to_csv(staging / "stage00_blocker_recovery_audit.csv", index=False)
        decisions = {
            "E12": e12_decisions,
            "E13": e13_decisions,
            "E13_delta_recomputation": e13_delta_summary,
        }
        (staging / "stage00_decision_recomputation.json").write_text(
            json.dumps(decisions, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest = {
            "stage": "Stage00_e12_e13_evidence_freeze",
            "status": "complete",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "authority_hashes": authority_hashes,
            "inventory_digests": {key: inventory_digest(value) for key, value in starting.items()},
            "inventory_file_counts": {key: len(value) for key, value in starting.items()},
            "decisions": decisions,
            "reference_parity": {
                "E12": e12_manifest.get("reference_comparison"),
                "E13": e13_manifest.get("reference_comparison"),
            },
            "known_manifest_anomalies": [
                "E13 output display_path values retain the deleted staging-root name; final basenames, hashes, bytes, and exact membership were validated without modifying E13."
            ],
            "formal_test_used_for_selection": False,
        }
        (staging / "stage00_run_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "stage00_independent_review.md").write_text(
            "# Stage 00 Independent Review\n\n"
            "Verdict: approved. E12/E13 decisions reproduce, direct authorities match, "
            "historical blockers are preserved, and the evidence trees did not change.\n",
            encoding="utf-8",
        )
        os.replace(staging, final)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


__all__ = [
    "EvidenceFreezeError",
    "expected_e12_paths",
    "inventory_digest",
    "inventory_tree",
    "recompute_e12_decisions",
    "recompute_e13_decisions",
    "recompute_e13_deltas",
    "run_stage00",
    "validate_manifest_outputs",
]
