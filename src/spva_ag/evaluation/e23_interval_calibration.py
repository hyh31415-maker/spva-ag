"""Leakage-controlled calibration primitives for E23 prediction intervals.

The functions in this module are deliberately independent of the formal-test
replay machinery.  They fit only from rows explicitly labelled ``calibration``
and apply a frozen hierarchical lookup without reading observations.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from spva_ag.evaluation.e11_metrics import split_positions_from_reference
from spva_ag.evaluation.e13_audit import _authority_from_e01
from spva_ag.training.dataset import load_serving_view


NOMINAL_LEVELS = (0.50, 0.80, 0.90, 0.95)
QUANTILE_METHOD = "higher"
PARTITION_CALIBRATION = "calibration"
PARTITION_FORMAL_TEST = "formal_test"
OPERATIONAL_SCOPE = "operational"
STRICT_STRESS_SCOPE = "strict_stress"
FORMAL_SPLITS = (
    "operational_pangaea",
    "strict_pangaea",
    "seabass_internal",
    "coastal_open",
    "geographic_block",
    "cruise_experiment",
)
DEFAULT_FALLBACK_LEVELS = (
    ("wavelength_nm", "domain_class", "depth_bin", "reliability_bin"),
    ("wavelength_nm", "domain_class", "depth_bin"),
    ("wavelength_nm", "domain_class"),
    ("wavelength_nm",),
    (),
)
REQUIRED_CALIBRATION_COLUMNS = {
    "partition_role",
    "interval_scope",
    "observed_mask",
    "y_true_log_ag",
    "y_pred_log_ag",
    "wavelength_nm",
    "domain_class",
    "depth_bin",
    "reliability_bin",
}


class E23ContractError(ValueError):
    """Raised when the preregistered E23 boundary is violated."""


@dataclass(frozen=True)
class E23Config:
    project_root: Path
    source_config_path: Path
    source_config_sha256: str
    output_root: Path
    nominal_levels: tuple[float, ...]
    quantile_method: str
    minimum_support: int
    min_half_width_log: float
    max_half_width_log: float
    valid_domain_classes: tuple[int, ...]
    calibration_partition: str
    formal_test_partition: str
    fallback_levels: tuple[tuple[str, ...], ...]
    authority_hashes: tuple[str, str]
    experiment_status: str
    e01_manifest: Path
    e01_manifest_sha256: str
    model_view_dir: Path
    splits_table: Path
    audit_seed: int
    audit_modulo: int
    audit_bucket: int
    audit_expected_sha256: str
    audit_test_group_intersections: tuple[tuple[str, int], ...]


def _as_relative(path: str | Path, root: Path) -> Path:
    value = Path(path)
    return value if not value.is_absolute() else value.resolve().relative_to(root.resolve())


def load_e23_config(path: str | Path, *, project_root: str | Path) -> E23Config:
    root = Path(project_root).resolve()
    source = _as_relative(path, root)
    raw = yaml.safe_load((root / source).read_text(encoding="utf-8"))
    if raw.get("experiment_id") != "E23_prediction_interval_calibration":
        raise E23ContractError("unexpected experiment_id")
    status = str(raw.get("status"))
    if status != "unavailable_no_independent_calibration_partition":
        raise E23ContractError("E23 must remain blocked without an independent calibration partition")
    calibration = raw["calibration"]
    application = raw["application"]
    audit = raw["independence_audit"]
    if (
        audit.get("finding") != "no_nonempty_partition_satisfies_required_isolation"
        or audit.get("target_values_accessed") is not False
        or audit.get("current_selector_confirmatory_fit_allowed") is not False
    ):
        raise E23ContractError("E23 independence closure fields changed")
    calibration_split = calibration["calibration_split"]
    if (
        calibration_split.get("source") != "unavailable"
        or calibration_split.get("assignment") != "none"
        or calibration_split.get("seed") is not None
        or calibration_split.get("optimizer_and_selection_membership_excluded")
        != "required_but_unavailable"
    ):
        raise E23ContractError("E23 calibration partition must remain unavailable")
    candidates = raw["candidates"]
    if any(candidate.get("fit_allowed") is not False for candidate in candidates.values()):
        raise E23ContractError("all E23-v1 candidates must remain fit-blocked")
    levels = tuple(float(value) for value in calibration["nominal_levels"])
    if levels != NOMINAL_LEVELS:
        raise E23ContractError(f"nominal levels must be frozen as {NOMINAL_LEVELS}")
    fallback = tuple(tuple(value) for value in calibration["fallback_hierarchy"])
    if fallback != DEFAULT_FALLBACK_LEVELS:
        raise E23ContractError("fallback hierarchy differs from the frozen E23 hierarchy")
    method = str(calibration["quantile_method"])
    if method != QUANTILE_METHOD:
        raise E23ContractError(f"quantile method must be {QUANTILE_METHOD}")
    valid_domains = tuple(int(value) for value in application["valid_domain_classes"])
    if not valid_domains or len(set(valid_domains)) != len(valid_domains):
        raise E23ContractError("valid_domain_classes must be a unique non-empty list")
    output_root = _as_relative(raw["outputs"]["root"], root)
    if not output_root.parts or output_root.parts[0] != "outputs":
        raise E23ContractError("E23 generated outputs must remain under outputs/")
    authorities = raw["authorities"]
    e01_manifest = root / _as_relative(authorities["e01_manifest"], root)
    e01_expected = str(authorities["e01_manifest_sha256"]).lower()
    if (
        not e01_manifest.is_file()
        or hashlib.sha256(e01_manifest.read_bytes()).hexdigest() != e01_expected
    ):
        raise E23ContractError("E01 authority is missing or changed")
    authority_hashes = []
    for prefix in ("e14_v2", "e20_v3"):
        manifest = root / _as_relative(authorities[f"{prefix}_manifest"], root)
        if not manifest.is_file():
            raise E23ContractError(f"required authority manifest is missing: {prefix}")
        actual_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
        expected_hash = str(authorities[f"{prefix}_manifest_sha256"]).lower()
        if actual_hash != expected_hash:
            raise E23ContractError(f"authority manifest hash mismatch: {prefix}")
        if json.loads(manifest.read_text(encoding="utf-8")).get("status") != "evaluation_complete":
            raise E23ContractError(f"authority manifest is not evaluation_complete: {prefix}")
        authority_hashes.append(actual_hash)
    evaluation = raw["evaluation"]
    if evaluation["one_time_formal_evaluation_authorized"] is not False:
        raise E23ContractError("this E23 config must not authorize formal evaluation")
    if evaluation.get("formal_evaluation_status") != "blocked_no_fitted_independent_calibration_package":
        raise E23ContractError("E23 formal evaluation must remain blocked")
    proposal = audit["audited_proposal"]
    recorded_intersections = tuple(
        (str(key), int(value))
        for key, value in audit["source_group_intersections_with_formal_test"].items()
    )
    if tuple(key for key, _ in recorded_intersections) != FORMAL_SPLITS:
        raise E23ContractError("E23 recorded formal split order changed")
    audit_modulo = int(proposal["modulo"])
    audit_bucket = int(proposal["selected_bucket"])
    if (
        proposal.get("assignment") != "deterministic_hash_modulo_5_equals_0"
        or audit_modulo != 5
        or audit_bucket != 0
    ):
        raise E23ContractError("E23 audited selector changed")
    expected_proof = str(audit["expected_proof_sha256"]).lower()
    if len(expected_proof) != 64 or any(value not in "0123456789abcdef" for value in expected_proof):
        raise E23ContractError("E23 expected metadata proof hash is invalid")
    runtime = raw["runtime_inputs"]
    return E23Config(
        project_root=root,
        source_config_path=source,
        source_config_sha256=hashlib.sha256((root / source).read_bytes()).hexdigest(),
        output_root=output_root,
        nominal_levels=levels,
        quantile_method=method,
        minimum_support=int(calibration["minimum_support"]),
        min_half_width_log=float(calibration["caps"]["min_half_width_log"]),
        max_half_width_log=float(calibration["caps"]["max_half_width_log"]),
        valid_domain_classes=valid_domains,
        calibration_partition=str(calibration_split["source"]),
        formal_test_partition=str(raw["evaluation"]["formal_test_partition_role"]),
        fallback_levels=fallback,
        authority_hashes=tuple(authority_hashes),
        experiment_status=status,
        e01_manifest=_as_relative(authorities["e01_manifest"], root),
        e01_manifest_sha256=e01_expected,
        model_view_dir=_as_relative(runtime["model_view_dir"], root),
        splits_table=_as_relative(runtime["splits_table"], root),
        audit_seed=int(proposal["seed"]),
        audit_modulo=audit_modulo,
        audit_bucket=audit_bucket,
        audit_expected_sha256=expected_proof,
        audit_test_group_intersections=recorded_intersections,
    )


def assert_partition_access(partition_role: str, *, operation: str) -> None:
    """Fail closed because E23-v1 has no independent calibration authority."""

    if operation not in {"fit", "formal_evaluate"}:
        raise E23ContractError(f"unknown interval operation: {operation}")
    raise E23ContractError(
        "E23-v1 calibration and formal evaluation are blocked: "
        "no independent calibration partition"
    )


def audit_calibration_independence(
    *,
    source_groups: Sequence[Any],
    calibration_positions: Sequence[int],
    optimizer_positions: Sequence[int],
    selection_positions: Sequence[int],
    formal_test_positions: Sequence[int],
    raise_on_violation: bool = True,
) -> dict[str, Any]:
    """Prove row- and source-group isolation before any target access."""

    groups = pd.Series(source_groups, dtype="object")
    n_rows = len(groups)

    def positions(values: Sequence[int], label: str) -> np.ndarray:
        raw = np.asarray(values)
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise E23ContractError(f"{label} positions must be one-dimensional integers")
        clean = raw.astype(np.int64, copy=False)
        if clean.size and (clean.min() < 0 or clean.max() >= n_rows):
            raise E23ContractError(f"{label} positions escape the source-group authority")
        if np.unique(clean).size != clean.size:
            raise E23ContractError(f"{label} positions contain duplicates")
        return np.sort(clean)

    partitions = {
        "calibration": positions(calibration_positions, "calibration"),
        "optimizer": positions(optimizer_positions, "optimizer"),
        "selection": positions(selection_positions, "selection"),
        "formal_test": positions(formal_test_positions, "formal_test"),
    }
    if not len(partitions["calibration"]):
        raise E23ContractError("independent calibration partition is empty")
    relevant = np.unique(np.concatenate(list(partitions.values())))
    if groups.iloc[relevant].isna().any() or (groups.iloc[relevant].astype(str).str.strip() == "").any():
        raise E23ContractError("source_group is missing in calibration-independence authority")

    calibration_groups = set(groups.iloc[partitions["calibration"]].astype(str))
    proof: dict[str, Any] = {
        "calibration_positions": int(len(partitions["calibration"])),
        "calibration_source_groups": int(len(calibration_groups)),
        "calibration_position_fingerprint": _position_fingerprint(partitions["calibration"]),
        "calibration_source_group_fingerprint": _group_fingerprint(calibration_groups),
    }
    violations = []
    for role in ("optimizer", "selection", "formal_test"):
        position_overlap = int(
            np.intersect1d(partitions["calibration"], partitions[role], assume_unique=True).size
        )
        role_groups = set(groups.iloc[partitions[role]].astype(str))
        group_overlap = int(len(calibration_groups.intersection(role_groups)))
        proof[f"calibration_{role}_position_intersection"] = position_overlap
        proof[f"calibration_{role}_source_group_intersection"] = group_overlap
        proof[f"{role}_positions"] = int(len(partitions[role]))
        proof[f"{role}_source_groups"] = int(len(role_groups))
        proof[f"{role}_position_fingerprint"] = _position_fingerprint(partitions[role])
        proof[f"{role}_source_group_fingerprint"] = _group_fingerprint(role_groups)
        if position_overlap or group_overlap:
            violations.append(role)
    proof["status"] = "independent" if not violations else "not_independent"
    if violations and raise_on_violation:
        raise E23ContractError(
            "calibration partition overlaps checkpoint/evaluation authority: "
            + ", ".join(violations)
        )
    return proof


def _position_fingerprint(positions: Sequence[int] | np.ndarray) -> str:
    values = np.asarray(positions, dtype="<i8")
    return hashlib.sha256(values.tobytes()).hexdigest()


def _group_fingerprint(groups: Iterable[str]) -> str:
    values = sorted(str(value) for value in groups)
    return hashlib.sha256(_canonical(values).encode("utf-8")).hexdigest()


def audit_current_e23_independence(config: E23Config) -> dict[str, Any]:
    """Recompute the blocked E23-v1 metadata proof without target access."""

    e01_path = config.project_root / config.e01_manifest
    if hashlib.sha256(e01_path.read_bytes()).hexdigest() != config.e01_manifest_sha256:
        raise E23ContractError("E01 authority changed before E23 metadata audit")
    authority = _authority_from_e01(
        project_root=config.project_root,
        e01_manifest=config.e01_manifest,
    )
    if Path(str(authority["model_view_dir"])) != config.model_view_dir:
        raise E23ContractError("E23 model-view authority differs from E01")
    if Path(str(authority["splits_table"])) != config.splits_table:
        raise E23ContractError("E23 split-table authority differs from E01")
    view = load_serving_view(config.project_root / config.model_view_dir)
    split_positions = split_positions_from_reference(
        view=view,
        split_config_paths=authority["v2_split_config_paths"],
        project_root=config.project_root,
        splits_table=config.project_root / config.splits_table,
    )
    proofs: dict[str, Any] = {}
    recorded = dict(config.audit_test_group_intersections)
    for formal_split in FORMAL_SPLITS:
        parts = split_positions[formal_split]
        optimizer = np.sort(np.asarray(parts["train"], dtype=np.int64))
        selection = np.sort(np.asarray(parts["validation"], dtype=np.int64))
        formal_test = np.sort(np.asarray(parts["test"], dtype=np.int64))
        if (
            np.intersect1d(optimizer, selection).size
            or np.intersect1d(optimizer, formal_test).size
            or np.intersect1d(selection, formal_test).size
        ):
            raise E23ContractError(f"E23 split positions overlap: {formal_split}")
        eligible = np.sort(np.concatenate([optimizer, selection]))
        labels = view.samples.iloc[eligible]["source_group"]
        if labels.isna().any() or (labels.astype(str).str.strip() == "").any():
            raise E23ContractError(f"E23 source_group is missing: {formal_split}")
        labels = labels.astype(str)
        group_bucket = {
            label: int.from_bytes(
                hashlib.sha256(f"{config.audit_seed}:{label}".encode("utf-8")).digest()[:8],
                "big",
            )
            % config.audit_modulo
            for label in sorted(labels.unique())
        }
        selected_mask = np.asarray(
            [group_bucket[label] == config.audit_bucket for label in labels],
            dtype=bool,
        )
        calibration = eligible[selected_mask]
        proof = audit_calibration_independence(
            source_groups=view.samples["source_group"].tolist(),
            calibration_positions=calibration,
            optimizer_positions=optimizer,
            selection_positions=selection,
            formal_test_positions=formal_test,
            raise_on_violation=False,
        )
        proof.update(
            {
                "eligible_non_test_positions": int(len(eligible)),
                "eligible_position_fingerprint": _position_fingerprint(eligible),
                "optimizer_selection_union_equals_eligible": bool(
                    np.array_equal(np.union1d(optimizer, selection), eligible)
                ),
                "unassigned_non_test_positions": 0,
            }
        )
        if proof["calibration_formal_test_source_group_intersection"] != recorded[formal_split]:
            raise E23ContractError(
                f"E23 recorded source-group intersection changed: {formal_split}"
            )
        if proof["status"] != "not_independent":
            raise E23ContractError(f"E23 blocked proposal unexpectedly became independent: {formal_split}")
        proofs[formal_split] = proof
    payload = {
        "schema_version": "e23_independence_audit_v1",
        "status": "unavailable_no_independent_calibration_partition",
        "authority": {
            "e01_manifest_sha256": config.e01_manifest_sha256,
            "e01_fingerprint": authority["fingerprint"],
        },
        "audited_proposal": {
            "assignment": "deterministic_hash_modulo",
            "seed": config.audit_seed,
            "modulo": config.audit_modulo,
            "selected_bucket": config.audit_bucket,
        },
        "formal_splits": proofs,
        "access_ledger": {
            "target_values_accessed": False,
            "predictions_accessed": False,
            "residuals_accessed": False,
            "metadata_columns_accessed": ["source_group", "partition_membership"],
        },
    }
    payload["proof_sha256"] = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
    return payload


def conformal_quantile(
    absolute_residuals: Iterable[float],
    nominal_level: float,
    *,
    method: str = QUANTILE_METHOD,
) -> float:
    """Return the finite-sample split-conformal absolute-residual quantile."""

    values = np.asarray(list(absolute_residuals), dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise E23ContractError("cannot calibrate a quantile without finite residuals")
    if not 0.0 < float(nominal_level) < 1.0:
        raise E23ContractError("nominal_level must lie strictly between zero and one")
    if method != QUANTILE_METHOD:
        raise E23ContractError(f"unsupported quantile method: {method}")
    rank = min(values.size, math.ceil((values.size + 1) * nominal_level))
    probability = 1.0 if values.size == 1 else (rank - 1) / (values.size - 1)
    return float(np.quantile(values, probability, method=method))


def _validate_fit_frame(
    frame: pd.DataFrame,
    *,
    interval_scope: str,
    valid_domain_classes: Sequence[int],
) -> pd.DataFrame:
    missing = sorted(REQUIRED_CALIBRATION_COLUMNS.difference(frame.columns))
    if missing:
        raise E23ContractError(f"calibration frame missing columns: {missing}")
    roles = set(frame["partition_role"].astype(str))
    if roles != {PARTITION_CALIBRATION}:
        raise E23ContractError("calibration frame contains non-calibration/test rows")
    scopes = set(frame["interval_scope"].astype(str))
    if scopes != {interval_scope}:
        raise E23ContractError("operational and strict-stress calibration must remain separate")
    out = frame.loc[frame["observed_mask"].astype(bool)].copy()
    out["y_true_log_ag"] = pd.to_numeric(out["y_true_log_ag"], errors="coerce")
    out["y_pred_log_ag"] = pd.to_numeric(out["y_pred_log_ag"], errors="coerce")
    out["domain_class"] = pd.to_numeric(out["domain_class"], errors="coerce")
    valid = np.isfinite(out["y_true_log_ag"]) & np.isfinite(out["y_pred_log_ag"])
    out = out.loc[valid].copy()
    allowed = set(int(value) for value in valid_domain_classes)
    finite_domains = np.isfinite(out["domain_class"])
    integral_domains = finite_domains & np.equal(out["domain_class"], np.floor(out["domain_class"]))
    domains = set(out.loc[integral_domains, "domain_class"].astype(int))
    if not bool(integral_domains.all()) or not domains.issubset(allowed):
        raise E23ContractError("calibration frame contains invalid or unavailable V4 domain_class")
    out["domain_class"] = out["domain_class"].astype(int)
    out["absolute_residual_log"] = np.abs(out["y_pred_log_ag"] - out["y_true_log_ag"])
    if out.empty:
        raise E23ContractError("no observed finite calibration residuals")
    return out


def fit_interval_lookup(
    frame: pd.DataFrame,
    *,
    candidate_id: str,
    interval_scope: str = OPERATIONAL_SCOPE,
    nominal_levels: Sequence[float] = NOMINAL_LEVELS,
    fallback_levels: Sequence[Sequence[str]] = DEFAULT_FALLBACK_LEVELS,
    minimum_support: int = 30,
    min_half_width_log: float = 0.0,
    max_half_width_log: float = 4.0,
    valid_domain_classes: Sequence[int] = (0, 1, 2, 3),
) -> dict[str, Any]:
    """Reject E23-v1 fitting until a new independent authority is registered."""

    del (
        frame,
        candidate_id,
        interval_scope,
        nominal_levels,
        fallback_levels,
        minimum_support,
        min_half_width_log,
        max_half_width_log,
        valid_domain_classes,
    )
    raise E23ContractError(
        "E23-v1 interval fitting is blocked: no independent calibration partition"
    )


def _fit_interval_lookup_future_design(
    frame: pd.DataFrame,
    *,
    candidate_id: str,
    interval_scope: str = OPERATIONAL_SCOPE,
    nominal_levels: Sequence[float] = NOMINAL_LEVELS,
    fallback_levels: Sequence[Sequence[str]] = DEFAULT_FALLBACK_LEVELS,
    minimum_support: int = 30,
    min_half_width_log: float = 0.0,
    max_half_width_log: float = 4.0,
    valid_domain_classes: Sequence[int] = (0, 1, 2, 3),
) -> dict[str, Any]:
    """Exercise the dormant future-version lookup design in unit tests only."""

    if interval_scope not in {OPERATIONAL_SCOPE, STRICT_STRESS_SCOPE}:
        raise E23ContractError("invalid interval_scope")
    if minimum_support < 1 or min_half_width_log < 0 or max_half_width_log < min_half_width_log:
        raise E23ContractError("invalid support or half-width cap")
    clean = _validate_fit_frame(
        frame, interval_scope=interval_scope, valid_domain_classes=valid_domain_classes
    )
    records: list[dict[str, Any]] = []
    for level_index, raw_columns in enumerate(fallback_levels):
        columns = tuple(raw_columns)
        grouped = [((), clean)] if not columns else clean.groupby(list(columns), sort=True, dropna=False)
        for key, group in grouped:
            if len(group) < minimum_support:
                continue
            keys = key if isinstance(key, tuple) else (key,)
            strata = {name: _json_scalar(value) for name, value in zip(columns, keys, strict=True)}
            widths = {}
            for nominal in nominal_levels:
                raw_width = conformal_quantile(group["absolute_residual_log"], float(nominal))
                widths[_level_key(nominal)] = float(
                    np.clip(raw_width, min_half_width_log, max_half_width_log)
                )
            records.append(
                {
                    "fallback_rank": level_index,
                    "strata": strata,
                    "support": int(len(group)),
                    "half_width_log": widths,
                }
            )
    if not any(record["strata"] == {} for record in records):
        raise E23ContractError("global fallback lacks minimum calibration support")
    records.sort(key=lambda record: (record["fallback_rank"], _canonical(record["strata"])))
    return {
        "schema_version": "e23_interval_lookup_v1",
        "candidate_id": str(candidate_id),
        "interval_scope": interval_scope,
        "fit_partition_role": PARTITION_CALIBRATION,
        "formal_test_accessed": False,
        "quantile_method": QUANTILE_METHOD,
        "nominal_levels": [float(value) for value in nominal_levels],
        "minimum_support": int(minimum_support),
        "caps": {
            "min_half_width_log": float(min_half_width_log),
            "max_half_width_log": float(max_half_width_log),
        },
        "valid_domain_classes": [int(value) for value in valid_domain_classes],
        "fallback_levels": [list(value) for value in fallback_levels],
        "records": records,
    }


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _level_key(level: float) -> str:
    return str(int(round(float(level) * 100)))


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def serialize_lookup(lookup: Mapping[str, Any]) -> str:
    """Serialize a lookup deterministically for hashing and local manifests."""

    validate_lookup(lookup)
    return json.dumps(lookup, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def deserialize_lookup(text: str) -> dict[str, Any]:
    value = json.loads(text)
    validate_lookup(value)
    return value


def validate_lookup(lookup: Mapping[str, Any]) -> None:
    if lookup.get("schema_version") != "e23_interval_lookup_v1":
        raise E23ContractError("invalid E23 lookup schema")
    if lookup.get("fit_partition_role") != PARTITION_CALIBRATION:
        raise E23ContractError("lookup provenance is not calibration-only")
    if lookup.get("formal_test_accessed") is not False:
        raise E23ContractError("lookup provenance indicates formal-test access")
    if lookup.get("interval_scope") not in {OPERATIONAL_SCOPE, STRICT_STRESS_SCOPE}:
        raise E23ContractError("invalid lookup interval scope")
    for record in lookup.get("records", []):
        ordered = [record["half_width_log"][_level_key(level)] for level in lookup["nominal_levels"]]
        if any(not np.isfinite(value) or value < 0 for value in ordered):
            raise E23ContractError("lookup contains invalid half-width")
        if any(right < left for left, right in zip(ordered, ordered[1:])):
            raise E23ContractError("lookup half-widths are not nested by nominal level")


def _lookup_width(
    lookup: Mapping[str, Any],
    context: Mapping[str, Any],
    nominal_level: float,
) -> tuple[float, int]:
    key = _level_key(nominal_level)
    for record in lookup["records"]:
        if all(_json_scalar(context.get(name)) == value for name, value in record["strata"].items()):
            return float(record["half_width_log"][key]), int(record["fallback_rank"])
    raise E23ContractError("lookup has no applicable global fallback")


def apply_interval_lookup(
    mean_ag: Any,
    *,
    wavelengths_nm: Sequence[int],
    domain_class: Any,
    depth_bin: Any,
    reliability_bin: Any,
    lookup: Mapping[str, Any],
    nominal_level: float,
    inverse_offset: float = 1.0e-8,
) -> dict[str, np.ndarray]:
    """Apply a frozen operational lookup without mutating the mean product."""

    validate_lookup(lookup)
    if lookup["interval_scope"] != OPERATIONAL_SCOPE:
        raise E23ContractError("strict-stress widths cannot be applied as operational intervals")
    if float(nominal_level) not in [float(value) for value in lookup["nominal_levels"]]:
        raise E23ContractError("nominal level is not registered in this lookup")
    mean = np.asarray(mean_ag, dtype=float)
    if mean.ndim < 1 or mean.shape[-1] != len(wavelengths_nm):
        raise E23ContractError("mean_ag last axis must match wavelengths_nm")
    spatial_shape = mean.shape[:-1]
    domains = np.broadcast_to(np.asarray(domain_class), spatial_shape)
    depths = np.broadcast_to(np.asarray(depth_bin), spatial_shape)
    reliability = np.broadcast_to(np.asarray(reliability_bin), spatial_shape)
    allowed = set(int(value) for value in lookup["valid_domain_classes"])
    lower = np.full(mean.shape, np.nan, dtype=float)
    upper = np.full(mean.shape, np.nan, dtype=float)
    half = np.full(mean.shape, np.nan, dtype=float)
    fallback_rank = np.full(mean.shape, -1, dtype=np.int16)
    for index in np.ndindex(spatial_shape):
        raw_domain = domains[index]
        try:
            numeric_domain = float(raw_domain)
        except (TypeError, ValueError):
            continue
        if (
            not np.isfinite(numeric_domain)
            or not numeric_domain.is_integer()
            or int(numeric_domain) not in allowed
        ):
            continue
        for band, wavelength in enumerate(wavelengths_nm):
            value = mean[index + (band,)]
            if not np.isfinite(value) or value < 0:
                continue
            context = {
                "wavelength_nm": int(wavelength),
                "domain_class": int(numeric_domain),
                "depth_bin": _json_scalar(depths[index]),
                "reliability_bin": _json_scalar(reliability[index]),
            }
            width, rank = _lookup_width(lookup, context, nominal_level)
            log_mean = math.log(value + inverse_offset)
            low = max(math.exp(log_mean - width) - inverse_offset, 0.0)
            high = max(math.exp(log_mean + width) - inverse_offset, 0.0)
            lower[index + (band,)] = low
            upper[index + (band,)] = high
            half[index + (band,)] = 0.5 * (high - low)
            fallback_rank[index + (band,)] = rank
    return {
        "lower": lower,
        "mean": mean.copy(),
        "upper": upper,
        "half_width": half,
        "fallback_rank": fallback_rank,
    }


__all__ = [
    "DEFAULT_FALLBACK_LEVELS",
    "E23Config",
    "E23ContractError",
    "NOMINAL_LEVELS",
    "apply_interval_lookup",
    "audit_calibration_independence",
    "audit_current_e23_independence",
    "assert_partition_access",
    "conformal_quantile",
    "deserialize_lookup",
    "fit_interval_lookup",
    "load_e23_config",
    "serialize_lookup",
    "validate_lookup",
]
