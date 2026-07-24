"""Freeze and validate the support-aware corrective full-fit refit contract."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Mapping

from spva_ag.training.corrective_screen import (
    CORRECTIVE_FINAL_DECISION_STATUS,
    load_corrective_screen_protocol,
    resolve_corrective_candidate,
)
from spva_ag.training.method_paper import (
    MethodPaperRuntimeError,
    load_yaml_mapping,
    sha256_file,
)


CORRECTIVE_REFIT_STATUS = "method_paper_corrective_refit_frozen_nonexecuting"
CORRECTIVE_REFIT_MEMBER_STATUS = (
    "method_paper_corrective_refit_member_completed_valid"
)
CORRECTIVE_REFIT_ENSEMBLE_STATUS = (
    "method_paper_corrective_refit_ensemble_completed_valid"
)
SHA256 = re.compile(r"[0-9a-f]{64}")
GIT_COMMIT = re.compile(r"[0-9a-f]{40}")


def _require_hash(value: object, *, label: str) -> str:
    normalized = str(value).strip().lower()
    if SHA256.fullmatch(normalized) is None:
        raise MethodPaperRuntimeError(f"{label} is not a lowercase SHA-256")
    return normalized


def _require_commit(value: object, *, label: str) -> str:
    normalized = str(value).strip().lower()
    if GIT_COMMIT.fullmatch(normalized) is None:
        raise MethodPaperRuntimeError(f"{label} is not a lowercase Git commit")
    return normalized


def _safe_repo_path(repo_root: Path, relative_path: object) -> Path:
    relative = Path(str(relative_path))
    if relative.is_absolute() or ".." in relative.parts:
        raise MethodPaperRuntimeError("corrective refit source path is unsafe")
    return repo_root / relative


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise MethodPaperRuntimeError(f"{label} is not a JSON object")
    return payload


def load_corrective_refit_protocol(
    path: str | Path,
    *,
    repo_root: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the compact refit freeze and resolve its effective model protocol."""

    overlay = load_yaml_mapping(path)
    if overlay.get("status") != CORRECTIVE_REFIT_STATUS:
        raise MethodPaperRuntimeError("corrective refit status drifted")
    source = dict(overlay.get("source_protocol", {}))
    source_path = _safe_repo_path(Path(repo_root), source.get("relative_path", ""))
    source_sha = _require_hash(source.get("sha256"), label="source protocol SHA-256")
    if not source_path.is_file() or sha256_file(source_path) != source_sha:
        raise MethodPaperRuntimeError("corrective refit source protocol drifted")
    screen_overlay, effective = load_corrective_screen_protocol(
        source_path,
        repo_root=repo_root,
    )

    selection = dict(overlay.get("selection_authority", {}))
    selection_commit = _require_commit(
        selection.get("code_commit"), label="selection code commit"
    )
    if (
        selection.get("selected_candidate") != "corrective_moe_slope10"
        or selection.get("run_id")
        != "method_paper_corrective_screen_seed42_20260720_r4"
        or selection.get("evaluated_seeds") != [0, 19, 42]
    ):
        raise MethodPaperRuntimeError("corrective refit selection identity drifted")
    for key in (
        "screen_preflight_certificate_sha256",
        "screen_decision_sha256",
        "final_decision_sha256",
    ):
        _require_hash(selection.get(key), label=key)
    members = list(selection.get("members", []))
    if [int(item.get("seed", -1)) for item in members] != [0, 19, 42]:
        raise MethodPaperRuntimeError("corrective refit member seed order drifted")
    if [int(item.get("fixed_epochs", -1)) for item in members] != [17, 17, 9]:
        raise MethodPaperRuntimeError("corrective refit fixed epochs drifted")
    for item in members:
        _require_hash(item.get("completion_sha256"), label="member completion SHA-256")
        _require_hash(item.get("metrics_sha256"), label="member metrics SHA-256")

    train = dict(overlay.get("train_authority", {}))
    expected_train = {
        "rows": 199325,
        "observed_target_cells": 6335507,
        "training_target_cells": 7852115,
        "interpolated_training_cells": 1516608,
        "formal_test_rows": 0,
    }
    if any(int(train.get(key, -1)) != value for key, value in expected_train.items()):
        raise MethodPaperRuntimeError("corrective refit train counts drifted")
    for key in ("manifest_sha256", "split_sha256"):
        _require_hash(train.get(key), label=f"train {key}")

    outer = dict(overlay.get("outer_validation_authority", {}))
    expected_outer = {
        "fit_pool_rows": 199325,
        "outer_validation_rows": 45617,
        "outer_validation_observed_cells": 669237,
        "formal_test_rows": 0,
    }
    if any(int(outer.get(key, -1)) != value for key, value in expected_outer.items()):
        raise MethodPaperRuntimeError("corrective outer-validation counts drifted")
    if (
        outer.get("manifest_name") != "corrective_model_view_manifest.json"
        or outer.get("split_column") != "v1_style_bridge_split"
    ):
        raise MethodPaperRuntimeError("corrective outer-validation layout drifted")
    for key in ("manifest_sha256", "split_sha256"):
        _require_hash(outer.get(key), label=f"outer {key}")

    refit = dict(overlay.get("refit", {}))
    if (
        refit.get("checkpoint_selection")
        != "per_seed_fixed_best_epoch_from_inner_selection"
        or refit.get("normalization_fit_scope") != "full_train_fit_pool"
        or refit.get("member_combination") != "median_log"
        or refit.get("outer_validation_used_for_selection") is not False
    ):
        raise MethodPaperRuntimeError("corrective refit policy drifted")
    gate = dict(overlay.get("execution_gate", {}))
    expected_gate = {
        "preflight_required": True,
        "no_overwrite": True,
        "training_job_concurrency": 1,
        "automatic_concurrency_change_allowed": False,
        "device": "cuda",
        "numerical_precision": "torch_float32_no_amp",
        "outer_validation_access_during_refit": False,
        "formal_test_access_allowed": False,
        "e16_allowed": False,
        "e23_allowed": False,
        "push_allowed": False,
    }
    if any(gate.get(key) != value for key, value in expected_gate.items()):
        raise MethodPaperRuntimeError("corrective refit execution gate drifted")

    effective = resolve_corrective_candidate(
        screen_overlay,
        effective,
        str(selection["selected_candidate"]),
        seeds=[0, 19, 42],
    )
    effective["data_boundary"]["train_only_rows"] = int(train["rows"])
    effective["data_boundary"].update(
        {
            "outer_manifest_name": str(outer["manifest_name"]),
            "outer_split_name": str(outer["split_name"]),
            "outer_split_column": str(outer["split_column"]),
            "outer_validation_observed_cells": int(
                outer["outer_validation_observed_cells"]
            ),
        }
    )
    effective["main_model_reporting"]["action"] = "corrective_full_fit_pool_refit"
    effective["main_model_reporting"]["member_combination"] = str(
        refit["member_combination"]
    )
    effective["selection_code_commit"] = selection_commit
    return overlay, effective


def validate_corrective_final_decision(
    path: str | Path,
    *,
    overlay: Mapping[str, Any],
) -> dict[str, Any]:
    selection = dict(overlay["selection_authority"])
    decision_path = Path(path)
    expected_sha = str(selection["final_decision_sha256"])
    if sha256_file(decision_path) != expected_sha:
        raise MethodPaperRuntimeError("corrective final decision hash mismatch")
    decision = _read_json(decision_path, label="corrective final decision")
    expected = {
        "status": CORRECTIVE_FINAL_DECISION_STATUS,
        "code_commit": str(selection["code_commit"]),
        "protocol_sha256": str(overlay["source_protocol"]["sha256"]),
        "preflight_certificate_sha256": str(
            selection["screen_preflight_certificate_sha256"]
        ),
        "screen_decision_sha256": str(selection["screen_decision_sha256"]),
        "run_id": str(selection["run_id"]),
        "selected_candidate": str(selection["selected_candidate"]),
        "evaluated_seeds": [0, 19, 42],
        "outer_validation_used": False,
        "formal_test_used": False,
        "e16_run": False,
        "e23_run": False,
    }
    if any(decision.get(key) != value for key, value in expected.items()):
        raise MethodPaperRuntimeError("corrective final decision binding drifted")
    return decision


def validate_corrective_selection_members(
    run_root: str | Path,
    *,
    overlay: Mapping[str, Any],
) -> dict[int, dict[str, Any]]:
    selection = dict(overlay["selection_authority"])
    candidate = str(selection["selected_candidate"])
    root = Path(run_root)
    if root.name != str(selection["run_id"]):
        raise MethodPaperRuntimeError("corrective selection run ID drifted")
    output: dict[int, dict[str, Any]] = {}
    for record in selection["members"]:
        seed = int(record["seed"])
        leaf = root / candidate / f"seed-{seed}"
        completion_path = leaf / "completed.json"
        metrics_path = leaf / "inner_selection_metrics.json"
        if sha256_file(completion_path) != str(record["completion_sha256"]):
            raise MethodPaperRuntimeError("corrective selection completion drifted")
        if sha256_file(metrics_path) != str(record["metrics_sha256"]):
            raise MethodPaperRuntimeError("corrective selection metrics drifted")
        completion = _read_json(completion_path, label="corrective selection member")
        if (
            completion.get("status") != "method_paper_neural_member_completed_valid"
            or completion.get("experiment_id") != candidate
            or completion.get("seed") != seed
            or completion.get("best_epoch") != int(record["fixed_epochs"])
            or completion.get("protocol_sha256")
            != str(overlay["source_protocol"]["sha256"])
            or completion.get("formal_validation_rows") != 0
            or completion.get("formal_test_rows") != 0
            or completion.get("e16_run") is not False
            or completion.get("e23_run") is not False
        ):
            raise MethodPaperRuntimeError("corrective selection member contract drifted")
        provenance = dict(completion.get("provenance", {}))
        if provenance.get("code_commit") != str(selection["code_commit"]):
            raise MethodPaperRuntimeError("corrective selection member commit drifted")
        artifacts = {
            "best_checkpoint.pt": completion.get("checkpoint_sha256"),
            "normalization.json": completion.get("normalization_sha256"),
            "history.csv": completion.get("history_sha256"),
            "inner_selection_metrics.json": completion.get(
                "inner_selection_metrics_sha256"
            ),
        }
        for name, expected in artifacts.items():
            if sha256_file(leaf / name) != _require_hash(
                expected, label=f"selection {name} SHA-256"
            ):
                raise MethodPaperRuntimeError("corrective selection artifact drifted")
        output[seed] = completion
    return output


def refit_epoch_map(overlay: Mapping[str, Any]) -> dict[int, int]:
    return {
        int(record["seed"]): int(record["fixed_epochs"])
        for record in overlay["selection_authority"]["members"]
    }


__all__ = [
    "CORRECTIVE_REFIT_ENSEMBLE_STATUS",
    "CORRECTIVE_REFIT_MEMBER_STATUS",
    "CORRECTIVE_REFIT_STATUS",
    "load_corrective_refit_protocol",
    "refit_epoch_map",
    "validate_corrective_final_decision",
    "validate_corrective_selection_members",
]
