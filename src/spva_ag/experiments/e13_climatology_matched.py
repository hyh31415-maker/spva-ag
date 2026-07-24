from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from spva_ag.experiments.e12_contract import E12_FORMAL_SPLIT_ORDER
from spva_ag.experiments.local_run_safety import resolve_project_root
from spva_ag.experiments.e11_domain_baselines import sha256_file


E13_EXPERIMENT_ID = "E13_climatology_matched_validation"
E13_RUN_VERSION = "v1"
E13_OUTPUT_ROOT = Path(
    "outputs/supplementary_experiments/E13_climatology_matched_validation/v1"
)
E13_FORMAL_SPLIT_ORDER = E12_FORMAL_SPLIT_ORDER
E13_MODEL_ID = "full_spva_v1"
E13_AGGREGATION_LEVELS: tuple[str, ...] = (
    "point",
    "product_cell_month_depth",
    "cruise_mean",
    "profile_mean",
)
E13_DEPTH_SCHEMES: tuple[str, ...] = ("v1_reporting", "mechanism_e12")


class E13ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class E13AggregationConfig:
    product_cell_lon_lat_bin_degrees: float
    product_cell_depth_scheme: str
    aggregate_min_observed_per_wavelength: int
    material_r2_gain_threshold: float
    material_rmse_reduction_fraction: float


@dataclass(frozen=True)
class E13ExperimentConfig:
    project_root: Path
    source_config_path: Path
    source_config_sha256: str
    e01_manifest: Path
    output_root: Path
    aggregation: E13AggregationConfig


def _contains_absolute_string(value: object) -> bool:
    if isinstance(value, str):
        return Path(value).is_absolute()
    if isinstance(value, Mapping):
        return any(_contains_absolute_string(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_absolute_string(item) for item in value)
    return False


def _project_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _relative(root: Path, value: Path) -> Path:
    return Path(value.resolve().relative_to(root.resolve()).as_posix())


def _require_mapping(payload: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise E13ConfigError(f"E13 config requires mapping section: {key}")
    return value


def _positive_float(value: object, *, label: str) -> float:
    out = float(value)
    if not out > 0.0:
        raise E13ConfigError(f"{label} must be positive")
    return out


def _nonnegative_float(value: object, *, label: str) -> float:
    out = float(value)
    if out < 0.0:
        raise E13ConfigError(f"{label} must be nonnegative")
    return out


def load_e13_config(
    path: str | Path,
    *,
    project_root: str | Path | None = None,
) -> E13ExperimentConfig:
    source = Path(path)
    root = resolve_project_root(
        project_root if project_root is not None else source.resolve().parents[2]
    )
    source = _project_path(root, source)
    if not source.is_file():
        raise E13ConfigError("E13 config is missing")
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise E13ConfigError("E13 config must be a mapping")
    if _contains_absolute_string(payload):
        raise E13ConfigError("E13 config must not contain absolute paths")
    if payload.get("experiment_id") != E13_EXPERIMENT_ID:
        raise E13ConfigError("E13 config has wrong experiment_id")

    reference = _require_mapping(payload, "reference")
    outputs = _require_mapping(payload, "outputs")
    execution = _require_mapping(payload, "execution")
    aggregation = _require_mapping(payload, "aggregation")

    if Path(str(outputs.get("reports", ""))) != E13_OUTPUT_ROOT:
        raise E13ConfigError("E13 reports root must match the registered v1 root")
    if tuple(execution.get("formal_split_order", ())) != E13_FORMAL_SPLIT_ORDER:
        raise E13ConfigError("E13 formal split order does not match the frozen order")
    if execution.get("model_id") != E13_MODEL_ID:
        raise E13ConfigError("E13 evaluates only the frozen full SPVA-Ag model")
    if execution.get("prediction_cache") != "forbidden":
        raise E13ConfigError("E13 prediction cache policy must be forbidden")
    if execution.get("formal_test_tuning_allowed") is not False:
        raise E13ConfigError("E13 formal-test tuning must be forbidden")

    depth_scheme = str(aggregation.get("product_cell_depth_scheme", "")).strip()
    if depth_scheme not in E13_DEPTH_SCHEMES:
        raise E13ConfigError("E13 product-cell depth scheme is not registered")
    min_observed = int(aggregation.get("aggregate_min_observed_per_wavelength", 0))
    if min_observed < 1:
        raise E13ConfigError("E13 aggregate min observed per wavelength must be >= 1")

    return E13ExperimentConfig(
        project_root=root,
        source_config_path=_relative(root, source),
        source_config_sha256=sha256_file(source),
        e01_manifest=Path(str(reference.get("e01_manifest", ""))),
        output_root=Path(str(outputs.get("reports", ""))),
        aggregation=E13AggregationConfig(
            product_cell_lon_lat_bin_degrees=_positive_float(
                aggregation.get("product_cell_lon_lat_bin_degrees"),
                label="product_cell_lon_lat_bin_degrees",
            ),
            product_cell_depth_scheme=depth_scheme,
            aggregate_min_observed_per_wavelength=min_observed,
            material_r2_gain_threshold=_nonnegative_float(
                aggregation.get("material_r2_gain_threshold"),
                label="material_r2_gain_threshold",
            ),
            material_rmse_reduction_fraction=_nonnegative_float(
                aggregation.get("material_rmse_reduction_fraction"),
                label="material_rmse_reduction_fraction",
            ),
        ),
    )


__all__ = [
    "E13_AGGREGATION_LEVELS",
    "E13_EXPERIMENT_ID",
    "E13_FORMAL_SPLIT_ORDER",
    "E13_MODEL_ID",
    "E13_OUTPUT_ROOT",
    "E13_RUN_VERSION",
    "E13AggregationConfig",
    "E13ConfigError",
    "E13ExperimentConfig",
    "load_e13_config",
]
