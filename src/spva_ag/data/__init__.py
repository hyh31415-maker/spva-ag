"""Data loading and registry helpers for SPVA-Ag."""

from __future__ import annotations

from importlib import import_module


_EXPORTS = {
    "DataRequirementReport": ("spva_ag.data.requirements", "DataRequirementReport"),
    "ModelViewBuildConfig": ("spva_ag.data.build_model_view", "ModelViewBuildConfig"),
    "WideSourceMaterializationConfig": (
        "spva_ag.data.materialize_sources",
        "WideSourceMaterializationConfig",
    ),
    "WideSourceMaterializationResult": (
        "spva_ag.data.materialize_sources",
        "WideSourceMaterializationResult",
    ),
    "build_model_view": ("spva_ag.data.build_model_view", "build_model_view"),
    "materialize_wide_source_tables": (
        "spva_ag.data.materialize_sources",
        "materialize_wide_source_tables",
    ),
    "prepare_serving_covariates": (
        "spva_ag.data.serving_covariates",
        "prepare_serving_covariates",
    ),
    "validate_model_view_inputs": (
        "spva_ag.data.requirements",
        "validate_model_view_inputs",
    ),
    "write_requirement_report": (
        "spva_ag.data.requirements",
        "write_requirement_report",
    ),
}


def __getattr__(name: str) -> object:
    """Load public helpers only when requested by a consumer."""

    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})

__all__ = [
    "DataRequirementReport",
    "ModelViewBuildConfig",
    "WideSourceMaterializationConfig",
    "WideSourceMaterializationResult",
    "build_model_view",
    "materialize_wide_source_tables",
    "prepare_serving_covariates",
    "validate_model_view_inputs",
    "write_requirement_report",
]
