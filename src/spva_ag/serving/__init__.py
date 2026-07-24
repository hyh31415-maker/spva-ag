"""Stable, lazily imported serving interfaces for frozen SPVA-Ag candidates."""

from __future__ import annotations

from importlib import import_module


_EXPORTS = {
    "PromotedEnsembleError": (
        "spva_ag.serving.v2_promoted_ensemble",
        "PromotedEnsembleError",
    ),
    "SPVAAgV2PromotedEnsemble": (
        "spva_ag.serving.v2_promoted_ensemble",
        "SPVAAgV2PromotedEnsemble",
    ),
    "load_spva_ag_v2_promoted_ensemble": (
        "spva_ag.serving.v2_promoted_ensemble",
        "load_spva_ag_v2_promoted_ensemble",
    ),
    "GlobalServingContract": (
        "spva_ag.serving.v2_global_tile_contract",
        "GlobalServingContract",
    ),
    "GlobalServingContractError": (
        "spva_ag.serving.v2_global_tile_contract",
        "GlobalServingContractError",
    ),
    "GlobalServingTile": (
        "spva_ag.serving.v2_global_tile_contract",
        "GlobalServingTile",
    ),
    "assemble_target_free_global_tile": (
        "spva_ag.serving.v2_global_tile_contract",
        "assemble_target_free_global_tile",
    ),
    "load_global_serving_contract": (
        "spva_ag.serving.v2_global_tile_contract",
        "load_global_serving_contract",
    ),
}


def __getattr__(name: str) -> object:
    """Load model-serving dependencies only when their public symbol is used."""

    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})


__all__ = [
    "PromotedEnsembleError",
    "GlobalServingContract",
    "GlobalServingContractError",
    "GlobalServingTile",
    "SPVAAgV2PromotedEnsemble",
    "assemble_target_free_global_tile",
    "load_global_serving_contract",
    "load_spva_ag_v2_promoted_ensemble",
]
