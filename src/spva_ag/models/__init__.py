"""Model definitions for SPVA-Ag."""

from spva_ag.models.spva_ag_v1 import SPVAAgV1, SPVAAgV1Config, build_spva_ag_v1
from spva_ag.models.spectral_baseline import LatentSpectralRegressor, LatentSpectralRegressorConfig
from spva_ag.models.v2_promoted_architecture import build_promoted_v2_model

__all__ = [
    "LatentSpectralRegressor",
    "LatentSpectralRegressorConfig",
    "SPVAAgV1",
    "SPVAAgV1Config",
    "build_spva_ag_v1",
    "build_promoted_v2_model",
]
