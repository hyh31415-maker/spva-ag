"""Training utilities for SPVA-Ag."""

from spva_ag.training.losses import observed_masked_mse, vertical_pair_delta_loss
from spva_ag.training.transforms import make_log_targets, masked_regression_metrics

__all__ = [
    "SpectralBaselineTrainingConfig",
    "SpectralBaselineTrainingResult",
    "make_log_targets",
    "masked_regression_metrics",
    "observed_masked_mse",
    "train_spectral_baseline_split",
    "vertical_pair_delta_loss",
]


def __getattr__(name: str):
    if name in {
        "SpectralBaselineTrainingConfig",
        "SpectralBaselineTrainingResult",
        "train_spectral_baseline_split",
    }:
        from spva_ag.training import spectral_baseline

        return getattr(spectral_baseline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
