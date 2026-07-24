"""Direct latent-head regressors for E11 spectral baselines."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from spva_ag.experiments.e11_contract import (
    E11_ACTIVATION,
    E11_DROPOUT,
    E11_HIDDEN_DIMS,
    E11_LAYER_NORM,
    E11_N_DYNAMIC,
    E11_N_STATIC,
)


@dataclass(frozen=True)
class LatentSpectralRegressorConfig:
    n_dynamic: int = E11_N_DYNAMIC
    n_static: int = E11_N_STATIC
    n_outputs: int = 1
    hidden_dims: tuple[int, ...] = E11_HIDDEN_DIMS
    dropout: float = E11_DROPOUT
    layer_norm: bool = E11_LAYER_NORM
    activation: str = E11_ACTIVATION


def _encoder_layers(
    n_input: int,
    hidden_dims: tuple[int, ...],
    *,
    dropout: float,
    layer_norm: bool,
    activation: str,
) -> tuple[nn.Sequential, int]:
    if activation != E11_ACTIVATION:
        raise ValueError(f"E11 activation must be {E11_ACTIVATION}")
    layers: list[nn.Module] = []
    previous = int(n_input)
    for hidden_width in hidden_dims:
        width = int(hidden_width)
        layers.append(nn.Linear(previous, width))
        if layer_norm:
            layers.append(nn.LayerNorm(width))
        layers.append(nn.GELU())
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        previous = width
    return nn.Sequential(*layers), previous


class LatentSpectralRegressor(nn.Module):
    """Direct concatenated serving-feature MLP with a latent parameter head."""

    def __init__(self, config: LatentSpectralRegressorConfig | None = None) -> None:
        super().__init__()
        self.config = config or LatentSpectralRegressorConfig()
        self.encoder, width = _encoder_layers(
            int(self.config.n_dynamic + self.config.n_static),
            tuple(int(value) for value in self.config.hidden_dims),
            dropout=float(self.config.dropout),
            layer_norm=bool(self.config.layer_norm),
            activation=str(self.config.activation),
        )
        self.output_head = nn.Linear(width, int(self.config.n_outputs))

    def forward(self, dynamic: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        if dynamic.ndim != 2 or dynamic.shape[1] != int(self.config.n_dynamic):
            raise ValueError("dynamic feature width mismatch")
        if static.ndim != 2 or static.shape[1] != int(self.config.n_static):
            raise ValueError("static feature width mismatch")
        if dynamic.shape[0] != static.shape[0]:
            raise ValueError("dynamic and static batch sizes must match")
        features = torch.cat([dynamic, static], dim=1)
        return self.output_head(self.encoder(features))


__all__ = ["LatentSpectralRegressor", "LatentSpectralRegressorConfig"]
