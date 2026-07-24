from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from spva_ag.models.spva_ag_v1 import DEFAULT_DYNAMIC_FEATURES, DEFAULT_STATIC_FEATURES


@dataclass(frozen=True)
class PlainAllFeatureMLPConfig:
    n_dynamic: int = len(DEFAULT_DYNAMIC_FEATURES)
    n_static: int = len(DEFAULT_STATIC_FEATURES)
    n_wavelengths: int = 226
    hidden_dims: tuple[int, ...] = (512, 512, 384)
    dropout: float = 0.10
    layer_norm: bool = True


def _mlp_layers(
    n_input: int,
    hidden: tuple[int, ...],
    *,
    dropout: float,
    layer_norm: bool,
) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    previous = int(n_input)
    for width in hidden:
        width = int(width)
        layers.append(nn.Linear(previous, width))
        if layer_norm:
            layers.append(nn.LayerNorm(width))
        layers.append(nn.GELU())
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        previous = width
    return nn.Sequential(*layers), previous


class PlainAllFeatureMLP(nn.Module):
    """Direct all-feature spectral MLP without FiLM or vertical residual adapter."""

    def __init__(self, config: PlainAllFeatureMLPConfig | None = None) -> None:
        super().__init__()
        self.config = config or PlainAllFeatureMLPConfig()
        self.n_input = int(self.config.n_dynamic + self.config.n_static)
        self.encoder, width = _mlp_layers(
            self.n_input,
            tuple(int(item) for item in self.config.hidden_dims),
            dropout=float(self.config.dropout),
            layer_norm=bool(self.config.layer_norm),
        )
        self.output_head = nn.Linear(width, int(self.config.n_wavelengths))

    def _combine(self, x_dynamic: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        if x_dynamic.ndim != 2 or x_dynamic.shape[1] != int(self.config.n_dynamic):
            raise ValueError(f"x_dynamic must have shape (n, {int(self.config.n_dynamic)})")
        if x_static.ndim != 2 or x_static.shape[1] != int(self.config.n_static):
            raise ValueError(f"x_static must have shape (n, {int(self.config.n_static)})")
        return torch.cat([x_dynamic, x_static], dim=1)

    def forward_components(
        self,
        x_dynamic: torch.Tensor,
        x_static: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = self._combine(x_dynamic, x_static)
        return {"spectrum": self.output_head(self.encoder(x))}

    def forward(self, x_dynamic: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        return self.forward_components(x_dynamic, x_static)["spectrum"]


def build_plain_all_feature_mlp(config: dict[str, Any] | None = None) -> PlainAllFeatureMLP:
    payload = dict(config or {})
    allowed = set(PlainAllFeatureMLPConfig.__dataclass_fields__)
    payload = {key: value for key, value in payload.items() if key in allowed}
    if "hidden_dims" in payload:
        payload["hidden_dims"] = tuple(int(item) for item in payload["hidden_dims"])
    cfg = PlainAllFeatureMLPConfig(**payload) if payload else PlainAllFeatureMLPConfig()
    return PlainAllFeatureMLP(cfg)


__all__ = [
    "PlainAllFeatureMLP",
    "PlainAllFeatureMLPConfig",
    "build_plain_all_feature_mlp",
]
