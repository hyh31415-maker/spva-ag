"""Minimal model definition for the frozen SPVA-Ag v2 promoted candidate.

The architecture-exploration branch retains the complete candidate model zoo.
This module intentionally exposes only the selected production architecture so
serving does not depend on rejected exploratory implementations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


PROMOTED_V2_ARCHITECTURE_ID = "auxiliary_residual_moe"


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, expansion: int, dropout: float) -> None:
        super().__init__()
        hidden = int(width * expansion)
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, width),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.net(inputs)


@dataclass(frozen=True)
class ResidualTabularConfig:
    n_dynamic: int = 41
    n_static: int = 8
    n_wavelengths: int = 226
    width: int = 384
    n_blocks: int = 4
    expansion: int = 2
    dropout: float = 0.08


class ResidualTabularRegressor(nn.Module):
    def __init__(self, config: ResidualTabularConfig) -> None:
        super().__init__()
        self.config = config
        self.input = nn.Sequential(
            nn.Linear(config.n_dynamic + config.n_static, config.width),
            nn.LayerNorm(config.width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[
                _ResidualBlock(config.width, config.expansion, config.dropout)
                for _ in range(config.n_blocks)
            ]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(config.width),
            nn.Linear(config.width, config.n_wavelengths),
        )

    def forward(self, x_dynamic: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        encoded = self.input(torch.cat([x_dynamic, x_static], dim=1))
        return self.output(self.blocks(encoded))


@dataclass(frozen=True)
class MissingnessAwareMoEConfig:
    n_dynamic: int = 45
    n_static: int = 8
    n_wavelengths: int = 226
    shared_width: int = 320
    shared_blocks: int = 2
    expert_width: int = 256
    n_experts: int = 4
    routing_feature_count: int = 4
    depth_feature_index: int = 10
    dropout: float = 0.08
    gate_temperature: float = 1.0
    gate_input_mode: str = "route"
    gate_top_k: int = 0
    expert_output_mode: str = "absolute"
    residual_scale_log: float = 0.5
    spectral_output_rank: int = 0
    spectral_output_basis: str = "full"


class MissingnessAwareMixtureOfExperts(nn.Module):
    """Route missingness/depth regimes through specialist spectral heads."""

    def __init__(self, config: MissingnessAwareMoEConfig) -> None:
        super().__init__()
        if config.n_experts < 2 or config.routing_feature_count < 1:
            raise ValueError("missingness-aware MoE needs multiple experts and routing flags")
        if config.routing_feature_count > config.n_dynamic:
            raise ValueError("routing features exceed dynamic predictor width")
        if config.gate_input_mode not in {"route", "shared_route", "uniform"}:
            raise ValueError("unknown missingness-aware MoE gate input mode")
        if config.gate_top_k < 0 or config.gate_top_k > config.n_experts:
            raise ValueError("missingness-aware MoE gate_top_k is invalid")
        if config.expert_output_mode not in {"absolute", "shared_base_residual"}:
            raise ValueError("unknown missingness-aware MoE expert output mode")
        if config.residual_scale_log <= 0.0:
            raise ValueError("missingness-aware MoE residual scale must be positive")
        if config.spectral_output_rank < 0:
            raise ValueError("spectral output rank cannot be negative")
        if config.spectral_output_rank == 0:
            if config.spectral_output_basis != "full":
                raise ValueError("full spectral output requires the full basis mode")
        elif config.spectral_output_basis != "cosine":
            raise ValueError("low-rank spectral output requires the cosine basis")
        elif config.spectral_output_rank > config.n_wavelengths:
            raise ValueError("spectral output rank exceeds the wavelength count")
        self.config = config
        self.shared = ResidualTabularRegressor(
            ResidualTabularConfig(
                n_dynamic=config.n_dynamic,
                n_static=config.n_static,
                n_wavelengths=config.shared_width,
                width=config.shared_width,
                n_blocks=config.shared_blocks,
                expansion=2,
                dropout=config.dropout,
            )
        )
        route_width = config.routing_feature_count + 1
        if config.gate_input_mode == "uniform":
            self.gate = None
        else:
            gate_input_width = route_width + (
                config.shared_width if config.gate_input_mode == "shared_route" else 0
            )
            self.gate = nn.Sequential(
                nn.Linear(gate_input_width, 64),
                nn.GELU(),
                nn.Linear(64, config.n_experts),
            )
        spectral_output_width = (
            config.n_wavelengths
            if config.spectral_output_rank == 0
            else config.spectral_output_rank
        )
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(config.shared_width),
                    nn.Linear(config.shared_width, config.expert_width),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(config.expert_width, spectral_output_width),
                )
                for _ in range(config.n_experts)
            ]
        )
        self.base_head = (
            nn.Linear(config.shared_width, spectral_output_width)
            if config.expert_output_mode == "shared_base_residual"
            else None
        )
        if config.spectral_output_rank:
            coordinate = torch.linspace(0.0, 1.0, config.n_wavelengths)
            basis = [torch.ones_like(coordinate)]
            basis.extend(
                torch.cos(torch.pi * order * coordinate)
                for order in range(1, config.spectral_output_rank)
            )
            cosine = torch.stack(basis, dim=0)
            cosine = cosine / torch.sqrt(
                torch.mean(cosine**2, dim=1, keepdim=True)
            )
            self.register_buffer(
                "spectral_output_basis_matrix", cosine, persistent=False
            )
        else:
            self.register_buffer(
                "spectral_output_basis_matrix",
                torch.empty(0, config.n_wavelengths),
                persistent=False,
            )

    def _decode_spectral_output(self, latent: torch.Tensor) -> torch.Tensor:
        if self.config.spectral_output_rank == 0:
            return latent
        return (
            latent @ self.spectral_output_basis_matrix
            / float(self.config.spectral_output_rank) ** 0.5
        )

    def forward_components(
        self, x_dynamic: torch.Tensor, x_static: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        shared = self.shared(x_dynamic, x_static)
        depth = x_dynamic[
            :, self.config.depth_feature_index : self.config.depth_feature_index + 1
        ]
        flags = x_dynamic[:, -self.config.routing_feature_count :]
        route = torch.cat([depth, flags], dim=1)
        if self.gate is None:
            weights = torch.full(
                (len(shared), self.config.n_experts),
                1.0 / float(self.config.n_experts),
                dtype=shared.dtype,
                device=shared.device,
            )
        else:
            gate_input = (
                torch.cat([route, shared], dim=1)
                if self.config.gate_input_mode == "shared_route"
                else route
            )
            logits = self.gate(gate_input)
            top_k = int(self.config.gate_top_k)
            temperature = max(float(self.config.gate_temperature), 1.0e-3)
            soft_weights = torch.softmax(logits / temperature, dim=1)
            if top_k == 1:
                hard_weights = torch.zeros_like(soft_weights)
                hard_weights.scatter_(1, torch.argmax(logits, dim=1, keepdim=True), 1.0)
                weights = hard_weights + soft_weights - soft_weights.detach()
            elif 1 < top_k < self.config.n_experts:
                selected = torch.topk(logits, k=top_k, dim=1).indices
                sparse_logits = torch.full_like(logits, -torch.inf)
                sparse_logits.scatter_(1, selected, logits.gather(1, selected))
                weights = torch.softmax(sparse_logits / temperature, dim=1)
            else:
                weights = soft_weights
        expert_outputs = torch.stack([expert(shared) for expert in self.experts], dim=1)
        combined = self._decode_spectral_output(
            torch.sum(weights[:, :, None] * expert_outputs, dim=1)
        )
        if self.base_head is None:
            spectrum = combined
            base = torch.zeros_like(spectrum)
        else:
            base = self._decode_spectral_output(self.base_head(shared))
            spectrum = base + float(self.config.residual_scale_log) * torch.tanh(
                combined
            )
        return {
            "spectrum": spectrum,
            "expert_weights": weights,
            "base_spectrum": base,
            "shared_state": shared,
        }

    def forward(self, x_dynamic: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        return self.forward_components(x_dynamic, x_static)["spectrum"]


@dataclass(frozen=True)
class AuxiliaryResidualMoEConfig:
    """Keep time/QC auxiliaries out of the base predictor."""

    n_dynamic: int = 45
    n_static: int = 8
    n_wavelengths: int = 226
    shared_width: int = 320
    shared_blocks: int = 2
    expert_width: int = 256
    n_experts: int = 4
    routing_feature_count: int = 5
    auxiliary_feature_count: int = 2
    depth_feature_index: int = 10
    dropout: float = 0.08
    gate_temperature: float = 1.0
    gate_input_mode: str = "shared_route"
    gate_top_k: int = 2
    expert_output_mode: str = "absolute"
    residual_scale_log: float = 0.5
    auxiliary_width: int = 96
    auxiliary_residual_scale_log: float = 0.15
    auxiliary_residual_rank: int = 0
    auxiliary_residual_basis: str = "full"
    auxiliary_adapter_input_mode: str = "shared_auxiliary"
    spectral_output_rank: int = 0
    spectral_output_basis: str = "full"


class AuxiliaryResidualMixtureOfExperts(nn.Module):
    """Base MoE plus a bounded, zero-initialized time/QC residual adapter."""

    def __init__(self, config: AuxiliaryResidualMoEConfig) -> None:
        super().__init__()
        if config.auxiliary_feature_count < 1:
            raise ValueError("auxiliary residual MoE needs at least one auxiliary feature")
        if config.auxiliary_width < 4:
            raise ValueError("auxiliary residual MoE width is too small")
        if config.auxiliary_residual_scale_log <= 0.0:
            raise ValueError("auxiliary residual MoE scale must be positive")
        if config.auxiliary_residual_rank < 0:
            raise ValueError("auxiliary residual rank cannot be negative")
        if config.auxiliary_residual_rank == 0:
            if config.auxiliary_residual_basis != "full":
                raise ValueError("full auxiliary residual requires the full basis mode")
        elif config.auxiliary_residual_basis != "cosine":
            raise ValueError("low-rank auxiliary residual requires the cosine basis")
        elif config.auxiliary_residual_rank > config.n_wavelengths:
            raise ValueError("auxiliary residual rank exceeds the wavelength count")
        if config.auxiliary_adapter_input_mode not in {
            "shared_auxiliary",
            "shared_only",
            "auxiliary_only",
        }:
            raise ValueError("unsupported auxiliary adapter input mode")
        auxiliary_start = (
            config.n_dynamic
            - config.routing_feature_count
            - config.auxiliary_feature_count
        )
        auxiliary_stop = config.n_dynamic - config.routing_feature_count
        if auxiliary_start < 0 or auxiliary_stop <= auxiliary_start:
            raise ValueError("auxiliary residual MoE feature layout is invalid")
        if auxiliary_start <= config.depth_feature_index < auxiliary_stop:
            raise ValueError("depth feature cannot be assigned to the auxiliary adapter")

        self.config = config
        self.auxiliary_start = int(auxiliary_start)
        self.auxiliary_stop = int(auxiliary_stop)
        self.base = MissingnessAwareMixtureOfExperts(
            MissingnessAwareMoEConfig(
                n_dynamic=config.n_dynamic,
                n_static=config.n_static,
                n_wavelengths=config.n_wavelengths,
                shared_width=config.shared_width,
                shared_blocks=config.shared_blocks,
                expert_width=config.expert_width,
                n_experts=config.n_experts,
                routing_feature_count=config.routing_feature_count,
                depth_feature_index=config.depth_feature_index,
                dropout=config.dropout,
                gate_temperature=config.gate_temperature,
                gate_input_mode=config.gate_input_mode,
                gate_top_k=config.gate_top_k,
                expert_output_mode=config.expert_output_mode,
                residual_scale_log=config.residual_scale_log,
                spectral_output_rank=config.spectral_output_rank,
                spectral_output_basis=config.spectral_output_basis,
            )
        )
        adapter_output = (
            config.n_wavelengths
            if config.auxiliary_residual_rank == 0
            else config.auxiliary_residual_rank
        )
        adapter_input = {
            "shared_auxiliary": config.shared_width + config.auxiliary_feature_count,
            "shared_only": config.shared_width,
            "auxiliary_only": config.auxiliary_feature_count,
        }[config.auxiliary_adapter_input_mode]
        self.auxiliary_adapter = nn.Sequential(
            nn.LayerNorm(adapter_input),
            nn.Linear(adapter_input, config.auxiliary_width),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.auxiliary_width, adapter_output),
        )
        output = self.auxiliary_adapter[-1]
        if not isinstance(output, nn.Linear):
            raise TypeError("auxiliary residual output layer must be linear")
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        if config.auxiliary_residual_rank:
            coordinate = torch.linspace(0.0, 1.0, config.n_wavelengths)
            basis = [torch.ones_like(coordinate)]
            basis.extend(
                torch.cos(torch.pi * order * coordinate)
                for order in range(1, config.auxiliary_residual_rank)
            )
            cosine = torch.stack(basis, dim=0)
            cosine = cosine / torch.sqrt(torch.mean(cosine**2, dim=1, keepdim=True))
            self.register_buffer("auxiliary_basis", cosine, persistent=False)
        else:
            self.register_buffer(
                "auxiliary_basis",
                torch.empty(0, config.n_wavelengths),
                persistent=False,
            )

    def forward_components(
        self, x_dynamic: torch.Tensor, x_static: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        auxiliary = x_dynamic[:, self.auxiliary_start : self.auxiliary_stop]
        base_dynamic = torch.cat(
            [
                x_dynamic[:, : self.auxiliary_start],
                torch.zeros_like(auxiliary),
                x_dynamic[:, self.auxiliary_stop :],
            ],
            dim=1,
        )
        components = self.base.forward_components(base_dynamic, x_static)
        adapter_input = {
            "shared_auxiliary": torch.cat(
                [components["shared_state"], auxiliary], dim=1
            ),
            "shared_only": components["shared_state"],
            "auxiliary_only": auxiliary,
        }[self.config.auxiliary_adapter_input_mode]
        adapter = self.auxiliary_adapter(adapter_input)
        raw_residual = (
            adapter
            if self.config.auxiliary_residual_rank == 0
            else adapter @ self.auxiliary_basis
            / float(self.config.auxiliary_residual_rank) ** 0.5
        )
        residual = float(self.config.auxiliary_residual_scale_log) * torch.tanh(
            raw_residual
        )
        return {
            **components,
            "spectrum": components["spectrum"] + residual,
            "auxiliary_residual": residual,
        }

    def forward(self, x_dynamic: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        return self.forward_components(x_dynamic, x_static)["spectrum"]


def build_promoted_v2_model(
    architecture_id: str,
    base_model_config: dict[str, Any] | None = None,
    architecture_parameters: dict[str, Any] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build only the exact architecture admitted to the v2 production registry."""

    resolved_id = str(architecture_id).strip()
    if resolved_id != PROMOTED_V2_ARCHITECTURE_ID:
        raise ValueError(f"Unsupported promoted architecture_id: {resolved_id}")
    allowed = set(AuxiliaryResidualMoEConfig.__dataclass_fields__)
    supplied = {**dict(base_model_config or {}), **dict(architecture_parameters or {})}
    resolved = {key: value for key, value in supplied.items() if key in allowed}
    model = AuxiliaryResidualMixtureOfExperts(AuxiliaryResidualMoEConfig(**resolved))
    return model, {
        "architecture_id": resolved_id,
        "parameters": resolved,
        "trainable_parameters": int(
            sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
        ),
    }


__all__ = [
    "AuxiliaryResidualMixtureOfExperts",
    "PROMOTED_V2_ARCHITECTURE_ID",
    "build_promoted_v2_model",
]
