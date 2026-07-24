from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

SPVA_AG_V1_PREDICTION_LOG_CLIP: tuple[float, float] = (-20.0, 6.0)

DEFAULT_BASE_DYNAMIC_FEATURES: tuple[str, ...] = (
    "season_sin",
    "season_cos",
    "season2_sin",
    "season2_cos",
    "season3_sin",
    "season3_cos",
    "woa_temperature_gapfilled",
    "woa_salinity_gapfilled",
    "woa_oxygen_gapfilled",
    "woa_aou_gapfilled",
    "depth_m",
    "log1p_depth",
    "woa_nitrate_gapfilled",
    "woa_phosphate_gapfilled",
    "woa_silicate_gapfilled",
)

DEFAULT_OPTICAL_FEATURES: tuple[str, ...] = (
    "log_chlorophyll_surface",
    "log_rrs_412_surface",
    "log_rrs_443_surface",
    "log_rrs_488_surface",
    "log_rrs_531_surface",
    "log_rrs_547_surface",
    "log_rrs_555_surface",
    "log_rrs_667_surface",
    "log_rrs_412_443",
    "log_rrs_443_488",
    "log_rrs_488_555",
    "log_rrs_412_555",
    "log_rrs_443_555",
    "log_rrs_667_555",
    "rrs_slope_412_488",
    "rrs_slope_488_555",
    "rrs_slope_555_667",
    "blue_rrs_mean",
    "green_rrs_mean",
    "red_rrs_667",
    "optical_blue_green_index",
    "optical_red_green_index",
    "log_kd490_surface",
    "log1p_par_surface",
    "kd490_surface",
    "par_surface",
)

DEFAULT_DYNAMIC_FEATURES: tuple[str, ...] = (
    *DEFAULT_BASE_DYNAMIC_FEATURES,
    *(f"gated_{name}" for name in DEFAULT_OPTICAL_FEATURES),
)

DEFAULT_STATIC_FEATURES: tuple[str, ...] = (
    "log1p_bottom_depth",
    "bottom_depth_smooth_5deg",
    "bottom_depth_smooth_10deg",
    "log1p_distance_to_coast_clipped",
    "coastalness_25km",
    "coastalness_100km",
    "coastalness_300km",
    "shelfness_continuous",
)

DEFAULT_GATE_QC_FEATURES: tuple[str, ...] = (
    "satellite_available",
    "satellite_gapfill_level",
    "satellite_high_risk_gapfill_flag",
    "satellite_source_year_count",
    "local_modis_sample_distance_km",
)


@dataclass(frozen=True)
class SPVAAgV1Config:
    n_dynamic: int = 41
    n_static: int = 8
    n_wavelengths: int = 226
    dynamic_hidden: tuple[int, ...] = (512, 512, 384)
    static_hidden: tuple[int, ...] = (96, 32)
    dropout_dynamic: float = 0.10
    dropout_static: float = 0.20
    gamma_scale: float = 0.30
    beta_scale: float = 0.15
    residual_hidden: tuple[int, ...] = (256, 128)
    residual_dropout: float = 0.08
    residual_bound_log_units: float = 0.35
    static_integration: str = "film"
    residual_mode: str = "bounded"
    depth_gate_mode: str = "surface_protected"
    depth_feature_index: int = 10
    depth_mean: float = 0.0
    depth_scale: float = 1.0
    surface_threshold_m: float = 20.0
    full_depth_m: float = 200.0
    gate_floor: float = 0.0
    gate_ceiling: float = 1.0


def _mlp_layers(
    n_input: int,
    hidden: tuple[int, ...],
    *,
    dropout: float,
    layer_norm: bool = True,
) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    previous = int(n_input)
    for width in hidden:
        width = int(width)
        layers.append(nn.Linear(previous, width))
        if layer_norm:
            layers.append(nn.LayerNorm(width))
        layers.append(nn.GELU())
        if dropout > 0:
            layers.append(nn.Dropout(float(dropout)))
        previous = width
    return nn.Sequential(*layers), previous


def apply_modis_reliability_gate(
    depth_m: torch.Tensor,
    qc_inputs: torch.Tensor | None = None,
    *,
    gate_max: float = 1.0,
) -> torch.Tensor:
    depth = torch.as_tensor(depth_m, dtype=torch.float32)
    log_depth = torch.log1p(torch.clamp(depth, min=0.0))
    depth_component = 1.0 / (
        1.0 + torch.exp((log_depth - torch.log1p(torch.tensor(40.0))) / 0.85)
    )
    reliability = torch.ones_like(depth_component)
    if qc_inputs is not None:
        qc = torch.as_tensor(qc_inputs, dtype=torch.float32, device=depth_component.device)
        if not qc.numel():
            return torch.clamp(float(gate_max) * depth_component * reliability, min=0.0, max=float(gate_max))
        if qc.ndim != 2:
            raise ValueError("qc_inputs must be a two-dimensional tensor")
        if qc.shape[1] >= 1:
            available = torch.nan_to_num(qc[:, 0], nan=1.0) > 0
            reliability = reliability * torch.where(available, 1.0, 0.0)
        if qc.shape[1] >= 2:
            level = torch.nan_to_num(qc[:, 1], nan=2.0)
            reliability = reliability * torch.where(
                level <= 0,
                1.0,
                torch.where(level <= 1, 0.72, 0.35),
            )
        if qc.shape[1] >= 3:
            high_risk = torch.nan_to_num(qc[:, 2], nan=0.0) > 0
            reliability = reliability * torch.where(high_risk, 0.45, 1.0)
        if qc.shape[1] >= 4:
            years = torch.nan_to_num(qc[:, 3], nan=0.0)
            reliability = reliability * torch.clamp(years / 10.0, min=0.25, max=1.0)
    gate = float(gate_max) * depth_component * reliability
    return torch.clamp(gate, min=0.0, max=float(gate_max))


def assemble_dynamic_features(
    base_dynamic: torch.Tensor,
    optical_features: torch.Tensor,
    qc_inputs: torch.Tensor | None = None,
    *,
    gate_max: float = 1.0,
) -> torch.Tensor:
    base = torch.as_tensor(base_dynamic, dtype=torch.float32)
    optical = torch.as_tensor(optical_features, dtype=torch.float32, device=base.device)
    if base.ndim != 2 or base.shape[1] != len(DEFAULT_BASE_DYNAMIC_FEATURES):
        raise ValueError("base_dynamic must have shape (n, 15)")
    if optical.ndim != 2 or optical.shape[1] != len(DEFAULT_OPTICAL_FEATURES):
        raise ValueError("optical_features must have shape (n, 26)")
    qc = None if qc_inputs is None else torch.as_tensor(qc_inputs, dtype=torch.float32, device=base.device)
    gate = apply_modis_reliability_gate(base[:, 10], qc, gate_max=gate_max).reshape(-1, 1)
    return torch.cat([base, optical * gate], dim=1)


class SPVAAgV1(nn.Module):
    def __init__(self, config: SPVAAgV1Config | None = None) -> None:
        super().__init__()
        self.config = config or SPVAAgV1Config()
        if self.config.n_dynamic != len(DEFAULT_DYNAMIC_FEATURES):
            raise ValueError("SPVA-Ag v1 requires exactly 41 dynamic inputs")
        if self.config.n_static != len(DEFAULT_STATIC_FEATURES):
            raise ValueError("SPVA-Ag v1 requires exactly 8 static inputs")
        static_integration = str(self.config.static_integration).strip().lower()
        if static_integration not in {"film", "none", "concat"}:
            raise ValueError("static_integration must be one of: film, none, concat")
        residual_mode = str(self.config.residual_mode).strip().lower()
        if residual_mode not in {"bounded", "none", "linear"}:
            raise ValueError("residual_mode must be one of: bounded, none, linear")
        depth_gate_mode = str(self.config.depth_gate_mode).strip().lower()
        if depth_gate_mode not in {"surface_protected", "all_depths"}:
            raise ValueError("depth_gate_mode must be one of: surface_protected, all_depths")
        dynamic_input = (
            self.config.n_dynamic + self.config.n_static
            if static_integration == "concat"
            else self.config.n_dynamic
        )
        self.dynamic_encoder, dynamic_width = _mlp_layers(
            dynamic_input,
            self.config.dynamic_hidden,
            dropout=self.config.dropout_dynamic,
            layer_norm=True,
        )
        if static_integration == "film":
            self.static_encoder, static_width = _mlp_layers(
                self.config.n_static,
                self.config.static_hidden,
                dropout=self.config.dropout_static,
                layer_norm=True,
            )
            self.gamma_head: nn.Linear | None = nn.Linear(static_width, dynamic_width)
            self.beta_head: nn.Linear | None = nn.Linear(static_width, dynamic_width)
        else:
            self.static_encoder = None
            self.gamma_head = None
            self.beta_head = None
        self.output_head = nn.Linear(dynamic_width, self.config.n_wavelengths)
        self.depth_residual_encoder, residual_width = _mlp_layers(
            dynamic_width,
            self.config.residual_hidden,
            dropout=self.config.residual_dropout,
            layer_norm=True,
        )
        self.depth_residual_head = nn.Linear(residual_width, self.config.n_wavelengths)
        self._last_gamma: torch.Tensor | None = None
        self._last_beta: torch.Tensor | None = None

    def apply_film(self, h_dynamic: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        if str(self.config.static_integration).strip().lower() == "none":
            self._last_gamma = torch.zeros_like(h_dynamic)
            self._last_beta = torch.zeros_like(h_dynamic)
            return h_dynamic
        if self.static_encoder is None or self.gamma_head is None or self.beta_head is None:
            raise RuntimeError("FiLM branch is not available for this static integration mode")
        h_static = self.static_encoder(x_static)
        gamma = self.config.gamma_scale * torch.tanh(self.gamma_head(h_static))
        beta = self.config.beta_scale * torch.tanh(self.beta_head(h_static))
        self._last_gamma = gamma
        self._last_beta = beta
        return (1.0 + gamma) * h_dynamic + beta

    def depth_gate(self, x_dynamic: torch.Tensor) -> torch.Tensor:
        if str(self.config.depth_gate_mode).strip().lower() == "all_depths":
            return torch.ones((x_dynamic.shape[0], 1), device=x_dynamic.device, dtype=x_dynamic.dtype)
        idx = int(self.config.depth_feature_index)
        if idx < 0 or idx >= x_dynamic.shape[1]:
            return torch.ones((x_dynamic.shape[0], 1), device=x_dynamic.device, dtype=x_dynamic.dtype)
        depth_m = x_dynamic[:, idx : idx + 1] * float(self.config.depth_scale) + float(
            self.config.depth_mean
        )
        width = max(float(self.config.full_depth_m - self.config.surface_threshold_m), 1.0e-6)
        u = torch.clamp((depth_m - float(self.config.surface_threshold_m)) / width, 0.0, 1.0)
        gate = u * u * (3.0 - 2.0 * u)
        return torch.clamp(gate, float(self.config.gate_floor), float(self.config.gate_ceiling))

    def encode(self, x_dynamic: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        if str(self.config.static_integration).strip().lower() == "concat":
            return self.dynamic_encoder(torch.cat([x_dynamic, x_static], dim=1))
        return self.apply_film(self.dynamic_encoder(x_dynamic), x_static)

    def forward_components(self, x_dynamic: torch.Tensor, x_static: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.encode(x_dynamic, x_static)
        surface = self.output_head(h)
        residual_mode = str(self.config.residual_mode).strip().lower()
        if residual_mode == "none":
            residual = torch.zeros_like(surface)
        else:
            raw_residual = self.depth_residual_head(self.depth_residual_encoder(h))
            if residual_mode == "linear":
                residual = raw_residual
            else:
                residual = float(self.config.residual_bound_log_units) * torch.tanh(raw_residual)
        gate = self.depth_gate(x_dynamic)
        return {
            "spectrum": surface + gate * residual,
            "surface_spectrum": surface,
            "depth_residual": residual,
            "depth_gate": gate,
        }

    def forward(self, x_dynamic: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        return self.forward_components(x_dynamic, x_static)["spectrum"]

    def film_bounds(self) -> dict[str, float]:
        gamma = self._last_gamma
        beta = self._last_beta
        return {
            "gamma_abs_max": float(gamma.detach().abs().max().cpu()) if gamma is not None else 0.0,
            "beta_abs_max": float(beta.detach().abs().max().cpu()) if beta is not None else 0.0,
            "gamma_scale": float(self.config.gamma_scale),
            "beta_scale": float(self.config.beta_scale),
        }


def count_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def build_spva_ag_v1(config: dict[str, Any] | None = None) -> SPVAAgV1:
    payload = dict(config or {})
    cfg = SPVAAgV1Config(**payload) if payload else SPVAAgV1Config()
    return SPVAAgV1(cfg)
