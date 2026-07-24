from __future__ import annotations

import torch
import torch.nn.functional as F


def _empty_loss_like(prediction: torch.Tensor) -> torch.Tensor:
    return prediction.sum() * 0.0


def _validated_sample_weight(
    sample_weight: torch.Tensor,
    *,
    n_rows: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    weights = sample_weight.reshape(-1).to(device=device, dtype=dtype)
    if len(weights) != n_rows:
        raise ValueError("sample_weight length must match the number of rows")
    if not bool(torch.isfinite(weights).all()) or not bool((weights > 0).all()):
        raise ValueError("sample_weight must be finite and strictly positive")
    return weights


def observed_masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    observed_mask: torch.Tensor,
    *,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    mask = observed_mask.to(dtype=torch.bool, device=prediction.device)
    valid = mask & torch.isfinite(prediction) & torch.isfinite(target)
    if not bool(valid.any()):
        return _empty_loss_like(prediction)
    squared = (prediction - target).pow(2)
    if sample_weight is not None:
        weights = _validated_sample_weight(
            sample_weight,
            n_rows=len(prediction),
            device=prediction.device,
            dtype=prediction.dtype,
        ).reshape(-1, 1)
        weighted = squared * weights
        denom = torch.clamp((valid.to(prediction.dtype) * weights).sum(), min=1.0e-12)
        return weighted.masked_select(valid).sum() / denom
    return squared.masked_select(valid).mean()


def weighted_row_mean(values: torch.Tensor, sample_weight: torch.Tensor | None = None) -> torch.Tensor:
    if values.numel() == 0:
        return values.sum() * 0.0
    if sample_weight is None:
        return values.mean()
    weights = _validated_sample_weight(
        sample_weight,
        n_rows=len(values),
        device=values.device,
        dtype=values.dtype,
    )
    weights = weights / weights.mean().clamp_min(1.0e-12)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def wavelength_weights(
    wavelengths_nm: torch.Tensor,
    *,
    weighting: str = "uniform",
    uv_boost_weight: float = 1.5,
) -> torch.Tensor:
    wavelengths = wavelengths_nm.to(dtype=torch.float32)
    weights = torch.ones_like(wavelengths, dtype=torch.float32)
    if str(weighting) == "uv_boost":
        weights = torch.where(wavelengths <= 350.0, torch.full_like(weights, float(uv_boost_weight)), weights)
    return weights


def per_spectrum_masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    observed_mask: torch.Tensor,
    weights: torch.Tensor,
    *,
    sample_weight: torch.Tensor | None = None,
    cell_confidence: torch.Tensor | None = None,
) -> torch.Tensor:
    mask = observed_mask.to(dtype=torch.bool, device=prediction.device)
    valid = mask & torch.isfinite(prediction) & torch.isfinite(target)
    if not bool(valid.any()):
        return _empty_loss_like(prediction)
    wave_weights = weights.to(device=prediction.device, dtype=prediction.dtype).reshape(1, -1)
    confidence = torch.ones_like(prediction)
    if cell_confidence is not None:
        confidence = cell_confidence.to(
            device=prediction.device, dtype=prediction.dtype
        )
        if confidence.shape != prediction.shape:
            raise ValueError("cell_confidence shape must match prediction")
        if not bool(torch.isfinite(confidence).all()) or not bool(
            (confidence >= 0.0).all()
        ):
            raise ValueError("cell_confidence must be finite and nonnegative")
    weighted_mask = valid.to(prediction.dtype) * wave_weights * confidence
    denom = weighted_mask.sum(dim=1).clamp_min(1.0)
    row_loss = (((prediction - target) ** 2) * weighted_mask).sum(dim=1) / denom
    valid_rows = weighted_mask.sum(dim=1) > 0
    selected_weight = sample_weight[valid_rows] if sample_weight is not None else None
    return weighted_row_mean(row_loss[valid_rows], selected_weight)


def smoothness_second_difference_loss(prediction: torch.Tensor) -> torch.Tensor:
    if prediction.shape[1] < 3:
        return _empty_loss_like(prediction)
    second = prediction[:, 2:] - 2.0 * prediction[:, 1:-1] + prediction[:, :-2]
    return second.pow(2).mean()


def _nearest_wavelength_index(wavelengths_nm: torch.Tensor, wavelength: float) -> int:
    return int(torch.argmin(torch.abs(wavelengths_nm - float(wavelength))).detach().cpu())


def keyband_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    observed_mask: torch.Tensor,
    wavelengths_nm: torch.Tensor,
    keyband_wavelengths: tuple[int, ...],
    *,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    mask = observed_mask.to(dtype=torch.bool, device=prediction.device)
    wavelengths = wavelengths_nm.to(device=prediction.device, dtype=torch.float32)
    losses = []
    for wavelength in keyband_wavelengths:
        idx = _nearest_wavelength_index(wavelengths, float(wavelength))
        valid = mask[:, idx] & torch.isfinite(prediction[:, idx]) & torch.isfinite(target[:, idx])
        if bool(valid.any()):
            selected_weight = sample_weight[valid] if sample_weight is not None else None
            losses.append(weighted_row_mean((prediction[valid, idx] - target[valid, idx]).pow(2), selected_weight))
    return torch.stack(losses).mean() if losses else _empty_loss_like(prediction)


def slope_for_window(
    values: torch.Tensor,
    observed_mask: torch.Tensor,
    wavelengths_nm: torch.Tensor,
    start_nm: float,
    end_nm: float,
    min_observed: int,
    min_span_nm: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    wavelengths = wavelengths_nm.to(device=values.device, dtype=torch.float32)
    window = (wavelengths >= float(start_nm)) & (wavelengths <= float(end_nm))
    if not bool(window.any()):
        enough = torch.zeros(values.shape[0], dtype=torch.bool, device=values.device)
        return torch.zeros(values.shape[0], dtype=values.dtype, device=values.device), enough
    x = wavelengths[window].reshape(1, -1)
    y = values[:, window]
    mask = observed_mask[:, window].to(device=values.device, dtype=torch.bool)
    x_for_min = torch.where(mask, x, torch.full_like(x, float("inf")))
    x_for_max = torch.where(mask, x, torch.full_like(x, float("-inf")))
    span = x_for_max.max(dim=1).values - x_for_min.min(dim=1).values
    enough = (mask.sum(dim=1) >= int(min_observed)) & (
        span >= float(min_span_nm)
    )
    if not bool(enough.any()):
        return torch.zeros(values.shape[0], dtype=values.dtype, device=values.device), enough
    mask_float = mask.to(dtype=values.dtype)
    denom = mask_float.sum(dim=1, keepdim=True).clamp_min(1.0)
    x_mean = (x * mask_float).sum(dim=1, keepdim=True) / denom
    y_mean = (y * mask_float).sum(dim=1, keepdim=True) / denom
    x_center = (x - x_mean) * mask_float
    y_center = (y - y_mean) * mask_float
    beta = (x_center * y_center).sum(dim=1) / x_center.square().sum(dim=1).clamp_min(1.0e-12)
    return -beta, enough


def observed_pair_slope_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    observed_mask: torch.Tensor,
    wavelengths_nm: torch.Tensor,
    slope_windows: tuple[tuple[int, int], ...],
    *,
    min_observed: int,
    min_span_fraction: float = 0.0,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    losses = []
    mask = observed_mask.to(device=prediction.device, dtype=torch.bool)
    for start_nm, end_nm in slope_windows:
        min_span_nm = float(min_span_fraction) * float(end_nm - start_nm)
        pred_slope, pred_enough = slope_for_window(
            prediction,
            mask,
            wavelengths_nm,
            start_nm,
            end_nm,
            min_observed,
            min_span_nm,
        )
        target_slope, target_enough = slope_for_window(
            target,
            mask,
            wavelengths_nm,
            start_nm,
            end_nm,
            min_observed,
            min_span_nm,
        )
        valid = pred_enough & target_enough & torch.isfinite(pred_slope) & torch.isfinite(target_slope)
        if bool(valid.any()):
            selected_weight = sample_weight[valid] if sample_weight is not None else None
            losses.append(weighted_row_mean((pred_slope[valid] - target_slope[valid]).pow(2), selected_weight))
    return torch.stack(losses).mean() if losses else _empty_loss_like(prediction)


def vertical_pair_delta_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    observed_mask: torch.Tensor,
    pair_indices: torch.Tensor,
    *,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if pair_indices.numel() == 0:
        return _empty_loss_like(prediction)
    pairs = pair_indices.to(device=prediction.device, dtype=torch.long)
    shallow = pairs[:, 0]
    deep = pairs[:, 1]
    common_mask = observed_mask[shallow].to(torch.bool) & observed_mask[deep].to(torch.bool)
    common_mask = common_mask.to(device=prediction.device)
    valid = common_mask.sum(dim=1) > 0
    if not bool(valid.any()):
        return _empty_loss_like(prediction)
    pred_delta = prediction[deep] - prediction[shallow]
    target_delta = target[deep] - target[shallow]
    squared = (pred_delta - target_delta).pow(2) * common_mask.to(dtype=prediction.dtype)
    row_loss = squared.sum(dim=1) / common_mask.to(dtype=prediction.dtype).sum(dim=1).clamp_min(1.0)
    if sample_weight is not None:
        weights = sample_weight.to(device=prediction.device, dtype=prediction.dtype)
        pair_weight = 0.5 * (weights[shallow] + weights[deep])
        return weighted_row_mean(row_loss[valid], pair_weight[valid])
    return row_loss[valid].mean()


def spectral_masked_loss_spva(
    prediction: torch.Tensor,
    target: torch.Tensor,
    observed_mask: torch.Tensor,
    *,
    wavelengths_nm: torch.Tensor | None = None,
    masked_mse_weight: float = 1.0,
    smoothness_weight: float = 0.015,
    monotonic_nonincreasing_weight: float = 0.0,
    adjacent_delta_upper_weight: float = 0.0,
    adjacent_delta_upper_bound: float = 0.055,
    keyband_magnitude_weight: float = 0.0,
    slope_loss_weight: float = 0.0,
    wavelength_weighting: str = "uniform",
    uv_boost_weight: float = 1.5,
    keyband_wavelengths: tuple[int, ...] = (275, 295, 350, 380, 400, 412, 443, 500),
    slope_windows: tuple[tuple[int, int], ...] = ((275, 295), (380, 443)),
    slope_min_observed: int = 6,
    slope_min_span_fraction: float = 0.0,
    native_observed_mask: torch.Tensor | None = None,
    interpolated_target_weight: float | torch.Tensor = 1.0,
    sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    wavelengths = (
        wavelengths_nm.to(device=prediction.device, dtype=torch.float32)
        if wavelengths_nm is not None
        else torch.arange(prediction.shape[1], dtype=torch.float32, device=prediction.device)
    )
    weights = wavelength_weights(
        wavelengths,
        weighting=wavelength_weighting,
        uv_boost_weight=uv_boost_weight,
    )
    target_mask = observed_mask.to(device=prediction.device, dtype=torch.bool)
    native_mask = target_mask
    cell_confidence = None
    if native_observed_mask is not None:
        native_mask = native_observed_mask.to(
            device=prediction.device, dtype=torch.bool
        )
        if native_mask.shape != target_mask.shape:
            raise ValueError("native_observed_mask shape must match target mask")
        if bool((native_mask & ~target_mask).any()):
            raise ValueError("native_observed_mask must be a subset of target mask")
        if isinstance(interpolated_target_weight, torch.Tensor):
            interpolation_weight = interpolated_target_weight.to(
                device=prediction.device, dtype=prediction.dtype
            )
            if interpolation_weight.ndim == 1:
                interpolation_weight = interpolation_weight.reshape(-1, 1)
            if interpolation_weight.shape not in {
                prediction.shape,
                (prediction.shape[0], 1),
            }:
                raise ValueError(
                    "interpolated_target_weight tensor must have one value per row "
                    "or per cell"
                )
            if not bool(torch.isfinite(interpolation_weight).all()) or not bool(
                ((interpolation_weight >= 0.0) & (interpolation_weight <= 1.0)).all()
            ):
                raise ValueError(
                    "interpolated_target_weight must be finite and between zero and one"
                )
        else:
            interpolation_weight = float(interpolated_target_weight)
            if not 0.0 <= interpolation_weight <= 1.0:
                raise ValueError(
                    "interpolated_target_weight must be between zero and one"
                )
        cell_confidence = torch.where(
            native_mask,
            torch.ones_like(prediction),
            torch.ones_like(prediction) * interpolation_weight,
        )
    slope_span_fraction = float(slope_min_span_fraction)
    if not 0.0 <= slope_span_fraction <= 1.0:
        raise ValueError("slope_min_span_fraction must be between zero and one")
    mse = per_spectrum_masked_mse(
        prediction,
        target,
        target_mask,
        weights,
        sample_weight=sample_weight,
        cell_confidence=cell_confidence,
    )
    if prediction.shape[1] < 3:
        smooth = _empty_loss_like(prediction)
    else:
        second = prediction[:, 2:] - 2.0 * prediction[:, 1:-1] + prediction[:, :-2]
        smooth = weighted_row_mean(second.square().mean(dim=1), sample_weight)
    upward = F.relu(prediction[:, 1:] - prediction[:, :-1])
    mono = weighted_row_mean(upward.square().mean(dim=1), sample_weight)
    excessive_drop = F.relu((prediction[:, :-1] - prediction[:, 1:]) - float(adjacent_delta_upper_bound))
    drop = weighted_row_mean(excessive_drop.square().mean(dim=1), sample_weight)
    key = keyband_loss(
        prediction,
        target,
        native_mask,
        wavelengths,
        tuple(int(item) for item in keyband_wavelengths),
        sample_weight=sample_weight,
    )
    slope = observed_pair_slope_loss(
        prediction,
        target,
        native_mask,
        wavelengths,
        tuple((int(start), int(end)) for start, end in slope_windows),
        min_observed=int(slope_min_observed),
        min_span_fraction=slope_span_fraction,
        sample_weight=sample_weight,
    )
    loss = (
        float(masked_mse_weight) * mse
        + float(smoothness_weight) * smooth
        + float(monotonic_nonincreasing_weight) * mono
        + float(adjacent_delta_upper_weight) * drop
        + float(keyband_magnitude_weight) * key
        + float(slope_loss_weight) * slope
    )
    return loss, {
        "mse_loss": float(mse.detach().cpu()),
        "smooth_loss": float(smooth.detach().cpu()),
        "monotonic_loss": float(mono.detach().cpu()),
        "adjacent_delta_loss": float(drop.detach().cpu()),
        "keyband_loss": float(key.detach().cpu()),
        "slope_loss": float(slope.detach().cpu()),
    }


__all__: list[str] = [
    "observed_masked_mse",
    "observed_pair_slope_loss",
    "per_spectrum_masked_mse",
    "keyband_loss",
    "slope_for_window",
    "smoothness_second_difference_loss",
    "spectral_masked_loss_spva",
    "vertical_pair_delta_loss",
    "wavelength_weights",
    "weighted_row_mean",
]
