# Preprocessing Rules

## Target Definition

Targets are measured CDOM/Gelbstoff absorption spectra only.

The formal SPVA-Ag v1.0 target window is:

```text
log ag(lambda), lambda = 275-500 nm, 226 wavelengths
```

The target wavelength registry is:

```text
data_registry/target_wavelengths_275_500.csv
```

## Observed-Mask Training

Target training and evaluation use observed mask cells only.

Missing wavelength cells are not zeros. A missing target cell means the
sample-wavelength pair is unavailable, outside the reliable interpolation
envelope, or otherwise not usable for target loss or metric computation.

Every values matrix used for modeling must have a matching mask matrix. A mask
value of `1` means the wavelength is usable as a target. A mask value of `0`
means the wavelength is missing or excluded from target use.

## Interpolation And Extrapolation

Measured spectra may be interpolated inside reliable observed wavelength
coverage when the preprocessing configuration allows it.

Extrapolated wavelength cells are not primary training targets.

Partial spectra must not be dropped solely because they do not cover the full
275-500 nm target window. Complete-window subsets may be generated for
diagnostics, but they are not the primary inventory rule.

## Predictor-Target Boundaries

No target-derived slope, band, residual, inverse-law value, or model-filled
target value may become a primary predictor.

Forbidden primary predictors include:

```text
DOC, POC, TOC, DON, DOP, DIC, TIC, alkalinity, pCO2, fCO2,
measured CDOM/Gelbstoff absorption, single-wavelength ag products,
measured CDOM spectral slopes, spectral indices derived from measured CDOM,
target windows, target-derived summaries, and model-filled target wavelengths.
```

Measured CDOM/Gelbstoff spectra are target data only.

Source IDs, cruises, files, experiments, and DOIs may be used for grouping,
provenance, diagnostics, and holdouts, but not as primary predictors.

## Feature Missingness

Predictor missingness must be handled with training-fold statistics or documented
serving-safe defaults. Missingness indicators used during training must be
regenerated during product serving before applying the saved transformer.

Do not rely on transformer medians for missingness indicators, because that
creates training-serving skew.

## Registry Rule

Tracked registry files document aggregate definitions and schemas. Real source
inventories, sample-level split assignments, processed feature matrices,
predictions, residuals, and local reports remain under ignored local storage.
