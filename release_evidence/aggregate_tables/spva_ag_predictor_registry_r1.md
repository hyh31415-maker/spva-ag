# Supplementary predictor registry

## Table S4a. Frozen ordered 56-predictor identity and provenance

The order below is the exact model input order: 48 dynamic or derived predictors followed by eight static predictors. “Provider-native” is used where the serving contract freezes routing and interpolation but does not declare one universal source resolution. Satellite variables are surface context at every modelled depth; they are not deep observations.

| # | Feature | Scientific meaning | Unit | Provider | Native resolution |
|---:|---|---|---|---|---|
| 1 | `season_sin` | Annual seasonal sine | 1 | Derived from datetime | Not applicable |
| 2 | `season_cos` | Annual seasonal cosine | 1 | Derived from datetime | Not applicable |
| 3 | `season2_sin` | Semi-annual seasonal sine | 1 | Derived from datetime | Not applicable |
| 4 | `season2_cos` | Semi-annual seasonal cosine | 1 | Derived from datetime | Not applicable |
| 5 | `season3_sin` | Third seasonal harmonic sine | 1 | Derived from datetime | Not applicable |
| 6 | `season3_cos` | Third seasonal harmonic cosine | 1 | Derived from datetime | Not applicable |
| 7 | `woa_temperature_gapfilled` | Potential temperature | °C | GLORYS; WOA23 fallback | Provider-native; routed |
| 8 | `woa_salinity_gapfilled` | Salinity | 10$^{-3}$ | GLORYS; WOA23 fallback | Provider-native; routed |
| 9 | `woa_oxygen_gapfilled` | Dissolved oxygen | µmol kg$^{-1}$ | Copernicus BGC; WOA23 fallback | Provider-native; routed |
| 10 | `woa_aou_gapfilled` | Apparent oxygen utilization | µmol kg$^{-1}$ | Derived from aligned T/S/O$_2$ | Provider-native inputs |
| 11 | `depth_m` | Sample or grid depth | m | Record/grid coordinate | Not applicable |
| 12 | `log1p_depth` | Log-transformed depth | ln(1+m) | Derived from depth | Not applicable |
| 13 | `woa_nitrate_gapfilled` | Nitrate | µmol kg$^{-1}$ | Copernicus BGC; WOA23 fallback | Provider-native; routed |
| 14 | `woa_phosphate_gapfilled` | Phosphate | µmol kg$^{-1}$ | Copernicus BGC; WOA23 fallback | Provider-native; routed |
| 15 | `woa_silicate_gapfilled` | Silicate | µmol kg$^{-1}$ | Copernicus BGC; WOA23 fallback | Provider-native; routed |
| 16 | `gated_log_chlorophyll_surface` | Log chlorophyll surface context | ln(mg m$^{-3}$) | Routed ocean-colour sensors | Provider-native monthly |
| 17 | `gated_log_rrs_412_surface` | Log remote-sensing reflectance at 412 nm | ln(sr$^{-1}$) | Routed ocean-colour sensors | Provider-native monthly |
| 18 | `gated_log_rrs_443_surface` | Log reflectance at 443 nm | ln(sr$^{-1}$) | Routed ocean-colour sensors | Provider-native monthly |
| 19 | `gated_log_rrs_488_surface` | Log reflectance at 488 nm | ln(sr$^{-1}$) | Routed ocean-colour sensors | Provider-native monthly |
| 20 | `gated_log_rrs_531_surface` | Log reflectance at 531 nm | ln(sr$^{-1}$) | Routed ocean-colour sensors | Provider-native monthly |
| 21 | `gated_log_rrs_547_surface` | Log reflectance at 547 nm | ln(sr$^{-1}$) | Routed ocean-colour sensors | Provider-native monthly |
| 22 | `gated_log_rrs_555_surface` | Log reflectance at 555 nm | ln(sr$^{-1}$) | Routed ocean-colour sensors | Provider-native monthly |
| 23 | `gated_log_rrs_667_surface` | Log reflectance at 667 nm | ln(sr$^{-1}$) | Routed ocean-colour sensors | Provider-native monthly |
| 24 | `gated_log_rrs_412_443` | Log reflectance ratio 412:443 | 1 | Derived from routed reflectances | As inputs |
| 25 | `gated_log_rrs_443_488` | Log reflectance ratio 443:488 | 1 | Derived from routed reflectances | As inputs |
| 26 | `gated_log_rrs_488_555` | Log reflectance ratio 488:555 | 1 | Derived from routed reflectances | As inputs |
| 27 | `gated_log_rrs_412_555` | Log reflectance ratio 412:555 | 1 | Derived from routed reflectances | As inputs |
| 28 | `gated_log_rrs_443_555` | Log reflectance ratio 443:555 | 1 | Derived from routed reflectances | As inputs |
| 29 | `gated_log_rrs_667_555` | Log reflectance ratio 667:555 | 1 | Derived from routed reflectances | As inputs |
| 30 | `gated_rrs_slope_412_488` | Reflectance slope, 412–488 nm | nm$^{-1}$ | Derived from routed reflectances | As inputs |
| 31 | `gated_rrs_slope_488_555` | Reflectance slope, 488–555 nm | nm$^{-1}$ | Derived from routed reflectances | As inputs |
| 32 | `gated_rrs_slope_555_667` | Reflectance slope, 555–667 nm | nm$^{-1}$ | Derived from routed reflectances | As inputs |
| 33 | `gated_blue_rrs_mean` | Mean blue reflectance | sr$^{-1}$ | Derived from routed reflectances | As inputs |
| 34 | `gated_green_rrs_mean` | Mean green reflectance | sr$^{-1}$ | Derived from routed reflectances | As inputs |
| 35 | `gated_red_rrs_667` | Red reflectance summary | sr$^{-1}$ | Routed ocean-colour sensors | Provider-native monthly |
| 36 | `gated_optical_blue_green_index` | Blue–green optical index | 1 | Derived from routed reflectances | As inputs |
| 37 | `gated_optical_red_green_index` | Red–green optical index | 1 | Derived from routed reflectances | As inputs |
| 38 | `gated_log_kd490_surface` | Log diffuse attenuation at 490 nm | ln(m$^{-1}$) | Routed ocean-colour sensors | Provider-native monthly |
| 39 | `gated_log1p_par_surface` | Log-transformed photosynthetically available radiation | ln(1+mol photons m$^{-2}$ d$^{-1}$) | MODIS/SeaWiFS radiation route | Provider-native monthly |
| 40 | `gated_kd490_surface` | Diffuse attenuation at 490 nm | m$^{-1}$ | Routed ocean-colour sensors | Provider-native monthly |
| 41 | `gated_par_surface` | Photosynthetically available radiation | mol photons m$^{-2}$ d$^{-1}$ | MODIS/SeaWiFS radiation route | Provider-native monthly |
| 42 | `derived_decimal_year_tanh20` | Bounded decimal-year coordinate | 1 | Derived from datetime | Not applicable |
| 43 | `derived_datetime_missing` | Missing datetime indicator | 1 | Derived | Not applicable |
| 44 | `derived_depth_missing` | Missing depth indicator | 1 | Derived | Not applicable |
| 45 | `derived_hydrography_missing` | Hydrography missing indicator | 1 | Derived from routed inputs | Not applicable |
| 46 | `derived_biogeochemistry_missing` | BGC missing indicator | 1 | Derived from routed inputs | Not applicable |
| 47 | `derived_satellite_missing` | Satellite context missing indicator | 1 | Derived from routed inputs | Not applicable |
| 48 | `derived_dynamic_missing_fraction` | Fraction of missing dynamic inputs | 1 | Derived | Not applicable |
| 49 | `log1p_bottom_depth` | Log-transformed bottom depth | ln(1+m) | Registered GEBCO/ETOPO context | Provider-native static grids |
| 50 | `bottom_depth_smooth_5deg` | Bottom depth smoothed at 5° scale | m | Derived from registered bathymetry | 5° smoothing kernel |
| 51 | `bottom_depth_smooth_10deg` | Bottom depth smoothed at 10° scale | m | Derived from registered bathymetry | 10° smoothing kernel |
| 52 | `log1p_distance_to_coast_clipped` | Clipped log distance to coast | ln(1+km) | Derived from registered land mask | Contract-level grid |
| 53 | `coastalness_25km` | Coastal proximity at 25 km | 1 | Derived from coast distance | 25-km scale |
| 54 | `coastalness_100km` | Coastal proximity at 100 km | 1 | Derived from coast distance | 100-km scale |
| 55 | `coastalness_300km` | Coastal proximity at 300 km | 1 | Derived from coast distance | 300-km scale |
| 56 | `shelfness_continuous` | Continuous shelf-context index | 1 | Derived from bathymetry | Contract-level grid |

## Table S4b. Frozen ordered 56-predictor support and serving semantics

Feature numbers and names are identical to Table S4a. This continuation separates time and depth support, routing, fallback, and missingness semantics from identity and provenance so that both tables remain readable at publication size.

| # | Feature | Time range | Depth support | Interpolation or fallback | Missingness flag / serving role |
|---:|---|---|---|---|---|
| 1 | `season_sin` | Record/grid time | All rows | Deterministic harmonic | `derived_datetime_missing`; temporal context |
| 2 | `season_cos` | Record/grid time | All rows | Deterministic harmonic | `derived_datetime_missing`; temporal context |
| 3 | `season2_sin` | Record/grid time | All rows | Deterministic harmonic | `derived_datetime_missing`; temporal context |
| 4 | `season2_cos` | Record/grid time | All rows | Deterministic harmonic | `derived_datetime_missing`; temporal context |
| 5 | `season3_sin` | Record/grid time | All rows | Deterministic harmonic | `derived_datetime_missing`; temporal context |
| 6 | `season3_cos` | Record/grid time | All rows | Deterministic harmonic | `derived_datetime_missing`; temporal context |
| 7 | `woa_temperature_gapfilled` | GLORYS era; WOA fallback | Provider native; WOA to ~5,500 m | Horizontal nearest, vertical linear; shallow clamp; WOA fallback | `derived_hydrography_missing`; science-primary hydrography |
| 8 | `woa_salinity_gapfilled` | GLORYS era; WOA fallback | Provider native; WOA to ~5,500 m | As temperature | `derived_hydrography_missing`; science-primary hydrography |
| 9 | `woa_oxygen_gapfilled` | Copernicus era; WOA fallback | Provider native; WOA to ~5,500 m | Horizontal nearest, vertical linear; WOA fallback | `derived_biogeochemistry_missing`; science-primary BGC |
| 10 | `woa_aou_gapfilled` | As aligned inputs | Common aligned support | TEOS-10 density/solubility; never mixes incompatible routes | Hydrography and BGC flags; science-primary derived state |
| 11 | `depth_m` | All records/months | 0–5,727.917 m grid | No interpolation in feature definition | `derived_depth_missing`; geometry |
| 12 | `log1p_depth` | All records/months | As `depth_m` | Deterministic transform | `derived_depth_missing`; geometry |
| 13 | `woa_nitrate_gapfilled` | Copernicus era; WOA fallback | Provider native; WOA to ~5,500 m | As oxygen | `derived_biogeochemistry_missing`; science-primary BGC |
| 14 | `woa_phosphate_gapfilled` | Copernicus era; WOA fallback | Provider native; WOA to ~5,500 m | As oxygen | `derived_biogeochemistry_missing`; science-primary BGC |
| 15 | `woa_silicate_gapfilled` | Copernicus era; WOA fallback | Provider native; WOA to ~5,500 m | As oxygen | `derived_biogeochemistry_missing`; science-primary BGC |
| 16 | `gated_log_chlorophyll_surface` | Sensor-specific; contract 1993–2025 | Surface context, gated by depth reliability | Exact month first; MODIS-Aqua monthly climatology last | `derived_satellite_missing`; optical context |
| 17 | `gated_log_rrs_412_surface` | Sensor-specific; contract 1993–2025 | Surface context, gated | Within-sensor spectral hull; registered fallback | `derived_satellite_missing`; optical context |
| 18 | `gated_log_rrs_443_surface` | As above | Surface context, gated | As 412 nm | `derived_satellite_missing`; optical context |
| 19 | `gated_log_rrs_488_surface` | As above | Surface context, gated | As 412 nm | `derived_satellite_missing`; optical context |
| 20 | `gated_log_rrs_531_surface` | As above | Surface context, gated | As 412 nm | `derived_satellite_missing`; optical context |
| 21 | `gated_log_rrs_547_surface` | As above | Surface context, gated | As 412 nm | `derived_satellite_missing`; optical context |
| 22 | `gated_log_rrs_555_surface` | As above | Surface context, gated | As 412 nm | `derived_satellite_missing`; optical context |
| 23 | `gated_log_rrs_667_surface` | As above | Surface context, gated | As 412 nm | `derived_satellite_missing`; optical context |
| 24 | `gated_log_rrs_412_443` | As inputs | Surface context, gated | Deterministic ratio after routing | `derived_satellite_missing`; optical shape |
| 25 | `gated_log_rrs_443_488` | As inputs | Surface context, gated | As above | `derived_satellite_missing`; optical shape |
| 26 | `gated_log_rrs_488_555` | As inputs | Surface context, gated | As above | `derived_satellite_missing`; optical shape |
| 27 | `gated_log_rrs_412_555` | As inputs | Surface context, gated | As above | `derived_satellite_missing`; optical shape |
| 28 | `gated_log_rrs_443_555` | As inputs | Surface context, gated | As above | `derived_satellite_missing`; optical shape |
| 29 | `gated_log_rrs_667_555` | As inputs | Surface context, gated | As above | `derived_satellite_missing`; optical shape |
| 30 | `gated_rrs_slope_412_488` | As inputs | Surface context, gated | Deterministic after routing | `derived_satellite_missing`; optical shape |
| 31 | `gated_rrs_slope_488_555` | As inputs | Surface context, gated | As above | `derived_satellite_missing`; optical shape |
| 32 | `gated_rrs_slope_555_667` | As inputs | Surface context, gated | As above | `derived_satellite_missing`; optical shape |
| 33 | `gated_blue_rrs_mean` | As inputs | Surface context, gated | Deterministic after routing | `derived_satellite_missing`; optical level |
| 34 | `gated_green_rrs_mean` | As inputs | Surface context, gated | As above | `derived_satellite_missing`; optical level |
| 35 | `gated_red_rrs_667` | Sensor-specific | Surface context, gated | Exact month then registered fallback | `derived_satellite_missing`; optical level |
| 36 | `gated_optical_blue_green_index` | As inputs | Surface context, gated | Deterministic after routing | `derived_satellite_missing`; optical shape |
| 37 | `gated_optical_red_green_index` | As inputs | Surface context, gated | As above | `derived_satellite_missing`; optical shape |
| 38 | `gated_log_kd490_surface` | Sensor-specific | Surface context, gated | Exact month then registered fallback | `derived_satellite_missing`; attenuation context |
| 39 | `gated_log1p_par_surface` | Sensor-specific | Surface context; independent gate | Independent exact-month and fallback route | `derived_satellite_missing`; radiation context |
| 40 | `gated_kd490_surface` | Sensor-specific | Surface context, gated | As log Kd490 | `derived_satellite_missing`; attenuation context |
| 41 | `gated_par_surface` | Sensor-specific | Surface context; independent gate | As log PAR | `derived_satellite_missing`; radiation context |
| 42 | `derived_decimal_year_tanh20` | Record/grid time | All rows | Deterministic transform | `derived_datetime_missing`; temporal context |
| 43 | `derived_datetime_missing` | All records | All rows | No fallback; explicit missingness | Missingness predictor |
| 44 | `derived_depth_missing` | All records | All rows | No fallback; explicit missingness | Missingness predictor |
| 45 | `derived_hydrography_missing` | All records/months | All rows | Preserves route failure | Missingness predictor |
| 46 | `derived_biogeochemistry_missing` | All records/months | All rows | Preserves route failure | Missingness predictor |
| 47 | `derived_satellite_missing` | All records/months | All rows | Preserves optical/radiation route failure | Missingness predictor |
| 48 | `derived_dynamic_missing_fraction` | All records/months | All rows | Deterministic summary before median fill | Missingness predictor |
| 49 | `log1p_bottom_depth` | Time invariant | Ocean geometry | Registered static alignment | Static availability required for serving |
| 50 | `bottom_depth_smooth_5deg` | Time invariant | Ocean geometry | Deterministic spatial smoothing | Static terrain |
| 51 | `bottom_depth_smooth_10deg` | Time invariant | Ocean geometry | Deterministic spatial smoothing | Static terrain |
| 52 | `log1p_distance_to_coast_clipped` | Time invariant | Surface geometry applied to all depths | Deterministic geospatial transform | Static coastal context |
| 53 | `coastalness_25km` | Time invariant | Applied to all depths | Deterministic transform | Static coastal context |
| 54 | `coastalness_100km` | Time invariant | Applied to all depths | Deterministic transform | Static coastal context |
| 55 | `coastalness_300km` | Time invariant | Applied to all depths | Deterministic transform | Static coastal context |
| 56 | `shelfness_continuous` | Time invariant | Applied to all depths | Deterministic terrain transform | Static terrain |

The authoritative registry is
`model_registry/spva_ag_v2_architecture_formal_candidate_r1.yaml`
(SHA-256
`81f5db3b6847dc560d162987fd3caa04e7276894239efa932a3c7b07b215cfd8`);
the serving semantics are frozen in
`configs/v2_global_serving_tile_contract_r1.yaml`.
