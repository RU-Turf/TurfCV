# Index Features

Index features transform RGB channels, color-space channels, or multispectral
bands into derived pixel-wise maps. Each map is then summarized across the plot.

Implementation: `src/turf_cv/features/indices.py`.

Preferred public APIs:

```python
compute_rgb_index_features(...)
compute_ms_index_features(...)
compute_dgci_map(...)
```

Import these APIs from `turf_cv.features`.

## Strategy

For every index map, TurfCV emits the shared scalar summaries defined in
[FEATURE_EXTRACTION.md](FEATURE_EXTRACTION.md#shared-scalar-summaries).

For nonlinear formulas, TurfCV also emits a value calculated from the mean
channels or mean bands.

```text
pixel-wise map mean:
  average of the index evaluated at every pixel

mean-channel or mean-band value:
  index evaluated once from the average plot color or spectrum
```

These values are generally not equal for nonlinear formulas. Linear formulas do
not need a separate mean-channel or mean-band value because linearity makes it a
duplicate of the map mean.

## Mask behavior

Invalid pixels are converted to `NaN` for map summaries. Mean-channel and
mean-band values are calculated from finite valid pixels only.

Division-based maps use safe division. Undefined pixels become `NaN` rather
than infinite values.

## Notation

```text
R, G, B       RGB channels
S, V          OpenCV HSV saturation and value channels
hue_sat_cos   saturation-weighted cosine of hue angle
hue_sat_sin   saturation-weighted sine of hue angle
L, A, B_lab   OpenCV encoded LAB channels
RE            red-edge band
NIR           near-infrared band
eps           small denominator stabilizer
```

## RGB indices

Names in the formula tables are local index identifiers. The exported CSV
schema adds the sensor and feature-family namespaces; public-name examples are
shown in the naming sections below.

### Classic RGB greenness and vegetation indices

| Name | Pixel-wise formula |
| --- | --- |
| `tgi` | `-0.5 * [0.75(G-R) - 0.47(R-B)]` |
| `exg` | `2G - R - B` |
| `exg_chromatic` | `2g - r - b`, where `r`, `g`, and `b` are chromatic coordinates |
| `exr` | `1.4r - g`, where `r=R/(R+G+B+eps)` and `g=G/(R+G+B+eps)` |
| `exb` | `1.4b - g`, where `b=B/(R+G+B+eps)` and `g=G/(R+G+B+eps)` |
| `exgr` | `exg - exr` |
| `exgr_chromatic` | `exg_chromatic - exr` |
| `exr_raw` | `1.4R - G` |
| `exb_raw` | `1.4B - G` |
| `exgr_raw` | `exg - exr_raw` |
| `gcc` | `G / (R + G + B + eps)` |
| `gli` | `(2G - R - B) / (2G + R + B + eps)` |
| `mg_rvi` | `(G^2 - R^2) / (G^2 + R^2 + eps)` |
| `rgbvi` | `(G^2 - B*R) / (G^2 + B*R + eps)` |

`exgr` is retained as a legacy mixed-scale feature. Prefer
`exgr_chromatic` when a scale-consistent chromatic-coordinate ExGR is needed,
or `exgr_raw` when a raw-channel contrast is intended.

### RGB ratios and differences

| Name | Formula |
| --- | --- |
| `ratio_g_r` | `G / R` |
| `ratio_g_b` | `G / B` |
| `ratio_r_g` | `R / G` |
| `ratio_b_r` | `B / R` |
| `diff_g_r` | `G - R` |
| `diff_g_b` | `G - B` |
| `diff_b_r` | `B - R` |
| `ngrd` | `(G - R) / (G + R + eps)` |
| `nbrd` | `(B - R) / (B + R + eps)` |
| `ngbd` | `(G - B) / (G + B + eps)` |

### HSV-derived descriptor maps

The current implementation avoids ratios, differences, and normalized
differences involving encoded hue. Hue-derived maps use saturation-weighted
circular components.

```text
hsv_s_over_v   S / V
hsv_v_over_s   V / S
hsv_sv_product S * V
hsv_vs_diff    V - S
hsv_nvsd       (V - S) / (V + S + eps)
hue_sat_cos    (S / 255) * cos(2*pi*H / 180)
hue_sat_sin    (S / 255) * sin(2*pi*H / 180)
```

Low-saturation pixels contribute values near zero to `hue_sat_cos` and
`hue_sat_sin`, reducing the influence of unstable hue estimates for nearly gray
pixels.

### LAB descriptor maps

The current implementation includes ratios, differences, normalized
differences, and products among encoded OpenCV LAB channels.

```text
lab_a_over_l    A / L
lab_b_over_l    B_lab / L
lab_a_over_b    A / B_lab
lab_b_over_a    B_lab / A
lab_l_over_a    L / A
lab_l_over_b    L / B_lab
lab_a_minus_l   A - L
lab_b_minus_l   B_lab - L
lab_b_minus_a   B_lab - A
lab_nald        (A - L) / (A + L + eps)
lab_nbld        (B_lab - L) / (B_lab + L + eps)
lab_nbad        (B_lab - A) / (B_lab + A + eps)
lab_a_times_l   A * L
lab_b_times_a   B_lab * A
```

These formulas use OpenCV's encoded LAB values. They should not be interpreted
as ratios of unscaled standard CIELAB coordinates.

### DGCI

Dark Green Color Index is calculated from HSV:

```text
hue_deg = 2 * H
sat      = S / 255
value    = V / 255

DGCI = [((hue_deg - 60) / 60) + (1 - sat) + (1 - value)] / 3
```

DGCI is calculated as a map and receives the same distribution and Otsu
summaries as other index maps.

### RGB naming examples

The following are public exported CSV names, not the shorter internal keys
used by the feature function:

```text
rgb_indices_excess_green_mean
rgb_indices_green_leaf_index_trimmed_mean
rgb_indices_mean_channel_green_leaf_index
rgb_indices_dgci_otsu_foreground_fraction
```

## Multispectral indices

Input band order is `G, R, RE, NIR`.

### Normalized and vegetation indices

| Name | Formula |
| --- | --- |
| `ndvi` | `(NIR - R) / (NIR + R)` |
| `ndre` | `(NIR - RE) / (NIR + RE)` |
| `gndvi` | `(NIR - G) / (NIR + G)` |
| `ndg_re` | `(G - RE) / (G + RE)` |
| `ndr_re` | `(R - RE) / (R + RE)` |
| `ci_red_edge` | `NIR / RE - 1` |
| `savi` | `1.5(NIR - R) / (NIR + R + 0.5)` |
| `osavi` | `(NIR - R) / (NIR + R + 0.16)` |
| `osavi_gain` | `1.16(NIR - R) / (NIR + R + 0.16)` |
| `mtci` | `(NIR - RE) / (RE - R)` |
| `evi2` | `2.5(NIR - R) / (NIR + 2.4R + 1)` |
| `ndwi` | `(G - NIR) / (G + NIR)` |

### Differences and ratios

| Name | Formula |
| --- | --- |
| `re_minus_g` | `RE - G` |
| `nir_minus_r` | `NIR - R` |
| `ratio_nir_r` | `NIR / R` |
| `ratio_nir_g` | `NIR / G` |
| `ratio_nir_re` | `NIR / RE` |
| `ratio_re_r` | `RE / R` |
| `ratio_re_g` | `RE / G` |
| `ratio_g_r` | `G / R` |

`osavi` is the no-gain convention. `osavi_gain` keeps the common 1.16 gain
variant as a separate feature so the choice is explicit.

Most nonlinear formulas also receive `mean_band_*` values. The two linear
multispectral difference indices do not because their map means already equal
the corresponding difference of mean bands. A few legacy RGB mean-channel
variants are retained for compatibility even when their formulas are linear.

### Multispectral naming examples

These are public exported CSV names:

```text
ms_indices_ndvi_mean
ms_indices_ndre_p75
ms_indices_mean_band_ndvi
ms_indices_ratio_nir_re_otsu_threshold
```

## Interpretation and limitations

- Index distributions describe within-plot heterogeneity as well as average
  condition.
- Mean-channel or mean-band values describe the index of the average spectrum,
  not the average of actual pixel-level index values.
- Ratio-based indices can become unstable when denominators approach zero.
- RGB indices operate on encoded image channels and are sensitive to illumination,
  camera processing, and radiometric inconsistency.
- Multispectral indices are only comparable when band definitions and
  reflectance scaling are compatible. Constant-based formulas such as SAVI,
  OSAVI, and EVI2 require reflectance-like `[0, 1]` inputs; configure
  `ms.radiometry.scale` for scaled-reflectance TIFFs.
- The current RGB HSV/LAB descriptor set is broad and should be treated as an
  empirical feature set rather than a collection of equally established
  vegetation indices.
