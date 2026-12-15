# First-Order Features

First-order features summarize the distribution of pixel or band values without
intentionally describing their spatial arrangement.

They answer questions such as:

```text
How bright is the plot?
How green, red, blue, or spectrally reflective is it?
How variable are the values?
How concentrated or heavy-tailed is the distribution?
Can the values be divided into two Otsu-defined groups?
```

The shared scalar summary metrics are defined in
[FEATURE_EXTRACTION.md](FEATURE_EXTRACTION.md#shared-scalar-summaries).

Implementation: `src/turf_cv/features/first_order.py`.

Preferred public APIs:

```python
compute_rgb_first_order_features(...)
compute_ms_first_order_features(...)
```

Import these APIs from `turf_cv.features`.

## Mask behavior

When a validity or segmentation mask is supplied, per-channel and multivariate
statistics use only valid pixels. Invalid values are excluded rather than
assigned a background value.

Image dimensions are metadata, not scientific first-order measurements.

## RGB first-order features

### Input

```text
OpenCV BGR image, H x W x 3
```

The image is converted internally into four representation groups.

### RGB channels

```text
red
green
blue
```

Local feature-function prefix examples:

```text
rgb_r_*
rgb_g_*
rgb_b_*
```

Exported CSV names are canonicalized to forms such as
`rgb_first_order_red_mean`, `rgb_first_order_green_mean`, and
`rgb_first_order_blue_mean`.

These retain the original encoded channel scale, normally `0-255`.

### HSV-derived channels

```text
saturation
value
```

Local feature-function prefix examples:

```text
hsv_s_*
hsv_v_*
```

OpenCV saturation/value channels remain encoded from `0-255` for first-order
channel summaries. Raw encoded hue is not summarized with ordinary linear
statistics.

For HSV hue, TurfCV emits saturation-weighted circular summaries in degrees:

```text
hsv_h_circular_mean_deg
hsv_h_circular_resultant_length
hsv_h_circular_variance
hsv_h_circular_std_deg
hsv_h_circular_entropy
```

### LAB channels

```text
lightness
a
b
```

Local feature-function prefix examples:

```text
lab_l_*
lab_a_*
lab_b_*
```

These are OpenCV's encoded `0-255` LAB channels, not unscaled standard CIELAB
coordinates.

### Grayscale

```text
gray_*
```

Grayscale is calculated with OpenCV's BGR-to-grayscale conversion. It is a
luminance-style weighted combination and is not identical to HSV value or LAB
lightness.

## RGB per-channel metrics

Each RGB, HSV saturation/value, LAB, and grayscale channel emits the shared
scalar summaries, including Otsu threshold and foreground fraction.

Histogram entropy uses the encoded channel range:

```text
RGB, saturation, value, LAB, grayscale: 0-255
```

For an effectively constant channel:

- `skew` and `kurtosis` are returned as `0.0` by the current implementation.
- higher standardized moments are undefined and return `NaN`.
- Otsu threshold and foreground fraction are undefined and return `NaN`.

## RGB multivariate summaries

RGB, HSV-derived, and LAB pixel vectors are summarized jointly.

| Metric | Meaning |
| --- | --- |
| `cov_trace` | Total variance across the three channels |
| `cov_det` | Generalized covariance volume |
| `eigval_1..3` | Ordered covariance eigenvalues |
| `mahalanobis_mean` | Mean Mahalanobis distance from the multivariate center |
| `colorfulness` | Current three-channel colorfulness-style summary |
| `entropy_3d` | Entropy of a 16 x 16 x 16 joint histogram |
| `variance_sum` | Sum of per-channel variances |

HSV multivariate summaries use `[hue_sat_cos, hue_sat_sin, value_normalized]`,
not encoded `(H,S,V)`. The `colorfulness` label is most directly interpretable
in RGB space; its HSV/LAB variants should be treated as generic three-channel
dispersion summaries unless the scientific definition is revised.

## Multispectral first-order features

### Input

```text
Float multispectral cube, H x W x 4
Band order: G, R, RE, NIR
```

### Per-band summaries

Each band emits the shared scalar summaries:

```text
G_*
R_*
RE_*
NIR_*
```

The numeric scale follows the loaded multispectral representation. TurfCV does
not perform per-image normalization for comparability. If a multispectral scale
factor is configured, the loader divides by it and first-order summaries operate
on canonical reflectance. If no scale is configured and values are not already
confined to `[0, 1]`, summaries retain the supplied raw DN, radiance, or other
user-provided scale and the output radiometry metadata marks the scale as
unknown.

For entropy, TurfCV uses fixed `[0, 1]` histogram bounds when all finite values
in the summarized band or multiband vector are on the expected reflectance
scale. If values fall outside `[0, 1]`, entropy falls back to finite observed
ranges because the input is no longer on the standard reflectance scale.

### Multispectral grayscale

A generic intensity layer is calculated as the finite per-pixel mean across the
four bands:

```text
ms_gray = mean(G, R, RE, NIR)
```

It is summarized with the same scalar metrics.

```text
gray_*
```

This is not a vegetation index. It is a generic average spectral intensity.

### Multiband summaries

The complete `G, R, RE, NIR` vectors are summarized jointly.

| Metric | Meaning |
| --- | --- |
| `cov_trace` | Total four-band variance |
| `cov_det` | Generalized covariance volume |
| `eigval_1..4` | Ordered covariance eigenvalues |
| `mahalanobis_mean` | Mean multivariate distance from the band-space center |
| `colorfulness` | Contrast summary based on red-green and NIR-red-edge differences |
| `entropy_4d` | Entropy of a 16-bin-per-band joint histogram |
| `variance_sum` | Sum of per-band variances |

Local feature-function prefix:

```text
multi_*
```

## Interpretation

First-order features are intentionally insensitive to location. Two images with
identical value distributions but different spatial arrangements can have the
same first-order features.

Use structural features when the scientific question concerns patchiness,
texture, edges, wavelength, clustering, or spatial autocorrelation.

## Naming examples

```text
rgb_first_order_green_trimmed_mean
rgb_first_order_gray_entropy
ms_first_order_nir_mean
ms_first_order_gray_otsu_foreground_fraction
ms_first_order_multiband_cov_trace
```
