# Segmentation Features

Segmentation has two distinct roles in TurfCV:

1. The **runtime gate** decides whether a threshold-defined split warrants a
   segmentation keep-mask.
2. The **feature module** exports numerical measurements describing that split.

Gate status is metadata. Thresholds, fractions, side means, and separation
scores are feature columns.

Implementation: `src/turf_cv/features/segmentation.py`.

Preferred public APIs:

```python
compute_rgb_segmentation_features(...)
compute_ms_segmentation_features(...)
```

The runtime gate lives in `src/turf_cv/segmentation_gate.py`.
Import feature measurement APIs from `turf_cv.features`.

## Runtime Behavior

### Gate output

The gate can report statuses such as:

```text
RGB: allgrass, small_nonplant_pixels, needssegment
MS:  allplant, small_nonplant_pixels, needssegment
```

The exact status vocabulary is runtime metadata and may evolve independently
from the scientific segmentation measurements.

### Analysis mask

When masking is enabled, the gate's selected keep-mask is passed to mask-aware
feature families as a Boolean validity mask. Excluded pixels are not simply
painted black in the source image.

### Output modes

```text
whole      downstream features use the full valid preprocessed plot
segmented  downstream features use the segmentation keep-mask
both       separate whole and segmented rows/tables are produced
```

Segmentation-derived measurements may still be reported when downstream masking
is disabled.

## RGB segmentation

The names in the tables below are internal feature-function keys. In exported
CSV files, they are canonicalized to the corresponding
`rgb_segmentation_gate_*` names. The multispectral keys become
`ms_segmentation_gate_*`.

### Source representation

RGB segmentation uses a Dark Green Color Index (DGCI) map, normalized to an
8-bit range over valid pixels, followed by Otsu thresholding.

```text
BGR image
  -> HSV
  -> DGCI map
  -> valid-pixel normalization
  -> Otsu split
```

The low and high sides are then summarized using DGCI, grayscale brightness,
saturation, circular hue, and OpenCV LAB. These partition-contrast metrics
describe the candidate split whether or not the gate ultimately applies the
candidate mask downstream.

### RGB feature outputs

| Feature | Meaning |
| --- | --- |
| `seg_rgb_dgci_otsu_threshold` | Otsu threshold on the normalized DGCI representation |
| `seg_rgb_dgci_separability` | Between-class separability of the Otsu split |
| `seg_rgb_low_side_percent` | Percent of valid pixels on the low side |
| `seg_rgb_high_side_percent` | Percent of valid pixels on the high side |
| `seg_rgb_low_side_hue_mean` | Circular mean hue of the low side, in degrees |
| `seg_rgb_high_side_hue_mean` | Circular mean hue of the high side, in degrees |
| `seg_rgb_lab_delta_e` | CIE76-style Euclidean distance between CIELAB-scaled side means |
| `seg_rgb_lab_balance_score` | LAB distance multiplied by a smaller-side balance weight |
| `seg_rgb_dgci_difference` | High-minus-low DGCI mean difference on the ordinary DGCI scale |
| `seg_rgb_dgci_standardized_difference` | DGCI difference divided by pooled within-side population SD |
| `seg_rgb_grayscale_standardized_difference` | Grayscale brightness separation relative to within-side variability |
| `seg_rgb_saturation_standardized_difference` | HSV saturation separation relative to within-side variability |
| `seg_rgb_hue_circular_distance_deg` | Saturation-weighted circular hue separation, 0-180 degrees |

The `_percent` fields are percentages on a `0-100` scale. The balance score
uses `min(low_proportion, high_proportion) / 0.5`, so a perfectly balanced
50/50 split has weight `1.0` and a very small side has weight near `0.0`.

Extended schemas also include the corresponding low- and high-side means for
DGCI, grayscale, saturation, and circular hue. Signed differences are always
high side minus low side. Standardized differences use
`sqrt((sd_high^2 + sd_low^2) / 2)` with population standard deviations; if that
pooled denominator is zero or invalid, the standardized difference is `NaN`.

OpenCV's encoded LAB values are converted to conventional CIELAB scaling before
side means are compared: `L* = L * 100 / 255`, `a* = a - 128`, and
`b* = b - 128`. The resulting `lab_delta_e` is a CIE76-style Euclidean distance,
not a CIEDE2000 color-difference calculation.

### Candidate mask

The RGB feature function returns the high-DGCI Otsu side as its candidate mask.
The runtime gate may apply additional decision thresholds before using it as
the downstream keep-mask.

## Multispectral segmentation

### Source representation

Multispectral segmentation uses NDVI:

```text
NDVI = (NIR - R) / (NIR + R + eps)
```

The NDVI map is normalized over valid pixels and then thresholded with Otsu's
method.
Reported NDVI and NDRE partition means and differences use the original index
scales, not the temporary threshold-normalized representation.

### MS feature outputs

| Feature | Meaning |
| --- | --- |
| `seg_ms_ndvi_otsu_threshold` | Otsu threshold on normalized NDVI |
| `seg_ms_ndvi_separability` | Between-class separability of the split |
| `seg_ms_low_side_percent` | Percent of valid pixels on the low side |
| `seg_ms_high_side_percent` | Percent of valid pixels on the high side |
| `seg_ms_low_ndvi_mean` | Mean NDVI of the low side |
| `seg_ms_high_ndvi_mean` | Mean NDVI of the high side |
| `seg_ms_spectral_distance` | Standardized Euclidean distance between four-band side means |
| `seg_ms_spectral_balance_score` | Spectral distance multiplied by a smaller-side balance weight |
| `seg_ms_ndvi_difference` | High-minus-low NDVI mean difference |
| `seg_ms_ndvi_standardized_difference` | NDVI difference divided by pooled within-side population SD |
| `seg_ms_ndre_standardized_difference` | NDRE separation relative to within-side variability |
| `seg_ms_mean_intensity_standardized_difference` | Mean four-band intensity separation relative to within-side variability |
| `seg_ms_green_standardized_difference` | Signed green-band component of the four-band spectral distance |
| `seg_ms_red_standardized_difference` | Signed red-band component of the four-band spectral distance |
| `seg_ms_red_edge_standardized_difference` | Signed red-edge-band component of the four-band spectral distance |
| `seg_ms_nir_standardized_difference` | Signed NIR-band component of the four-band spectral distance |

The spectral distance standardizes the difference between side means by the
valid-pixel standard deviation of each band before calculating the four-band
Euclidean norm.

Extended schemas also include the low- and high-side means for NDVI, NDRE, and
mean spectral intensity. The four signed band components decompose
`seg_ms_spectral_distance`; squaring them, summing them, and taking the square
root reconstructs the existing distance.

The `_percent` fields are percentages on a `0-100` scale. The balance score
uses the same smaller-side balance weight as RGB segmentation.

### Candidate mask

The MS feature function returns the high-NDVI Otsu side as its candidate mask.
The runtime gate decides whether that mask should be used downstream.

## Mask and failure behavior

- All thresholding and side summaries operate over valid pixels.
- If one side has no valid pixels, side-specific means and separation metrics
  are `NaN`.
- If a segmentation feature category fails in non-strict processing, expected
  columns should remain present as `NaN` and diagnostics should record the
  failure.
- A segmentation decision and a segmentation measurement are different. A plot
  can have valid split measurements even when the gate decides not to apply a
  mask.

## Proof artifacts

Useful proof outputs include:

- source DGCI or NDVI maps
- normalized threshold input
- Otsu candidate mask
- final keep-mask after gate logic
- side-colored diagnostic composites

Proof artifacts are diagnostics and should not determine exported feature names
or profile membership.
