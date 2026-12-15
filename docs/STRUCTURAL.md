# Structural Features

Structural features describe how image values are arranged spatially across a
plot. They complement first-order and index features, which primarily summarize
value distributions.

Structural families address questions such as:

```text
How heterogeneous is the local texture?
At what physical scale is variation strongest?
How fragmented are high- or low-response regions?
How uniform are local cells or spectral clusters?
Are neighboring values spatially autocorrelated?
```

## Source of truth

This document explains scientific meaning, representations, scale behavior,
and interpretation.

The exact selected structural features, sensors, profile membership, requested
scales, dependencies, and schema cardinality belong to:

```text
src/turf_cv/features/structural/manifest.py
```

Do not maintain a second exact feature list or profile count in this document.

## Representations

### RGB scalar representations

```text
hue_cos
  8-bit representation of (S / 255) * cos(2*pi*H / 180), mapped from [-1, 1].

hue_sin
  8-bit representation of (S / 255) * sin(2*pi*H / 180), mapped from [-1, 1].

grayscale
  OpenCV BGR-to-grayscale representation.

dgci
  Dark Green Color Index mapped to a fixed 8-bit range for RGB ordered
  threshold families.
```

Raw encoded OpenCV hue is not used as a structural scalar. Representation
membership is family-specific: most RGB texture families use DGCI, grayscale,
and the circular hue components; density, quantile-patch density, and grid
uniformity use selected ordered representations; Gabor and Tamura use DGCI,
`hue_cos`, and grayscale; wavelet and frequency use DGCI and grayscale; and
cluster uniformity uses RGB LAB or multispectral bands. RGB Otsu-oriented
families use DGCI and grayscale rather than ordered thresholding of hue
components. The manifest is authoritative for the exact matrix.

### Multispectral scalar representations

```text
ndvi
  (NIR - R) / (NIR + R), mapped to an 8-bit representation when required.

ms_grayscale
  Per-pixel mean of G, R, RE, and NIR, mapped to an 8-bit representation when
  required.
```

`ms_grayscale` is a generic spectral-intensity layer, not a vegetation index.

### Multichannel cluster representations

```text
rgb_lab
  OpenCV LAB vectors.

ms_bands
  G, R, RE, NIR vectors.
```

These multichannel representations are used by cluster uniformity rather than
scalar texture kernels.

## Scaling and normalization

Structural scalar families operate on fixed sensor-specific representations,
not image-specific percentile-normalized layers. RGB grayscale is encoded on
the OpenCV 0-255 scale; circular hue cosine/sine, NDVI, DGCI, and multispectral
mean intensity use fixed mappings to 8-bit. Gabor, wavelet, frequency, Tamura,
and edge descriptors do not stretch, standardize, or rescale individual images
before analysis.

Response magnitudes therefore retain differences in texture strength among
images. Relative summaries such as energy fractions, entropy, and dominant- or
weighted-scale outputs describe how spatial variation is distributed across
scales. The boundary policy of each family must be explicit in the
implementation and tests.

## Scale Model

Every structural feature belongs to exactly one scale class.

| Scale class | Definition |
| --- | --- |
| Global | The entire valid image or segmented region is summarized without an explicit local scale. |
| Adaptive | The method evaluates candidate scales and reports a selected scale, dominant response, or scale-dependent summary. |
| Fixed pixel | Neighborhoods, radii, lags, windows, or wavelengths are defined directly in pixels. |
| Physical fixed | Real-world distances are converted from centimeters to pixels using the image-specific GSD. |

Each exported structural measurement is one scalar per image. GSD can be used
inside a global or adaptive calculation for unit conversion; that does not make
the feature physical fixed. The scale class describes how spatial structure is
evaluated.

The command-line option `--structural-scale-basis {physical,pixel,both}`
selects fixed-scale classes:

| Mode | Included structural scale classes |
| --- | --- |
| `physical` | Physical fixed, adaptive, and global |
| `pixel` | Fixed pixel, adaptive, and global |
| `both` | Global, adaptive, fixed pixel, and physical fixed |

Feature names do not include image-specific GSD values. Source GSD is recorded
in metadata, and diagnostics report resolved pixel parameters when diagnostics
are enabled. For example, a requested 5 cm edge feature remains `smooth5cm` for
every image; the image-specific GSD controls the pixel smoothing support and
whether the requested physical scale is supported.

## Family Scale Classes

| Structural family | Global | Adaptive | Fixed pixel | Physical fixed |
| --- | :---: | :---: | :---: | :---: |
| GLCM | yes | no | yes | yes |
| LBP | no | no | yes | yes |
| Edge / Sobel / Canny | no | no | yes | yes |
| Gabor | no | no | yes | no |
| Wavelet | no | yes | no | yes |
| Fourier frequency | no | yes | no | yes |
| Tamura | no | yes | no | no |
| Moran / Geary spatial lag | no | no | yes | yes |
| Regional fragmentation | yes | no | no | no |
| Grid heterogeneity | no | no | no | yes |
| Cluster organization | yes | no | no | no |

Canny-derived measurements remain in the edge family. Regional fragmentation
contains density and quantile patch density. Cluster organization contains
cluster uniformity.

## Implemented Scales

| Family | Fixed-pixel specification | Physical-scale specification |
| --- | --- | --- |
| GLCM | 1-pixel neighbor distance; 3-pixel local window | 2.5, 5, 15, and 40 cm windows |
| LBP | 1-pixel radius | 2.5, 5, 15, and 40 cm radii |
| Edge | 1-pixel smoothing response | 2.5, 5, and 15 cm smoothing |
| Gabor | 8-pixel wavelength | not implemented |
| Wavelet | not implemented | 2.5, 5, and 15 cm scales |
| Fourier frequency | not implemented | 2.5, 5, 15, and 75 cm wavelengths |
| Tamura | candidate pixel scales evaluated adaptively | not implemented |
| Moran / Geary spatial lag | 1-pixel spatial lag | 2.5, 5, and 15 cm lags |
| Grid heterogeneity | not implemented | 2.5, 15, and 40 cm grid cells |

## Profiles

Structural profile membership is cumulative:

```text
minimal subset core subset extended
```

The selected profile determines which structural specifications are resolved
and computed. A family skip list may subtract from that plan but cannot add
features outside the profile.

The minimal structural profile is a focused screening set across four scale
classes:

| Scale class | Minimal structural coverage |
| --- | --- |
| Global | RGB LAB and MS-band cluster centroid effective rank; DGCI and NDVI GLCM entropy |
| Adaptive | DGCI and NDVI Tamura response mean |
| Fixed pixel | DGCI and NDVI 1 px smoothed Sobel mean |
| Physical fixed | DGCI and NDVI 2.5 cm smoothed Sobel mean, 40 cm GLCM entropy, and 2.5 cm grid cell mean standard deviation |

Use `turfcv schema --profile minimal --sensor both` for the exact exported
column names in the active manifest.

## Schema behavior

Structural output columns are fixed for a supplied sensor, profile, selected
structural scale basis, and family skip configuration. Names do not depend on
image GSD, image contrast, successful calculation, or input order. Unsupported
physical scales remain in the schema and are returned as `NaN`.

## Family reference

### GLCM

Gray-level co-occurrence matrix features summarize how often quantized value
pairs occur at selected offsets.

Current production concepts include:

```text
quantization levels: 32
directions:           0, 45, 90, 135 degrees
base metrics:         contrast, homogeneity, energy, entropy, correlation
```

GLCM includes a pixel-fixed `d1px_w3px` local window, physical fixed windows
`w2p5cm`, `w5cm`, `w15cm`, and `w40cm`, and global summaries.

Mask-aware GLCM counts only pairs for which both pixels are valid. Empty
directions are skipped; if no valid pair exists, the result is `NaN`.

Interpretation:

- Higher contrast indicates stronger neighboring differences.
- Higher homogeneity indicates concentration near equal-value pairs.
- Higher energy indicates a more concentrated/repetitive co-occurrence pattern.
- Higher entropy indicates more diverse, less predictable co-occurrence.
- Correlation describes linear dependence between paired levels.

### LBP

Local binary pattern features encode the sign pattern of a center pixel relative
to its neighbors.

Current production includes a pixel-fixed uniform radius-1, eight-neighbor
pattern (`r1px`) and physical fixed radii `r2p5cm`, `r5cm`, `r15cm`, and
`r40cm`. The histogram entropy is the principal compact summary.

For masked analysis, the center and required neighbors must all be valid. Invalid
neighborhoods are excluded rather than treated as a background LBP class.

Pixel-fixed LBP captures native image texture. Physical fixed LBP columns
preserve the requested ground-scale phenotype across images.

### Edge

Edge features summarize first-order image derivatives and thresholded boundaries.

Method components can include:

```text
Sobel gradient magnitude
Canny edge density
gradient orientation histograms
pixel-fixed and physically smoothed supports
```

Edge descriptors are calculated directly from fixed sensor-specific
representations: RGB DGCI, grayscale, circular hue cosine/sine, MS NDVI, and
fixed multispectral mean intensity. No per-image percentile stretching is
applied before or after smoothing.

Sobel magnitude measures local transition strength on the common representation
scale. Canny thresholds remain adaptive and are derived from the median of valid
summary pixels. Canny edge density measures the prevalence of detectable
within-image boundaries, not an absolute contrast magnitude. Orientation
summaries describe whether edge energy is directionally concentrated.

When smoothing is requested in centimeters, the kernel is resolved from GSD.
Unsupported physical smoothing scales remain in the output schema as `NaN`.
Summary masks are eroded by the smoothing plus derivative support so invalid
boundaries do not contaminate valid summaries.

### Gabor

Gabor filters measure oriented pixel-fixed texture energy.

Current production uses a single pixel-fixed wavelength:

```text
8 px
```

When GSD is available, this pixel support can be interpreted physically as:

```text
8 * GSD cm
```

For example, an image with 0.33472 cm/px GSD has an 8 px Gabor wavelength of
2.67776 cm. The public feature name remains `wl8px`; GSD metadata carries the
physical interpretation.

Current production uses four orientations:

```text
0, 45, 90, 135 degrees
```

Outputs include direction-averaged quadrature energy summaries:

```text
mean
median
standard deviation
75th percentile
95th percentile
```

RGB Gabor is computed on DGCI, `hue_cos`, and grayscale. Multispectral Gabor
is computed on NDVI and `ms_grayscale`, the fixed 8-bit representation of mean
multispectral intensity. The filter combines real and imaginary responses
as `real^2 + imag^2` and averages energy across orientations. Masked summaries
erode the valid support by the 8 px wavelength support before averaging
response energy. Gabor filters are applied directly to the fixed 8-bit
representation converted to `float32`; response magnitudes are not
contrast-normalized per image. Wavelength dominance metrics are not exported.

### Wavelet

Wavelet features use a multilevel discrete wavelet decomposition to separate
image variation into approximation and directional detail components.

Current production uses a `db2` wavelet with up to three supported levels.
Outputs can include:

```text
approximation energy
detail energy by level and direction
directional energy fractions
effective texture scale
```

A representative method summary is:

```text
effective_texture_scale_cm
  = sum(detail_energy_i * scale_cm_i) / sum(detail_energy_i)
```

The number of usable levels depends on image dimensions and wavelet support.
Expected physical-scale and adaptive columns remain stable; unsupported levels
are returned as `NaN`. Wavelet decomposition is applied directly to the fixed
representation converted to `float32`; detail energies retain contrast-strength
differences among images.

### Frequency

Frequency features use the non-DC Fourier power spectrum to summarize spatial
wavelength content.

Outputs can include:

```text
energy in physical wavelength bands
peak wavelength
energy-weighted mean wavelength
spectral entropy
```

FFT features are sensitive to image boundaries, crop extent, padding, and
windowing. Their mask and boundary policy must be documented explicitly because
a hard plot boundary can contribute substantial spectral energy. TurfCV crops
to valid support, fills invalid internal pixels with the valid-pixel mean, and
subtracts the valid-pixel mean before the Fourier transform. This removes the
zero-frequency brightness component without contrast rescaling.

### Tamura-style scale selection

Tamura-style coarseness evaluates candidate scales and selects the scale with
the strongest local response.

Outputs can summarize:

```text
selected scale mean and variability
dominant selected-scale fraction
response strength
```

These are method summaries rather than ordinary fixed-scale outputs. Candidate
scales are pixel candidates, and exported selected-scale summaries are reported
in pixels. Masked summaries erode the valid support by the largest supported
candidate scale before summarizing selected-scale and response maps.
Candidate comparisons are bounded; opposite sides of the image are not compared
through circular wraparound. Response strength is calculated on the fixed
representation and is not normalized by each image's contrast range.

### Spatial lag autocorrelation

Spatial-lag features summarize similarity between values separated by selected
lags and directions.

Principal metric analogs:

```text
lag_moran_i
lag_geary_c
```

These are directional fixed-lag analogs, averaged across selected lag
directions. `lag_moran_i` emphasizes covariance-like neighbor similarity at the
requested lag. `lag_geary_c` emphasizes squared local differences at the
requested lag. They are not full spatial-weights Moran's I or Geary's C over a
complete adjacency graph.

Mask-aware computation includes only valid-valid lag pairs. If no valid pair
exists at a requested lag, the result is `NaN`.

Spatial dependencies should be imported locally or declared explicitly so their
absence does not prevent unrelated structural families from running.

### Density

Density features apply an Otsu split to a scalar representation and summarize
the high-value connected components.

Typical measurements include:

```text
high_fraction
blob_count
blob_density_per_m2
effective_blob_density_per_m2
blob_area_mean_cm2
blob_area_std_cm2
largest_blob_fraction
```

Physical areas and densities require a valid `pixel_size_cm`.

A representative effective-density definition is:

```text
(total_high_area_cm2 / median_blob_area_cm2) / valid_area_m2
```

This estimates how many median-sized high-response blobs are represented by the
total high-response area, normalized by plot area.

### Quantile patch density

Quantile patch density thresholds the low tail of a representation, currently
using a lower quantile such as the 15th percentile, and summarizes connected
low-value patches.

Typical measurements include:

```text
low_fraction
component count
component area summaries
small-component fraction
fragmentation or density indices
```

Morphological cleanup and minimum-component definitions must be interpreted in
physical units when cross-GSD comparability is required.

### Grid uniformity

Grid uniformity divides the plot into cells and summarizes cell-to-cell
variation.

Typical summaries include:

```text
cell_mean_std
cell_mean_range
cell_coverage_std
```

For masked analysis, cells use only valid pixels and empty cells are skipped.
If a requested physical grid cannot produce enough valid cells, the expected
columns remain present and receive `NaN`.

### Cluster uniformity

Cluster uniformity applies K-means to multichannel vectors:

```text
RGB: OpenCV LAB vectors
MS:  G, R, RE, NIR vectors
```

Metrics can describe:

```text
cluster fractions and entropy
effective number of clusters
within-cluster variance
cluster-center separation
silhouette
cluster-size inequality
centroid geometry and stability
```

The effective number of clusters is commonly defined as:

```text
1 / sum(p_i^2)
```

where `p_i` is the fraction assigned to cluster `i`.

Sampling, channel standardization, requested cluster count, and random seed must
be explicit for reproducibility.

## Mask and boundary behavior

Structural mask handling is family-specific because local, convolutional,
transform, and connected-component methods interact differently with invalid
regions.

The implementation must document whether each family:

- uses only valid scalar values,
- requires valid-valid pixel pairs,
- erodes the mask according to filter support,
- uses mask-aware convolution,
- operates on a cropped rectangular region, or
- necessarily uses full-image transform mathematics.

One generic three-by-three erosion is not sufficient for every requested scale;
scale-aware erosion is required where the kernel or response support is larger
than a native 3 by 3 neighborhood.

## Missing values and failures

A requested structural feature can be `NaN` because:

- GSD is unavailable for a physical fixed-scale calculation or physical-unit
  conversion,
- the mask is empty,
- the image is too small for the requested support,
- a distribution is constant,
- no connected component exists,
- no valid lag pair exists,
- no Fourier bins represent the requested wavelength,
- the method does not support a requested level, or
- a non-strict algorithm failure occurred.

Expected columns remain present. Unexpected failures are diagnostics, not a
reason to silently change row schema.

When `--diagnostic` is enabled, diagnostic CSVs include structural status
fields such as `computed`, `missing_gsd`,
`missing_gsd_for_unit_conversion`, `below_minimum_pixel_support`,
`exceeds_image_extent`, `insufficient_valid_support`, `zero_variance`,
`no_frequency_bins`, and `internal_output_contract_error`. These fields are
not written to the phenotype feature table.

## Final contract

Structural computation is driven by the manifest and selected profile. Export
schemas come from the feature plan and manifest, not from suffix matching.
