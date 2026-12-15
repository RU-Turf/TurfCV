# TurfCV Feature Extraction

TurfCV converts plot-level RGB and multispectral imagery into tabular
handcrafted features and optional learned image embeddings.

> **Architecture status**
>
> The final feature and runtime layout is active. Public feature APIs are
> exported from `turf_cv.features`; legacy submodule imports are removed.

## Workflow

```text
image discovery and loading
        |
input validation and preprocessing
        |
GSD resolution
        |
optional segmentation gate and keep-mask
        |
        profile-aware feature computation and export
        |
conceptual and exported naming
        |
profile-specific CSV output
```

1. RGB and multispectral images are loaded into standard internal channel
   orders.
2. Plot preprocessing can build a validity mask, straighten the visible plot,
   crop to content, and remove a configured margin.
3. Ground sampling distance (GSD) is resolved from configuration, raster
   metadata, or a documented fallback.
4. The segmentation gate may build a keep-mask for segmented analysis.
5. The selected feature profile controls computation across all handcrafted
   feature families and the maximum handcrafted export view.
6. Family-local names are mapped to exported sensor-prefixed names.
7. Each output row represents one input image.

## Input conventions

### RGB

```text
Array shape: H x W x 3
Internal channel order: OpenCV BGR
Typical data type: uint8
```

RGB feature functions convert BGR internally when RGB, HSV, LAB, or grayscale
representations are needed.

### Multispectral

```text
Array shape: H x W x 4
Internal band order: G, R, RE, NIR
Typical data type: float32 reflectance or scaled reflectance
```

Multispectral inputs contain user-defined spectral bands and may be stored as
raw digital numbers, radiance, reflectance, or scaled reflectance values in TIFF
format. TurfCV does not apply per-image normalization to make multispectral
images look comparable. By default, calculations based directly on channel or
band values retain the supplied numerical scale. If `ms.radiometry.scale` is
configured, values are converted during loading by dividing by that positive
scale so downstream reflectance formulas
receive a canonical `[0, 1]` representation.

When no scale is configured, TurfCV labels inputs whose finite band values are
already confined to `[0, 1]` as inferred reflectance. Otherwise, it preserves
the supplied values and writes radiometry metadata with an unknown-scale
warning. Direct comparison among multispectral images therefore requires
consistent sensor definitions and equivalent preprocessing, including the same
channel or band assignments, radiometric units or scale, calibration
procedures, and masking conventions.

The learned multispectral adapter is intentionally different: it creates a
fixed `G, NIR, R` pseudo-RGB image for the pretrained vision transformer.

## Preprocessing and masks

The preprocessing mask identifies pixels that belong to the visible plot. It
may be derived from alpha information, nonzero pixels, or an explicitly
provided validity mask.

A segmentation keep-mask is an additional analysis mask. Mask-aware feature
functions receive it as a Boolean array; the preprocessed image is not simply
recolored or zero-filled to represent excluded pixels.

Three output modes are supported conceptually:

```text
whole      compute over the full valid preprocessed plot
segmented  compute with the segmentation keep-mask
both       compute and write separate whole and segmented results
```

See [SEGMENTATION.md](SEGMENTATION.md) for the distinction between segmentation
metadata, segmentation-derived measurements, and downstream mask propagation.

When `--save-preprocessed` is enabled, TurfCV writes diagnostic views of the
preprocessed RGB and multispectral inputs. These files are for inspection of
the analysis-ready pixel arrays, not authoritative geospatial products. If an
input has no usable geotransform, TurfCV does not fabricate one; the saved
multispectral debug TIFF remains a pixel-grid raster.

## Feature families

| Family | Implementation path | Scientific question | Detailed reference |
| --- | --- | --- |
| First-order | `src/turf_cv/features/first_order.py` | What are the pixel or band values overall? | [FIRST_ORDER.md](FIRST_ORDER.md) |
| Indices | `src/turf_cv/features/indices.py` | How do channel or band combinations describe color, greenness, or spectral condition? | [INDICES.md](INDICES.md) |
| Segmentation | `src/turf_cv/features/segmentation.py` | How strongly does the image divide into two threshold-defined sides? | [SEGMENTATION.md](SEGMENTATION.md) |
| Structural | `src/turf_cv/features/structural/` | How are values arranged spatially across the plot? | [STRUCTURAL.md](STRUCTURAL.md) |
| Learned representations | `src/turf_cv/features/learned.py` | What global and patch-level representations are produced by a pretrained vision model? | [LEARNED_REPRESENTATIONS.md](LEARNED_REPRESENTATIONS.md) |

Shared scalar helpers used by multiple handcrafted families live in
`src/turf_cv/features/common.py`.

## Feature profiles

The handcrafted profiles form a cumulative hierarchy:

```text
minimal subset core subset extended
```

- **Minimal** is the smallest selected feature set.
- **Core** includes all minimal features plus the designated core features.
- **Extended** includes the complete supported handcrafted feature set.

All handcrafted families are profile-driven. Features outside the selected
profile are not requested from first-order, index, segmentation-derived, or
structural computation.

The minimal structural profile is intentionally compact. It keeps the selected
global cluster/GLCM features, adaptive Tamura response, fixed-pixel Sobel
response, and the selected 2.5 cm or 40 cm physical-scale structural summaries.
The authoritative column set is encoded in the structural manifest and exposed
through `turfcv schema --profile minimal`.

A configured structural skip list may remove families from the selected profile,
but it cannot add features that are outside that profile.

The selected compute profile is the maximum output view available. Lower
profile views can also be requested with `--also-export-lower-profiles`:

| Compute profile | Available output views |
| --- | --- |
| `minimal` | `minimal` |
| `core` | `minimal`, `core` |
| `extended` | `minimal`, `core`, `extended` |

Exact structural profile membership belongs to the structural manifest, not to
manually maintained Markdown lists.

Legacy feature import paths have been removed. New code should import public
feature APIs from `turf_cv.features`.

## Shared scalar summaries

First-order channels and pixel-wise index maps use a common family of
summaries. Let `x` be the finite analysis values after masking.

| Metric | Definition or interpretation |
| --- | --- |
| `mean` | Arithmetic mean of `x` |
| `median` | 50th percentile |
| `std` | Population standard deviation (`ddof=0`) |
| `skew` | Distribution asymmetry |
| `kurtosis` | Fisher excess kurtosis |
| `p05`, `p25`, `p75`, `p95` | Selected percentiles |
| `min`, `max` | Observed extrema |
| `range` | `max - min` |
| `entropy` | Shannon entropy of a discrete histogram |
| `energy` | Mean squared value, `mean(x^2)` |
| `mad` | Median absolute deviation from the median |
| `trimmed_mean` | Mean after removing the configured fraction from each tail |
| `interdecile_range` | `P90 - P10` |
| `moment_standardized_5` | Fifth standardized central moment |
| `moment_standardized_6` | Sixth standardized central moment |
| `otsu_threshold` | Otsu threshold mapped back to the original value range |
| `otsu_foreground_fraction` | Fraction of finite values above the Otsu threshold |

Undefined summaries return `NaN`. Constant distributions may have defined
values for some metrics and undefined values for others.

## GSD and structural scale behavior

Structural features use four scale classes:

| Scale class | Meaning |
| --- | --- |
| Global | The full valid image or segmented region is summarized. |
| Adaptive | Candidate scales are evaluated and a selected scale or multiscale summary is exported. |
| Fixed pixel | The support is defined directly in pixels, such as `r1px` or `wl8px`. |
| Physical fixed | The support is requested in centimeters and converted through image-specific GSD, such as `lag15cm`. |

`--structural-scale-basis physical` includes physical fixed, adaptive, and
global features. `--structural-scale-basis pixel` includes fixed pixel,
adaptive, and global features. `--structural-scale-basis both` includes all
four classes.

Fixed-pixel features preserve native sensor-resolution structure: the pixel
parameter stays the same and the physical footprint changes with GSD.
Physical fixed features preserve the requested ground scale: the column name
stays the same and the pixel parameter changes by image. If a physical scale
cannot be supported, the column remains present as `NaN`.

### GSD resolution

GSD is resolved in this order:

1. Explicit configuration override.
2. Raster metadata and coordinate-system units.
3. An explicitly enabled nominal fallback from configuration.

If none of these provide a valid value, GSD remains unresolved. TurfCV does
not invent a nominal physical scale by default; physical-scale features remain
in the schema and may be returned as `NaN`.

GSD provenance should be retained in row metadata even when source-GSD identity
is omitted from feature names.

### Naming

Exported feature names carry sensor identity once, followed by the feature
family and family-specific descriptor.

Examples:

```text
rgb_first_order_red_mean
rgb_indices_excess_green_mean
rgb_structural_glcm_grayscale_d1px_w3px_entropy

ms_first_order_nir_mean
ms_indices_ndvi_mean
ms_structural_density_ndvi_global_high_fraction
```

Metadata columns are outside the feature namespace:

```text
file_name
metadata_rgb_image_width
metadata_rgb_gsd_cm_per_px
metadata_ms_image_height
```

## Missing values and failures

The target behavior distinguishes three cases.

### Invalid configuration

Unknown families, representations, profiles, units, or contradictory manifest
entries are configuration errors and must raise an error.

### Valid undefined results

A requested metric may be mathematically undefined because of a constant image,
an empty mask, insufficient image support, or no valid components. The expected
column remains present and receives `NaN`.

### Unexpected algorithm failures

- In strict mode, unexpected failures raise an exception.
- In non-strict mode, expected columns remain present as `NaN` and structured
  diagnostics record the failure.

A failed requested feature must not silently disappear from the output schema.

## Outputs

Handcrafted features are written to profile-specific tables. Whole-image and
segmented analyses use the same conceptual feature schema for a given compute
profile, but the values are recomputed under different masks.

Learned ViT embeddings are optional and are written separately from the
handcrafted profile tables.

Each extraction run writes a log file under the output directory. The first
lines record a reproducible command string and the exact argv vector before any
level-filtered log records, so the run can be repeated even when normal logging
is configured at `WARNING`, `ERROR`, or `DEBUG`.

## Documentation authority

| Question | Authoritative source |
| --- | --- |
| What does the subsystem do? | `docs/FEATURE_EXTRACTION.md` |
| What does a feature mean scientifically? | The relevant family document |
| Which structural features belong to each profile? | `src/turf_cv/features/structural/manifest.py` |
| What exact columns are expected for a runtime context? | `src/turf_cv/schema.py` |
| What outputs will a run create? | `src/turf_cv/run_plan.py` |
| What executes extraction? | `src/turf_cv/runtime.py` |
| What configuration is supported? | `src/turf_cv/config.py` |

Exact structural feature lists, profile membership, counts, requested scales,
and runtime names should not be duplicated manually across Markdown files.

