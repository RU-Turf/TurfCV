# Learned Representations

Learned representation output is optional. It is written separately from the
handcrafted minimal/core/extended feature tables.

Use `--embeddings-only` with a selected `--embeddings` feature set and
`--segmentation whole` to skip handcrafted computation and export only learned
representations. ViT-only runs write `vit_embeddings.csv` and, when needed,
`vit_processing_failures.csv`. Handcrafted feature CSVs, proofs, and saved
preprocessed-image exports are not produced in this mode.

Implementation: `src/turf_cv/features/learned.py`.

Preferred public APIs include:

```python
ViTEmbeddingExtractor
ViTOutputs
vit_outputs_to_rows(...)
bgr_array_to_pil(...)
ms_g_nir_r_to_pil(...)
```

Import these APIs from `turf_cv.features`.

The current backbone is:

```text
google/vit-base-patch16-224-in21k
```

The implementation uses the Hugging Face `ViTImageProcessor` and `ViTModel`.
Model weights are loaded locally when available and otherwise retrieved through
the normal Hugging Face mechanism.

## Input adapters

### RGB

Input is an OpenCV BGR or BGRA image. The first three channels are converted to
RGB before creating a PIL image.

### Multispectral

Input is a four-band `G, R, RE, NIR` cube. The learned adapter creates a fixed
pseudo-RGB image:

```text
R-like output channel = G
G-like output channel = NIR
B-like output channel = R
```

In array order this is:

```text
G, NIR, R
```

This adapter is a model-input convention. It is not the normal multispectral
band order used by handcrafted features.

## Numeric scaling

Three-channel arrays are jointly scaled so relative channel balance is
preserved.

- `uint8` inputs are used directly.
- Other numeric inputs are jointly clipped to the first and 99th percentiles.
- The clipped range is mapped to `0-255`.
- Nonfinite values are assigned zero in the model input.

Scaling is joint across the three channels rather than independently per
channel.

## Model outputs

The ViT last hidden state contains one CLS token followed by patch tokens.
The pooler output is not used.

### `cls`

```text
CLS token only
768 scalar features per sensor
```

This is the default global image representation.

### `cls_patch_mean`

```text
CLS token
+ mean across patch tokens
1536 scalar features per sensor
```

Patch-token mean adds a compact summary of the average local representation.

### `cls_patch_mean_std`

```text
CLS token
+ patch-token mean
+ patch-token standard deviation
2304 scalar features per sensor
```

Patch-token standard deviation summarizes variability among local patches
without exporting every patch token.

For a 224 x 224 input and a patch size of 16, the standard ViT grid contains 196
patch tokens.

## Naming

The current exported CSV prefixes are:

```text
rgb_learned_representations_rgb_vit_*
ms_learned_representations_vit_nir_re_g_*
```

Examples:

```text
rgb_learned_representations_rgb_vit_cls_000
rgb_learned_representations_rgb_vit_patch_mean_127
ms_learned_representations_vit_nir_re_g_patch_std_767
```

Dimensions are zero-padded to three digits.

## Whole-image embeddings

The current runtime exports whole-image embeddings only. The CLI explicitly
requires `--segmentation whole` for `--embeddings-only`, and the normal
embedding path also passes whole-image inputs to the ViT adapter. Segmented ViT
embeddings are not currently implemented.

This is intentional: the handcrafted segmentation mask cannot be transferred
automatically to a pretrained model because the ViT requires a dense
rectangular image. A future segmented-embedding implementation would need an
explicit policy for masking, inpainting, cropping, or another image transform.

## Dependencies

Learned representations require:

```text
torch
transformers
Pillow
```

If these dependencies are unavailable and learned output was requested, the
error should identify the missing dependency directly. Their absence should not
prevent handcrafted features from running.

## Interpretation

ViT dimensions are learned latent coordinates, not individually interpretable
biological measurements.

Use them as representations for downstream modeling, similarity, clustering, or
dimensionality reduction. Do not assign biological meaning to individual
embedding dimensions without additional analysis.

RGB and multispectral pseudo-RGB embeddings should be treated as separate
modalities even though they use the same backbone and output dimensionality.
