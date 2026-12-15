<p align="center">
  <img src="assets/TurfCV_logo_light.png" alt="TurfCV logo" width="720">
</p>

# TurfCV: Drone-native Software for Turfgrass Image Analysis

TurfCV is a configurable turfgrass phenotyping framework and Python command-
line tool for extracting plot-level features from RGB and multispectral
GeoTIFF imagery. It extends conventional light-box image analysis to UAV
imagery while supporting reproducible downstream statistical and machine-
learning analyses.

TurfCV converts analysis-ready images into reproducible, tabular outputs. It
supports handcrafted color, spectral, segmentation, texture, and spatial
features, with optional learned image representations from pretrained vision
transformers.

![TurfCV feature-extraction workflow](assets/schema.svg)

## What TurfCV does

The extraction workflow is:

1. Discover and validate input imagery.
2. Load RGB or multispectral bands using the configured band mapping.
3. Build a validity mask and preprocess the visible plot.
4. Resolve ground sampling distance (GSD) when scale-dependent features are
   requested.
5. Optionally apply a segmentation keep-mask.
6. Compute the selected feature profile.
7. Export profile-specific CSV files, diagnostics, logs, and optional proof
   images.

Each output row represents one input image unless sensor pairing is explicitly
requested.

The main handcrafted feature families are:

| Family | Purpose |
| --- | --- |
| First-order | Summaries of pixel or band-value distributions |
| Indices | Color, greenness, and spectral-condition indices |
| Segmentation | Measurements describing threshold-defined image partitions |
| Structural | Texture, spatial arrangement, clustering, and scale-dependent features |
| Learned representations | Optional global and patch-level vision-transformer embeddings |

## Example proof output

When `--proofs` is enabled, TurfCV writes inspection collages showing the
preprocessed image, masks, index maps, texture maps, and other intermediate
artifacts. These are diagnostic views for checking the analysis workflow; they
are not authoritative geospatial products.

![Example TurfCV proof collage](assets/proof_example.png)

## Installation

Python 3.10 or newer is required. A virtual environment is recommended.

First, clone the repository and enter its directory:

```bash
git clone https://github.com/RU-Turf/TurfCV.git
cd TurfCV
```

### Linux or macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
```

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
```

The regular installation includes the scientific and image-processing
dependencies. The `test` extra adds `pytest`. The optional `learned` extra
adds PyTorch, Transformers, and Pillow for ViT embeddings:

```bash
python -m pip install -e ".[test,learned]"
```

The package exposes the `turfcv` command. The equivalent module form,
`python -m turf_cv`, is also supported and can be useful when the Python user
Scripts directory is not on `PATH`.

## Quick start

The included proof datasets are small and are intended for examples and tests.
This command runs a compact RGB/multispectral extraction and writes proof
collages:

```bash
python -m turf_cv extract \
  --rgb-input sample_datasets/dataset1_minimal_test/rgb \
  --ms-input sample_datasets/dataset1_minimal_test/ms \
  --output outputs/features/sample \
  --config configs/auto_template.json \
  --profile core \
  --proofs
```

On Windows PowerShell, the same command can be written on one line or with
PowerShell backticks for line continuation.

The main command-line operations are:

```text
turfcv extract
turfcv validate-config
turfcv schema
turfcv benchmark
turfcv audit-output
```

Get command-specific help with:

```bash
python -m turf_cv --help
python -m turf_cv extract --help
```

## Inputs and configuration

TurfCV accepts explicitly separated RGB and multispectral directories or a
mixed directory that it classifies automatically.

By default, the expected GeoTIFF band mappings are:

| Input | Default bands |
| --- | --- |
| RGB | Red, green, blue; optional alpha |
| Multispectral | Green, red, red-edge, NIR; optional alpha |

The implemented multispectral workflow is centered on four analytical bands:
green, red, red-edge, and near-infrared (NIR). Alpha is used for validity
masking when available.

Custom band mappings and algorithm settings are defined in
[`configs/auto_template.json`](configs/auto_template.json). Use that file as a
starting point and create an experiment-specific configuration when needed.

### Multispectral radiometry

TurfCV does not normalize multispectral images merely to make them look
similar. Direct band-based calculations retain the supplied numerical scale
unless `ms.radiometry.scale` is configured. For comparable analyses, images
should use consistent band assignments, radiometric units or scale, calibration
procedures, and preprocessing conventions.

### Ground sampling distance

Some structural features are defined in physical units. TurfCV can resolve GSD
from a run-level override, raster metadata, or an explicitly allowed nominal
fallback. If physical-scale features matter, provide a documented and
consistent GSD rather than relying on an undocumented assumption. GSD provides
the physical context for spatial measurements, but it does not make every
measurement invariant to image resolution.

## Feature profiles and analysis modes

Handcrafted profiles are cumulative:

- `minimal` selects the smallest supported feature set.
- `core` includes the minimal set plus designated core features.
- `extended` includes the complete supported handcrafted set for exploratory
  feature discovery and learning or machine-learning analyses.

The segmentation output mode controls how downstream features use the
segmentation keep-mask:

- `whole`: compute features over the full valid preprocessed plot.
- `segmented`: compute features using the segmentation keep-mask.
- `both`: export separate whole-image and segmented results.

Segmentation is conditional rather than unconditional. TurfCV uses empirically
calibrated separation and area criteria to decide whether the candidate
vegetation mask should be applied; segmentation-derived measurements can still
be reported when downstream masking is disabled.

Structural scale output can be controlled with `--structural-scale-basis`
(`physical`, `pixel`, or `both`). Structural families can also be excluded
from a run with repeated `--exclude-family` options.

Inspect the expected feature schema without processing images:

```bash
python -m turf_cv schema \
  --sensor both \
  --profile minimal \
  --format text
```

The schema command describes the feature columns for the selected sensor,
profile, GSD context, and structural scale basis. The workflow image at the
top of this README is illustrative; the command output and the code-defined
schema are authoritative.

## Common extraction options

The most useful `extract` options include:

```text
--profile {minimal,core,extended}
--segmentation {whole,segmented,both}
--structural-scale-basis {physical,pixel,both}
--gsd-cm-per-px VALUE
--allow-nominal-gsd-fallback
--include-metadata
--include-diagnostics
--proofs
--save-preprocessed
--also-export-lower-profiles
--workers N
--strict
--dry-run
--print-config
```

Use `--dry-run` to inspect the resolved run plan before computing features and
`--print-config` to inspect the final validated configuration.

## Outputs

An extraction output directory can contain:

```text
output_directory/
|-- logs/                         reproducibility and runtime logs
|-- proofs/                       optional proof collages
|-- *_features.csv                profile-specific handcrafted features
|-- diagnostics.csv               optional diagnostic/provenance rows
|-- processing_failures.csv       recoverable image-processing failures
|-- vit_embeddings.csv            optional learned representations
`-- vit_processing_failures.csv   optional learned-model failures
```

The exact filenames depend on the selected sensors, output mode, profile, and
options. Logs record the reproducible command and argument vector used for the
run. Diagnostics and failure tables are separate from the feature tables so
that feature columns remain suitable for downstream analysis.

## Learned representations

Learned output is optional and requires the `learned` installation extra. A
ViT-only run can be made with:

```bash
python -m turf_cv extract \
  --rgb-input path/to/rgb \
  --ms-input path/to/ms \
  --output outputs/vit \
  --config configs/auto_template.json \
  --segmentation whole \
  --embeddings cls \
  --embeddings-only
```

ViT-only mode requires `--segmentation whole` and a non-`none` embedding mode.
It writes learned embedding outputs instead of handcrafted feature CSVs.

See [`LEARNED_REPRESENTATIONS.md`](docs/LEARNED_REPRESENTATIONS.md) for the
supported embedding modes and preprocessing details.

## Configuration validation and inspection

Validate a configuration before a run:

```bash
python -m turf_cv validate-config \
  --config configs/auto_template.json
```

To include input-directory validation or print the effective configuration:

```bash
python -m turf_cv validate-config \
  --config configs/auto_template.json \
  --rgb-input path/to/rgb \
  --ms-input path/to/ms \
  --print-effective
```

## Testing

Run the test suite with:

```bash
python -m pytest -q
```

The tests use the small datasets included under
[`sample_datasets/`](sample_datasets/). They cover loading and validation,
feature formulas, schemas, profiles, structural features, CLI behavior, and
proof-image generation. The optional learned-representation dependencies are
not required for the standard test suite.

## Repository layout

```text
src/turf_cv/       reusable package and command-line implementation
tests/             unit, formula, schema, structural, and smoke tests
configs/           example configuration files
docs/              feature definitions and operational documentation
sample_datasets/  small proof inputs used by tests and examples
assets/           logo and README visual assets
.github/           continuous-integration workflow
pyproject.toml     package metadata and dependency declarations
```

Research-scale imagery, generated outputs, and machine-specific files should
remain outside the repository unless they are intentionally published through
an appropriate data archive, release asset, or Git LFS.

## Documentation

The README is the starting point for installation and common workflows. The
detailed documentation is organized by feature family:

- [Feature extraction overview](docs/FEATURE_EXTRACTION.md)
- [First-order features](docs/FIRST_ORDER.md)
- [Index features](docs/INDICES.md)
- [Segmentation features](docs/SEGMENTATION.md)
- [Structural features](docs/STRUCTURAL.md)
- [Learned representations](docs/LEARNED_REPRESENTATIONS.md)

The code-defined schema resolver and structural manifest are authoritative for
exact feature membership, naming, scale classes, and expected output columns.

## Reproducibility and data handling

TurfCV is intended to support reproducible analysis. For a documented run:

- Keep the configuration file with the analysis record.
- Record the input sensor and band definitions.
- Provide the GSD or document the fallback used.
- Retain the generated log and diagnostic tables when appropriate.
- Use the schema command to record the expected feature set.

## Project status and license

TurfCV is research software. It provides feature extraction and analysis
outputs; it does not by itself provide agronomic recommendations or a complete
production deployment system.

TurfCV is intended to be distributed under the MIT License. The current
[`LICENSE`](LICENSE) file is a stand-in and contains a placeholder copyright
holder that must be updated before public release.

## Use of generative AI

TurfCV was manually designed and implemented by the authors, with generative
AI tools subsequently used to assist with code refinement, implementation of
additional functionality, debugging, and documentation.
