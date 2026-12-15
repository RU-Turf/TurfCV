import logging
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin

import turf_cv as turf_cv_api
import turf_cv.extraction as extraction_impl
from turf_cv import (
    compute_ms_feature_row,
    compute_rgb_feature_row,
    load_ms_image,
)
from turf_cv.batch import (
    _save_ms_preprocessed_image,
    collect_rgb_feature_rows,
    iter_valid_paths,
    split_mixed_image_paths_with_failures,
)
from turf_cv.export import write_diagnostic_rows, write_profile_feature_csvs
from turf_cv.features import (
    ViTOutputs,
    compute_ms_first_order_features,
    compute_ms_index_features,
    compute_rgb_first_order_features,
    compute_rgb_index_features,
    vit_outputs_to_rows,
)
from turf_cv.inputs import (
    classify_image_type,
    resolve_gsd,
    validate_ms_image,
)
from turf_cv.logging_setup import setup_logging
from turf_cv.schema import canonical_feature_row
from turf_cv.segmentation_gate import RGBSegmentationGateResult

ROOT = Path(__file__).resolve().parents[1]
DATASET1_TEST_DIR = ROOT / "sample_datasets" / "dataset1_minimal_test"
RGB_SAMPLE_DIR = DATASET1_TEST_DIR / "rgb"
MS_SAMPLE_DIR = DATASET1_TEST_DIR / "ms"
SMOKE_OUTPUT_DIR = ROOT / "outputs" / "test_smoke"


def _load_extract_command_module():
    import turf_cv.runtime as module

    return module


def _sample_count(sample_dir: Path) -> int:
    return len(list(sample_dir.glob("*.tif"))) + len(list(sample_dir.glob("*.tiff")))


def _sample_path(sample_dir: Path) -> Path:
    return next(
        iter(sorted(sample_dir.glob("*.tif")) + sorted(sample_dir.glob("*.tiff")))
    )


def _write_multiband_tif(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=image.shape[0],
        width=image.shape[1],
        count=image.shape[2],
        dtype=image.dtype,
        transform=from_origin(0, 0, 1.0, 1.0),
    ) as dst:
        for idx in range(image.shape[2]):
            dst.write(image[:, :, idx], idx + 1)


def test_classify_image_type_on_samples():
    rgb_path = _sample_path(RGB_SAMPLE_DIR)
    ms_path = _sample_path(MS_SAMPLE_DIR)

    assert classify_image_type(rgb_path) == "rgb"
    assert classify_image_type(ms_path) == "ms"


def test_classify_image_type_with_configured_band_maps():
    rgb_path = _sample_path(RGB_SAMPLE_DIR)
    ms_path = _sample_path(MS_SAMPLE_DIR)

    assert (
        classify_image_type(
            rgb_path,
            rgb_config={"bands": {"red": 1, "green": 2, "blue": 3, "alpha": 4}},
            ms_config={
                "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": 5}
            },
        )
        == "rgb"
    )
    assert (
        classify_image_type(
            ms_path,
            rgb_config={"bands": {"red": 1, "green": 2, "blue": 3, "alpha": 4}},
            ms_config={
                "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": 5}
            },
        )
        == "ms"
    )


def test_ms_loader_uses_configured_band_map():
    ms_path = _sample_path(MS_SAMPLE_DIR)
    image, meta = load_ms_image(
        ms_path,
        config={"bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": 5}},
    )

    assert image.shape[2] == 4
    assert meta["band_map"] == {"G": 1, "R": 2, "RE": 3, "NIR": 4}
    assert meta["alpha_band"] == 5
    assert meta["alpha_mask"] is not None


def test_uint_ms_custom_format_validates_and_scales():
    path = SMOKE_OUTPUT_DIR / "uint_ms_scale" / "uint16_ms.tif"
    image = np.zeros((6, 6, 4), dtype=np.uint16)
    image[:, :] = np.array([5000, 1000, 2000, 9000], dtype=np.uint16)
    _write_multiband_tif(path, image)

    default_config = {
        "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": None}
    }
    custom_config = {
        **default_config,
        "dtype_policy": "float_or_uint",
        "radiometry": {"scale": 10000},
    }

    default_validation = validate_ms_image(path, config=default_config)
    custom_validation = validate_ms_image(path, config=custom_config)
    loaded, meta = load_ms_image(path, config=custom_config)

    assert not default_validation.ok
    assert custom_validation.ok
    assert (
        classify_image_type(
            path,
            rgb_config={"bands": {"red": 1, "green": 2, "blue": 3, "alpha": 4}},
            ms_config=custom_config,
        )
        == "ms"
    )
    assert loaded.dtype == np.float32
    assert np.allclose(loaded[0, 0], np.array([0.5, 0.1, 0.2, 0.9], dtype=np.float32))
    assert meta["scale"] == 10000.0
    assert meta["radiometry_status"] == "configured_scale_to_reflectance"
    assert meta["radiometry_units"] == "reflectance"
    assert meta["radiometry_warning"] is None


def test_ms_loader_accepts_nested_radiometry_scale():
    path = SMOKE_OUTPUT_DIR / "nested_radiometry_scale" / "uint16_ms.tif"
    image = np.zeros((4, 4, 4), dtype=np.uint16)
    image[:, :] = np.array([2500, 5000, 7500, 10000], dtype=np.uint16)
    _write_multiband_tif(path, image)

    loaded, meta = load_ms_image(
        path,
        config={
            "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": None},
            "dtype_policy": "float_or_uint",
            "radiometry": {"units": "scaled_reflectance", "scale": 10000},
        },
    )

    assert np.allclose(loaded[0, 0], np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float32))
    assert meta["scale"] == 10000.0
    assert meta["radiometry_status"] == "configured_scale_to_reflectance"
    assert meta["radiometry_input_max"] == 10000.0
    assert meta["radiometry_loaded_max"] == 1.0


def test_ms_loader_infers_already_reflectance_without_scaling():
    path = SMOKE_OUTPUT_DIR / "reflectance_inference" / "float_ms.tif"
    image = np.zeros((4, 4, 4), dtype=np.float32)
    image[:, :] = np.array([0.2, 0.3, 0.4, 0.8], dtype=np.float32)
    _write_multiband_tif(path, image)

    loaded, meta = load_ms_image(
        path,
        config={
            "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": None}
        },
    )

    assert np.allclose(loaded[0, 0], image[0, 0])
    assert meta["scale"] == 1.0
    assert meta["radiometry_status"] == "inferred_reflectance_0_1"
    assert meta["radiometry_warning"] is None


def test_ms_loader_preserves_unknown_scale_and_warns():
    path = SMOKE_OUTPUT_DIR / "unknown_ms_scale" / "uint16_ms.tif"
    image = np.zeros((4, 4, 4), dtype=np.uint16)
    image[:, :] = np.array([2500, 5000, 7500, 10000], dtype=np.uint16)
    _write_multiband_tif(path, image)

    loaded, meta = load_ms_image(
        path,
        config={
            "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": None},
            "dtype_policy": "float_or_uint",
        },
    )

    assert np.allclose(loaded[0, 0], image[0, 0].astype(np.float32))
    assert meta["scale"] is None
    assert meta["radiometry_status"] == "unknown_scale_retained"
    assert "not configured" in meta["radiometry_warning"]


def test_declared_ms_folder_uses_ms_validator_with_custom_schema():
    folder = SMOKE_OUTPUT_DIR / "declared_ms"
    path = folder / "uint16_ms.tif"
    image = np.zeros((6, 6, 4), dtype=np.uint16)
    image[:, :] = np.array([5000, 1000, 2000, 9000], dtype=np.uint16)
    _write_multiband_tif(path, image)
    config = {
        "ms": {
            "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": None},
            "dtype_policy": "float_or_uint",
            "radiometry": {"scale": 10000},
        }
    }

    assert list(iter_valid_paths(folder, expected_type="ms", config=config)) == [path]


def test_declared_inputs_accept_single_files():
    folder = SMOKE_OUTPUT_DIR / "declared_single_files"
    folder.mkdir(parents=True, exist_ok=True)
    rgb_path = folder / "plot.jpg"
    ms_path = folder / "plot_ms.tif"
    rgb = np.full((12, 12, 3), 120, dtype=np.uint8)
    ms = np.zeros((12, 12, 4), dtype=np.float32)
    ms[:, :] = np.array([0.4, 0.3, 0.5, 0.8], dtype=np.float32)

    assert cv2.imwrite(str(rgb_path), rgb)
    _write_multiband_tif(ms_path, ms)

    assert list(iter_valid_paths(rgb_path, expected_type="rgb", config={})) == [
        rgb_path
    ]
    assert list(
        iter_valid_paths(
            ms_path, expected_type="ms", config={"ms": {"bands": {"alpha": None}}}
        )
    ) == [ms_path]


def test_mixed_input_accepts_single_rgb_file():
    folder = SMOKE_OUTPUT_DIR / "mixed_single_rgb_file"
    folder.mkdir(parents=True, exist_ok=True)
    rgb_path = folder / "plot.png"
    rgb = np.full((12, 12, 3), 120, dtype=np.uint8)

    assert cv2.imwrite(str(rgb_path), rgb)

    rgb_paths, ms_paths, failures, feature_rows = split_mixed_image_paths_with_failures(
        rgb_path, config={}
    )

    assert rgb_paths == [rgb_path]
    assert ms_paths == []
    assert failures == []
    assert feature_rows == []


def test_declared_rgb_folder_accepts_common_cv_image_formats():
    folder = SMOKE_OUTPUT_DIR / "declared_rgb_common_formats"
    folder.mkdir(parents=True, exist_ok=True)
    jpg_path = folder / "plot_a.jpg"
    png_path = folder / "plot_b.png"
    tif_path = folder / "plot_c.tif"
    image = np.full((12, 12, 3), 120, dtype=np.uint8)

    assert cv2.imwrite(str(jpg_path), image)
    assert cv2.imwrite(str(png_path), image)
    _write_multiband_tif(
        tif_path, np.dstack([image, np.full((12, 12), 255, dtype=np.uint8)])
    )

    paths = list(iter_valid_paths(folder, expected_type="rgb", config={}))

    assert paths == [jpg_path, png_path, tif_path]


def test_declared_ms_folder_ignores_non_raster_image_formats():
    folder = SMOKE_OUTPUT_DIR / "declared_ms_ignores_common_formats"
    folder.mkdir(parents=True, exist_ok=True)
    png_path = folder / "plot.png"
    tif_path = folder / "plot.tif"
    image = np.full((12, 12, 3), 120, dtype=np.uint8)
    ms = np.zeros((12, 12, 4), dtype=np.float32)
    ms[:, :] = np.array([0.4, 0.3, 0.5, 0.8], dtype=np.float32)

    assert cv2.imwrite(str(png_path), image)
    _write_multiband_tif(tif_path, ms)

    paths = list(
        iter_valid_paths(
            folder, expected_type="ms", config={"ms": {"bands": {"alpha": None}}}
        )
    )

    assert paths == [tif_path]


def test_failed_rgb_processing_is_exported_as_feature_row():
    folder = SMOKE_OUTPUT_DIR / "failed_rgb_row"
    folder.mkdir(parents=True, exist_ok=True)
    bad_path = folder / "bad.jpg"
    bad_path.write_bytes(b"not an image")
    output_dir = SMOKE_OUTPUT_DIR / "failed_rgb_row_output"
    shutil.rmtree(output_dir, ignore_errors=True)

    rows, failures = collect_rgb_feature_rows(
        [bad_path],
        {
            "feature_profile": "minimal",
            "preprocess": {"straighten": False, "margin_ratio": 0.0},
            "segmentation_gate": {"enabled": False},
            "structural": {
                "skip_families": [
                    "gabor",
                    "wavelet",
                    "frequency",
                    "tamura",
                    "cluster_uniformity",
                    "grid_uniformity",
                ]
            },
        },
    )
    write_profile_feature_csvs(
        rows, output_dir, selected_profile="minimal", include_metadata=True
    )
    write_diagnostic_rows(rows, output_dir / "diagnostics.csv")
    df = pd.read_csv(output_dir / "minimal_features.csv")
    diagnostics = pd.read_csv(output_dir / "diagnostics.csv")

    assert len(rows) == 1
    assert len(failures) == 1
    assert df.loc[0, "file_name"] == "bad.jpg"
    assert "metadata_input_valid_format" not in df.columns
    assert diagnostics.loc[0, "metadata_input_valid_format"] == False
    assert diagnostics.loc[0, "feature_status_rgb_processing"] == "failed"
    feature_cols = [
        col
        for col in df.columns
        if col.startswith("rgb_") and not col.startswith("rgb_segmentation_")
    ]
    assert all(pd.isna(df.loc[0, col]) for col in feature_cols)


def test_alpha_band_can_be_disabled_with_null_config():
    rgb_path = _sample_path(RGB_SAMPLE_DIR)
    ms_path = _sample_path(MS_SAMPLE_DIR)

    assert (
        classify_image_type(
            rgb_path,
            rgb_config={"bands": {"red": 1, "green": 2, "blue": 3, "alpha": None}},
            ms_config={
                "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": None}
            },
        )
        == "rgb"
    )
    assert (
        classify_image_type(
            ms_path,
            rgb_config={"bands": {"red": 1, "green": 2, "blue": 3, "alpha": None}},
            ms_config={
                "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": None}
            },
        )
        == "ms"
    )

    _, meta = load_ms_image(
        ms_path,
        config={
            "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": None}
        },
    )
    assert meta["alpha_band"] is None
    assert meta["alpha_mask"] is None


def test_rgb_feature_row_includes_segmentation_features():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, :16] = np.array([40, 80, 40], dtype=np.uint8)
    image[:, 16:] = np.array([180, 220, 180], dtype=np.uint8)

    features = compute_rgb_feature_row(
        image,
        pixel_size_cm=0.55,
        config={
            "preprocess": {"straighten": False, "margin_ratio": 0.0},
            "segmentation_gate": {"enabled": True, "apply_mask": False},
        },
    )

    assert "metadata_rgb_segmentation_needssegment" in features
    assert "rgb_segmentation_gate_lab_delta_e" in features


def test_gsd_resolution_prefers_explicit_override():
    path = SMOKE_OUTPUT_DIR / "gsd_resolution_override" / "rgb_meter_gsd.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((8, 8, 4), dtype=np.uint8)
    image[:, :, :3] = 100
    image[:, :, 3] = 255
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=image.shape[0],
        width=image.shape[1],
        count=4,
        dtype=image.dtype,
        transform=from_origin(0, 0, 0.02, 0.02),
        crs="EPSG:32618",
    ) as dst:
        for idx in range(4):
            dst.write(image[:, :, idx], idx + 1)

    metadata_gsd = resolve_gsd(path, {"gsd": {}})
    override_gsd = resolve_gsd(path, {"gsd": {"override_cm_per_px": 0.55}})

    assert np.isclose(metadata_gsd.cm_per_px, 2.0)
    assert metadata_gsd.source == "metadata"
    assert np.isclose(override_gsd.cm_per_px, 0.55)
    assert override_gsd.source == "override"


def test_gsd_resolution_bins_tiny_metadata_jitter():
    image = np.zeros((8, 8, 4), dtype=np.uint8)
    image[:, :, 3] = 255
    paths = []
    folder = SMOKE_OUTPUT_DIR / "gsd_resolution_jitter"
    folder.mkdir(parents=True, exist_ok=True)
    for idx, pixel_size_m in enumerate((0.03265968967054, 0.03265968968095)):
        path = folder / f"jitter_{idx}.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=image.shape[0],
            width=image.shape[1],
            count=4,
            dtype=image.dtype,
            transform=from_origin(0, 0, pixel_size_m, pixel_size_m),
            crs="EPSG:32618",
        ) as dst:
            for band_idx in range(4):
                dst.write(image[:, :, band_idx], band_idx + 1)
        paths.append(path)

    first = resolve_gsd(paths[0], {"gsd": {}})
    second = resolve_gsd(paths[1], {"gsd": {}})

    assert first.cm_per_px == second.cm_per_px
    assert first.cm_per_px == 3.265969
    assert first.source == "metadata"
    assert second.source == "metadata"


def test_gsd_resolution_missing_metadata_runs_unaware():
    path = SMOKE_OUTPUT_DIR / "gsd_resolution_missing" / "plain.tif"
    image = np.zeros((8, 8, 4), dtype=np.uint8)
    _write_multiband_tif(path, image)

    missing_gsd = resolve_gsd(path, {"gsd": {}})

    assert missing_gsd.cm_per_px is None
    assert missing_gsd.source == "unavailable"
    assert (
        missing_gsd.warning
        == "No GSD override or usable geospatial metadata was available."
    )


def test_nominal_gsd_fallback_requires_explicit_opt_in():
    path = SMOKE_OUTPUT_DIR / "nominal_gsd_fallback" / "plain.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not a raster")

    missing_gsd = resolve_gsd(path, {"gsd": {"nominal_cm_per_px": 2.5}})
    nominal_gsd = resolve_gsd(
        path,
        {"gsd": {"allow_nominal_fallback": True, "nominal_cm_per_px": 2.5}},
    )

    assert missing_gsd.cm_per_px is None
    assert missing_gsd.source == "unavailable"
    assert np.isclose(nominal_gsd.cm_per_px, 2.5)
    assert nominal_gsd.source == "nominal_fallback"


def test_feature_row_records_resolved_gsd_override():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, :, :] = 120

    features = compute_rgb_feature_row(
        image,
        config={"preprocess": {"straighten": False, "margin_ratio": 0.0}},
        pixel_size_cm=0.55,
    )

    assert np.isclose(features["metadata_rgb_gsd_cm_per_px"], 0.55)
    assert features["metadata_rgb_gsd_source"] == "override"
    assert features["metadata_rgb_gsd_cm_per_px"] == 0.55


def test_structural_skip_families_are_passed_to_texture_extractor(monkeypatch):
    image = np.full((16, 16, 3), 120, dtype=np.uint8)
    captured = {}

    def fake_texture_features(*_args, **kwargs):
        captured["families"] = kwargs.get("families")
        return {}

    monkeypatch.setattr(
        extraction_impl, "compute_rgb_structural_features", fake_texture_features
    )

    compute_rgb_feature_row(
        image,
        config={
            "preprocess": {"straighten": False, "margin_ratio": 0.0},
            "segmentation_gate": {"enabled": False},
            "structural": {
                "skip_families": ["gabor", "cluster_uniformity", "grid_uniformity"]
            },
        },
    )

    assert captured["families"] is not None
    assert "gabor" not in captured["families"]
    assert "cluster_uniformity" not in captured["families"]
    assert "grid_uniformity" not in captured["families"]
    assert "glcm" in captured["families"]


def test_setup_logging_keeps_external_debug_quiet():
    setup_logging(SMOKE_OUTPUT_DIR / "logging", "logging_test", level=logging.DEBUG)

    assert logging.getLogger().level == logging.WARNING
    assert logging.getLogger("turf_cv").level == logging.DEBUG
    assert logging.getLogger("__main__").level == logging.DEBUG


def test_rgb_apply_mask_keeps_gate_diagnostics():
    import cv2

    image = cv2.imread(str(_sample_path(RGB_SAMPLE_DIR)), cv2.IMREAD_UNCHANGED)
    features = compute_rgb_feature_row(
        image,
        config={
            "preprocess": {"straighten": False, "margin_ratio": 0.0},
            "segmentation_gate": {"enabled": True, "apply_mask": True},
        },
    )

    assert "metadata_rgb_segmentation_needssegment" in features
    assert "rgb_first_order_gray_mean" in features


def test_apply_mask_does_not_zero_fill_preprocessed_image(monkeypatch):
    image = np.full((8, 8, 3), 100, dtype=np.uint8)
    keep_mask = np.zeros((8, 8), dtype=bool)
    keep_mask[2:6, 2:6] = True

    def fake_segmentation_gate(*_args, **_kwargs):
        return RGBSegmentationGateResult(
            status="needssegment",
            keep_mask=keep_mask,
            candidate_mask=keep_mask,
            source_map=np.ones((8, 8), dtype=np.float32),
            features={
                "seg_rgb_dgci_separability": 0.5,
            },
        )

    monkeypatch.setattr(
        extraction_impl, "compute_rgb_segmentation_gate", fake_segmentation_gate
    )
    _features, preprocessed = turf_cv_api.compute_rgb_feature_row(
        image,
        config={
            "preprocess": {"straighten": False, "margin_ratio": 0.0},
            "segmentation_gate": {"enabled": True, "apply_mask": True},
        },
        return_preprocessed=True,
    )

    assert np.all(preprocessed == image)


def test_ms_preprocessed_export_suppresses_expected_missing_georeference_warning():
    image = np.ones((8, 8, 4), dtype=np.float32)
    output_dir = Path(".tmp") / "tests"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "preprocessed_ms_warning_test.tif"

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _save_ms_preprocessed_image(image, output_path)

        assert output_path.exists()
        assert not any(
            issubclass(item.category, NotGeoreferencedWarning) for item in caught
        )
    finally:
        output_path.unlink(missing_ok=True)


def test_segmented_rgb_vit_uses_whole_preprocessed_input(monkeypatch):
    extract_cmd = _load_extract_command_module()

    image = np.array(
        [
            [[10, 20, 30], [30, 40, 50], [250, 1, 1]],
            [[50, 60, 70], [70, 80, 90], [240, 2, 2]],
        ],
        dtype=np.uint8,
    )

    class FakeExtractor:
        def __init__(self):
            self.images = []

        def embed_batch(self, images):
            self.images.extend(images)
            return ViTOutputs(
                cls_embeddings=np.zeros((len(images), 2), dtype=np.float32),
                patch_tokens=None,
            )

    monkeypatch.setattr(extract_cmd, "load_rgb_image", lambda *_args, **_kwargs: image)
    extractor = FakeExtractor()

    rows = extract_cmd.collect_rgb_vit_rows(
        [Path("plot.tif")],
        {},
        extractor=extractor,
        batch_size=1,
        segmented=True,
    )

    assert rows[0]["file_name"] == "plot.tif"
    embedded_rgb = np.asarray(extractor.images[0])
    assert np.array_equal(embedded_rgb[0, 2], np.array([1, 1, 250], dtype=np.uint8))
    assert np.array_equal(embedded_rgb[1, 1], np.array([90, 80, 70], dtype=np.uint8))


def test_vit_feature_sets_expand_cls_patch_summaries():
    outputs = ViTOutputs(
        cls_embeddings=np.array([[1.0, 2.0]], dtype=np.float32),
        patch_tokens=np.array([[[1.0, 3.0], [5.0, 7.0]]], dtype=np.float32),
    )

    cls_row = vit_outputs_to_rows(outputs, prefix="vit", feature_set="cls")[0]
    mean_row = vit_outputs_to_rows(outputs, prefix="vit", feature_set="cls_patch_mean")[
        0
    ]
    mean_std_row = vit_outputs_to_rows(
        outputs, prefix="vit", feature_set="cls_patch_mean_std"
    )[0]

    assert cls_row == {"vit_cls_000": 1.0, "vit_cls_001": 2.0}
    assert mean_row == {
        "vit_cls_000": 1.0,
        "vit_cls_001": 2.0,
        "vit_patch_mean_000": 3.0,
        "vit_patch_mean_001": 5.0,
    }
    assert mean_std_row == {
        "vit_cls_000": 1.0,
        "vit_cls_001": 2.0,
        "vit_patch_mean_000": 3.0,
        "vit_patch_mean_001": 5.0,
        "vit_patch_std_000": 2.0,
        "vit_patch_std_001": 2.0,
    }


def test_apply_mask_does_not_change_segmentation_diagnostics():
    y, x = np.indices((32, 32))
    rgb_image = np.stack(
        (
            (x * 5 + y * 3) % 255,
            (x * 7 + y * 11 + 30) % 255,
            (x * 13 + y * 2 + 60) % 255,
        ),
        axis=2,
    ).astype(np.uint8)
    ms_image = np.stack(
        (
            0.15 + 0.002 * x + 0.001 * y,
            0.20 + 0.001 * x + 0.0015 * y,
            0.35 + 0.0015 * x + 0.001 * y,
            0.55 + 0.002 * x + 0.002 * y,
        ),
        axis=2,
    ).astype(np.float32)

    base_cfg = {
        "preprocess": {"straighten": False, "margin_ratio": 0.0},
        "segmentation_gate": {"enabled": True, "apply_mask": False},
    }
    masked_cfg = {
        "preprocess": {"straighten": False, "margin_ratio": 0.0},
        "segmentation_gate": {"enabled": True, "apply_mask": True},
    }

    rgb_full = turf_cv_api.compute_rgb_feature_row(rgb_image, config=base_cfg)
    rgb_masked = turf_cv_api.compute_rgb_feature_row(rgb_image, config=masked_cfg)
    ms_full = turf_cv_api.compute_ms_feature_row(ms_image, config=base_cfg)
    ms_masked = turf_cv_api.compute_ms_feature_row(ms_image, config=masked_cfg)

    for key in [name for name in rgb_full if name.startswith("segmentation_")]:
        assert rgb_full[key] == rgb_masked[key]
    for key in [name for name in ms_full if name.startswith("segmentation_")]:
        assert ms_full[key] == ms_masked[key]


def test_rgb_grayscale_input_is_rejected():
    gray_image = np.zeros((10, 10), dtype=np.uint8)

    try:
        compute_rgb_feature_row(gray_image)
    except ValueError as exc:
        assert "requires at least 3 color channels" in str(exc)
    else:
        raise AssertionError("Expected grayscale RGB input to be rejected")


def test_ms_first_order_gray_features_use_four_band_mean():
    image = np.array(
        [
            [[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]],
            [[3.0, 6.0, 9.0, 12.0], [4.0, 8.0, 12.0, 16.0]],
        ],
        dtype=np.float32,
    )

    raw_features = compute_ms_first_order_features(image)
    features = canonical_feature_row("ms", raw_features)

    expected_gray = np.mean(image, axis=2)
    flat = image.reshape(-1, image.shape[-1])
    red_green = flat[:, 1] - flat[:, 0]
    nir_red_edge = flat[:, 3] - flat[:, 2]
    expected_colorfulness = np.sqrt(
        np.var(red_green) + np.var(nir_red_edge)
    ) + 0.3 * np.sqrt(np.mean(red_green) ** 2 + np.mean(nir_red_edge) ** 2)
    assert np.isclose(raw_features["gray_mean"], np.mean(expected_gray))
    assert np.isclose(features["ms_first_order_gray_mean"], np.mean(expected_gray))
    assert np.isclose(
        features["ms_first_order_multiband_colorfulness"], expected_colorfulness
    )
    assert "unmapped_ms_gray_mean" not in features


def test_first_order_features_respect_valid_mask():
    rgb_image = np.array(
        [
            [[10, 20, 30], [100, 110, 120]],
            [[130, 140, 150], [200, 210, 220]],
        ],
        dtype=np.uint8,
    )
    ms_image = np.array(
        [
            [[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]],
            [[5.0, 6.0, 7.0, 8.0], [50.0, 60.0, 70.0, 80.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array([[True, False], [False, False]])

    rgb_features = compute_rgb_first_order_features(rgb_image, valid_mask=mask)
    ms_features = compute_ms_first_order_features(ms_image, valid_mask=mask)

    assert np.isclose(rgb_features["rgb_r_mean"], 30.0)
    assert np.isclose(ms_features["gray_mean"], 2.5)


def test_index_features_respect_valid_mask():
    rgb_image = np.array(
        [
            [[10, 20, 30], [100, 120, 140]],
            [[30, 70, 40], [40, 90, 30]],
        ],
        dtype=np.uint8,
    )
    ms_image = np.array(
        [
            [[1.0, 2.0, 3.0, 8.0], [2.0, 3.0, 4.0, 9.0]],
            [[3.0, 4.0, 5.0, 10.0], [4.0, 5.0, 6.0, 11.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array([[True, False], [False, False]])

    rgb_features = compute_rgb_index_features(rgb_image, valid_mask=mask)
    ms_features = compute_ms_index_features(ms_image, valid_mask=mask)

    # BGR [10, 20, 30] -> RGB red=30, green=20, blue=10.
    assert np.isclose(rgb_features["idx_exg_mean"], 0.0)
    assert np.isclose(ms_features["ndvi_mean"], (8.0 - 2.0) / (8.0 + 2.0))


def test_index_strategy_uses_map_summaries_and_global_nonlinear_values():
    rgb_image = np.array(
        [
            [[10, 40, 80], [20, 50, 90]],
            [[30, 70, 40], [40, 90, 30]],
        ],
        dtype=np.uint8,
    )
    ms_image = np.array(
        [
            [[1.0, 2.0, 3.0, 8.0], [2.0, 3.0, 4.0, 9.0]],
            [[3.0, 4.0, 5.0, 10.0], [4.0, 5.0, 6.0, 11.0]],
        ],
        dtype=np.float32,
    )

    rgb_features = canonical_feature_row("rgb", compute_rgb_index_features(rgb_image))
    ms_features = canonical_feature_row("ms", compute_ms_index_features(ms_image))

    assert "rgb_indices_excess_green_mean" in rgb_features
    assert "rgb_indices_excess_red_raw_mean" in rgb_features
    assert "rgb_indices_excess_green_std" in rgb_features
    assert "rgb_indices_excess_green_otsu_threshold" in rgb_features
    assert "rgb_indices_mean_channel_green_leaf_index" in rgb_features
    assert "rgb_indices_excess_green" not in rgb_features
    assert "rgb_indices_mean_channel_excess_green" not in rgb_features

    assert "ms_indices_ndvi_mean" in ms_features
    assert "ms_indices_osavi_gain_mean" in ms_features
    assert "ms_indices_ndvi_otsu_threshold" in ms_features
    assert "ms_indices_mean_band_ndvi" in ms_features
    assert "ms_indices_mean_band_re_minus_g" not in ms_features


def test_feature_rows_use_conceptual_names():
    import cv2

    image = cv2.imread(str(_sample_path(RGB_SAMPLE_DIR)), cv2.IMREAD_UNCHANGED)
    features = compute_rgb_feature_row(
        image,
        pixel_size_cm=0.55,
        config={
            "preprocess": {"straighten": False, "margin_ratio": 0.0},
            "segmentation_gate": {"enabled": True, "apply_mask": False},
        },
    )

    assert "rgb_first_order_red_mean" in features
    assert "rgb_indices_excess_green_mean" in features
    assert "rgb_segmentation_gate_lab_delta_e" in features
    assert "rgb_segmentation_gate_high_side_percent" in features
    assert "rgb_structural_glcm_grayscale_global_entropy" in features
    assert "rgb_structural_density_grayscale_global_blob_count" in features
    assert "texture_spatial_rgb_glcm_contrast" not in features
    assert "rgb_r_mean" not in features
    assert "seg_rgb_lab_delta_e" not in features


def test_auto_cli_writes_segmented_and_whole_image_outputs():
    output_dir = SMOKE_OUTPUT_DIR / "cli_outputs"
    shutil.rmtree(output_dir, ignore_errors=True)
    command = [
        sys.executable,
        "-m",
        "turf_cv.cli",
        "extract",
        "--rgb-input",
        str(RGB_SAMPLE_DIR),
        "--ms-input",
        str(MS_SAMPLE_DIR),
        "--output",
        str(output_dir),
        "--config",
        str(ROOT / "configs" / "auto_template.json"),
        "--segmentation",
        "both",
        "--log-level",
        "WARNING",
    ]

    subprocess.run(command, cwd=ROOT, check=True)

    expected_outputs = ["extended_features.csv"]
    assert not (output_dir / "minimal_features.csv").exists()
    assert not (output_dir / "core_features.csv").exists()
    assert not (output_dir / "minimal_segmented_features.csv").exists()
    assert not (output_dir / "core_segmented_features.csv").exists()
    assert not (output_dir / "extended_segmented_features.csv").exists()
    assert not (output_dir / "minimal_whole_image_features.csv").exists()
    assert not (output_dir / "core_whole_image_features.csv").exists()
    assert not (output_dir / "extended_whole_image_features.csv").exists()
    for name in expected_outputs:
        path = output_dir / name
        assert path.exists()
        df = pd.read_csv(path)
        assert df.shape[0] == _sample_count(RGB_SAMPLE_DIR) + _sample_count(
            MS_SAMPLE_DIR
        )
        assert any(col.startswith("segmented_rgb_") for col in df.columns)
        assert any(col.startswith("segmented_ms_") for col in df.columns)
        assert any(col.startswith("whole_image_rgb_") for col in df.columns)
        assert any(col.startswith("whole_image_ms_") for col in df.columns)


def test_auto_cli_pairs_rgb_ms_outputs():
    output_dir = SMOKE_OUTPUT_DIR / "cli_paired_outputs"
    shutil.rmtree(output_dir, ignore_errors=True)
    command = [
        sys.executable,
        "-m",
        "turf_cv.cli",
        "extract",
        "--rgb-input",
        str(RGB_SAMPLE_DIR),
        "--ms-input",
        str(MS_SAMPLE_DIR),
        "--output",
        str(output_dir),
        "--config",
        str(ROOT / "configs" / "auto_template.json"),
        "--profile",
        "minimal",
        "--pair-sensors",
        "--log-level",
        "WARNING",
    ]

    subprocess.run(command, cwd=ROOT, check=True)

    df = pd.read_csv(output_dir / "minimal_features.csv")
    assert df.shape[0] == _sample_count(RGB_SAMPLE_DIR)
    assert list(df.columns[:4]) == [
        "file_name",
        "record_key",
        "metadata_rgb_image_name",
        "metadata_ms_image_name",
    ]
    assert any(col.startswith("rgb_") for col in df.columns)
    assert any(col.startswith("ms_") for col in df.columns)


def test_ms_feature_row_includes_segmentation_features():
    y, x = np.indices((32, 32))
    image = np.stack(
        (
            0.15 + 0.001 * x,
            0.20 + 0.001 * y,
            0.35 + 0.001 * x,
            0.55 + 0.004 * x,
        ),
        axis=2,
    ).astype(np.float32)

    features = compute_ms_feature_row(
        image,
        config={
            "preprocess": {"straighten": False, "margin_ratio": 0.0},
            "segmentation_gate": {"enabled": True, "apply_mask": False},
        },
    )

    assert "metadata_ms_segmentation_needssegment" in features
    assert "ms_segmentation_gate_spectral_distance" in features
    assert "ms_first_order_gray_mean" in features
