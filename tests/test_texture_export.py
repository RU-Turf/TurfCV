import inspect
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from turf_cv.features import (
    compute_ms_structural_features,
    compute_rgb_structural_features,
)
from turf_cv.features.structural import scale as structural_scale
from turf_cv.features.structural.manifest import expected_structural_features
from turf_cv.features.structural.representations import rgb_layers
from turf_cv.features.structural.scale import (
    frequency_records,
    gabor_records,
    tamura_records,
    wavelet_records,
)
from turf_cv.proofs import MS_PROOF_SPECS, RGB_PROOF_SPECS

DYNAMIC_PREFIXES = (
    "glcm_",
    "lbp_",
    "gabor_",
    "wavelet_",
    "frequency_",
    "tamura_",
    "edge_",
    "spatial_lag_autocorr_",
    "density_",
    "quantile_patch_density_",
    "grid_uniformity_",
    "cluster_uniformity_",
)


def _dynamic_names(features: dict[str, float], prefixes: tuple[str, ...]) -> list[str]:
    return [name for name in features if name.startswith(prefixes)]


def _record_values(records: list[tuple[str, str, float]]) -> dict[str, float]:
    return {f"{scale}_{name}": value for scale, name, value in records}


def test_core_texture_export_has_clean_feature_names():
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 255, size=(96, 96, 3), dtype=np.uint8)
    ms = rng.random((96, 96, 4), dtype=np.float32)

    rgb_features = compute_rgb_structural_features(
        rgb,
        pixel_size_cm=0.55,
        cluster_max_pixels=400,
    )
    ms_features = compute_ms_structural_features(
        ms,
        pixel_size_cm=0.55,
        cluster_max_pixels=400,
    )
    features = {**rgb_features, **ms_features}

    rgb_expected = expected_structural_features(
        sensor="rgb", profile="extended", pixel_size_cm=1.0, image_shape=rgb.shape[:2]
    )
    ms_expected = expected_structural_features(
        sensor="ms", profile="extended", pixel_size_cm=1.0, image_shape=ms.shape[:2]
    )
    assert all(
        name in rgb_features
        for name in rgb_expected
        if not name.startswith(DYNAMIC_PREFIXES)
    )
    assert all(
        name in ms_features
        for name in ms_expected
        if not name.startswith(DYNAMIC_PREFIXES)
    )
    assert not any("_fine_" in name or "tier" in name for name in features)
    assert not any("_gsd" in name for name in features)
    assert not any(
        "wl03cm" in name or "wl04cm" in name or "wl06cm" in name or "wl08cm" in name
        for name in features
    )
    assert any(name.startswith("gabor_") for name in features)
    assert any(name.startswith("gabor_grayscale_wl8px_") for name in rgb_features)
    assert not any(name.startswith("gabor_rgbvi_wl8px_") for name in rgb_features)
    assert any(name.startswith("gabor_ms_grayscale_wl8px_") for name in ms_features)
    assert not any("ms_spectral_angle" in name for name in ms_features)
    assert not any(
        "dominant_wavelength" in name or "energy_weighted_mean_wavelength" in name
        for name in features
        if name.startswith("gabor_")
    )
    assert any(name.startswith("lbp_") for name in features)
    assert any("_d1px_w3px_" in name for name in features if name.startswith("glcm_"))
    assert any("_w2p5cm_" in name for name in features if name.startswith("glcm_"))
    assert any("_w5cm_" in name for name in features if name.startswith("glcm_"))
    assert any("_w15cm_" in name for name in features if name.startswith("glcm_"))
    assert any("_global_" in name for name in features if name.startswith("glcm_"))
    assert not any(
        "_local_" in name
        or "_regional_" in name
        or "_w03px_" in name
        or "_w21px_" in name
        for name in features
        if name.startswith("glcm_")
    )


def test_glcm_texture_ignores_masked_non_grass_pairs():
    y, x = np.indices((32, 32))
    grass = ((x * 7 + y * 5) % 180 + 40).astype(np.uint8)
    mask = np.zeros((32, 32), dtype=bool)
    mask[4:28, 4:28] = True

    image_a = np.zeros((32, 32, 3), dtype=np.uint8)
    image_a[:, :, 0] = grass
    image_a[:, :, 1] = grass
    image_a[:, :, 2] = grass

    image_b = image_a.copy()
    image_b[~mask] = np.array([255, 0, 0], dtype=np.uint8)

    features_a = compute_rgb_structural_features(
        image_a, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )
    features_b = compute_rgb_structural_features(
        image_b, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )

    glcm_names = [name for name in features_a if name.startswith("glcm_")]
    assert glcm_names
    for name in glcm_names:
        assert np.isclose(features_a[name], features_b[name], equal_nan=True), name


def test_glcm_feature_names_align_across_source_gsd():
    rng = np.random.default_rng(7)
    image = rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8)

    fine = compute_rgb_structural_features(
        image, pixel_size_cm=0.55, cluster_max_pixels=400
    )
    coarse = compute_rgb_structural_features(
        image, pixel_size_cm=2.0, cluster_max_pixels=400
    )

    fine_glcm = {name for name in fine if name.startswith("glcm_")}
    coarse_glcm = {name for name in coarse if name.startswith("glcm_")}

    assert fine_glcm == coarse_glcm
    assert any("_d1px_w3px_" in name for name in fine_glcm)
    assert any("_w2p5cm_" in name for name in fine_glcm)
    assert any("_w15cm_" in name for name in fine_glcm)
    assert not any("_gsd" in name for name in fine_glcm | coarse_glcm)


def test_pixel_only_metrics_are_pixel_labeled_only():
    rng = np.random.default_rng(11)
    image = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)

    features = compute_rgb_structural_features(
        image, pixel_size_cm=0.55, cluster_max_pixels=400
    )
    names = set(features)

    assert any(
        name.startswith("glcm_grayscale_")
        and "_d1px_w3px_" in name
        and name.endswith("_contrast")
        for name in names
    )
    assert not any(
        name.startswith("glcm_grayscale_")
        and "_d1px_w3px_" not in name
        and name.endswith("_contrast")
        for name in names
    )
    assert any(
        name.startswith("glcm_grayscale_")
        and "_w2p5cm_" in name
        and name.endswith("_entropy")
        for name in names
    )

    assert any(
        name.startswith("edge_hue_cos_")
        and "_smooth1px_" in name
        and name.endswith("_edge_density_fraction")
        for name in names
    )
    assert any(
        name.startswith("edge_hue_sin_") and "_smooth1px_" in name for name in names
    )
    assert not any(
        name.startswith(("edge_hue_cos_", "edge_hue_sin_"))
        and "_smooth1px_" not in name
        and name.endswith("_edge_density_fraction")
        for name in names
    )
    assert any(
        name.startswith("edge_grayscale_")
        and "_smooth2p5cm_" in name
        and name.endswith("_sobel_mean")
        for name in names
    )


def test_proof_specs_use_explicit_pixel_glcm_contrast_artifacts():
    rgb_glcm_artifacts: dict[str, np.ndarray] = {}
    ms_glcm_artifacts: dict[str, np.ndarray] = {}

    rng = np.random.default_rng(12)
    rgb = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    ms = rng.random((32, 32, 4), dtype=np.float32)

    compute_rgb_structural_features(
        rgb,
        pixel_size_cm=0.55,
        cluster_max_pixels=400,
        proof_artifacts=rgb_glcm_artifacts,
    )
    compute_ms_structural_features(
        ms,
        pixel_size_cm=0.55,
        cluster_max_pixels=400,
        proof_artifacts=ms_glcm_artifacts,
    )

    rgb_artifact = next(
        spec["artifact"]
        for spec in RGB_PROOF_SPECS
        if spec["caption"] == "Local texture contrast"
    )
    ms_artifact = next(
        spec["artifact"]
        for spec in MS_PROOF_SPECS
        if spec["caption"] == "Local texture contrast"
    )

    assert rgb_artifact == "rgb_glcm_grayscale_d1px_w3px_contrast"
    assert ms_artifact == "ms_glcm_ms_grayscale_d1px_w3px_contrast"
    assert rgb_artifact in rgb_glcm_artifacts
    assert ms_artifact in ms_glcm_artifacts


def test_cluster_uniformity_handles_uniform_rgb_without_convergence_warning():
    image = np.full((24, 24, 3), 80, dtype=np.uint8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        features = compute_rgb_structural_features(
            image,
            pixel_size_cm=1.0,
            cluster_max_pixels=400,
            families=("cluster_uniformity",),
        )

    assert not any(issubclass(item.category, ConvergenceWarning) for item in caught)
    effective_counts = [
        value
        for name, value in features.items()
        if name.startswith("cluster_uniformity_")
        and name.endswith("_effective_num_clusters")
    ]
    assert effective_counts
    assert all(value == 1.0 for value in effective_counts)


def test_tamura_uses_exact_supported_pixel_candidates_without_cm_phenotypes():
    image = np.random.default_rng(13).integers(0, 255, size=(24, 24), dtype=np.uint8)

    records = dict(
        (name, value)
        for _scale, name, value in tamura_records(image, pixel_size_cm=0.5)
    )

    for candidate_px in (1, 2, 3, 4, 5, 6, 8, 10):
        assert records[f"scale_{candidate_px:02d}px_px"] == float(candidate_px)
    for candidate_px in (12, 16, 20, 24, 32):
        assert np.isnan(records[f"scale_{candidate_px:02d}px_px"])
    assert "selected_scale_px_mean" in records
    assert "selected_scale_cm_mean" not in records
    assert not any(
        name.endswith("_cm") and name.startswith("scale_") for name in records
    )


def test_structural_representations_only_create_fixed_scalar_layers():
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[:, :8] = 100
    image[:, 8:] = 110

    layers = rgb_layers(image, channel_order="bgr")

    assert set(layers) == {
        "hue_angle",
        "hue_sat_cos",
        "hue_sat_sin",
        "saturation",
        "value",
        "hue_cos",
        "hue_sin",
        "grayscale",
        "dgci",
        "rgb_lab",
    }


def test_gabor_wavelet_and_frequency_use_fixed_contrast_scale():
    low = np.zeros((96, 96), dtype=np.uint8)
    low[:, :48] = 100
    low[:, 48:] = 110
    high = np.zeros((96, 96), dtype=np.uint8)
    high[:, :48] = 50
    high[:, 48:] = 200

    low_gabor = _record_values(gabor_records(low, pixel_size_cm=0.5))
    high_gabor = _record_values(gabor_records(high, pixel_size_cm=0.5))
    low_wavelet = _record_values(wavelet_records(low, pixel_size_cm=0.5))
    high_wavelet = _record_values(wavelet_records(high, pixel_size_cm=0.5))
    low_frequency = _record_values(frequency_records(low, pixel_size_cm=0.5))
    high_frequency = _record_values(frequency_records(high, pixel_size_cm=0.5))

    assert set(low_gabor) == {
        "wl8px_energy_mean",
        "wl8px_energy_std",
        "wl8px_energy_median",
        "wl8px_energy_p75",
        "wl8px_energy_p95",
    }
    assert high_gabor["wl8px_energy_mean"] > low_gabor["wl8px_energy_mean"] * 100.0
    assert (
        high_wavelet["scale2p5cm_detail_energy_mean"]
        > low_wavelet["scale2p5cm_detail_energy_mean"] * 100.0
    )
    assert (
        high_frequency["wl15cm_mean_power"] > low_frequency["wl15cm_mean_power"] * 100.0
    )


def test_gabor_uses_pixel_fixed_8px_scale():
    rng = np.random.default_rng(19)
    rgb = rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)
    ms = rng.random((48, 48, 4), dtype=np.float32)

    rgb_pixel = compute_rgb_structural_features(
        rgb,
        pixel_size_cm=0.5,
        scale_basis="pixel",
        families=("gabor",),
        cluster_max_pixels=400,
    )
    ms_pixel = compute_ms_structural_features(
        ms,
        pixel_size_cm=0.5,
        scale_basis="pixel",
        families=("gabor",),
        cluster_max_pixels=400,
    )
    rgb_both = compute_rgb_structural_features(
        rgb,
        pixel_size_cm=0.5,
        scale_basis="both",
        families=("gabor",),
        cluster_max_pixels=400,
    )
    rgb_missing_gsd = compute_rgb_structural_features(
        rgb,
        pixel_size_cm=None,
        scale_basis="both",
        families=("gabor",),
        cluster_max_pixels=400,
    )

    assert "gabor_grayscale_wl8px_energy_mean" in rgb_pixel
    assert "gabor_rgbvi_wl8px_energy_mean" not in rgb_pixel
    assert "gabor_ms_grayscale_wl8px_energy_mean" in ms_pixel
    assert "gabor_ms_spectral_angle_cos_wl8px_energy_mean" not in ms_pixel
    assert "gabor_ms_spectral_angle_sin_wl8px_energy_mean" not in ms_pixel
    assert set(rgb_both) == set(rgb_pixel)
    assert {name for name in rgb_missing_gsd if name.startswith("gabor_")} == set(
        rgb_pixel
    )


def test_frequency_mean_centers_without_contrast_normalization():
    base = np.zeros((64, 64), dtype=np.uint8)
    base[:, :32] = 100
    base[:, 32:] = 110
    shifted = base + 50

    base_records = _record_values(frequency_records(base, pixel_size_cm=1.0))
    shifted_records = _record_values(frequency_records(shifted, pixel_size_cm=1.0))

    assert np.isclose(
        base_records["wl75cm_mean_power"],
        shifted_records["wl75cm_mean_power"],
    )


def test_tamura_does_not_compare_opposite_image_boundaries():
    source = inspect.getsource(structural_scale.tamura_records)

    assert "np.roll" not in source


def test_wavelet_effective_texture_scale_name_aligns_across_gsd():
    rng = np.random.default_rng(17)
    image = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)

    fine = compute_rgb_structural_features(
        image, pixel_size_cm=0.55, cluster_max_pixels=400
    )
    coarse = compute_rgb_structural_features(
        image, pixel_size_cm=2.0, cluster_max_pixels=400
    )

    fine_name = "wavelet_grayscale_adaptive_effective_texture_scale_cm"
    coarse_name = "wavelet_grayscale_adaptive_effective_texture_scale_cm"

    assert fine_name in fine
    assert coarse_name in coarse
    assert fine_name in coarse
    assert coarse_name in fine
    assert np.isfinite(fine[fine_name])
    assert np.isfinite(coarse[coarse_name])


def test_lbp_texture_ignores_masked_non_grass_codes():
    y, x = np.indices((32, 32))
    mask = np.zeros((32, 32), dtype=bool)
    mask[4:28, 4:28] = True

    green = ((x * 3 + y * 2) % 100).astype(np.float32) / 255.0 + 0.20
    red = ((x * 5 + y * 7) % 80).astype(np.float32) / 255.0 + 0.15
    red_edge = ((x * 2 + y * 11) % 90).astype(np.float32) / 255.0 + 0.35
    nir = ((x * 13 + y * 3) % 100).astype(np.float32) / 255.0 + 0.55
    image_a = np.stack((green, red, red_edge, nir), axis=2).astype(np.float32)

    image_b = image_a.copy()
    image_b[~mask] = np.array([0.95, 0.05, 0.10, 0.02], dtype=np.float32)

    features_a = compute_ms_structural_features(
        image_a, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )
    features_b = compute_ms_structural_features(
        image_b, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )

    lbp_names = _dynamic_names(features_a, ("lbp_",))
    assert lbp_names
    for name in lbp_names:
        assert np.isclose(features_a[name], features_b[name], equal_nan=True), name


def test_eroded_mask_texture_families_return_nan_without_interior_pixels():
    rng = np.random.default_rng(123)
    rgb = rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8)
    ms = rng.random((40, 40, 4), dtype=np.float32)
    mask = np.zeros((40, 40), dtype=bool)
    mask[20, 20] = True

    rgb_features = compute_rgb_structural_features(
        rgb, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )
    ms_features = compute_ms_structural_features(
        ms, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )

    prefixes = ("edge_", "gabor_", "tamura_")
    checked = 0
    for features in (rgb_features, ms_features):
        for name in _dynamic_names(features, prefixes):
            checked += 1
            assert np.isnan(features[name]), name
    assert checked > 0


def test_spatial_lag_autocorr_ignores_masked_non_grass_pairs():
    y, x = np.indices((40, 40))
    mask = np.zeros((40, 40), dtype=bool)
    mask[6:34, 6:34] = True

    grass = ((x * 4 + y * 9) % 180 + 40).astype(np.uint8)
    image_a = np.zeros((40, 40, 3), dtype=np.uint8)
    image_a[:, :, 0] = grass
    image_a[:, :, 1] = grass
    image_a[:, :, 2] = grass

    image_b = image_a.copy()
    image_b[~mask] = np.array([0, 255, 255], dtype=np.uint8)

    rgb_a = compute_rgb_structural_features(
        image_a, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )
    rgb_b = compute_rgb_structural_features(
        image_b, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )

    green = ((x * 3 + y * 2) % 100).astype(np.float32) / 255.0 + 0.20
    red = ((x * 5 + y * 7) % 80).astype(np.float32) / 255.0 + 0.15
    red_edge = ((x * 2 + y * 11) % 90).astype(np.float32) / 255.0 + 0.35
    nir = ((x * 13 + y * 3) % 100).astype(np.float32) / 255.0 + 0.55
    ms_a = np.stack((green, red, red_edge, nir), axis=2).astype(np.float32)
    ms_b = ms_a.copy()
    ms_b[~mask] = np.array([0.95, 0.05, 0.10, 0.02], dtype=np.float32)

    ms_features_a = compute_ms_structural_features(
        ms_a, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )
    ms_features_b = compute_ms_structural_features(
        ms_b, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )

    checked = 0
    for features_a, features_b in ((rgb_a, rgb_b), (ms_features_a, ms_features_b)):
        for name in _dynamic_names(features_a, ("spatial_lag_autocorr_",)):
            checked += 1
            assert np.isclose(features_a[name], features_b[name], equal_nan=True), name
    assert checked > 0


def test_density_families_ignore_masked_non_grass_pixels():
    y, x = np.indices((48, 48))
    mask = np.zeros((48, 48), dtype=bool)
    mask[8:40, 8:40] = True

    grass = ((x * 4 + y * 9) % 180 + 40).astype(np.uint8)
    image_a = np.zeros((48, 48, 3), dtype=np.uint8)
    image_a[:, :, 0] = grass
    image_a[:, :, 1] = grass
    image_a[:, :, 2] = grass
    image_b = image_a.copy()
    image_b[~mask] = np.array([255, 0, 255], dtype=np.uint8)

    rgb_a = compute_rgb_structural_features(
        image_a, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )
    rgb_b = compute_rgb_structural_features(
        image_b, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )

    green = ((x * 3 + y * 2) % 100).astype(np.float32) / 255.0 + 0.20
    red = ((x * 5 + y * 7) % 80).astype(np.float32) / 255.0 + 0.15
    red_edge = ((x * 2 + y * 11) % 90).astype(np.float32) / 255.0 + 0.35
    nir = ((x * 13 + y * 3) % 100).astype(np.float32) / 255.0 + 0.55
    ms_a = np.stack((green, red, red_edge, nir), axis=2).astype(np.float32)
    ms_b = ms_a.copy()
    ms_b[~mask] = np.array([0.95, 0.05, 0.10, 0.02], dtype=np.float32)

    ms_features_a = compute_ms_structural_features(
        ms_a, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )
    ms_features_b = compute_ms_structural_features(
        ms_b, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )

    prefixes = ("density_", "quantile_patch_density_")
    checked = 0
    for features_a, features_b in ((rgb_a, rgb_b), (ms_features_a, ms_features_b)):
        for name in _dynamic_names(features_a, prefixes):
            checked += 1
            assert np.isclose(features_a[name], features_b[name], equal_nan=True), name
    assert checked > 0


def test_uniformity_families_ignore_masked_non_grass_pixels():
    y, x = np.indices((48, 48))
    mask = np.zeros((48, 48), dtype=bool)
    mask[8:40, 8:40] = True

    grass = ((x * 4 + y * 9) % 180 + 40).astype(np.uint8)
    image_a = np.zeros((48, 48, 3), dtype=np.uint8)
    image_a[:, :, 0] = grass
    image_a[:, :, 1] = ((grass.astype(np.uint16) + 30) % 255).astype(np.uint8)
    image_a[:, :, 2] = ((grass.astype(np.uint16) + 80) % 255).astype(np.uint8)
    image_b = image_a.copy()
    image_b[~mask] = np.array([255, 0, 255], dtype=np.uint8)

    rgb_a = compute_rgb_structural_features(
        image_a, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )
    rgb_b = compute_rgb_structural_features(
        image_b, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )

    green = ((x * 3 + y * 2) % 100).astype(np.float32) / 255.0 + 0.20
    red = ((x * 5 + y * 7) % 80).astype(np.float32) / 255.0 + 0.15
    red_edge = ((x * 2 + y * 11) % 90).astype(np.float32) / 255.0 + 0.35
    nir = ((x * 13 + y * 3) % 100).astype(np.float32) / 255.0 + 0.55
    ms_a = np.stack((green, red, red_edge, nir), axis=2).astype(np.float32)
    ms_b = ms_a.copy()
    ms_b[~mask] = np.array([0.95, 0.05, 0.10, 0.02], dtype=np.float32)

    ms_features_a = compute_ms_structural_features(
        ms_a, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )
    ms_features_b = compute_ms_structural_features(
        ms_b, pixel_size_cm=1.0, cluster_max_pixels=400, valid_mask=mask
    )

    prefixes = ("grid_uniformity_", "cluster_uniformity_")
    checked = 0
    for features_a, features_b in ((rgb_a, rgb_b), (ms_features_a, ms_features_b)):
        for name in _dynamic_names(features_a, prefixes):
            checked += 1
            assert np.isclose(features_a[name], features_b[name], equal_nan=True), name
    assert checked > 0


def test_structural_names_are_canonical_for_main_outputs():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, :, 1] = np.arange(32, dtype=np.uint8)[None, :] * 4

    both = compute_rgb_structural_features(
        image, pixel_size_cm=0.55, scale_basis="both"
    )
    no_gsd = compute_rgb_structural_features(
        image, pixel_size_cm=None, scale_basis="both"
    )

    both_names = set(both)
    no_gsd_names = set(no_gsd)
    assert both_names == no_gsd_names
    assert any(name.startswith("gabor_grayscale_wl8px_") for name in both_names)
    assert any("_d1px_w3px_" in name for name in both if name.startswith("glcm_"))
    assert any("_adaptive_" in name for name in both_names)
    assert not any(
        "_gsd" in name or "method_native" in name for name in both_names | no_gsd_names
    )
