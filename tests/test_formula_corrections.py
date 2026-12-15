import cv2
import numpy as np

from turf_cv.features import (
    compute_ms_index_features,
    compute_rgb_first_order_features,
    compute_rgb_index_features,
    compute_rgb_structural_features,
)
from turf_cv.features.segmentation import (
    compute_ms_segmentation_features,
    compute_rgb_segmentation_features,
)
from turf_cv.features.structural.representations import rgb_layers
from turf_cv.schema import build_feature_plan


def _standardized_difference(
    values: np.ndarray, low: np.ndarray, high: np.ndarray
) -> float:
    low_values = values[low].astype(np.float32)
    high_values = values[high].astype(np.float32)
    difference = float(np.mean(high_values) - np.mean(low_values))
    pooled = float(np.sqrt((np.var(high_values) + np.var(low_values)) / 2.0))
    return difference / pooled if pooled > 0 else float("nan")


def test_rgb_indices_include_normalized_and_raw_excess_red_blue_variants():
    image = np.array([[[10, 40, 80]]], dtype=np.uint8)

    features = compute_rgb_index_features(image)

    # BGR [10, 40, 80] -> RGB R=80, G=40, B=10.
    total = 80.0 + 40.0 + 10.0 + 1e-6
    assert np.isclose(features["idx_exr_mean"], 1.4 * (80.0 / total) - (40.0 / total))
    assert np.isclose(
        features["idx_exg_chromatic_mean"],
        2 * (40.0 / total) - (80.0 / total) - (10.0 / total),
    )
    assert np.isclose(
        features["idx_exgr_chromatic_mean"],
        features["idx_exg_chromatic_mean"] - features["idx_exr_mean"],
    )
    assert np.isclose(features["idx_exb_mean"], 1.4 * (10.0 / total) - (40.0 / total))
    assert np.isclose(features["idx_exr_raw_mean"], 1.4 * 80.0 - 40.0)
    assert np.isclose(features["idx_exb_raw_mean"], 1.4 * 10.0 - 40.0)


def test_rgb_first_order_includes_circular_hue_summaries():
    image = np.array([[[0, 0, 255], [0, 20, 255]]], dtype=np.uint8)

    features = compute_rgb_first_order_features(image)

    assert "hsv_h_circular_mean_deg" in features
    assert "hsv_h_circular_resultant_length" in features
    assert "hsv_h_circular_std_deg" in features
    assert np.isfinite(features["hsv_h_circular_mean_deg"])
    assert not any(
        key.startswith("hsv_h_")
        and key
        not in {
            "hsv_h_circular_mean_deg",
            "hsv_h_circular_resultant_length",
            "hsv_h_circular_variance",
            "hsv_h_circular_std_deg",
            "hsv_h_circular_entropy",
        }
        for key in features
    )


def test_circular_hue_wraparound_mean_stays_near_boundary():
    hsv = np.array([[[0, 255, 255], [179, 255, 255]]], dtype=np.uint8)

    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    features = compute_rgb_first_order_features(image)
    mean = features["hsv_h_circular_mean_deg"]

    assert mean <= 2.0 or mean >= 358.0
    assert features["hsv_h_circular_resultant_length"] > 0.99


def test_low_saturation_pixels_have_near_zero_hue_components():
    hsv = np.array([[[0, 0, 128], [90, 2, 200]]], dtype=np.uint8)

    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    layers = rgb_layers(image, channel_order="bgr")

    assert np.all(np.abs(layers["hue_sat_cos"]) < 0.02)
    assert np.all(np.abs(layers["hue_sat_sin"]) < 0.02)


def test_hue_wraparound_split_does_not_create_artificial_structural_edge():
    hsv = np.zeros((32, 32, 3), dtype=np.uint8)
    hsv[:, :16] = np.array([0, 255, 255], dtype=np.uint8)
    hsv[:, 16:] = np.array([179, 255, 255], dtype=np.uint8)

    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    features = compute_rgb_structural_features(
        image,
        pixel_size_cm=1.0,
        cluster_max_pixels=400,
        families=("edge",),
        feature_profile="extended",
    )

    assert features["edge_hue_cos_smooth1px_sobel_mean"] == 0.0
    assert features["edge_hue_sin_smooth1px_sobel_mean"] < 2.0


def test_edge_sobel_uses_fixed_scale_without_percentile_stretching():
    low_contrast = np.zeros((32, 32, 3), dtype=np.uint8)
    low_contrast[:, :16] = 100
    low_contrast[:, 16:] = 110
    high_contrast = np.zeros((32, 32, 3), dtype=np.uint8)
    high_contrast[:, :16] = 50
    high_contrast[:, 16:] = 200

    low = compute_rgb_structural_features(
        low_contrast,
        pixel_size_cm=1.0,
        families=("edge",),
        feature_profile="extended",
        cluster_max_pixels=100,
    )
    high = compute_rgb_structural_features(
        high_contrast,
        pixel_size_cm=1.0,
        families=("edge",),
        feature_profile="extended",
        cluster_max_pixels=100,
    )

    assert low["edge_grayscale_smooth1px_sobel_mean"] > 0.0
    assert (
        high["edge_grayscale_smooth1px_sobel_mean"]
        > low["edge_grayscale_smooth1px_sobel_mean"] * 10.0
    )


def test_missing_gsd_keeps_pixel_edge_and_nans_physical_edge_scales():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, :16] = 80
    image[:, 16:] = 180

    features = compute_rgb_structural_features(
        image,
        pixel_size_cm=None,
        families=("edge",),
        feature_profile="extended",
        cluster_max_pixels=100,
    )

    assert np.isfinite(features["edge_grayscale_smooth1px_sobel_mean"])
    assert np.isnan(features["edge_grayscale_smooth2p5cm_sobel_mean"])
    assert np.isnan(features["edge_grayscale_smooth5cm_sobel_mean"])
    assert np.isnan(features["edge_grayscale_smooth15cm_sobel_mean"])


def test_ms_indices_include_safe_savi_and_both_osavi_conventions():
    image = np.array([[[0.2, 0.3, 0.4, 0.8]]], dtype=np.float32)

    features = compute_ms_index_features(image)

    savi = 1.5 * (0.8 - 0.3) / (0.8 + 0.3 + 0.5)
    osavi = (0.8 - 0.3) / (0.8 + 0.3 + 0.16)
    assert np.isclose(features["savi_mean"], savi)
    assert np.isclose(features["osavi_mean"], osavi)
    assert np.isclose(features["osavi_gain_mean"], 1.16 * osavi)


def test_segmentation_percent_and_balance_score_names_are_explicit():
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :2] = np.array([20, 60, 20], dtype=np.uint8)
    image[:, 2:] = np.array([120, 220, 120], dtype=np.uint8)

    features, _mask, _dgci = compute_rgb_segmentation_features(image)

    assert "seg_rgb_low_side_percent" in features
    assert "seg_rgb_high_side_percent" in features
    assert "seg_rgb_lab_balance_score" in features


def test_rgb_segmentation_partition_contrasts_use_candidate_groups():
    hsv = np.zeros((4, 4, 3), dtype=np.uint8)
    for row, value in enumerate((90, 105, 120, 135)):
        hsv[row, :2] = np.array([20, 100, value], dtype=np.uint8)
        hsv[row, 2:] = np.array([60, 220, value + 70], dtype=np.uint8)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    features, candidate_mask, dgci = compute_rgb_segmentation_features(image)
    low = ~candidate_mask
    high = candidate_mask
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)

    assert np.isclose(features["seg_rgb_dgci_low_mean"], float(np.mean(dgci[low])))
    assert np.isclose(features["seg_rgb_dgci_high_mean"], float(np.mean(dgci[high])))
    assert np.isclose(
        features["seg_rgb_dgci_difference"],
        float(np.mean(dgci[high]) - np.mean(dgci[low])),
    )
    assert np.isclose(
        features["seg_rgb_grayscale_standardized_difference"],
        _standardized_difference(gray, low, high),
    )
    assert np.isclose(
        features["seg_rgb_saturation_difference"],
        float(np.mean(saturation[high]) - np.mean(saturation[low])),
    )


def test_rgb_segmentation_hue_distance_is_circular_and_saturation_weighted():
    hsv = np.zeros((4, 4, 3), dtype=np.uint8)
    hsv[:, :2] = np.array([0, 255, 120], dtype=np.uint8)
    hsv[:, 2:] = np.array([179, 255, 220], dtype=np.uint8)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    features, _candidate_mask, _dgci = compute_rgb_segmentation_features(image)

    assert features["seg_rgb_hue_circular_distance_deg"] <= 2.5

    hsv[:, :2] = np.array([0, 0, 120], dtype=np.uint8)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    low_sat_features, _candidate_mask, _dgci = compute_rgb_segmentation_features(image)

    assert np.isnan(low_sat_features["seg_rgb_hue_low_circular_mean_deg"]) or np.isnan(
        low_sat_features["seg_rgb_hue_high_circular_mean_deg"]
    )


def test_ms_segmentation_partition_contrasts_and_band_components():
    image = np.zeros((4, 4, 4), dtype=np.float32)
    for row, offset in enumerate((0.00, 0.01, 0.02, 0.03)):
        image[row, :2] = np.array(
            [0.18 + offset, 0.34, 0.28 + offset, 0.42 + offset], dtype=np.float32
        )
        image[row, 2:] = np.array(
            [0.32 + offset, 0.18, 0.52 + offset, 0.86 + offset], dtype=np.float32
        )

    features, candidate_mask, ndvi = compute_ms_segmentation_features(image)
    low = ~candidate_mask
    high = candidate_mask
    red_edge = image[:, :, 2]
    nir = image[:, :, 3]
    ndre = (nir - red_edge) / (nir + red_edge + 1e-6)
    mean_intensity = np.nanmean(image, axis=2)

    assert np.isclose(features["seg_ms_ndvi_low_mean"], float(np.mean(ndvi[low])))
    assert np.isclose(features["seg_ms_ndvi_high_mean"], float(np.mean(ndvi[high])))
    assert np.isclose(
        features["seg_ms_ndvi_difference"],
        float(np.mean(ndvi[high]) - np.mean(ndvi[low])),
    )
    assert np.isclose(
        features["seg_ms_ndre_standardized_difference"],
        _standardized_difference(ndre, low, high),
    )
    assert np.isclose(
        features["seg_ms_mean_intensity_difference"],
        float(np.mean(mean_intensity[high]) - np.mean(mean_intensity[low])),
    )

    components = np.array(
        [
            features["seg_ms_green_standardized_difference"],
            features["seg_ms_red_standardized_difference"],
            features["seg_ms_red_edge_standardized_difference"],
            features["seg_ms_nir_standardized_difference"],
        ]
    )
    assert np.isclose(
        float(np.sqrt(np.sum(components**2))), features["seg_ms_spectral_distance"]
    )


def test_segmentation_standardized_difference_is_nan_for_zero_pooled_variance():
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :2] = np.array([20, 60, 20], dtype=np.uint8)
    image[:, 2:] = np.array([120, 220, 120], dtype=np.uint8)

    features, _candidate_mask, _dgci = compute_rgb_segmentation_features(image)

    assert np.isnan(features["seg_rgb_grayscale_standardized_difference"])


def test_generated_schemas_do_not_include_linear_hue_or_hue_ratio_features():
    plan = build_feature_plan(
        sensor="rgb", profile="extended", pixel_size_cm=0.55, image_shape=(40, 40)
    )

    forbidden = (
        "hsv_h_mean",
        "hsv_h_trimmed_mean",
        "hsv_s_over_h",
        "hsv_v_over_h",
        "hsv_h_over_s",
        "hsv_h_over_v",
        "hsv_sh_diff",
        "hsv_vh_diff",
        "hsv_nshd",
        "hsv_nvhd",
        "structural_glcm_hue_gsd",
        "structural_edge_hue_gsd",
    )
    assert not any(
        any(token in name for token in forbidden) for name in plan.canonical_names
    )
    assert any("rgb_structural_glcm_hue_cos_" in name for name in plan.canonical_names)
    assert any("rgb_structural_glcm_hue_sin_" in name for name in plan.canonical_names)
    assert any("rgb_structural_density_dgci_" in name for name in plan.canonical_names)


def test_missing_gsd_keeps_fixed_pixel_structural_and_nans_physical_outputs():
    image = np.random.default_rng(3).integers(0, 255, size=(32, 32, 3), dtype=np.uint8)

    features = compute_rgb_structural_features(
        image,
        pixel_size_cm=None,
        feature_profile="extended",
        cluster_max_pixels=100,
    )

    assert np.isfinite(features["glcm_grayscale_d1px_w3px_entropy"])
    assert np.isfinite(features["glcm_grayscale_global_entropy"])
    assert np.isnan(features["glcm_grayscale_w2p5cm_entropy"])
    assert np.isnan(features["density_grayscale_global_blob_density_per_m2"])
    assert not any(name.startswith("feature_status_") for name in features)


def test_nominal_gsd_fallback_uses_configured_physical_scale():
    image = np.random.default_rng(4).integers(0, 255, size=(32, 32, 3), dtype=np.uint8)

    features = compute_rgb_structural_features(
        image,
        pixel_size_cm=2.5,
        feature_profile="minimal",
        cluster_max_pixels=100,
    )

    assert "glcm_dgci_global_entropy" in features
    assert "glcm_dgci_w40cm_entropy" in features
    assert "glcm_dgci_d1px_w3px_entropy" not in features
    assert "feature_status_rgb_structural_physical_scale" not in features
