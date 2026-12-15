from pathlib import Path

import pandas as pd

from turf_cv.export import (
    pair_sensor_rows,
    write_combined_mode_rows,
    write_combined_rows,
    write_diagnostic_rows,
    write_embedding_rows,
    write_paired_rows,
)
from turf_cv.schema import build_feature_plan

ROOT = Path(__file__).resolve().parents[1]
PROFILE_OUTPUT_DIR = ROOT / "outputs" / "test_feature_profiles"


def test_feature_plan_profile_hierarchy_for_rgb_and_ms():
    for sensor in ("rgb", "ms"):
        minimal = set(
            build_feature_plan(
                sensor=sensor,
                profile="minimal",
                pixel_size_cm=0.55,
                image_shape=(40, 40),
            ).canonical_names
        )
        core = set(
            build_feature_plan(
                sensor=sensor, profile="core", pixel_size_cm=0.55, image_shape=(40, 40)
            ).canonical_names
        )
        extended = set(
            build_feature_plan(
                sensor=sensor,
                profile="extended",
                pixel_size_cm=0.55,
                image_shape=(40, 40),
            ).canonical_names
        )

        assert minimal < core < extended


def test_minimal_plan_uses_single_sensor_prefixes():
    rgb = set(
        build_feature_plan(
            sensor="rgb", profile="minimal", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )
    ms = set(
        build_feature_plan(
            sensor="ms", profile="minimal", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )

    assert "metadata_rgb_image_width" not in rgb
    assert "metadata_rgb_image_height" not in rgb
    assert "metadata_ms_image_width" not in ms
    assert "metadata_ms_image_height" not in ms
    assert "rgb_first_order_red_mean" in rgb
    assert "rgb_first_order_green_mean" in rgb
    assert "rgb_first_order_blue_mean" in rgb
    assert "rgb_indices_rgb_vegetation_index_mean" in rgb
    assert "rgb_indices_dgci_mean" in rgb
    assert "rgb_segmentation_gate_high_side_percent" in rgb
    assert "rgb_segmentation_gate_hue_circular_distance_deg" in rgb
    assert "ms_first_order_green_mean" in ms
    assert "ms_first_order_red_mean" in ms
    assert "ms_first_order_red_edge_mean" in ms
    assert "ms_first_order_nir_mean" in ms
    assert "ms_indices_ndvi_mean" in ms
    assert "ms_segmentation_gate_high_side_percent" in ms
    assert "ms_segmentation_gate_spectral_distance" in ms
    assert all(
        name.startswith("rgb_") for name in rgb if not name.startswith("metadata_")
    )
    assert all(
        name.startswith("ms_") for name in ms if not name.startswith("metadata_")
    )


def test_minimal_plan_includes_curated_structural_features():
    rgb = set(
        build_feature_plan(
            sensor="rgb", profile="minimal", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )
    ms = set(
        build_feature_plan(
            sensor="ms", profile="minimal", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )

    expected_rgb = {
        "rgb_structural_glcm_dgci_global_entropy",
        "rgb_structural_glcm_dgci_w40cm_entropy",
        "rgb_structural_cluster_uniformity_rgb_lab_global_centroid_effective_rank",
        "rgb_structural_tamura_dgci_adaptive_response_mean",
        "rgb_structural_edge_dgci_smooth1px_sobel_mean",
        "rgb_structural_edge_dgci_smooth2p5cm_sobel_mean",
        "rgb_structural_grid_uniformity_dgci_cell2p5cm_cell_mean_std",
    }
    expected_ms = {
        name.replace("rgb_structural_", "ms_structural_")
        .replace("_dgci_", "_ndvi_")
        .replace("_rgb_lab_", "_ms_bands_")
        for name in expected_rgb
    }

    assert {name for name in rgb if name.startswith("rgb_structural_")} == expected_rgb
    assert {name for name in ms if name.startswith("ms_structural_")} == expected_ms
    assert not any(
        "_hue_" in name or "_rgbvi_" in name
        for name in rgb
        if name.startswith("rgb_structural_")
    )
    assert not any(
        "_ms_spectral_angle_" in name or "_ms_grayscale_" in name
        for name in ms
        if name.startswith("ms_structural_")
    )
    assert "rgb_structural_density_dgci_global_blob_area_mean_cm2" not in rgb
    assert "ms_structural_density_ndvi_global_blob_area_mean_cm2" not in ms
    assert "rgb_structural_density_dgci_global_effective_blob_density_per_m2" not in rgb
    assert "ms_structural_density_ndvi_global_effective_blob_density_per_m2" not in ms


def test_segmentation_partition_contrasts_are_profile_scoped():
    rgb_minimal = set(
        build_feature_plan(
            sensor="rgb", profile="minimal", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )
    rgb_core = set(
        build_feature_plan(
            sensor="rgb", profile="core", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )
    rgb_extended = set(
        build_feature_plan(
            sensor="rgb", profile="extended", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )
    ms_minimal = set(
        build_feature_plan(
            sensor="ms", profile="minimal", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )
    ms_core = set(
        build_feature_plan(
            sensor="ms", profile="core", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )
    ms_extended = set(
        build_feature_plan(
            sensor="ms", profile="extended", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )

    assert "rgb_segmentation_gate_dgci_difference" not in rgb_minimal
    assert "rgb_segmentation_gate_dgci_difference" not in rgb_core
    assert "rgb_segmentation_gate_dgci_low_mean" not in rgb_core
    assert "rgb_segmentation_gate_dgci_low_mean" in rgb_extended
    assert "rgb_segmentation_gate_hue_circular_distance_deg" in rgb_minimal
    assert "rgb_segmentation_gate_lab_delta_e" in rgb_core
    assert "ms_segmentation_gate_spectral_distance" in ms_minimal
    assert "rgb_segmentation_gate_hue_low_circular_mean_deg" in rgb_extended

    assert "ms_segmentation_gate_ndvi_difference" not in ms_minimal
    assert "ms_segmentation_gate_ndvi_difference" not in ms_core
    assert "ms_segmentation_gate_ndvi_low_mean" not in ms_core
    assert "ms_segmentation_gate_ndvi_low_mean" in ms_extended
    assert "ms_segmentation_gate_ndvi_standardized_difference" in ms_core
    assert "ms_segmentation_gate_nir_standardized_difference" in ms_core


def test_core_plan_uses_mean_summaries_for_first_order_and_indices():
    rgb_core = set(
        build_feature_plan(
            sensor="rgb", profile="core", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )
    ms_core = set(
        build_feature_plan(
            sensor="ms", profile="core", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )

    assert "rgb_first_order_hsv_saturation_mean" in rgb_core
    assert "rgb_first_order_hsv_value_mean" in rgb_core
    assert "rgb_first_order_hsv_h_circular_mean_deg" in rgb_core
    assert "rgb_first_order_lab_lightness_mean" in rgb_core
    assert "rgb_first_order_lab_a_mean" in rgb_core
    assert "rgb_first_order_lab_b_mean" in rgb_core
    assert "rgb_first_order_green_trimmed_mean" not in rgb_core
    assert "rgb_indices_green_leaf_index_mean" in rgb_core
    assert "rgb_indices_green_leaf_index_trimmed_mean" not in rgb_core
    assert "rgb_indices_mean_channel_green_leaf_index" not in rgb_core

    assert "ms_first_order_gray_mean" in ms_core
    assert "ms_first_order_nir_mean" in ms_core
    assert "ms_first_order_nir_trimmed_mean" not in ms_core
    assert "ms_indices_ndre_mean" in ms_core
    assert "ms_indices_ndre_trimmed_mean" not in ms_core
    assert "ms_indices_mean_band_ndre" not in ms_core


def test_core_plan_includes_curated_structural_additions():
    rgb_core = set(
        build_feature_plan(
            sensor="rgb", profile="core", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )
    ms_core = set(
        build_feature_plan(
            sensor="ms", profile="core", pixel_size_cm=0.55, image_shape=(40, 40)
        ).canonical_names
    )

    expected_rgb = {
        "rgb_structural_glcm_hue_cos_global_entropy",
        "rgb_structural_glcm_hue_cos_w15cm_entropy",
        "rgb_structural_tamura_hue_cos_adaptive_response_mean",
        "rgb_structural_grid_uniformity_hue_cos_cell15cm_cell_mean_std",
        "rgb_structural_grid_uniformity_hue_cos_cell40cm_cell_mean_std",
        "rgb_structural_spatial_lag_autocorr_hue_cos_lag1px_lag_moran_i",
        "rgb_structural_lbp_dgci_r1px_entropy",
        "rgb_structural_lbp_dgci_r5cm_entropy",
        "rgb_structural_gabor_dgci_wl8px_energy_mean",
        "rgb_structural_glcm_dgci_d1px_w3px_correlation",
        "rgb_structural_glcm_dgci_global_correlation",
    }
    expected_ms = {
        "ms_structural_lbp_ndvi_r1px_entropy",
        "ms_structural_lbp_ndvi_r5cm_entropy",
        "ms_structural_gabor_ndvi_wl8px_energy_mean",
        "ms_structural_glcm_ndvi_d1px_w3px_correlation",
        "ms_structural_glcm_ndvi_global_correlation",
    }

    assert expected_rgb <= rgb_core
    assert expected_ms <= ms_core
    assert "rgb_structural_density_dgci_global_blob_area_mean_cm2" in rgb_core
    assert "ms_structural_density_ndvi_global_blob_area_mean_cm2" in ms_core
    assert (
        "rgb_structural_wavelet_dgci_adaptive_effective_texture_scale_cm"
        not in rgb_core
    )
    assert "rgb_structural_frequency_dgci_adaptive_peak_wavelength_cm" not in rgb_core
    assert (
        "rgb_structural_quantile_patch_density_dgci_global_component_area_mean_cm2"
        not in rgb_core
    )
    assert "rgb_structural_glcm_grayscale_global_entropy" in rgb_core
    assert "rgb_structural_edge_grayscale_smooth1px_sobel_mean" in rgb_core
    assert "rgb_structural_lbp_grayscale_r1px_entropy" in rgb_core
    assert "rgb_structural_gabor_grayscale_wl8px_energy_mean" in rgb_core
    assert "rgb_structural_tamura_grayscale_adaptive_response_mean" in rgb_core
    assert "ms_structural_glcm_ms_grayscale_global_entropy" in ms_core
    assert "ms_structural_edge_ms_grayscale_smooth1px_sobel_mean" in ms_core
    assert "ms_structural_lbp_ms_grayscale_r1px_entropy" in ms_core
    assert "ms_structural_gabor_ms_grayscale_wl8px_energy_mean" in ms_core
    assert "ms_structural_tamura_ms_grayscale_adaptive_response_mean" in ms_core
    assert (
        "ms_structural_spatial_lag_autocorr_ms_grayscale_lag1px_lag_moran_i" in ms_core
    )
    assert not any(
        "_ms_spectral_angle_" in name
        for name in ms_core
        if name.startswith("ms_structural_")
    )
    assert not any(
        "_rgbvi_" in name for name in rgb_core if name.startswith("rgb_structural_")
    )


def test_feature_csv_omits_metadata_by_default():
    output_path = PROFILE_OUTPUT_DIR / "metadata_omitted.csv"
    rows = [
        {
            "file_name": "plot_a.tif",
            "metadata_rgb_image_path": "raw/plot_a.tif",
            "metadata_rgb_image_width": 100,
            "metadata_rgb_image_height": 80,
            "metadata_rgb_gsd_cm_per_px": 0.55,
            "rgb_indices_dgci_mean": 0.42,
        }
    ]

    write_combined_rows(rows, output_path, feature_profile="minimal")

    df = pd.read_csv(output_path)
    assert "rgb_indices_dgci_mean" in df.columns
    assert not any(column.startswith("metadata_") for column in df.columns)


def test_feature_csv_can_include_metadata_at_front():
    output_path = PROFILE_OUTPUT_DIR / "metadata_included.csv"
    rows = [
        {
            "file_name": "plot_a.tif",
            "metadata_rgb_image_path": "raw/plot_a.tif",
            "metadata_rgb_image_name": "plot_a.tif",
            "metadata_rgb_image_extension": ".tif",
            "metadata_rgb_image_width": 100,
            "metadata_rgb_image_height": 80,
            "metadata_rgb_gsd_cm_per_px": 0.55,
            "rgb_indices_dgci_mean": 0.42,
        }
    ]

    write_combined_rows(
        rows, output_path, feature_profile="minimal", include_metadata=True
    )

    df = pd.read_csv(output_path)
    assert list(df.columns[:4]) == [
        "file_name",
        "metadata_rgb_image_path",
        "metadata_rgb_image_name",
        "metadata_rgb_image_extension",
    ]
    assert "metadata_rgb_image_width" not in df.columns
    assert "metadata_rgb_image_height" not in df.columns
    assert "metadata_rgb_gsd_cm_per_px" not in df.columns
    assert "rgb_indices_dgci_mean" in df.columns


def test_non_minimal_feature_csv_can_include_full_metadata():
    output_path = PROFILE_OUTPUT_DIR / "metadata_included_core.csv"
    rows = [
        {
            "file_name": "plot_a.tif",
            "metadata_rgb_image_path": "raw/plot_a.tif",
            "metadata_rgb_image_name": "plot_a.tif",
            "metadata_rgb_image_width": 100,
            "metadata_rgb_image_height": 80,
            "metadata_rgb_gsd_cm_per_px": 0.55,
            "rgb_indices_dgci_mean": 0.42,
        }
    ]

    write_combined_rows(
        rows, output_path, feature_profile="core", include_metadata=True
    )

    df = pd.read_csv(output_path)
    assert "metadata_rgb_image_path" in df.columns
    assert "metadata_rgb_image_name" in df.columns
    assert "metadata_rgb_image_width" in df.columns
    assert "metadata_rgb_image_height" in df.columns
    assert "metadata_rgb_gsd_cm_per_px" in df.columns
    assert "rgb_indices_dgci_mean" in df.columns


def test_feature_csv_omits_diagnostics_by_default():
    output_path = PROFILE_OUTPUT_DIR / "diagnostics_omitted.csv"
    rows = [
        {
            "file_name": "plot_a.tif",
            "metadata_rgb_image_width": 100,
            "metadata_rgb_image_height": 80,
            "metadata_rgb_gsd_cm_per_px": 0.55,
            "metadata_rgb_gsd_source": "metadata",
            "feature_status_rgb_segmentation": "ok",
            "rgb_indices_dgci_mean": 0.42,
            "rgb_structural_frequency_grayscale_wl75cm_bin_count": 12,
            "rgb_structural_grid_uniformity_dgci_cell15cm_n_cells_used": 18,
        }
    ]

    write_combined_rows(rows, output_path, feature_profile="minimal")

    df = pd.read_csv(output_path)
    assert "rgb_indices_dgci_mean" in df.columns
    assert "metadata_rgb_gsd_source" not in df.columns
    assert "feature_status_rgb_segmentation" not in df.columns
    assert "rgb_structural_frequency_grayscale_wl75cm_bin_count" not in df.columns


def test_feature_csv_does_not_include_diagnostics_when_requested_elsewhere():
    output_path = PROFILE_OUTPUT_DIR / "diagnostics_not_in_features.csv"
    rows = [
        {
            "file_name": "plot_a.tif",
            "metadata_rgb_image_width": 100,
            "metadata_rgb_image_height": 80,
            "metadata_rgb_gsd_cm_per_px": 0.55,
            "metadata_rgb_gsd_source": "metadata",
            "feature_status_rgb_segmentation": "ok",
            "rgb_indices_dgci_mean": 0.42,
            "rgb_structural_frequency_grayscale_wl75cm_bin_count": 12,
            "rgb_structural_grid_uniformity_dgci_cell15cm_n_cells_used": 18,
        }
    ]

    write_combined_rows(rows, output_path, feature_profile="minimal")

    df = pd.read_csv(output_path)
    assert "metadata_rgb_gsd_source" not in df.columns
    assert "feature_status_rgb_segmentation" not in df.columns
    assert "rgb_structural_frequency_grayscale_wl75cm_bin_count" not in df.columns
    assert "rgb_indices_dgci_mean" in df.columns


def test_diagnostic_csv_contains_only_diagnostics():
    output_path = PROFILE_OUTPUT_DIR / "diagnostics.csv"
    rows = [
        {
            "file_name": "plot_a.tif",
            "metadata_rgb_image_width": 100,
            "metadata_rgb_image_height": 80,
            "metadata_rgb_gsd_cm_per_px": 0.55,
            "metadata_rgb_gsd_source": "metadata",
            "feature_status_rgb_segmentation": "ok",
            "rgb_indices_dgci_mean": 0.42,
            "rgb_structural_frequency_grayscale_wl75cm_bin_count": 12,
            "rgb_structural_grid_uniformity_dgci_cell15cm_n_cells_used": 18,
        }
    ]

    write_diagnostic_rows(rows, output_path)

    df = pd.read_csv(output_path)
    assert "file_name" in df.columns
    assert "metadata_rgb_gsd_source" in df.columns
    assert "feature_status_rgb_segmentation" in df.columns
    assert "rgb_structural_frequency_grayscale_wl75cm_bin_count" in df.columns
    assert "rgb_structural_grid_uniformity_dgci_cell15cm_n_cells_used" in df.columns
    assert "metadata_rgb_image_width" not in df.columns
    assert "rgb_indices_dgci_mean" not in df.columns


def test_structural_support_outputs_are_diagnostics_not_features():
    output_path = PROFILE_OUTPUT_DIR / "structural_support_diagnostics.csv"
    rows = [
        {
            "file_name": "plot_a.tif",
            "metadata_rgb_image_width": 100,
            "metadata_rgb_image_height": 80,
            "metadata_rgb_gsd_cm_per_px": 0.55,
            "rgb_structural_frequency_grayscale_wl75cm_energy_fraction": 0.12,
            "rgb_structural_grid_uniformity_dgci_cell15cm_cell_mean_std": 0.09,
            "diagnostic_rgb_structural_frequency_grayscale_wl75cm_bin_count": 12,
            "diagnostic_rgb_structural_tamura_grayscale_adaptive_scale_01px_px": 1,
            "diagnostic_rgb_structural_grid_uniformity_dgci_cell15cm_n_cells_used": 18,
        }
    ]

    write_combined_rows(rows, output_path, feature_profile="extended")
    feature_df = pd.read_csv(output_path)
    assert (
        "rgb_structural_frequency_grayscale_wl75cm_energy_fraction"
        in feature_df.columns
    )
    assert (
        "rgb_structural_grid_uniformity_dgci_cell15cm_cell_mean_std"
        in feature_df.columns
    )
    assert (
        "diagnostic_rgb_structural_frequency_grayscale_wl75cm_bin_count"
        not in feature_df.columns
    )
    assert (
        "diagnostic_rgb_structural_tamura_grayscale_adaptive_scale_01px_px"
        not in feature_df.columns
    )
    assert (
        "diagnostic_rgb_structural_grid_uniformity_dgci_cell15cm_n_cells_used"
        not in feature_df.columns
    )

    write_diagnostic_rows(
        rows, output_path.with_name("structural_support_diagnostics_only.csv")
    )
    diagnostic_df = pd.read_csv(
        output_path.with_name("structural_support_diagnostics_only.csv")
    )
    assert (
        "diagnostic_rgb_structural_frequency_grayscale_wl75cm_bin_count"
        in diagnostic_df.columns
    )
    assert (
        "diagnostic_rgb_structural_tamura_grayscale_adaptive_scale_01px_px"
        in diagnostic_df.columns
    )
    assert (
        "diagnostic_rgb_structural_grid_uniformity_dgci_cell15cm_n_cells_used"
        in diagnostic_df.columns
    )
    assert (
        "rgb_structural_frequency_grayscale_wl75cm_energy_fraction"
        not in diagnostic_df.columns
    )
    assert (
        "rgb_structural_grid_uniformity_dgci_cell15cm_cell_mean_std"
        not in diagnostic_df.columns
    )


def test_embedding_csv_keeps_learned_columns_without_profile_filtering():
    output_path = PROFILE_OUTPUT_DIR / "vit_embeddings.csv"
    rows = [
        {
            "file_name": "plot_a.tif",
            "rgb_learned_representations_rgb_vit_cls_000": 1.0,
            "rgb_learned_representations_rgb_vit_patch_mean_000": 2.0,
            "rgb_learned_representations_rgb_vit_patch_std_000": 3.0,
        }
    ]

    write_embedding_rows(rows, output_path)
    df = pd.read_csv(output_path)

    assert "rgb_learned_representations_rgb_vit_cls_000" in df.columns
    assert "rgb_learned_representations_rgb_vit_patch_mean_000" in df.columns
    assert "rgb_learned_representations_rgb_vit_patch_std_000" in df.columns


def test_structural_support_metrics_are_not_in_feature_plan():
    extended = set(
        build_feature_plan(
            sensor="rgb", profile="extended", pixel_size_cm=0.55, image_shape=(100, 80)
        ).canonical_names
    )

    assert "rgb_structural_frequency_grayscale_wl75cm_energy_fraction" in extended
    assert "rgb_structural_frequency_grayscale_wl75cm_bin_count" not in extended
    assert "rgb_structural_tamura_grayscale_adaptive_scale_01px_px" not in extended
    assert "rgb_structural_grid_uniformity_dgci_cell15cm_n_cells_used" not in extended
    assert "rgb_structural_tamura_grayscale_adaptive_scale_01px_fraction" in extended
    assert (
        "rgb_structural_grid_uniformity_dgci_cell2p5cm_cell_coverage_range" in extended
    )


def test_blob_area_columns_remain_actual_features():
    output_path = PROFILE_OUTPUT_DIR / "blob_area_feature.csv"
    rows = [
        {
            "file_name": "plot_a.tif",
            "metadata_rgb_image_width": 100,
            "metadata_rgb_image_height": 80,
            "metadata_rgb_gsd_cm_per_px": 0.55,
            "rgb_structural_density_dgci_global_blob_area_mean_cm2": 12.3,
            "rgb_structural_density_dgci_global_blob_area_std_cm2": 4.5,
        }
    ]

    write_combined_rows(rows, output_path, feature_profile="extended")

    df = pd.read_csv(output_path)
    assert "rgb_structural_density_dgci_global_blob_area_mean_cm2" in df.columns
    assert "rgb_structural_density_dgci_global_blob_area_std_cm2" in df.columns


def test_pair_sensor_rows_uses_matching_rgb_ms_stems():
    rows = [
        {
            "file_name": "Flight_15_plot_16_RGB.tiff",
            "metadata_input_sensor": "rgb",
            "metadata_rgb_image_name": "Flight_15_plot_16_RGB.tiff",
            "rgb_indices_dgci_mean": 0.42,
        },
        {
            "file_name": "Flight_15_plot_16_MS.tiff",
            "metadata_input_sensor": "ms",
            "metadata_ms_image_name": "Flight_15_plot_16_MS.tiff",
            "ms_indices_ndvi_mean": 0.72,
        },
    ]

    paired = pair_sensor_rows(rows)

    assert len(paired) == 1
    assert paired[0]["record_key"] == "Flight_15_plot_16"
    assert paired[0]["metadata_rgb_image_name"] == "Flight_15_plot_16_RGB.tiff"
    assert paired[0]["metadata_ms_image_name"] == "Flight_15_plot_16_MS.tiff"


def test_paired_feature_csv_keeps_minimal_image_identity_without_metadata():
    output_path = PROFILE_OUTPUT_DIR / "paired_features.csv"
    rows = [
        {
            "file_name": "Flight_15_plot_16_RGB.tiff",
            "metadata_input_sensor": "rgb",
            "metadata_rgb_image_width": 100,
            "metadata_rgb_image_height": 80,
            "metadata_rgb_gsd_cm_per_px": 0.55,
            "metadata_rgb_image_name": "Flight_15_plot_16_RGB.tiff",
            "rgb_indices_dgci_mean": 0.42,
        },
        {
            "file_name": "Flight_15_plot_16_MS.tiff",
            "metadata_input_sensor": "ms",
            "metadata_ms_image_width": 100,
            "metadata_ms_image_height": 80,
            "metadata_ms_gsd_cm_per_px": 0.55,
            "metadata_ms_image_name": "Flight_15_plot_16_MS.tiff",
            "ms_indices_ndvi_mean": 0.72,
        },
    ]

    write_paired_rows(rows, output_path, feature_profile="minimal")

    df = pd.read_csv(output_path)
    assert list(df.columns[:4]) == [
        "file_name",
        "record_key",
        "metadata_rgb_image_name",
        "metadata_ms_image_name",
    ]
    assert df.shape[0] == 1
    assert "rgb_indices_dgci_mean" in df.columns
    assert "ms_indices_ndvi_mean" in df.columns
    assert "metadata_rgb_image_width" not in df.columns


def test_paired_both_mode_prefixes_mode_and_sensor_features():
    output_path = PROFILE_OUTPUT_DIR / "paired_both_features.csv"
    segmented_rows = [
        {
            "file_name": "Flight_15_plot_16_RGB.tiff",
            "metadata_input_sensor": "rgb",
            "metadata_rgb_image_width": 100,
            "metadata_rgb_image_height": 80,
            "metadata_rgb_gsd_cm_per_px": 0.55,
            "metadata_rgb_image_name": "Flight_15_plot_16_RGB.tiff",
            "rgb_indices_dgci_mean": 0.42,
        },
        {
            "file_name": "Flight_15_plot_16_MS.tiff",
            "metadata_input_sensor": "ms",
            "metadata_ms_image_width": 100,
            "metadata_ms_image_height": 80,
            "metadata_ms_gsd_cm_per_px": 0.55,
            "metadata_ms_image_name": "Flight_15_plot_16_MS.tiff",
            "ms_indices_ndvi_mean": 0.72,
        },
    ]
    whole_rows = [
        {**segmented_rows[0], "rgb_indices_dgci_mean": 0.40},
        {**segmented_rows[1], "ms_indices_ndvi_mean": 0.70},
    ]

    write_combined_mode_rows(
        segmented_rows,
        whole_rows,
        output_path,
        feature_profile="minimal",
        pair_sensors=True,
    )

    df = pd.read_csv(output_path)
    assert df.shape[0] == 1
    assert list(df.columns[:4]) == [
        "file_name",
        "record_key",
        "metadata_rgb_image_name",
        "metadata_ms_image_name",
    ]
    assert "segmented_rgb_indices_dgci_mean" in df.columns
    assert "segmented_ms_indices_ndvi_mean" in df.columns
    assert "whole_image_rgb_indices_dgci_mean" in df.columns
    assert "whole_image_ms_indices_ndvi_mean" in df.columns
