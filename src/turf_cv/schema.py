"""Repository-wide handcrafted feature planning and canonical names."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

from .features.structural.manifest import expected_structural_features

Sensor = Literal["rgb", "ms"]
FeatureProfile = Literal["minimal", "core", "extended"]

FEATURE_PROFILES: tuple[FeatureProfile, ...] = ("minimal", "core", "extended")
PROFILE_RANK = {profile: index for index, profile in enumerate(FEATURE_PROFILES)}

SUMMARY_METRICS = (
    "mean",
    "median",
    "std",
    "skew",
    "kurtosis",
    "p05",
    "p25",
    "p75",
    "p95",
    "min",
    "max",
    "range",
    "entropy",
    "energy",
    "mad",
    "trimmed_mean",
    "interdecile_range",
    "moment_standardized_5",
    "moment_standardized_6",
)
OTSU_METRICS = ("otsu_threshold", "otsu_foreground_fraction")
MAP_SUMMARY_METRICS = SUMMARY_METRICS + OTSU_METRICS

RGB_COLOR_CHANNELS = {
    "rgb_r": "red",
    "rgb_g": "green",
    "rgb_b": "blue",
    "hsv_s": "hsv_saturation",
    "hsv_v": "hsv_value",
    "lab_l": "lab_lightness",
    "lab_a": "lab_a",
    "lab_b": "lab_b",
    "gray": "gray",
}
RGB_MULTIVARIATE_PREFIXES = ("rgb", "hsv", "lab")
RGB_MULTIVARIATE_METRICS = (
    "cov_trace",
    "cov_det",
    "eigval_1",
    "eigval_2",
    "eigval_3",
    "mahalanobis_mean",
    "colorfulness",
    "entropy_3d",
    "variance_sum",
)
MS_BAND_PREFIXES = {
    "G": "green",
    "R": "red",
    "RE": "red_edge",
    "NIR": "nir",
    "gray": "gray",
}
MS_MULTIVARIATE_METRICS = (
    "cov_trace",
    "cov_det",
    "eigval_1",
    "eigval_2",
    "eigval_3",
    "eigval_4",
    "mahalanobis_mean",
    "colorfulness",
    "entropy_4d",
    "variance_sum",
)

RGB_INDEX_NAMES = {
    "tgi": "triangular_green_index",
    "exg": "excess_green",
    "exg_chromatic": "excess_green_chromatic",
    "exr": "excess_red",
    "exb": "excess_blue",
    "exr_raw": "excess_red_raw",
    "exb_raw": "excess_blue_raw",
    "exgr": "excess_green_minus_red",
    "exgr_chromatic": "excess_green_minus_red_chromatic",
    "exgr_raw": "excess_green_minus_red_raw",
    "gcc": "green_chromatic_coordinate",
    "gli": "green_leaf_index",
    "mg_rvi": "modified_green_red_vegetation_index",
    "rgbvi": "rgb_vegetation_index",
}
RGB_MAP_INDICES = (
    "tgi",
    "exg",
    "exg_chromatic",
    "exr",
    "exb",
    "exr_raw",
    "exb_raw",
    "gcc",
    "gli",
    "mg_rvi",
    "rgbvi",
    "ratio_g_r",
    "ratio_g_b",
    "ratio_r_g",
    "ratio_b_r",
    "diff_g_r",
    "diff_g_b",
    "diff_b_r",
    "ngrd",
    "nbrd",
    "ngbd",
    "hsv_s_over_v",
    "hsv_v_over_s",
    "hsv_sv_product",
    "hsv_vs_diff",
    "hsv_nvsd",
    "hue_sat_cos",
    "hue_sat_sin",
    "lab_a_over_l",
    "lab_b_over_l",
    "lab_a_over_b",
    "lab_b_over_a",
    "lab_l_over_a",
    "lab_l_over_b",
    "lab_a_minus_l",
    "lab_b_minus_l",
    "lab_b_minus_a",
    "lab_nald",
    "lab_nbld",
    "lab_nbad",
    "lab_a_times_l",
    "lab_b_times_a",
    "exgr",
    "exgr_chromatic",
    "exgr_raw",
)
RGB_MEAN_CHANNEL_INDICES = (
    "exg_chromatic",
    "exr",
    "exb",
    "exr_raw",
    "exb_raw",
    "gcc",
    "gli",
    "mg_rvi",
    "rgbvi",
    "ratio_g_r",
    "ratio_g_b",
    "ratio_r_g",
    "ratio_b_r",
    "ngrd",
    "nbrd",
    "ngbd",
    "hsv_s_over_v",
    "hsv_v_over_s",
    "hsv_sv_product",
    "hsv_nvsd",
    "lab_a_over_l",
    "lab_b_over_l",
    "lab_a_over_b",
    "lab_b_over_a",
    "lab_l_over_a",
    "lab_l_over_b",
    "lab_nald",
    "lab_nbld",
    "lab_nbad",
    "lab_a_times_l",
    "lab_b_times_a",
    "exgr",
    "exgr_chromatic",
    "exgr_raw",
)
MS_MAP_INDICES = (
    "ndvi",
    "ndre",
    "gndvi",
    "ndg_re",
    "ndr_re",
    "ci_red_edge",
    "savi",
    "osavi",
    "osavi_gain",
    "mtci",
    "evi2",
    "ndwi",
    "re_minus_g",
    "nir_minus_r",
    "ratio_nir_r",
    "ratio_nir_g",
    "ratio_nir_re",
    "ratio_re_r",
    "ratio_re_g",
    "ratio_g_r",
)

RGB_SEGMENTATION_LOCAL = (
    "seg_rgb_dgci_otsu_threshold",
    "seg_rgb_dgci_separability",
    "seg_rgb_low_side_percent",
    "seg_rgb_high_side_percent",
    "seg_rgb_low_side_hue_mean",
    "seg_rgb_high_side_hue_mean",
    "seg_rgb_lab_delta_e",
    "seg_rgb_lab_balance_score",
    "seg_rgb_dgci_low_mean",
    "seg_rgb_dgci_high_mean",
    "seg_rgb_dgci_difference",
    "seg_rgb_dgci_standardized_difference",
    "seg_rgb_grayscale_low_mean",
    "seg_rgb_grayscale_high_mean",
    "seg_rgb_grayscale_difference",
    "seg_rgb_grayscale_standardized_difference",
    "seg_rgb_saturation_low_mean",
    "seg_rgb_saturation_high_mean",
    "seg_rgb_saturation_difference",
    "seg_rgb_saturation_standardized_difference",
    "seg_rgb_hue_low_circular_mean_deg",
    "seg_rgb_hue_high_circular_mean_deg",
    "seg_rgb_hue_circular_distance_deg",
)
MS_SEGMENTATION_LOCAL = (
    "seg_ms_ndvi_otsu_threshold",
    "seg_ms_ndvi_separability",
    "seg_ms_low_side_percent",
    "seg_ms_high_side_percent",
    "seg_ms_low_ndvi_mean",
    "seg_ms_high_ndvi_mean",
    "seg_ms_spectral_distance",
    "seg_ms_spectral_balance_score",
    "seg_ms_ndvi_low_mean",
    "seg_ms_ndvi_high_mean",
    "seg_ms_ndvi_difference",
    "seg_ms_ndvi_standardized_difference",
    "seg_ms_ndre_low_mean",
    "seg_ms_ndre_high_mean",
    "seg_ms_ndre_difference",
    "seg_ms_ndre_standardized_difference",
    "seg_ms_mean_intensity_low_mean",
    "seg_ms_mean_intensity_high_mean",
    "seg_ms_mean_intensity_difference",
    "seg_ms_mean_intensity_standardized_difference",
    "seg_ms_green_standardized_difference",
    "seg_ms_red_standardized_difference",
    "seg_ms_red_edge_standardized_difference",
    "seg_ms_nir_standardized_difference",
)


@dataclass(frozen=True)
class HandcraftedFeaturePlan:
    sensor: Sensor
    profile: FeatureProfile
    scale_basis: str
    first_order_local_names: frozenset[str]
    index_local_names: frozenset[str]
    segmentation_local_names: frozenset[str]
    structural_local_names: frozenset[str]
    structural_families: tuple[str, ...] | None
    canonical_names: tuple[str, ...]


def normalize_profile(profile: object) -> FeatureProfile:
    value = str(profile).lower()
    if value not in FEATURE_PROFILES:
        raise ValueError(f"Unknown feature profile: {value}")
    return value  # type: ignore[return-value]


def profiles_for(selected: FeatureProfile) -> tuple[FeatureProfile, ...]:
    rank = PROFILE_RANK[selected]
    return tuple(
        profile for profile in FEATURE_PROFILES if PROFILE_RANK[profile] <= rank
    )


def _name_index(short_name: str) -> str:
    return RGB_INDEX_NAMES.get(short_name, short_name)


def rgb_first_order_local_names() -> tuple[str, ...]:
    names = ["image_width", "image_height"]
    for prefix in RGB_COLOR_CHANNELS:
        names.extend(f"{prefix}_{metric}" for metric in SUMMARY_METRICS)
        names.extend(f"{prefix}_{metric}" for metric in OTSU_METRICS)
    names.extend(
        f"hsv_h_{metric}"
        for metric in (
            "circular_mean_deg",
            "circular_resultant_length",
            "circular_variance",
            "circular_std_deg",
            "circular_entropy",
        )
    )
    for prefix in RGB_MULTIVARIATE_PREFIXES:
        names.extend(f"{prefix}_{metric}" for metric in RGB_MULTIVARIATE_METRICS)
    return tuple(names)


def ms_first_order_local_names() -> tuple[str, ...]:
    names = ["image_width", "image_height"]
    for prefix in MS_BAND_PREFIXES:
        names.extend(f"{prefix}_{metric}" for metric in SUMMARY_METRICS)
        names.extend(f"{prefix}_{metric}" for metric in OTSU_METRICS)
    names.extend(f"multi_{metric}" for metric in MS_MULTIVARIATE_METRICS)
    return tuple(names)


def rgb_index_local_names() -> tuple[str, ...]:
    names: list[str] = []
    for index in RGB_MAP_INDICES:
        names.extend(f"idx_{index}_{metric}" for metric in MAP_SUMMARY_METRICS)
    names.extend(f"idx_mean_channel_{index}" for index in RGB_MEAN_CHANNEL_INDICES)
    names.extend(f"dgci_{metric}" for metric in MAP_SUMMARY_METRICS)
    return tuple(names)


def ms_index_local_names() -> tuple[str, ...]:
    names: list[str] = []
    for index in MS_MAP_INDICES:
        names.extend(f"{index}_{metric}" for metric in MAP_SUMMARY_METRICS)
    names.extend(
        f"mean_band_{index}"
        for index in MS_MAP_INDICES
        if not index.startswith(("re_minus", "nir_minus"))
    )
    return tuple(names)


def segmentation_local_names(sensor: Sensor) -> tuple[str, ...]:
    return RGB_SEGMENTATION_LOCAL if sensor == "rgb" else MS_SEGMENTATION_LOCAL


def canonical_feature_name(sensor: Sensor, local_name: str) -> str:
    if local_name == "file_name":
        return local_name
    if local_name.startswith("metadata_"):
        return f"metadata_{sensor}_{local_name.removeprefix('metadata_')}"
    if local_name.startswith("feature_status_") or local_name.startswith(
        "feature_error_"
    ):
        return local_name
    if local_name.startswith("diagnostic_structural_"):
        return f"diagnostic_{sensor}_structural_{local_name.removeprefix('diagnostic_structural_')}"
    if local_name == "image_width":
        return f"metadata_{sensor}_image_width"
    if local_name == "image_height":
        return f"metadata_{sensor}_image_height"

    if local_name.startswith("seg_rgb_"):
        return f"rgb_segmentation_gate_{local_name.removeprefix('seg_rgb_')}"
    if local_name.startswith("seg_ms_"):
        return f"ms_segmentation_gate_{local_name.removeprefix('seg_ms_')}"

    structural_prefixes = (
        "cluster_uniformity_",
        "density_",
        "edge_",
        "frequency_",
        "gabor_",
        "glcm_",
        "grid_uniformity_",
        "hog_",
        "lbp_",
        "quantile_patch_density_",
        "rilbp_",
        "spatial_lag_autocorr_",
        "tamura_",
        "wavelet_",
    )
    if local_name.startswith(structural_prefixes):
        return f"{sensor}_structural_{local_name}"

    if sensor == "rgb" and local_name.startswith("idx_mean_channel_"):
        remainder = local_name.removeprefix("idx_mean_channel_")
        return f"rgb_indices_mean_channel_{_name_index(remainder)}"
    if sensor == "rgb" and local_name.startswith("idx_"):
        remainder = local_name.removeprefix("idx_")
        for short_name, full_name in sorted(
            RGB_INDEX_NAMES.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if remainder == short_name:
                return f"rgb_indices_{full_name}"
            prefix = f"{short_name}_"
            if remainder.startswith(prefix):
                return f"rgb_indices_{full_name}_{remainder.removeprefix(prefix)}"
        return f"rgb_indices_{remainder}"
    if sensor == "rgb" and local_name.startswith("dgci_"):
        return f"rgb_indices_dgci_{local_name.removeprefix('dgci_')}"

    if sensor == "ms":
        if local_name.startswith("mean_band_"):
            return f"ms_indices_mean_band_{local_name.removeprefix('mean_band_')}"
        for prefix in MS_MAP_INDICES:
            if local_name == prefix or local_name.startswith(f"{prefix}_"):
                return f"ms_indices_{local_name}"

    if sensor == "rgb":
        for prefix, label in RGB_COLOR_CHANNELS.items():
            prefix_key = f"{prefix}_"
            if local_name.startswith(prefix_key):
                return f"rgb_first_order_{label}_{local_name.removeprefix(prefix_key)}"
        for prefix in RGB_MULTIVARIATE_PREFIXES:
            if local_name.startswith(f"{prefix}_"):
                return f"rgb_first_order_{local_name}"

    if sensor == "ms":
        for prefix, label in MS_BAND_PREFIXES.items():
            prefix_key = f"{prefix}_"
            if local_name.startswith(prefix_key):
                return f"ms_first_order_{label}_{local_name.removeprefix(prefix_key)}"
        if local_name.startswith("multi_"):
            return f"ms_first_order_multiband_{local_name.removeprefix('multi_')}"

    return f"{sensor}_unmapped_{local_name}"


def canonical_feature_row(
    sensor: Sensor, row: Mapping[str, float | str]
) -> dict[str, float | str]:
    return {canonical_feature_name(sensor, key): value for key, value in row.items()}


def _selected_by_profile(
    names: tuple[str, ...], profile: FeatureProfile
) -> frozenset[str]:
    minimal = {
        "rgb_r_mean",
        "rgb_g_mean",
        "rgb_b_mean",
        "G_mean",
        "R_mean",
        "RE_mean",
        "NIR_mean",
    }
    if profile == "extended":
        return frozenset(names)
    if profile == "core":
        mean_prefixes = tuple(RGB_COLOR_CHANNELS) + tuple(MS_BAND_PREFIXES)
        return frozenset(
            name
            for name in names
            if name in minimal
            or any(name == f"{prefix}_mean" for prefix in mean_prefixes)
            or name == "hsv_h_circular_mean_deg"
        )
    return frozenset(name for name in names if name in minimal)


def _selected_indices_by_profile(
    sensor: Sensor, names: tuple[str, ...], profile: FeatureProfile
) -> frozenset[str]:
    minimal = {"dgci_mean", "idx_rgbvi_mean"} if sensor == "rgb" else {"ndvi_mean"}
    if profile == "extended":
        return frozenset(names)
    if profile == "core":
        return frozenset(
            name
            for name in names
            if name in minimal
            or (name.endswith("_mean") and not name.endswith("_trimmed_mean"))
        )
    return frozenset(name for name in names if name in minimal)


def _selected_segmentation_by_profile(
    sensor: Sensor, names: tuple[str, ...], profile: FeatureProfile
) -> frozenset[str]:
    if profile == "extended":
        return frozenset(names)
    minimal = (
        {"seg_rgb_high_side_percent", "seg_rgb_hue_circular_distance_deg"}
        if sensor == "rgb"
        else {"seg_ms_high_side_percent", "seg_ms_spectral_distance"}
    )
    if profile == "minimal":
        return frozenset(name for name in names if name in minimal)
    core = (
        {
            "seg_rgb_dgci_standardized_difference",
            "seg_rgb_grayscale_standardized_difference",
            "seg_rgb_saturation_standardized_difference",
            "seg_rgb_hue_circular_distance_deg",
            "seg_rgb_lab_delta_e",
        }
        if sensor == "rgb"
        else {
            "seg_ms_ndvi_standardized_difference",
            "seg_ms_ndre_standardized_difference",
            "seg_ms_mean_intensity_standardized_difference",
            "seg_ms_green_standardized_difference",
            "seg_ms_red_standardized_difference",
            "seg_ms_red_edge_standardized_difference",
            "seg_ms_nir_standardized_difference",
            "seg_ms_spectral_distance",
        }
    )
    return frozenset(name for name in names if name in minimal or name in core)


def build_feature_plan(
    *,
    sensor: Sensor,
    profile: object = "extended",
    pixel_size_cm: float | None = None,
    image_shape: tuple[int, int],
    scale_basis: str = "both",
    skipped_families: tuple[str, ...] = (),
) -> HandcraftedFeaturePlan:
    selected_profile = normalize_profile(profile)
    first_order_names = (
        rgb_first_order_local_names()
        if sensor == "rgb"
        else ms_first_order_local_names()
    )
    index_names = rgb_index_local_names() if sensor == "rgb" else ms_index_local_names()
    seg_names = segmentation_local_names(sensor)
    first_order_selected = _selected_by_profile(first_order_names, selected_profile)
    index_selected = _selected_indices_by_profile(sensor, index_names, selected_profile)
    seg_selected = _selected_segmentation_by_profile(
        sensor, seg_names, selected_profile
    )
    structural_selected = frozenset(
        expected_structural_features(
            sensor=sensor,
            profile=selected_profile,
            pixel_size_cm=pixel_size_cm,
            image_shape=image_shape,
            scale_basis=scale_basis,  # type: ignore[arg-type]
            skipped_families=skipped_families,
        )
    )
    local_names = (
        *first_order_selected,
        *index_selected,
        *seg_selected,
        *structural_selected,
    )
    canonical_names = tuple(
        sorted(canonical_feature_name(sensor, name) for name in local_names)
    )
    return HandcraftedFeaturePlan(
        sensor=sensor,
        profile=selected_profile,
        scale_basis=scale_basis,
        first_order_local_names=first_order_selected,
        index_local_names=index_selected,
        segmentation_local_names=seg_selected,
        structural_local_names=structural_selected,
        structural_families=None,
        canonical_names=canonical_names,
    )


def describe_feature_schema(
    *,
    sensor: Sensor | Literal["both"] = "both",
    profile: object = "extended",
    gsd_cm_per_px: float = 1.0,
    image_shape: tuple[int, int] = (32, 32),
    scale_basis: str = "both",
    excluded_families: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build the authoritative expected-column payload for CLI and audits."""

    selected_profile = normalize_profile(profile)
    sensors: tuple[Sensor, ...] = ("rgb", "ms") if sensor == "both" else (sensor,)
    payload: dict[str, Any] = {
        "profile": selected_profile,
        "gsd_cm_per_px": gsd_cm_per_px,
        "image_shape": [int(image_shape[0]), int(image_shape[1])],
        "scale_basis": scale_basis,
        "excluded_families": list(excluded_families),
        "sensors": {},
    }
    for selected_sensor in sensors:
        plan = build_feature_plan(
            sensor=selected_sensor,
            profile=selected_profile,
            pixel_size_cm=gsd_cm_per_px,
            image_shape=image_shape,
            scale_basis=scale_basis,
            skipped_families=excluded_families,
        )
        payload["sensors"][selected_sensor] = {
            "total_feature_count": len(plan.canonical_names),
            "counts_by_family": {
                "first_order": len(plan.first_order_local_names),
                "indices": len(plan.index_local_names),
                "segmentation": len(plan.segmentation_local_names),
                "structural": len(plan.structural_local_names),
            },
            "profile_membership": selected_profile,
            "schema_cardinality_requirements": ["structural_scale_basis"],
            "optional_dependencies": [],
            "columns": list(plan.canonical_names),
        }
    return payload


__all__ = [
    "FEATURE_PROFILES",
    "FeatureProfile",
    "HandcraftedFeaturePlan",
    "Sensor",
    "build_feature_plan",
    "canonical_feature_name",
    "canonical_feature_row",
    "describe_feature_schema",
    "normalize_profile",
    "profiles_for",
]
