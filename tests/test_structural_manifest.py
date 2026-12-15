import pytest

from turf_cv.features.structural.manifest import (
    StructuralFeatureID,
    StructuralScaleClass,
    build_structural_feature_name,
    expected_structural_features,
    validate_profile_membership,
    validate_scale_basis,
)


def test_profile_membership_must_be_cumulative() -> None:
    validate_profile_membership(("minimal", "core", "extended"))
    validate_profile_membership(("core", "extended"))
    validate_profile_membership(("extended",))

    with pytest.raises(ValueError, match="Profile membership"):
        validate_profile_membership(("minimal", "extended"))


def test_feature_names_are_centralized_from_structural_ids() -> None:
    feature_id = StructuralFeatureID(
        family="edge",
        representation="grayscale",
        scale_class=StructuralScaleClass.PHYSICAL_FIXED,
        scale_label="smooth5cm",
        metric="sobel_mean",
    )

    assert (
        build_structural_feature_name(feature_id)
        == "edge_grayscale_smooth5cm_sobel_mean"
    )
    with pytest.raises(ValueError, match="scale_basis"):
        validate_scale_basis("legacy")


def test_schema_scale_basis_contract() -> None:
    physical = set(
        expected_structural_features(
            sensor="rgb",
            profile="core",
            pixel_size_cm=0.55,
            image_shape=(48, 48),
            scale_basis="physical",
        )
    )
    pixel = set(
        expected_structural_features(
            sensor="rgb",
            profile="core",
            pixel_size_cm=0.55,
            image_shape=(48, 48),
            scale_basis="pixel",
        )
    )
    both = set(
        expected_structural_features(
            sensor="rgb",
            profile="core",
            pixel_size_cm=0.55,
            image_shape=(48, 48),
            scale_basis="both",
        )
    )
    no_gsd = set(
        expected_structural_features(
            sensor="rgb",
            profile="core",
            pixel_size_cm=None,
            image_shape=(48, 48),
            scale_basis="both",
        )
    )

    assert physical
    assert pixel
    assert physical | pixel == both
    assert both == no_gsd
    assert any("_r5cm_" in name for name in physical)
    assert not any("_r1px_" in name for name in physical)
    assert any("_r1px_" in name for name in pixel)
    assert not any("_r15cm_" in name for name in pixel)
    assert any("_adaptive_" in name for name in physical)
    assert any("_global_" in name for name in pixel)
    assert any("_w40cm_" in name and name.startswith("glcm_") for name in both)
    assert any("tamura_" in name and "selected_scale_px" in name for name in both)
    assert not any("tamura_" in name and "selected_scale_cm" in name for name in both)
    assert len(both) == len(set(both))
    assert not any(
        "gsd" in name or "method_native" in name or "native_native" in name
        for name in both
    )


def test_static_schema_resolver_filters_sensor_profile_and_skipped_families() -> None:
    rgb_minimal = expected_structural_features(
        sensor="rgb",
        profile="minimal",
        pixel_size_cm=0.55,
        image_shape=(48, 48),
        scale_basis="both",
    )
    rgb_minimal_without_gabor = expected_structural_features(
        sensor="rgb",
        profile="minimal",
        pixel_size_cm=0.55,
        image_shape=(48, 48),
        scale_basis="both",
        skipped_families=("gabor",),
    )

    assert rgb_minimal
    assert all("_ms_" not in name for name in rgb_minimal)
    assert len(rgb_minimal_without_gabor) <= len(rgb_minimal)
    assert all(not name.startswith("gabor_") for name in rgb_minimal_without_gabor)
