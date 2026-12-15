import numpy as np
import pytest

from turf_cv.features import (
    compute_ms_structural_features,
    compute_rgb_structural_features,
)
from turf_cv.features.indices import compute_ms_index_features
from turf_cv.features.structural import utils as kernels
from turf_cv.features.structural.manifest import expected_structural_features
from turf_cv.features.structural.organization import (
    cluster_uniformity_records,
    density_records,
)
from turf_cv.features.structural.scale import frequency_records
from turf_cv.features.structural.texture import (
    edge_summary_records,
    glcm_direction_averaged_local_maps,
)


def _rgb_image() -> np.ndarray:
    return np.random.default_rng(101).integers(0, 255, size=(40, 40, 3), dtype=np.uint8)


def _ms_image() -> np.ndarray:
    return np.random.default_rng(102).random((40, 40, 4), dtype=np.float32)


def test_profile_schema_hierarchy_for_rgb_and_ms() -> None:
    for sensor in ("rgb", "ms"):
        minimal = set(
            expected_structural_features(
                sensor=sensor,
                profile="minimal",
                pixel_size_cm=0.55,
                image_shape=(40, 40),
            )
        )
        core = set(
            expected_structural_features(
                sensor=sensor, profile="core", pixel_size_cm=0.55, image_shape=(40, 40)
            )
        )
        extended = set(
            expected_structural_features(
                sensor=sensor,
                profile="extended",
                pixel_size_cm=0.55,
                image_shape=(40, 40),
            )
        )

        assert minimal < core < extended


def test_rgb_profile_computation_is_pruned_by_family_scale_and_metric(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, tuple[str, ...]]] = []

    def stub_records(family: str):
        def _stub(_layer, _pixel_size_cm, **kwargs):
            production_keys = tuple(sorted(kwargs.get("production_keys") or ()))
            calls.append((family, kwargs.get("artifact_prefix") or "", production_keys))
            return []

        return _stub

    for family in kernels.FAMILY_FUNCTIONS:
        monkeypatch.setitem(kernels.FAMILY_FUNCTIONS, family, stub_records(family))

    compute_rgb_structural_features(
        _rgb_image(),
        pixel_size_cm=0.55,
        feature_profile="minimal",
        cluster_max_pixels=100,
    )

    called_families = {family for family, _artifact, _keys in calls}
    assert "gabor" not in called_families
    assert "frequency" not in called_families
    assert "glcm" in called_families
    glcm_keys = {
        key for family, _artifact, keys in calls if family == "glcm" for key in keys
    }
    assert glcm_keys == {"global_entropy", "w40cm_entropy"}
    assert not any(key.endswith("_contrast") for key in glcm_keys)
    assert not any("_w5cm_" in key for key in glcm_keys)


def test_ms_profile_requested_calculation_counts_increase_by_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts: dict[str, int] = {}

    def run(profile: str) -> None:
        requested_keys = 0

        def stub_records(_layer, _pixel_size_cm, **_kwargs):
            nonlocal requested_keys
            requested_keys += len(_kwargs.get("production_keys") or ())
            return []

        for family in kernels.FAMILY_FUNCTIONS:
            monkeypatch.setitem(kernels.FAMILY_FUNCTIONS, family, stub_records)
        compute_ms_structural_features(
            _ms_image(),
            pixel_size_cm=0.55,
            feature_profile=profile,
            cluster_max_pixels=100,
        )
        counts[profile] = requested_keys

    run("minimal")
    run("core")
    run("extended")

    assert counts["minimal"] < counts["core"] < counts["extended"]


def test_skip_family_removes_only_that_family_from_core_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def stub_records(family: str):
        def _stub(_layer, _pixel_size_cm, **_kwargs):
            calls.append(family)
            return []

        return _stub

    for family in kernels.FAMILY_FUNCTIONS:
        monkeypatch.setitem(kernels.FAMILY_FUNCTIONS, family, stub_records(family))

    compute_rgb_structural_features(
        _rgb_image(),
        pixel_size_cm=0.55,
        feature_profile="core",
        families=tuple(
            family for family in kernels.FAMILY_FUNCTIONS if family != "lbp"
        ),
        cluster_max_pixels=100,
    )

    assert "lbp" not in calls
    assert "glcm" in calls
    assert "edge" in calls


def test_non_strict_selected_family_failure_preserves_expected_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_density(*_args, **_kwargs):
        raise RuntimeError("forced density failure")

    monkeypatch.setitem(kernels.FAMILY_FUNCTIONS, "density", fail_density)
    features = compute_rgb_structural_features(
        _rgb_image(),
        pixel_size_cm=0.55,
        feature_profile="core",
        families=("density",),
        cluster_max_pixels=100,
        strict=False,
    )

    expected_density = [
        name
        for name in expected_structural_features(
            sensor="rgb",
            profile="core",
            pixel_size_cm=0.55,
            image_shape=(40, 40),
            skipped_families=tuple(
                family for family in kernels.FAMILY_FUNCTIONS if family != "density"
            ),
        )
        if name.startswith("density_")
    ]
    assert expected_density
    assert all(
        name in features and np.isnan(features[name]) for name in expected_density
    )
    assert not any(
        name.startswith("feature_status_") or name.startswith("feature_error_")
        for name in features
    )


def test_strict_selected_family_failure_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_density(*_args, **_kwargs):
        raise RuntimeError("forced density failure")

    monkeypatch.setitem(kernels.FAMILY_FUNCTIONS, "density", fail_density)
    with pytest.raises(RuntimeError, match="forced density failure"):
        compute_rgb_structural_features(
            _rgb_image(),
            pixel_size_cm=0.55,
            feature_profile="core",
            families=("density",),
            cluster_max_pixels=100,
            strict=True,
        )


def test_valid_undefined_results_are_nan_without_failure_diagnostics() -> None:
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    features = compute_rgb_structural_features(
        image,
        pixel_size_cm=0.55,
        feature_profile="core",
        families=("density",),
        cluster_max_pixels=100,
    )

    selected = [
        name
        for name in features
        if name.startswith("density_") and name.endswith("_blob_area_mean_cm2")
    ]
    assert selected
    assert all(np.isnan(features[name]) for name in selected)
    assert not any(name.startswith("feature_status_") for name in features)


def test_structural_diagnostics_are_explicitly_enabled() -> None:
    image = _rgb_image()

    without_diagnostics = compute_rgb_structural_features(
        image,
        pixel_size_cm=None,
        feature_profile="core",
        families=("edge",),
        cluster_max_pixels=100,
    )
    with_diagnostics = compute_rgb_structural_features(
        image,
        pixel_size_cm=None,
        feature_profile="core",
        families=("edge",),
        cluster_max_pixels=100,
        diagnostics_enabled=True,
    )

    status_name = "diagnostic_structural_edge_grayscale_smooth15cm_sobel_mean_status"
    assert not any(name.startswith("diagnostic_") for name in without_diagnostics)
    assert with_diagnostics[status_name] == "missing_gsd"


def test_cluster_uniformity_skips_extended_only_metrics_when_not_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(103)
    layer = rng.random((35, 35, 3), dtype=np.float32)

    def fail_metric(*_args, **_kwargs):
        raise AssertionError("extended-only cluster metric was computed")

    monkeypatch.setattr(
        "turf_cv.features.structural.organization.silhouette_score", fail_metric
    )
    monkeypatch.setattr(
        "turf_cv.features.structural.organization.cluster_stability_ari", fail_metric
    )
    monkeypatch.setattr(
        "turf_cv.features.structural.organization.convex_hull_volume", fail_metric
    )
    monkeypatch.setattr(
        "turf_cv.features.structural.organization.minimum_spanning_tree_length",
        fail_metric,
    )

    records = cluster_uniformity_records(
        layer,
        pixel_size_cm=0.55,
        production_keys={"global_centroid_effective_rank"},
    )

    assert [name for _scale, name, _value in records] == ["centroid_effective_rank"]


def test_glcm_local_maps_only_return_requested_metric() -> None:
    layer = np.random.default_rng(104).integers(0, 255, size=(18, 18), dtype=np.uint8)

    maps = glcm_direction_averaged_local_maps(
        layer,
        window=3,
        distance=1,
        requested_features={"entropy"},
    )

    assert set(maps) == {"entropy"}


def test_edge_summary_separates_sobel_and_density_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer = np.random.default_rng(105).integers(0, 255, size=(24, 24), dtype=np.uint8)

    def fail_canny(*_args, **_kwargs):
        raise AssertionError("Canny should not run for Sobel-only production keys")

    monkeypatch.setattr("turf_cv.features.structural.texture.cv2.Canny", fail_canny)
    sobel_records = edge_summary_records(
        layer,
        scale="smooth1px",
        production_keys={"smooth1px_sobel_mean"},
    )
    assert [name for _scale, name, _value in sobel_records] == ["sobel_mean"]

    def fail_sobel(*_args, **_kwargs):
        raise AssertionError("Sobel should not run for density-only production keys")

    monkeypatch.setattr("turf_cv.features.structural.texture.cv2.Sobel", fail_sobel)
    monkeypatch.setattr(
        "turf_cv.features.structural.texture.cv2.Canny",
        lambda image, _lower, _upper: np.zeros_like(image, dtype=np.uint8),
    )
    density_records = edge_summary_records(
        layer,
        scale="smooth1px",
        production_keys={"smooth1px_edge_density_fraction"},
    )
    assert [name for _scale, name, _value in density_records] == [
        "edge_density_fraction"
    ]


def test_density_threshold_only_skips_connected_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer = np.random.default_rng(106).integers(0, 255, size=(24, 24), dtype=np.uint8)

    def fail_components(*_args, **_kwargs):
        raise AssertionError(
            "connected components should not run for threshold-only density"
        )

    monkeypatch.setattr(
        "turf_cv.features.structural.organization.cv2.connectedComponentsWithStats",
        fail_components,
    )
    records = density_records(
        layer,
        pixel_size_cm=0.55,
        production_keys={"global_otsu_threshold_u8"},
    )

    assert [name for _scale, name, _value in records] == ["otsu_threshold_u8"]


def test_frequency_bin_count_only_skips_fft(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = np.random.default_rng(107).integers(0, 255, size=(32, 32), dtype=np.uint8)

    def fail_fft(*_args, **_kwargs):
        raise AssertionError("FFT should not run for bin_count-only frequency")

    monkeypatch.setattr("turf_cv.features.structural.scale.np.fft.fft2", fail_fft)
    records = frequency_records(
        layer,
        pixel_size_cm=0.55,
        production_keys={"wl2p5cm_bin_count"},
    )

    assert [name for _scale, name, _value in records] == ["bin_count"]


def test_ms_index_ndvi_only_builds_one_index_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = np.random.default_rng(108).random((18, 18, 4), dtype=np.float32)
    calls = 0

    def counting_safe_divide(numerator, denominator):
        nonlocal calls
        calls += 1
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.true_divide(numerator, denominator)
            result[~np.isfinite(result)] = np.nan
        return result

    monkeypatch.setattr("turf_cv.features.indices._safe_divide", counting_safe_divide)
    features = compute_ms_index_features(image, selected_features={"ndvi_mean"})

    assert set(features) == {"ndvi_mean"}
    assert calls == 1
