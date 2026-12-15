"""Structural feature manifest and schema helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import numpy as np

from . import utils as kernels

Sensor = Literal["rgb", "ms"]
Profile = Literal["minimal", "core", "extended"]
StructuralFamily = Literal[
    "glcm",
    "lbp",
    "gabor",
    "wavelet",
    "frequency",
    "tamura",
    "edge",
    "spatial_lag_autocorr",
    "density",
    "quantile_patch_density",
    "cluster_uniformity",
    "grid_uniformity",
]
ScaleUnit = Literal["px", "cm"]
ScaleBasis = Literal["physical", "pixel", "both"]

PROFILE_HIERARCHY: tuple[Profile, ...] = ("minimal", "core", "extended")
VALID_PROFILE_MEMBERSHIPS: tuple[tuple[Profile, ...], ...] = (
    ("minimal", "core", "extended"),
    ("core", "extended"),
    ("extended",),
)
STRUCTURAL_FAMILIES: tuple[StructuralFamily, ...] = tuple(kernels.FAMILY_FUNCTIONS)  # type: ignore[assignment]
RGB_REPRESENTATIONS = ("hue_cos", "hue_sin", "grayscale", "dgci", "rgb_lab")
MS_REPRESENTATIONS = ("ndvi", "ms_grayscale", "ms_bands")

MINIMAL_STRUCTURAL_METRICS = {
    "glcm": ("entropy",),
    "edge": ("edge_density_fraction",),
    "density": ("effective_blob_density_per_m2", "effective_component_density_per_m2"),
    "quantile_patch_density": ("effective_component_density_per_m2",),
    "grid_uniformity": ("cell_mean_std",),
    "cluster_uniformity": ("effective_num_clusters",),
    "wavelet": ("effective_texture_scale_cm",),
    "spatial_lag_autocorr": ("lag_moran_i",),
}

MINIMAL_STRUCTURAL_FEATURES_BY_SENSOR: dict[Sensor, frozenset[str]] = {
    "rgb": frozenset(
        {
            "cluster_uniformity_rgb_lab_global_centroid_effective_rank",
            "glcm_dgci_global_entropy",
            "tamura_dgci_adaptive_response_mean",
            "edge_dgci_smooth1px_sobel_mean",
            "edge_dgci_smooth2p5cm_sobel_mean",
            "glcm_dgci_w40cm_entropy",
            "grid_uniformity_dgci_cell2p5cm_cell_mean_std",
        }
    ),
    "ms": frozenset(
        {
            "cluster_uniformity_ms_bands_global_centroid_effective_rank",
            "glcm_ndvi_global_entropy",
            "tamura_ndvi_adaptive_response_mean",
            "edge_ndvi_smooth1px_sobel_mean",
            "edge_ndvi_smooth2p5cm_sobel_mean",
            "glcm_ndvi_w40cm_entropy",
            "grid_uniformity_ndvi_cell2p5cm_cell_mean_std",
        }
    ),
}

CORE_STRUCTURAL_METRICS = {
    "glcm": ("contrast", "entropy"),
    "lbp": ("entropy",),
    "edge": ("edge_density_fraction", "sobel_mean"),
    "density": (
        "high_fraction",
        "blob_area_mean_cm2",
        "effective_blob_density_per_m2",
        "effective_component_density_per_m2",
    ),
    "quantile_patch_density": ("low_fraction", "effective_component_density_per_m2"),
    "grid_uniformity": ("cell_mean_std", "cell_coverage_std"),
    "cluster_uniformity": ("effective_num_clusters", "centroid_effective_rank"),
    "frequency": (
        "energy_weighted_mean_wavelength_cm",
        "peak_wavelength_cm",
        "spectral_entropy",
    ),
    "gabor": ("energy_mean", "energy_std", "energy_p95"),
    "wavelet": ("effective_texture_scale_cm",),
    "tamura": ("selected_scale_px_mean", "dominant_scale_fraction", "response_mean"),
    "spatial_lag_autocorr": ("lag_moran_i", "lag_geary_c"),
}


class StructuralScaleClass(str, Enum):
    PHYSICAL_FIXED = "physical_fixed"
    PIXEL_FIXED = "pixel_fixed"
    ADAPTIVE = "adaptive"
    GLOBAL = "global"


@dataclass(frozen=True)
class StructuralFeatureID:
    family: str
    representation: str
    scale_class: StructuralScaleClass
    scale_label: str
    metric: str


@dataclass(frozen=True)
class RequestedScale:
    value: float
    unit: ScaleUnit

    def __post_init__(self) -> None:
        if self.unit not in ("px", "cm"):
            raise ValueError(f"Invalid scale unit: {self.unit!r}")
        if self.value <= 0:
            raise ValueError("Requested scale value must be positive.")


@dataclass(frozen=True)
class StructuralFeatureSpec:
    feature_id: StructuralFeatureID
    requested_value: float | int | None
    requested_unit: str | None
    profiles: tuple[Profile, ...]
    output_units: str = ""
    requires_gsd_for_calculation: bool = False
    requires_gsd_for_units: bool = False
    sensors: tuple[Sensor, ...] = ("rgb", "ms")
    optional_dependency: str | None = None

    @property
    def family(self) -> str:
        return self.feature_id.family

    @property
    def representation(self) -> str:
        return self.feature_id.representation

    @property
    def metric(self) -> str:
        return self.feature_id.metric

    @property
    def public_name(self) -> str:
        return build_structural_feature_name(self.feature_id)

    def __post_init__(self) -> None:
        if self.family not in STRUCTURAL_FAMILIES:
            raise ValueError(f"Invalid structural family: {self.family!r}")
        if not self.representation:
            raise ValueError("Structural representation is required.")
        if not self.metric:
            raise ValueError("Structural metric is required.")
        if not self.sensors or any(
            sensor not in ("rgb", "ms") for sensor in self.sensors
        ):
            raise ValueError(f"Invalid sensors: {self.sensors!r}")
        validate_profile_membership(self.profiles)


@dataclass(frozen=True)
class StructuralComputationContext:
    pixel_size_cm: float | None
    scale_basis: ScaleBasis
    valid_mask: np.ndarray | None
    diagnostics_enabled: bool = False
    strict: bool = True


@dataclass(frozen=True)
class ResolvedPhysicalScale:
    requested_cm: float
    raw_px: float
    resolved_px: int | None
    realized_cm: float | None
    relative_error: float | None
    status: str


@dataclass(frozen=True)
class StructuralDiagnosticRecord:
    image_id: str | None = None
    sensor: str | None = None
    mask_mode: str | None = None
    family: str | None = None
    representation: str | None = None
    scale_class: str | None = None
    scale_label: str | None = None
    requested_scale_value: float | int | None = None
    requested_scale_unit: str | None = None
    gsd_cm_per_px: float | None = None
    raw_resolved_scale_px: float | None = None
    resolved_scale_px: int | None = None
    realized_scale_cm: float | None = None
    relative_scale_rounding_error: float | None = None
    valid_pixel_count: int | None = None
    valid_support_count: int | None = None
    valid_pair_count: int | None = None
    status: str = "computed"
    reason: str | None = None
    exception_type: str | None = None
    exception_message: str | None = None
    extra: dict[str, float | int | str] = field(default_factory=dict)


@dataclass
class StructuralKernelResult:
    values: dict[StructuralFeatureID, float]
    diagnostics: list[StructuralDiagnosticRecord] = field(default_factory=list)
    artifacts: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class StructuralProductionPlan:
    """Concrete selected structural schema and kernel production identifiers."""

    specs_by_target: dict[tuple[str, str], tuple[StructuralFeatureSpec, ...]]
    production_ids_by_target: dict[tuple[str, str], frozenset[StructuralFeatureID]]

    @property
    def expected_names_by_target(self) -> dict[tuple[str, str], tuple[str, ...]]:
        return {
            target: tuple(spec.public_name for spec in specs)
            for target, specs in self.specs_by_target.items()
        }

    @property
    def production_keys_by_target(self) -> dict[tuple[str, str], frozenset[str]]:
        return {
            target: frozenset(_production_key(feature_id) for feature_id in feature_ids)
            for target, feature_ids in self.production_ids_by_target.items()
        }

    @property
    def output_name_by_production_key(self) -> dict[tuple[str, str], dict[str, str]]:
        return {
            target: {
                _production_key(spec.feature_id): spec.public_name for spec in specs
            }
            for target, specs in self.specs_by_target.items()
        }

    @property
    def expected_names(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                spec.public_name
                for specs in self.specs_by_target.values()
                for spec in specs
            )
        )

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(
            sorted({family for family, _representation in self.specs_by_target})
        )


_LBP_FEATURES = tuple(f"bin_{idx:02d}" for idx in range(10)) + (
    "entropy",
    "dominant_fraction",
    "uniform_fraction",
    "nonuniform_fraction",
)
_WAVELET_SCALE_FEATURES = (
    "approx_scale_cm",
    "detail_energy_mean",
    "detail_energy_std",
    "detail_energy_median",
    "detail_energy_p75",
    "detail_energy_p95",
    "directionality_fraction",
    "horizontal_fraction",
    "vertical_fraction",
    "diagonal_fraction",
)
_WAVELET_APPROX_FEATURES = (
    "approximation_energy_mean",
    "approximation_energy_std",
    "approximation_energy_median",
    "approximation_energy_p75",
    "approximation_energy_p95",
)
_WAVELET_METHOD_FEATURES = ("effective_texture_scale_cm",)
_FREQUENCY_SCALE_FEATURES = ("energy_fraction", "mean_power")
_FREQUENCY_METHOD_FEATURES = (
    "peak_wavelength_cm",
    "energy_weighted_mean_wavelength_cm",
    "spectral_entropy",
)
_TAMURA_METHOD_FEATURES = (
    "selected_scale_px_mean",
    "selected_scale_px_std",
    "selected_scale_px_min",
    "selected_scale_px_max",
    "selected_scale_px_median",
    "selected_scale_px_p25",
    "selected_scale_px_p75",
    "selected_scale_px_p95",
    "response_mean",
    "response_std",
    "response_min",
    "response_max",
    "response_median",
    "response_p25",
    "response_p75",
    "response_p95",
    "dominant_scale_px",
    "dominant_scale_fraction",
) + tuple(
    item
    for candidate_px in kernels.TAMURA_CANDIDATE_SCALES_PX
    for item in (f"scale_{int(candidate_px):02d}px_fraction",)
)
_EDGE_FEATURES = (
    "sobel_mean",
    "sobel_std",
    "sobel_p95",
    "edge_density_fraction",
    "orientation_entropy",
    "orientation_dominant_fraction",
) + tuple(f"orientation_bin_{idx:02d}" for idx in range(kernels.EDGE_ORIENTATION_BINS))
_SPATIAL_LAG_FEATURES = ("lag_moran_i", "lag_geary_c")
_DENSITY_FEATURES = (
    "otsu_threshold_u8",
    "high_fraction",
    "low_fraction",
    "blob_count",
    "blob_area_mean_cm2",
    "blob_area_std_cm2",
    "blob_area_max_cm2",
    "largest_blob_fraction",
    "blob_density_per_m2",
    "effective_blob_density_per_m2",
)
_QUANTILE_PATCH_DENSITY_FEATURES = (
    "low_quantile_threshold_u8",
    "low_fraction",
    "component_count",
    "small_component_count",
    "small_component_fraction",
    "small_component_area_sum_cm2",
    "component_area_mean_cm2",
    "component_area_std_cm2",
    "component_area_max_cm2",
    "patch_density_index",
    "effective_component_density_per_m2",
)
_GRID_UNIFORMITY_FEATURES = (
    "cell_mean_variance",
    "cell_mean_std",
    "cell_mean_range",
    "cell_mean_interdecile_range",
    "cell_coverage_variance",
    "cell_coverage_std",
    "cell_coverage_range",
    "grid_heterogeneity_raw",
    "grid_uniformity_raw",
)
_CLUSTER_UNIFORMITY_FEATURES = (
    "largest_fraction",
    "smallest_fraction",
    "cluster_entropy",
    "mean_intra_variance",
    "center_distance_mean",
    "center_distance_max",
    "cluster_separation_silhouette",
    "effective_num_clusters",
    "gini_cluster_size",
    "centroid_convex_hull_volume",
    "centroid_mst_length",
    "centroid_effective_rank",
    "cluster_stability_ari_mean",
)


def validate_profile_membership(profiles: tuple[Profile, ...]) -> None:
    if profiles not in VALID_PROFILE_MEMBERSHIPS:
        raise ValueError(
            "Profile membership must be cumulative: "
            "('minimal', 'core', 'extended'), ('core', 'extended'), or ('extended',)."
        )


def validate_scale_basis(scale_basis: str) -> ScaleBasis:
    value = str(scale_basis).lower()
    if value not in {"physical", "pixel", "both"}:
        raise ValueError(
            "structural.scale_basis must be one of: physical, pixel, both."
        )
    return value  # type: ignore[return-value]


def build_structural_feature_name(
    feature_id: StructuralFeatureID | StructuralFeatureSpec,
) -> str:
    if isinstance(feature_id, StructuralFeatureSpec):
        feature_id = feature_id.feature_id
    return f"{feature_id.family}_{feature_id.representation}_{feature_id.scale_label}_{feature_id.metric}"


def resolve_physical_scale(
    value_cm: float, pixel_size_cm: float | None, *, minimum: int = 1, odd: bool = False
) -> ResolvedPhysicalScale:
    if pixel_size_cm is None:
        return ResolvedPhysicalScale(
            value_cm, float("nan"), None, None, None, "missing_gsd"
        )
    raw_px = float(value_cm) / float(pixel_size_cm)
    if raw_px < minimum:
        return ResolvedPhysicalScale(
            value_cm, raw_px, None, None, None, "below_minimum_pixel_support"
        )
    resolved_px = max(minimum, int(round(raw_px)))
    if odd and resolved_px % 2 == 0:
        resolved_px += 1
    realized_cm = resolved_px * pixel_size_cm
    relative_error = abs(realized_cm - value_cm) / value_cm if value_cm else None
    return ResolvedPhysicalScale(
        value_cm, raw_px, resolved_px, realized_cm, relative_error, "computed"
    )


def _profile_metric_allowed(family: str, metric: str, profile: Profile) -> bool:
    if profile == "extended":
        return True
    metrics = (
        MINIMAL_STRUCTURAL_METRICS if profile == "minimal" else CORE_STRUCTURAL_METRICS
    )
    return any(metric.endswith(allowed) for allowed in metrics.get(family, ()))


def _minimal_feature_allowed(
    *,
    sensor: Sensor,
    family: str,
    representation: str,
    scale_label: str,
    metric: str,
) -> bool:
    feature_id = StructuralFeatureID(
        family=family,
        representation=representation,
        scale_class=StructuralScaleClass.GLOBAL,
        scale_label=scale_label,
        metric=metric,
    )
    return (
        build_structural_feature_name(feature_id)
        in MINIMAL_STRUCTURAL_FEATURES_BY_SENSOR[sensor]
    )


def _core_feature_allowed(
    *,
    sensor: Sensor,
    family: str,
    representation: str,
    scale_label: str,
    metric: str,
) -> bool:
    if _minimal_feature_allowed(
        sensor=sensor,
        family=family,
        representation=representation,
        scale_label=scale_label,
        metric=metric,
    ):
        return True

    if sensor == "rgb":
        if family == "density" and representation == "dgci":
            return scale_label == "global" and metric == "blob_area_mean_cm2"
        if family == "glcm" and representation == "hue_cos":
            return metric == "entropy" and scale_label in {"global", "w15cm"}
        if family == "glcm" and representation == "grayscale":
            return (metric == "entropy" and scale_label in {"global", "w15cm"}) or (
                metric == "correlation" and scale_label in {"global", "d1px_w3px"}
            )
        if family == "tamura" and representation == "hue_cos":
            return scale_label == "adaptive" and metric in {
                "selected_scale_px_mean",
                "dominant_scale_fraction",
                "response_mean",
            }
        if family == "tamura" and representation == "grayscale":
            return scale_label == "adaptive" and metric in {
                "selected_scale_px_mean",
                "dominant_scale_fraction",
                "response_mean",
            }
        if family == "grid_uniformity" and representation == "hue_cos":
            return metric == "cell_mean_std" and scale_label in {"cell15cm", "cell40cm"}
        if family == "spatial_lag_autocorr" and representation == "hue_cos":
            return metric == "lag_moran_i" and scale_label == "lag1px"
        if family == "edge" and representation == "grayscale":
            return metric == "sobel_mean" and scale_label in {"smooth1px", "smooth15cm"}
        if family == "lbp" and representation == "dgci":
            return metric == "entropy" and scale_label in {"r1px", "r5cm"}
        if family == "lbp" and representation == "grayscale":
            return metric == "entropy" and scale_label in {"r1px", "r5cm"}
        if family == "gabor" and representation == "dgci":
            return metric == "energy_mean" and scale_label == "wl8px"
        if family == "gabor" and representation == "grayscale":
            return metric == "energy_mean" and scale_label == "wl8px"
        if family == "glcm" and representation == "dgci":
            return metric == "correlation" and scale_label in {"global", "d1px_w3px"}
        return False

    if family == "density" and representation == "ndvi":
        return scale_label == "global" and metric == "blob_area_mean_cm2"
    if family == "lbp" and representation == "ndvi":
        return metric == "entropy" and scale_label in {"r1px", "r5cm"}
    if family == "lbp" and representation == "ms_grayscale":
        return metric == "entropy" and scale_label in {"r1px", "r5cm"}
    if family == "gabor" and representation == "ndvi":
        return metric == "energy_mean" and scale_label == "wl8px"
    if family == "gabor" and representation == "ms_grayscale":
        return metric == "energy_mean" and scale_label == "wl8px"
    if family == "glcm" and representation == "ndvi":
        return metric == "correlation" and scale_label in {"global", "d1px_w3px"}
    if family == "glcm" and representation == "ms_grayscale":
        return (metric == "entropy" and scale_label in {"global", "w15cm"}) or (
            metric == "correlation" and scale_label in {"global", "d1px_w3px"}
        )
    if family == "edge" and representation == "ms_grayscale":
        return metric == "sobel_mean" and scale_label in {"smooth1px", "smooth15cm"}
    if family == "tamura" and representation == "ms_grayscale":
        return scale_label == "adaptive" and metric in {
            "selected_scale_px_mean",
            "dominant_scale_fraction",
            "response_mean",
        }
    if family == "spatial_lag_autocorr" and representation == "ms_grayscale":
        return metric == "lag_moran_i" and scale_label == "lag1px"
    return False


def _minimal_scale_allowed(scale_class: StructuralScaleClass, scale_label: str) -> bool:
    return scale_class in {
        StructuralScaleClass.PIXEL_FIXED,
        StructuralScaleClass.ADAPTIVE,
        StructuralScaleClass.GLOBAL,
    } or scale_label in {
        "w2p5cm",
        "r2p5cm",
        "smooth2p5cm",
        "lag2p5cm",
        "cell2p5cm",
        "scale2p5cm",
    }


def _profile_scale_allowed(
    scale_class: StructuralScaleClass, scale_label: str, profile: Profile
) -> bool:
    if profile == "minimal":
        return _minimal_scale_allowed(scale_class, scale_label)
    return True


def _metric_requires_gsd_units(metric: str) -> bool:
    return any(token in metric for token in ("_cm", "cm2", "per_m2", "wavelength_cm"))


def _sensor_for_representation(representation: str) -> tuple[Sensor, ...]:
    sensors: list[Sensor] = []
    if representation in RGB_REPRESENTATIONS:
        sensors.append("rgb")
    if representation in MS_REPRESENTATIONS:
        sensors.append("ms")
    if not sensors:
        raise ValueError(f"Unknown structural representation: {representation}")
    return tuple(sensors)  # type: ignore[return-value]


def _family_representations(family: str, sensor: Sensor) -> tuple[str, ...]:
    if sensor == "rgb" and family == "cluster_uniformity":
        return ("rgb_lab",)
    if sensor == "ms" and family == "cluster_uniformity":
        return ("ms_bands",)
    if sensor == "rgb":
        if family in {"density", "quantile_patch_density"}:
            return ("dgci", "grayscale")
        if family in {"grid_uniformity", "spatial_lag_autocorr"}:
            return ("dgci", "hue_cos")
        if family == "edge":
            return ("dgci", "hue_cos", "hue_sin", "grayscale")
        if family in {"gabor", "tamura"}:
            return ("dgci", "hue_cos", "grayscale")
        if family in {"wavelet", "frequency"}:
            return ("dgci", "grayscale")
        return ("dgci", "hue_cos", "hue_sin", "grayscale")
    if family in {"density", "quantile_patch_density", "grid_uniformity"}:
        return ("ndvi",)
    return ("ndvi", "ms_grayscale")


def _scale_specs(
    family: str,
) -> tuple[
    tuple[StructuralScaleClass, str, float | int | None, str | None, tuple[str, ...]],
    ...,
]:
    if family == "glcm":
        return (
            (
                StructuralScaleClass.PIXEL_FIXED,
                "d1px_w3px",
                1,
                "px",
                tuple(kernels.GLCM_FEATURES),
            ),
            *(
                (
                    StructuralScaleClass.PHYSICAL_FIXED,
                    f"w{kernels.fixed_cm_scale_label(cm)}",
                    cm,
                    "cm",
                    tuple(name for name in kernels.GLCM_FEATURES if name != "contrast"),
                )
                for cm in kernels.GLCM_WINDOW_SCALES_CM
            ),
            (
                StructuralScaleClass.GLOBAL,
                "global",
                None,
                None,
                tuple(name for name in kernels.GLCM_FEATURES if name != "contrast"),
            ),
        )
    if family == "lbp":
        return (
            (StructuralScaleClass.PIXEL_FIXED, "r1px", 1, "px", _LBP_FEATURES),
            *(
                (
                    StructuralScaleClass.PHYSICAL_FIXED,
                    f"r{kernels.fixed_cm_scale_label(cm)}",
                    cm,
                    "cm",
                    _LBP_FEATURES,
                )
                for cm in kernels.LBP_RADIUS_SCALES_CM
            ),
        )
    if family == "gabor":
        return (
            (
                StructuralScaleClass.PIXEL_FIXED,
                f"wl{kernels.px_label(kernels.GABOR_NATIVE_WAVELENGTH_PX)}",
                kernels.GABOR_NATIVE_WAVELENGTH_PX,
                "px",
                kernels.GABOR_SUMMARY_FEATURES,
            ),
        )
    if family == "wavelet":
        return (
            *(
                (
                    StructuralScaleClass.PHYSICAL_FIXED,
                    f"scale{kernels.fixed_cm_scale_label(cm)}",
                    cm,
                    "cm",
                    _WAVELET_SCALE_FEATURES,
                )
                for cm in kernels.WAVELET_SCALES_CM
            ),
            (
                StructuralScaleClass.ADAPTIVE,
                "adaptive",
                None,
                None,
                _WAVELET_APPROX_FEATURES + _WAVELET_METHOD_FEATURES,
            ),
        )
    if family == "frequency":
        return (
            *(
                (
                    StructuralScaleClass.PHYSICAL_FIXED,
                    f"wl{kernels.fixed_cm_scale_label(cm)}",
                    cm,
                    "cm",
                    _FREQUENCY_SCALE_FEATURES,
                )
                for cm in kernels.FREQUENCY_WAVELENGTHS_CM
            ),
            (
                StructuralScaleClass.ADAPTIVE,
                "adaptive",
                None,
                None,
                _FREQUENCY_METHOD_FEATURES,
            ),
        )
    if family == "tamura":
        return (
            (
                StructuralScaleClass.ADAPTIVE,
                "adaptive",
                None,
                None,
                _TAMURA_METHOD_FEATURES,
            ),
        )
    if family == "edge":
        return (
            (StructuralScaleClass.PIXEL_FIXED, "smooth1px", 1, "px", _EDGE_FEATURES),
            *(
                (
                    StructuralScaleClass.PHYSICAL_FIXED,
                    f"smooth{kernels.fixed_cm_scale_label(cm)}",
                    cm,
                    "cm",
                    tuple(
                        name
                        for name in _EDGE_FEATURES
                        if name != "edge_density_fraction"
                    ),
                )
                for cm in kernels.EDGE_SCALES_CM
            ),
        )
    if family == "spatial_lag_autocorr":
        return (
            (
                StructuralScaleClass.PIXEL_FIXED,
                "lag1px",
                1,
                "px",
                _SPATIAL_LAG_FEATURES,
            ),
            *(
                (
                    StructuralScaleClass.PHYSICAL_FIXED,
                    f"lag{kernels.fixed_cm_scale_label(cm)}",
                    cm,
                    "cm",
                    _SPATIAL_LAG_FEATURES,
                )
                for cm in kernels.SPATIAL_LAG_SCALES_CM
            ),
        )
    if family == "density":
        return ((StructuralScaleClass.GLOBAL, "global", None, None, _DENSITY_FEATURES),)
    if family == "quantile_patch_density":
        return (
            (
                StructuralScaleClass.GLOBAL,
                "global",
                None,
                None,
                _QUANTILE_PATCH_DENSITY_FEATURES,
            ),
        )
    if family == "grid_uniformity":
        return tuple(
            (
                StructuralScaleClass.PHYSICAL_FIXED,
                f"cell{kernels.fixed_cm_scale_label(cm)}",
                cm,
                "cm",
                _GRID_UNIFORMITY_FEATURES,
            )
            for cm in kernels.GRID_CELL_SCALES_CM
        )
    if family == "cluster_uniformity":
        return (
            (
                StructuralScaleClass.GLOBAL,
                "global",
                None,
                None,
                _CLUSTER_UNIFORMITY_FEATURES,
            ),
        )
    raise ValueError(f"Unknown structural family: {family}")


def _scale_basis_allows(
    scale_class: StructuralScaleClass, scale_basis: ScaleBasis
) -> bool:
    if scale_class in {StructuralScaleClass.ADAPTIVE, StructuralScaleClass.GLOBAL}:
        return True
    if scale_class == StructuralScaleClass.PHYSICAL_FIXED:
        return scale_basis in {"physical", "both"}
    if scale_class == StructuralScaleClass.PIXEL_FIXED:
        return scale_basis in {"pixel", "both"}
    return False


def _production_key(feature_id: StructuralFeatureID) -> str:
    return f"{feature_id.scale_label}_{feature_id.metric}"


def _specs_for_target(
    family: str,
    representation: str,
    sensor: Sensor,
    profile: Profile,
    scale_basis: ScaleBasis,
) -> tuple[StructuralFeatureSpec, ...]:
    specs: list[StructuralFeatureSpec] = []
    for (
        scale_class,
        scale_label,
        requested_value,
        requested_unit,
        metrics,
    ) in _scale_specs(family):
        if not _scale_basis_allows(scale_class, scale_basis):
            continue
        if profile != "minimal" and not _profile_scale_allowed(
            scale_class, scale_label, profile
        ):
            continue
        for metric in metrics:
            if profile == "minimal":
                if not _minimal_feature_allowed(
                    sensor=sensor,
                    family=family,
                    representation=representation,
                    scale_label=scale_label,
                    metric=metric,
                ):
                    continue
            elif profile == "core":
                if not _core_feature_allowed(
                    sensor=sensor,
                    family=family,
                    representation=representation,
                    scale_label=scale_label,
                    metric=metric,
                ):
                    continue
            elif not _profile_metric_allowed(family, metric, profile):
                continue
            feature_id = StructuralFeatureID(
                family=family,
                representation=representation,
                scale_class=scale_class,
                scale_label=scale_label,
                metric=metric,
            )
            specs.append(
                StructuralFeatureSpec(
                    feature_id=feature_id,
                    requested_value=requested_value,
                    requested_unit=requested_unit,
                    profiles=(
                        ("minimal", "core", "extended")
                        if profile == "minimal"
                        else (
                            ("core", "extended") if profile == "core" else ("extended",)
                        )
                    ),
                    output_units="",
                    requires_gsd_for_calculation=scale_class
                    == StructuralScaleClass.PHYSICAL_FIXED,
                    requires_gsd_for_units=_metric_requires_gsd_units(metric),
                    sensors=_sensor_for_representation(representation),
                    optional_dependency=None,
                )
            )
    return tuple(specs)


def structural_production_plan(
    *,
    sensor: Sensor,
    profile: Profile,
    pixel_size_cm: float | None = None,
    image_shape: tuple[int, int] | None = None,
    scale_basis: ScaleBasis = "both",
    skipped_families: tuple[str, ...] = (),
) -> StructuralProductionPlan:
    """Return expected structural names and exact production identifiers."""

    scale_basis = validate_scale_basis(scale_basis)
    if sensor not in ("rgb", "ms"):
        raise ValueError(f"Unknown sensor: {sensor}")
    if profile not in PROFILE_HIERARCHY:
        raise ValueError(f"Unknown profile: {profile}")
    if pixel_size_cm is not None and pixel_size_cm <= 0:
        raise ValueError("pixel_size_cm must be positive.")
    unknown_skips = sorted(set(skipped_families) - set(STRUCTURAL_FAMILIES))
    if unknown_skips:
        raise ValueError(
            f"Unknown skipped structural families: {', '.join(unknown_skips)}"
        )

    specs_by_target: dict[tuple[str, str], tuple[StructuralFeatureSpec, ...]] = {}
    production_ids_by_target: dict[tuple[str, str], frozenset[StructuralFeatureID]] = {}
    for family in STRUCTURAL_FAMILIES:
        if family in skipped_families:
            continue
        for representation in _family_representations(family, sensor):
            specs = _specs_for_target(
                family, representation, sensor, profile, scale_basis
            )
            if not specs:
                continue
            target = (family, representation)
            specs_by_target[target] = tuple(
                sorted(specs, key=lambda spec: spec.public_name)
            )
            production_ids = [
                spec.feature_id
                for spec in specs
                if not (
                    (spec.requires_gsd_for_calculation or spec.requires_gsd_for_units)
                    and pixel_size_cm is None
                )
            ]
            production_ids_by_target[target] = frozenset(production_ids)
    return StructuralProductionPlan(
        specs_by_target=specs_by_target,
        production_ids_by_target=production_ids_by_target,
    )


def expected_structural_features(
    *,
    sensor: Sensor,
    profile: Profile,
    pixel_size_cm: float | None = None,
    image_shape: tuple[int, int] | None = None,
    scale_basis: ScaleBasis = "both",
    skipped_families: tuple[str, ...] = (),
) -> tuple[str, ...]:
    return structural_production_plan(
        sensor=sensor,
        profile=profile,
        pixel_size_cm=pixel_size_cm,
        image_shape=image_shape,
        scale_basis=scale_basis,
        skipped_families=skipped_families,
    ).expected_names


STRUCTURAL_FEATURE_SPECS: tuple[StructuralFeatureSpec, ...] = tuple(
    spec
    for sensor in ("rgb", "ms")
    for family in STRUCTURAL_FAMILIES
    for representation in _family_representations(family, sensor)  # type: ignore[arg-type]
    for spec in _specs_for_target(family, representation, sensor, "extended", "both")  # type: ignore[arg-type]
)


__all__ = [
    "CORE_STRUCTURAL_METRICS",
    "MINIMAL_STRUCTURAL_METRICS",
    "MINIMAL_STRUCTURAL_FEATURES_BY_SENSOR",
    "PROFILE_HIERARCHY",
    "Profile",
    "RequestedScale",
    "ResolvedPhysicalScale",
    "ScaleBasis",
    "ScaleUnit",
    "Sensor",
    "STRUCTURAL_FEATURE_SPECS",
    "STRUCTURAL_FAMILIES",
    "StructuralComputationContext",
    "StructuralDiagnosticRecord",
    "StructuralFeatureID",
    "StructuralFeatureSpec",
    "StructuralKernelResult",
    "StructuralProductionPlan",
    "StructuralScaleClass",
    "build_structural_feature_name",
    "expected_structural_features",
    "resolve_physical_scale",
    "structural_production_plan",
    "validate_profile_membership",
    "validate_scale_basis",
]
