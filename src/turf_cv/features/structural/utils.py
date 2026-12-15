"""Reusable helpers for structural feature blocks."""

from __future__ import annotations

import logging
import math
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

from ..common import RequestedFeatures

logger = logging.getLogger(__name__)

ProductionKeys = set[str] | None

DEFAULT_FAMILIES = (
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
)
FINAL_REPRESENTATIONS = (
    "hue_cos",
    "hue_sin",
    "grayscale",
    "dgci",
    "ndvi",
    "ms_grayscale",
)
CLUSTER_REPRESENTATIONS = ("rgb_lab", "ms_bands")
CLUSTER_UNIFORMITY_RANDOM_STATE = 42
CLUSTER_UNIFORMITY_K = 6
CLUSTER_UNIFORMITY_STABILITY_RUNS = 5
DEFAULT_CLUSTER_UNIFORMITY_MAX_PIXELS = 20_000
CLUSTER_UNIFORMITY_MAX_PIXELS: int | None = DEFAULT_CLUSTER_UNIFORMITY_MAX_PIXELS
THETAS_DEG = (0, 45, 90, 135)
SUMMARY_STATS = ("mean", "std", "median", "p75", "p95")
REFERENCE_PIXEL_SIZE_CM = 0.55
GLCM_LEVELS = 32
GLCM_OFFSETS = ((0, 1), (-1, 1), (-1, 0), (-1, -1))
GLCM_FEATURES = ("contrast", "homogeneity", "energy", "entropy", "correlation")
GLCM_DISTANCE_PX = 1
GLCM_NATIVE_WINDOW_PX = 3
GLCM_WINDOW_SCALES_CM = (2.5, 5.0, 15.0, 40.0)
GABOR_NATIVE_WAVELENGTH_PX = 8
GABOR_SUMMARY_FEATURES = (
    "energy_mean",
    "energy_std",
    "energy_median",
    "energy_p75",
    "energy_p95",
)
GABOR_METHOD_FEATURES: tuple[str, ...] = ()
REFERENCE_EDGE_REGIONAL_WINDOW_PX = 21
EDGE_REGIONAL_SMOOTHING_WINDOW_CM = (
    REFERENCE_PIXEL_SIZE_CM * REFERENCE_EDGE_REGIONAL_WINDOW_PX
)
EDGE_SCALES_CM = (2.5, 5.0, 15.0)
EDGE_ORIENTATION_BINS = 8
SPATIAL_LAG_SCALES_CM = (2.5, 5.0, 15.0)
FREQUENCY_WAVELENGTHS_CM = (2.5, 5.0, 15.0, 75.0)
WAVELET_SCALES_CM = (2.5, 5.0, 15.0)
LBP_RADIUS_SCALES_CM = (2.5, 5.0, 15.0, 40.0)
TAMURA_CANDIDATE_SCALES_PX = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32)
QUANTILE_PATCH_DENSITY_LOW_QUANTILE = 0.15
QUANTILE_PATCH_DENSITY_SMALL_COMPONENT_MAX_AREA_FRAC = 0.0025
QUANTILE_PATCH_DENSITY_MIN_COMPONENT_PIXELS = 3
GRID_CELL_SCALES_CM = (2.5, 15.0, 40.0)
DYNAMIC_GSD_FAMILIES = {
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
    "grid_uniformity",
    "cluster_uniformity",
}


def _feature_key(scale: str, feature: str) -> str:
    return f"{scale}_{feature}"


def requested_structural_features(production_keys: ProductionKeys) -> RequestedFeatures:
    return RequestedFeatures.from_optional(production_keys)


def requested_structural_scale(production_keys: ProductionKeys, scale: str):
    return requested_structural_features(production_keys).scaled(scale)


def _wants(production_keys: ProductionKeys, scale: str, feature: str) -> bool:
    return requested_structural_scale(production_keys, scale).wants(feature)


def _wants_scale(production_keys: ProductionKeys, scale: str) -> bool:
    return requested_structural_features(production_keys).wants_prefix(f"{scale}_")


def _production_values(
    values: dict[str, float], production_keys: ProductionKeys, scale: str
) -> dict[str, float]:
    requested = requested_structural_scale(production_keys, scale)
    return {name: values[name] for name in requested.names_from(values)}


def compute_standardized_moments(
    values: np.ndarray,
    *,
    prefix: str | None,
    orders: Iterable[int] = (5, 6),
) -> Dict[str, float]:
    """Return standardized central moments for the supplied values."""

    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]

    result: Dict[str, float] = {}
    key_prefix = f"{prefix}_" if prefix else ""

    if arr.size == 0:
        for order in orders:
            result[f"{key_prefix}moment_standardized_{order}"] = float("nan")
        return result

    mean = float(np.mean(arr))
    centered = arr - mean
    std = float(np.std(centered))
    if std <= 1e-12:
        for order in orders:
            result[f"{key_prefix}moment_standardized_{order}"] = float("nan")
        return result

    for order in orders:
        result[f"{key_prefix}moment_standardized_{order}"] = float(
            np.mean(centered**order) / (std**order)
        )
    return result


def otsu_threshold(array: np.ndarray) -> Tuple[float, Optional[float]]:
    """Compute an Otsu threshold in the original value range."""

    values = np.asarray(array, dtype=np.float32).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size <= 1:
        return float("nan"), None

    min_val = float(np.min(values))
    max_val = float(np.max(values))
    if np.isclose(max_val, min_val):
        return float("nan"), None

    scaled = ((values - min_val) / (max_val - min_val) * 255.0).astype(np.uint8)
    _, threshold = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold_original = min_val + (threshold / 255.0) * (max_val - min_val)
    return float(np.asarray(threshold_original).reshape(-1)[0]), float(max_val)


def compute_otsu_metrics(array: np.ndarray, prefix: str) -> Dict[str, float]:
    """Return Otsu threshold and foreground fraction for a numeric array."""

    feature_keys = {
        f"{prefix}_otsu_threshold": float("nan"),
        f"{prefix}_otsu_foreground_fraction": float("nan"),
    }

    threshold_original, _ = otsu_threshold(array)
    threshold_original = float(np.asarray(threshold_original).reshape(-1)[0])
    if math.isnan(threshold_original):
        return feature_keys

    values = np.asarray(array, dtype=np.float32).reshape(-1)
    values = values[np.isfinite(values)]
    feature_keys[f"{prefix}_otsu_threshold"] = threshold_original
    feature_keys[f"{prefix}_otsu_foreground_fraction"] = float(
        np.mean(values > threshold_original)
    )
    return feature_keys


def odd_round(value: float, *, minimum: int = 3) -> int:
    rounded = max(minimum, int(round(value)))
    if rounded % 2 == 0:
        rounded += 1
    return rounded


def cm_label(value: float) -> str:
    """Return a compact ASCII-safe centimeter label for feature names."""

    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    if text == "-0":
        text = "0"
    return f"{text.replace('.', 'p')}cm"


def gsd_label(pixel_size_cm: float | None) -> str:
    if pixel_size_cm is None:
        return "gsdNA"
    return f"gsd{cm_label(pixel_size_cm)}"


def px_label(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    if text == "-0":
        text = "0"
    return f"{text.replace('.', 'p')}px"


def scale_length_label(value_px: float, pixel_size_cm: float) -> str:
    return cm_label(value_px * pixel_size_cm)


def scale_pair_label(width_px: float, height_px: float, pixel_size_cm: float) -> str:
    return cm_pair_label(width_px * pixel_size_cm, height_px * pixel_size_cm)


def cm_pair_label(width_cm: float, height_cm: float) -> str:
    return f"{cm_label(width_cm).removesuffix('cm')}x{cm_label(height_cm)}"


def fixed_cm_scale_label(value_cm: float) -> str:
    return cm_label(value_cm)


def cm_to_px(
    value_cm: float, pixel_size_cm: float, *, minimum: int = 1, odd: bool = False
) -> int | None:
    raw_px = float(value_cm) / float(pixel_size_cm)
    if raw_px < minimum:
        return None
    px = max(minimum, int(round(raw_px)))
    if odd and px % 2 == 0:
        px += 1
    return px


def wants_feature(production_keys: ProductionKeys, scale: str, feature: str) -> bool:
    return _wants(production_keys, scale, feature)


def production_values_for_scale(
    values: dict[str, float], production_keys: ProductionKeys, scale: str
) -> dict[str, float]:
    requested = requested_structural_scale(production_keys, scale)
    return {name: values[name] for name in requested.names_from(values)}


def pixel_scale_values_only(
    values: dict[str, float], scale: str, feature_names: set[str]
) -> dict[str, float]:
    if "px" in scale:
        return values
    return {name: value for name, value in values.items() if name not in feature_names}


FeatureItem = tuple[str, str, float]


def finite_values(values: np.ndarray) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    return flat[np.isfinite(flat)]


def summarize(values: np.ndarray, prefix: str) -> list[tuple[str, float]]:
    finite = finite_values(values)
    if finite.size == 0:
        return [(f"{prefix}_{stat}", float("nan")) for stat in SUMMARY_STATS]
    return [
        (f"{prefix}_mean", float(np.mean(finite))),
        (f"{prefix}_std", float(np.std(finite))),
        (f"{prefix}_median", float(np.median(finite))),
        (f"{prefix}_p75", float(np.percentile(finite, 75))),
        (f"{prefix}_p95", float(np.percentile(finite, 95))),
    ]


def entropy_from_probs(probs: np.ndarray) -> float:
    nonzero = probs[probs > 0]
    return float(-np.sum(nonzero * np.log2(nonzero))) if nonzero.size else 0.0


def _texture_valid_mask(
    valid_mask: np.ndarray | None, shape: tuple[int, int]
) -> np.ndarray | None:
    if valid_mask is None:
        return None
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.shape != shape:
        raise ValueError(
            f"valid_mask shape {mask.shape} does not match layer shape {shape}"
        )
    return mask


def eroded_summary_mask(
    valid_mask: np.ndarray | None, shape: tuple[int, int]
) -> np.ndarray | None:
    return support_eroded_summary_mask(valid_mask, shape, radius_px=1)


def support_eroded_summary_mask(
    valid_mask: np.ndarray | None, shape: tuple[int, int], *, radius_px: int
) -> np.ndarray | None:
    mask = _texture_valid_mask(valid_mask, shape)
    if mask is None:
        return None
    radius_px = max(0, int(radius_px))
    if radius_px == 0:
        return mask.copy()
    kernel_size = radius_px * 2 + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    return eroded.astype(bool)


def selected_finite_values(
    values: np.ndarray, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    selected = np.asarray(values, dtype=np.float64)
    if valid_mask is not None:
        selected = selected[valid_mask]
    else:
        selected = selected.ravel()
    return selected[np.isfinite(selected)]


def summary_stats_from_values(values: np.ndarray) -> dict[str, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "p75": float("nan"),
            "p95": float("nan"),
        }
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "median": float(np.median(finite)),
        "p75": float(np.percentile(finite, 75)),
        "p95": float(np.percentile(finite, 95)),
    }


def shifted_pairs(
    q: np.ndarray, dy: int, dx: int
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    h, w = q.shape
    y0_a = max(0, -dy)
    y1_a = min(h, h - dy)
    x0_a = max(0, -dx)
    x1_a = min(w, w - dx)
    return (
        q[y0_a:y1_a, x0_a:x1_a],
        q[y0_a + dy : y1_a + dy, x0_a + dx : x1_a + dx],
        (y0_a, h - y1_a, x0_a, w - x1_a),
    )


from .organization import (
    cluster_uniformity_records,
    density_records,
    grid_uniformity_records,
    quantile_patch_density_records,
)
from .scale import frequency_records, gabor_records, tamura_records, wavelet_records
from .spatial import spatial_lag_autocorr_records
from .texture import edge_records, glcm_records, lbp_records

FAMILY_FUNCTIONS = {
    "glcm": glcm_records,
    "lbp": lbp_records,
    "gabor": gabor_records,
    "wavelet": wavelet_records,
    "frequency": frequency_records,
    "tamura": tamura_records,
    "edge": edge_records,
    "spatial_lag_autocorr": spatial_lag_autocorr_records,
    "density": density_records,
    "quantile_patch_density": quantile_patch_density_records,
    "cluster_uniformity": cluster_uniformity_records,
    "grid_uniformity": grid_uniformity_records,
}


def family_feature_dict(
    family: str,
    representation: str,
    layer: np.ndarray,
    pixel_size_cm: float | None,
    *,
    valid_mask: np.ndarray | None = None,
    proof_artifacts: dict[str, np.ndarray] | None = None,
    artifact_prefix: str | None = None,
    production_keys: ProductionKeys = None,
) -> dict[str, float]:
    """Return production spatial features for one family/representation as a plain dict."""

    function = FAMILY_FUNCTIONS[family]
    if family in {"glcm", "density", "tamura", "cluster_uniformity"}:
        records = function(
            layer,
            pixel_size_cm,
            valid_mask=valid_mask,
            proof_artifacts=proof_artifacts,
            artifact_prefix=artifact_prefix,
            production_keys=production_keys,
        )
    elif family in {
        "lbp",
        "gabor",
        "edge",
        "spatial_lag_autocorr",
        "quantile_patch_density",
        "grid_uniformity",
    }:
        records = function(
            layer,
            pixel_size_cm,
            valid_mask=valid_mask,
            production_keys=production_keys,
        )
    elif family in {"wavelet", "frequency"}:
        records = function(
            layer,
            pixel_size_cm,
            valid_mask=valid_mask,
            production_keys=production_keys,
        )
    else:
        records = function(layer, pixel_size_cm, production_keys=production_keys)
    return {
        f"{family}_{representation}_{record[0]}_{record[1]}": float(record[2])
        for record in records
    }
