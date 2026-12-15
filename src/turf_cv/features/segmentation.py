"""Segmentation-derived exported feature measurements."""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from .common import RequestedFeatures
from .indices import compute_dgci_map


def build_valid_mask(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.isfinite(image) & (image != 0)
    return np.all(np.isfinite(image), axis=2) & np.any(image != 0, axis=2)


def normalize_u8(array: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)[valid_mask]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.zeros(array.shape, dtype=np.uint8)
    lo = float(np.nanpercentile(values, 1))
    hi = float(np.nanpercentile(values, 99))
    if np.isclose(hi, lo):
        return np.zeros(array.shape, dtype=np.uint8)
    scaled = np.clip((array.astype(np.float32) - lo) / (hi - lo) * 255.0, 0, 255)
    scaled[~valid_mask] = 0
    return scaled.astype(np.uint8)


def otsu_with_separability(
    array_u8: np.ndarray, valid_mask: np.ndarray
) -> tuple[float, np.ndarray, float]:
    values = array_u8[valid_mask]
    if values.size <= 1 or np.all(values == values[0]):
        empty = np.zeros(array_u8.shape, dtype=np.uint8)
        return float("nan"), empty, float("nan")

    threshold, _ = cv2.threshold(
        values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    threshold = float(threshold)
    mask = ((array_u8 > threshold) & valid_mask).astype(np.uint8) * 255

    low = values[values <= threshold].astype(np.float32)
    high = values[values > threshold].astype(np.float32)
    if low.size == 0 or high.size == 0:
        return threshold, mask, float("nan")
    total_var = float(np.var(values.astype(np.float32))) + 1e-6
    separability = float(
        (low.size * high.size / (values.size**2))
        * ((np.mean(high) - np.mean(low)) ** 2)
        / total_var
    )
    return threshold, mask, separability


def lab_side_mean(lab: np.ndarray, side_mask: np.ndarray) -> np.ndarray:
    if not np.any(side_mask):
        return np.full(3, np.nan, dtype=np.float32)
    return np.mean(lab[side_mask].astype(np.float32), axis=0)


def opencv_lab_to_cielab(lab: np.ndarray) -> np.ndarray:
    lab_f = np.asarray(lab, dtype=np.float32)
    out = lab_f.copy()
    out[..., 0] = out[..., 0] * (100.0 / 255.0)
    out[..., 1] = out[..., 1] - 128.0
    out[..., 2] = out[..., 2] - 128.0
    return out


MIN_PARTITION_PIXELS = 2


def circular_hue_mean_degrees(
    hue_degrees: np.ndarray, weights: np.ndarray | None = None
) -> float:
    if hue_degrees.size == 0:
        return float("nan")
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float32)
        valid = np.isfinite(hue_degrees) & np.isfinite(weights) & (weights > 0)
        if (
            int(np.sum(valid)) < MIN_PARTITION_PIXELS
            or float(np.sum(weights[valid])) <= 1e-6
        ):
            return float("nan")
        hue_degrees = hue_degrees[valid]
        weights = weights[valid]
    else:
        valid = np.isfinite(hue_degrees)
        if int(np.sum(valid)) < MIN_PARTITION_PIXELS:
            return float("nan")
        hue_degrees = hue_degrees[valid]
        weights = None
    radians = np.deg2rad(hue_degrees)
    if weights is None:
        sin_mean = float(np.mean(np.sin(radians)))
        cos_mean = float(np.mean(np.cos(radians)))
    else:
        sin_mean = float(np.average(np.sin(radians), weights=weights))
        cos_mean = float(np.average(np.cos(radians), weights=weights))
    if (
        not np.isfinite(sin_mean)
        or not np.isfinite(cos_mean)
        or np.hypot(sin_mean, cos_mean) <= 1e-6
    ):
        return float("nan")
    return float((np.rad2deg(np.arctan2(sin_mean, cos_mean)) + 360.0) % 360.0)


def circular_distance_degrees(a: float, b: float) -> float:
    if not np.isfinite(a) or not np.isfinite(b):
        return float("nan")
    return float(np.rad2deg(np.arccos(np.clip(np.cos(np.deg2rad(a - b)), -1.0, 1.0))))


def partition_contrast_features(
    prefix: str,
    values: np.ndarray,
    low_side: np.ndarray,
    high_side: np.ndarray,
    *,
    min_pixels: int = MIN_PARTITION_PIXELS,
    selected_features: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    selection = RequestedFeatures.from_optional(selected_features)

    def wants(suffix: str) -> bool:
        return selection.wants_suffix(prefix, suffix)

    values = np.asarray(values, dtype=np.float32)
    low = values[low_side]
    high = values[high_side]
    low = low[np.isfinite(low)]
    high = high[np.isfinite(high)]
    if low.size < min_pixels or high.size < min_pixels:
        return {
            f"{prefix}_{suffix}": float("nan")
            for suffix in (
                "low_mean",
                "high_mean",
                "difference",
                "standardized_difference",
            )
            if wants(suffix)
        }
    out: Dict[str, float] = {}
    low_mean = float(np.mean(low))
    high_mean = float(np.mean(high))
    if wants("low_mean"):
        out[f"{prefix}_low_mean"] = low_mean
    if wants("high_mean"):
        out[f"{prefix}_high_mean"] = high_mean
    if wants("difference") or wants("standardized_difference"):
        difference = high_mean - low_mean
        if wants("difference"):
            out[f"{prefix}_difference"] = difference
        if wants("standardized_difference"):
            pooled_sd = float(np.sqrt((float(np.var(high)) + float(np.var(low))) / 2.0))
            out[f"{prefix}_standardized_difference"] = (
                float(difference / pooled_sd)
                if np.isfinite(pooled_sd) and pooled_sd > 0
                else float("nan")
            )
    return out


def compute_rgb_segmentation_features(
    image: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    selected_features: set[str] | frozenset[str] | None = None,
) -> tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Return RGB segmentation measurements plus the candidate mask and DGCI map."""

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("RGB segmentation features require a three-channel BGR image.")

    selection = RequestedFeatures.from_optional(selected_features)

    def wants(name: str) -> bool:
        return selection.wants(name)

    valid = build_valid_mask(image) if valid_mask is None else valid_mask.astype(bool)
    dgci = compute_dgci_map(image)
    dgci_u8 = normalize_u8(dgci, valid)
    threshold, otsu_mask, separability = otsu_with_separability(dgci_u8, valid)

    low_side = (otsu_mask == 0) & valid
    high_side = (otsu_mask > 0) & valid
    valid_pixels = max(int(np.sum(valid)), 1)

    low_proportion = float(np.sum(low_side) / valid_pixels)
    high_proportion = float(np.sum(high_side) / valid_pixels)
    features: Dict[str, float] = {}
    if wants("seg_rgb_dgci_otsu_threshold"):
        features["seg_rgb_dgci_otsu_threshold"] = float(threshold)
    if wants("seg_rgb_dgci_separability"):
        features["seg_rgb_dgci_separability"] = float(separability)
    if wants("seg_rgb_low_side_percent"):
        features["seg_rgb_low_side_percent"] = low_proportion * 100.0
    if wants("seg_rgb_high_side_percent"):
        features["seg_rgb_high_side_percent"] = high_proportion * 100.0

    hue_needed = any(
        wants(name)
        for name in (
            "seg_rgb_low_side_hue_mean",
            "seg_rgb_high_side_hue_mean",
            "seg_rgb_hue_low_circular_mean_deg",
            "seg_rgb_hue_high_circular_mean_deg",
            "seg_rgb_hue_circular_distance_deg",
        )
    )
    saturation_needed = selection.wants_prefix("seg_rgb_saturation_")
    if hue_needed or saturation_needed:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1].astype(np.float32)
        if hue_needed:
            hue = hsv[:, :, 0].astype(np.float32) * 2.0
            low_hue = circular_hue_mean_degrees(hue[low_side], saturation[low_side])
            high_hue = circular_hue_mean_degrees(hue[high_side], saturation[high_side])
            if wants("seg_rgb_low_side_hue_mean"):
                features["seg_rgb_low_side_hue_mean"] = low_hue
            if wants("seg_rgb_high_side_hue_mean"):
                features["seg_rgb_high_side_hue_mean"] = high_hue
            if wants("seg_rgb_hue_low_circular_mean_deg"):
                features["seg_rgb_hue_low_circular_mean_deg"] = low_hue
            if wants("seg_rgb_hue_high_circular_mean_deg"):
                features["seg_rgb_hue_high_circular_mean_deg"] = high_hue
            if wants("seg_rgb_hue_circular_distance_deg"):
                features["seg_rgb_hue_circular_distance_deg"] = (
                    circular_distance_degrees(high_hue, low_hue)
                )
        if saturation_needed:
            features.update(
                {
                    key: value
                    for key, value in partition_contrast_features(
                        "seg_rgb_saturation",
                        saturation,
                        low_side,
                        high_side,
                        selected_features=selection.keys,
                    ).items()
                    if wants(key)
                }
            )

    if wants("seg_rgb_lab_delta_e") or wants("seg_rgb_lab_balance_score"):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab_cielab = opencv_lab_to_cielab(lab)
        low_lab = lab_side_mean(lab_cielab, low_side)
        high_lab = lab_side_mean(lab_cielab, high_side)
        lab_delta_e = (
            float(np.linalg.norm(low_lab - high_lab))
            if np.all(np.isfinite(low_lab)) and np.all(np.isfinite(high_lab))
            else float("nan")
        )
        if wants("seg_rgb_lab_delta_e"):
            features["seg_rgb_lab_delta_e"] = lab_delta_e
        if wants("seg_rgb_lab_balance_score"):
            side_balance = min(low_proportion, high_proportion) / 0.5
            features["seg_rgb_lab_balance_score"] = (
                float(lab_delta_e * side_balance)
                if np.isfinite(lab_delta_e)
                else float("nan")
            )
    if selection.wants_prefix("seg_rgb_dgci_"):
        features.update(
            {
                key: value
                for key, value in partition_contrast_features(
                    "seg_rgb_dgci",
                    dgci,
                    low_side,
                    high_side,
                    selected_features=selection.keys,
                ).items()
                if wants(key)
            }
        )
    if selection.wants_prefix("seg_rgb_grayscale_"):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        features.update(
            {
                key: value
                for key, value in partition_contrast_features(
                    "seg_rgb_grayscale",
                    gray,
                    low_side,
                    high_side,
                    selected_features=selection.keys,
                ).items()
                if wants(key)
            }
        )
    return features, otsu_mask > 0, dgci


def compute_ms_segmentation_features(
    image: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    selected_features: set[str] | frozenset[str] | None = None,
) -> tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Return multispectral segmentation measurements plus the candidate mask and NDVI map."""

    if image.ndim != 3 or image.shape[2] < 4:
        raise ValueError(
            "MS segmentation features require at least four bands G/R/RE/NIR."
        )

    selection = RequestedFeatures.from_optional(selected_features)

    def wants(name: str) -> bool:
        return selection.wants(name)

    valid = (
        build_valid_mask(image[:, :, :4])
        if valid_mask is None
        else valid_mask.astype(bool)
    )
    red = image[:, :, 1].astype(np.float32)
    red_edge = image[:, :, 2].astype(np.float32)
    nir = image[:, :, 3].astype(np.float32)
    ndvi = (nir - red) / (nir + red + 1e-6)
    ndvi_u8 = normalize_u8(ndvi, valid)
    threshold, otsu_mask, separability = otsu_with_separability(ndvi_u8, valid)

    low_side = (otsu_mask == 0) & valid
    high_side = (otsu_mask > 0) & valid
    valid_pixels = max(int(np.sum(valid)), 1)
    low_proportion = float(np.sum(low_side) / valid_pixels)
    high_proportion = float(np.sum(high_side) / valid_pixels)

    bands = image[:, :, :4].astype(np.float32)
    spectral_needed = any(
        wants(name)
        for name in (
            "seg_ms_spectral_distance",
            "seg_ms_spectral_balance_score",
            "seg_ms_green_standardized_difference",
            "seg_ms_red_standardized_difference",
            "seg_ms_red_edge_standardized_difference",
            "seg_ms_nir_standardized_difference",
        )
    )
    if spectral_needed and np.any(low_side) and np.any(high_side):
        low_mean = np.array(
            [float(np.mean(bands[:, :, idx][low_side])) for idx in range(4)]
        )
        high_mean = np.array(
            [float(np.mean(bands[:, :, idx][high_side])) for idx in range(4)]
        )
        band_std = (
            np.array([float(np.std(bands[:, :, idx][valid])) for idx in range(4)])
            + 1e-6
        )
        spectral_components = (high_mean - low_mean) / band_std
        spectral_distance = float(np.linalg.norm(spectral_components))
    elif spectral_needed:
        spectral_distance = float("nan")
        spectral_components = np.full(4, np.nan, dtype=np.float32)

    features: Dict[str, float] = {}
    if wants("seg_ms_ndvi_otsu_threshold"):
        features["seg_ms_ndvi_otsu_threshold"] = float(threshold)
    if wants("seg_ms_ndvi_separability"):
        features["seg_ms_ndvi_separability"] = float(separability)
    if wants("seg_ms_low_side_percent"):
        features["seg_ms_low_side_percent"] = low_proportion * 100.0
    if wants("seg_ms_high_side_percent"):
        features["seg_ms_high_side_percent"] = high_proportion * 100.0
    if wants("seg_ms_low_ndvi_mean"):
        features["seg_ms_low_ndvi_mean"] = (
            float(np.mean(ndvi[low_side])) if np.any(low_side) else float("nan")
        )
    if wants("seg_ms_high_ndvi_mean"):
        features["seg_ms_high_ndvi_mean"] = (
            float(np.mean(ndvi[high_side])) if np.any(high_side) else float("nan")
        )
    if spectral_needed:
        if wants("seg_ms_spectral_distance"):
            features["seg_ms_spectral_distance"] = spectral_distance
        if wants("seg_ms_spectral_balance_score"):
            side_balance = min(low_proportion, high_proportion) / 0.5
            features["seg_ms_spectral_balance_score"] = (
                float(spectral_distance * side_balance)
                if np.isfinite(spectral_distance)
                else float("nan")
            )
        component_names = (
            "seg_ms_green_standardized_difference",
            "seg_ms_red_standardized_difference",
            "seg_ms_red_edge_standardized_difference",
            "seg_ms_nir_standardized_difference",
        )
        for idx, name in enumerate(component_names):
            if wants(name):
                features[name] = float(spectral_components[idx])
    if selection.wants_prefix("seg_ms_ndvi_"):
        features.update(
            {
                key: value
                for key, value in partition_contrast_features(
                    "seg_ms_ndvi",
                    ndvi,
                    low_side,
                    high_side,
                    selected_features=selection.keys,
                ).items()
                if wants(key)
            }
        )
    if selection.wants_prefix("seg_ms_ndre_"):
        ndre = (nir - red_edge) / (nir + red_edge + 1e-6)
        features.update(
            {
                key: value
                for key, value in partition_contrast_features(
                    "seg_ms_ndre",
                    ndre,
                    low_side,
                    high_side,
                    selected_features=selection.keys,
                ).items()
                if wants(key)
            }
        )
    if selection.wants_prefix("seg_ms_mean_intensity_"):
        mean_intensity = np.nanmean(bands, axis=2)
        features.update(
            {
                key: value
                for key, value in partition_contrast_features(
                    "seg_ms_mean_intensity",
                    mean_intensity,
                    low_side,
                    high_side,
                    selected_features=selection.keys,
                ).items()
                if wants(key)
            }
        )
    return features, otsu_mask > 0, ndvi


__all__ = [
    "build_valid_mask",
    "compute_ms_segmentation_features",
    "compute_rgb_segmentation_features",
]
