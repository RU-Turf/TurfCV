"""Small shared helpers for handcrafted feature families."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np
from scipy.stats import entropy, kurtosis, skew

TRIM_FRACTION = 0.03


FeatureSelection = set[str] | frozenset[str] | None


@dataclass(frozen=True)
class RequestedFeatures:
    """Shared selected-feature query helper for handcrafted feature kernels."""

    keys: frozenset[str] | None = None

    @classmethod
    def from_optional(cls, selected_features: FeatureSelection) -> "RequestedFeatures":
        return cls(None if selected_features is None else frozenset(selected_features))

    @property
    def all(self) -> bool:
        return self.keys is None

    def wants(self, name: str) -> bool:
        return self.keys is None or name in self.keys

    def wants_prefix(self, prefix: str) -> bool:
        return self.keys is None or any(name.startswith(prefix) for name in self.keys)

    def wants_suffix(self, prefix: str, suffix: str) -> bool:
        return self.wants(f"{prefix}_{suffix}")

    def suffixes(
        self, prefix: str, allowed: Iterable[str] | None = None
    ) -> frozenset[str] | None:
        if self.keys is None:
            return None if allowed is None else frozenset(allowed)
        token = f"{prefix}_"
        selected = frozenset(
            name.removeprefix(token) for name in self.keys if name.startswith(token)
        )
        if allowed is None:
            return selected
        allowed_set = set(allowed)
        return frozenset(name for name in selected if name in allowed_set)

    def names_from(self, names: Iterable[str]) -> tuple[str, ...]:
        candidates = tuple(names)
        if self.keys is None:
            return candidates
        return tuple(name for name in candidates if name in self.keys)

    def scaled(self, scale: str) -> "ScaledRequestedFeatures":
        return ScaledRequestedFeatures(self, scale)


@dataclass(frozen=True)
class ScaledRequestedFeatures:
    selection: RequestedFeatures
    scale: str

    def key(self, feature: str) -> str:
        return f"{self.scale}_{feature}"

    def wants(self, feature: str) -> bool:
        return self.selection.wants(self.key(feature))

    def any(self, features: Iterable[str]) -> bool:
        return any(self.wants(feature) for feature in features)

    def names_from(self, features: Iterable[str]) -> tuple[str, ...]:
        candidates = tuple(features)
        if self.selection.all:
            return candidates
        return tuple(feature for feature in candidates if self.wants(feature))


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


def histogram_entropy(
    values: np.ndarray,
    *,
    bins: int = 256,
    value_range: tuple[float, float] | None = None,
) -> float:
    if values.size == 0:
        return float("nan")
    if value_range is None:
        min_val = float(np.min(values))
        max_val = float(np.max(values))
    else:
        min_val, max_val = (float(value_range[0]), float(value_range[1]))
    if np.isclose(max_val, min_val):
        return 0.0
    hist, _ = np.histogram(values, bins=bins, range=(min_val, max_val), density=False)
    total = hist.sum()
    if total <= 0:
        return float("nan")
    probabilities = hist[hist > 0] / total
    return float(entropy(probabilities, base=2))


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


def compute_distribution_summary(
    values: np.ndarray,
    prefix: str,
    *,
    selected_metrics: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    """Return standard distribution summaries for a pixel-wise index map."""

    requested = RequestedFeatures.from_optional(selected_metrics)

    requested_metrics = requested.names_from(SUMMARY_METRICS)
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return {f"{prefix}_{metric}": float("nan") for metric in requested_metrics}

    stats: Dict[str, float] = {}
    if requested.wants("mean"):
        stats[f"{prefix}_mean"] = float(np.mean(flat))
    if requested.wants("median") or requested.wants("mad"):
        median = float(np.median(flat))
        if requested.wants("median"):
            stats[f"{prefix}_median"] = median
        if requested.wants("mad"):
            stats[f"{prefix}_mad"] = float(np.median(np.abs(flat - median)))
    if requested.wants("std") or requested.wants("skew") or requested.wants("kurtosis"):
        std = float(np.std(flat))
        if requested.wants("std"):
            stats[f"{prefix}_std"] = std
        if requested.wants("skew") or requested.wants("kurtosis"):
            if std <= 1e-12:
                if requested.wants("skew"):
                    stats[f"{prefix}_skew"] = 0.0
                if requested.wants("kurtosis"):
                    stats[f"{prefix}_kurtosis"] = 0.0
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    if requested.wants("skew"):
                        stats[f"{prefix}_skew"] = float(skew(flat))
                    if requested.wants("kurtosis"):
                        stats[f"{prefix}_kurtosis"] = float(kurtosis(flat))
    percentile_requests = {
        metric: pct
        for metric, pct in (("p05", 5), ("p25", 25), ("p75", 75), ("p95", 95))
        if requested.wants(metric)
    }
    for metric, pct in percentile_requests.items():
        stats[f"{prefix}_{metric}"] = float(np.percentile(flat, pct))
    if requested.wants("min") or requested.wants("range"):
        min_value = float(np.min(flat))
        if requested.wants("min"):
            stats[f"{prefix}_min"] = min_value
    else:
        min_value = None
    if requested.wants("max") or requested.wants("range"):
        max_value = float(np.max(flat))
        if requested.wants("max"):
            stats[f"{prefix}_max"] = max_value
    else:
        max_value = None
    if requested.wants("range"):
        if min_value is None:
            min_value = float(np.min(flat))
        if max_value is None:
            max_value = float(np.max(flat))
        stats[f"{prefix}_range"] = max_value - min_value
    if requested.wants("energy"):
        stats[f"{prefix}_energy"] = float(np.mean(flat**2))
    if requested.wants("trimmed_mean"):
        sorted_vals = np.sort(flat)
        trim = int(TRIM_FRACTION * sorted_vals.size)
        if trim > 0 and trim * 2 < sorted_vals.size:
            stats[f"{prefix}_trimmed_mean"] = float(np.mean(sorted_vals[trim:-trim]))
        else:
            stats[f"{prefix}_trimmed_mean"] = float(np.mean(flat))
    if requested.wants("interdecile_range"):
        stats[f"{prefix}_interdecile_range"] = float(
            np.percentile(flat, 90) - np.percentile(flat, 10)
        )
    if requested.wants("entropy"):
        stats[f"{prefix}_entropy"] = histogram_entropy(flat)
    moment_orders = [
        order for order in (5, 6) if requested.wants(f"moment_standardized_{order}")
    ]
    if moment_orders:
        stats.update(
            compute_standardized_moments(flat, prefix=prefix, orders=moment_orders)
        )
    return stats


__all__ = [
    "TRIM_FRACTION",
    "RequestedFeatures",
    "hsv_circular_components",
    "compute_distribution_summary",
    "compute_otsu_metrics",
    "compute_standardized_moments",
    "histogram_entropy",
    "otsu_threshold",
]


def hsv_circular_components(hsv: np.ndarray) -> dict[str, np.ndarray]:
    """Return saturation-weighted circular hue components from OpenCV HSV."""

    hsv_f = np.asarray(hsv, dtype=np.float32)
    hue_angle = (2.0 * np.pi * hsv_f[:, :, 0]) / 180.0
    saturation = hsv_f[:, :, 1] / 255.0
    value = hsv_f[:, :, 2] / 255.0
    return {
        "hue_angle": hue_angle.astype(np.float32),
        "hue_sat_cos": (saturation * np.cos(hue_angle)).astype(np.float32),
        "hue_sat_sin": (saturation * np.sin(hue_angle)).astype(np.float32),
        "saturation": saturation.astype(np.float32),
        "value": value.astype(np.float32),
    }
