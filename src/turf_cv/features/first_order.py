"""First-order handcrafted feature measurements."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import entropy, kurtosis, skew

from .common import (
    TRIM_FRACTION,
    RequestedFeatures,
    compute_otsu_metrics,
    compute_standardized_moments,
    histogram_entropy,
    hsv_circular_components,
)

MS_BAND_NAMES = ("G", "R", "RE", "NIR")


@dataclass(frozen=True)
class ColorSpaceConfig:
    name: str
    conversion_code: int
    channel_labels: Tuple[str, ...]
    histogram_ranges: Tuple[Tuple[int, int], ...]


COLOR_SPACES: Tuple[ColorSpaceConfig, ...] = (
    ColorSpaceConfig(
        name="rgb",
        conversion_code=cv2.COLOR_BGR2RGB,
        channel_labels=("r", "g", "b"),
        histogram_ranges=((0, 255), (0, 255), (0, 255)),
    ),
    ColorSpaceConfig(
        name="hsv",
        conversion_code=cv2.COLOR_BGR2HSV,
        channel_labels=("s", "v"),
        histogram_ranges=((0, 255), (0, 255)),
    ),
    ColorSpaceConfig(
        name="lab",
        conversion_code=cv2.COLOR_BGR2LAB,
        channel_labels=("l", "a", "b"),
        histogram_ranges=((0, 255), (0, 255), (0, 255)),
    ),
)

CIRCULAR_HUE_METRICS = (
    "circular_mean_deg",
    "circular_resultant_length",
    "circular_variance",
    "circular_std_deg",
    "circular_entropy",
)
CHANNEL_STATISTICS = (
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

logger = logging.getLogger(__name__)


def _rgb_histogram_entropy(
    channel: np.ndarray, histogram_range: Tuple[int, int]
) -> float:
    low, high = histogram_range
    values = np.rint(channel).astype(np.int32)
    values = np.clip(values, low, high) - low
    hist = np.bincount(values, minlength=high - low + 1).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return float("nan")
    probabilities = hist[hist > 0] / total
    return float(entropy(probabilities, base=2))


def _rgb_channel_statistics(
    channel: ArrayLike,
    *,
    histogram_range: Tuple[int, int],
    selected_metrics: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    selection = RequestedFeatures.from_optional(selected_metrics)

    def wants(metric: str) -> bool:
        return selection.wants(metric)

    requested = selection.names_from(CHANNEL_STATISTICS)
    channel = np.asarray(channel, dtype=np.float32).reshape(-1)
    channel = channel[np.isfinite(channel)]
    if channel.size == 0:
        return {metric: float("nan") for metric in requested}

    stats: Dict[str, float] = {}
    if wants("mean"):
        stats["mean"] = float(np.mean(channel))
    if wants("median") or wants("mad"):
        median = float(np.median(channel))
        if wants("median"):
            stats["median"] = median
        if wants("mad"):
            stats["mad"] = float(np.median(np.abs(channel - median)))
    if wants("std") or wants("skew") or wants("kurtosis"):
        std = float(np.std(channel))
        if wants("std"):
            stats["std"] = std
        if wants("skew") or wants("kurtosis"):
            if std <= 1e-12:
                if wants("skew"):
                    stats["skew"] = 0.0
                if wants("kurtosis"):
                    stats["kurtosis"] = 0.0
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    if wants("skew"):
                        stats["skew"] = float(skew(channel))
                    if wants("kurtosis"):
                        stats["kurtosis"] = float(kurtosis(channel))
    for metric, pct in (("p05", 5), ("p25", 25), ("p75", 75), ("p95", 95)):
        if wants(metric):
            stats[metric] = float(np.percentile(channel, pct))
    if wants("min") or wants("range"):
        min_value = float(np.min(channel))
        if wants("min"):
            stats["min"] = min_value
    else:
        min_value = None
    if wants("max") or wants("range"):
        max_value = float(np.max(channel))
        if wants("max"):
            stats["max"] = max_value
    else:
        max_value = None
    if wants("range"):
        if min_value is None:
            min_value = float(np.min(channel))
        if max_value is None:
            max_value = float(np.max(channel))
        stats["range"] = max_value - min_value
    if wants("entropy"):
        stats["entropy"] = _rgb_histogram_entropy(channel, histogram_range)
    if wants("energy"):
        stats["energy"] = float(np.mean(channel**2))
    if wants("trimmed_mean"):
        sorted_vals = np.sort(channel)
        trim = int(TRIM_FRACTION * sorted_vals.size)
        stats["trimmed_mean"] = (
            float(np.mean(sorted_vals[trim:-trim]))
            if trim > 0 and trim * 2 < sorted_vals.size
            else float(np.mean(channel))
        )
    if wants("interdecile_range"):
        stats["interdecile_range"] = float(
            np.percentile(channel, 90) - np.percentile(channel, 10)
        )
    moment_orders = [order for order in (5, 6) if wants(f"moment_standardized_{order}")]
    if moment_orders:
        stats.update(
            compute_standardized_moments(channel, prefix=None, orders=moment_orders)
        )
    return stats


def _hue_circular_statistics(
    channel: ArrayLike,
    *,
    selected_metrics: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    selection = RequestedFeatures.from_optional(selected_metrics)

    def wants(metric: str) -> bool:
        return selection.wants(metric)

    requested = selection.names_from(CIRCULAR_HUE_METRICS)
    values = np.asarray(channel, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(
            "Circular hue statistics require columns [hue_angle, saturation]."
        )
    values = values[np.all(np.isfinite(values), axis=1)]
    if values.shape[0] == 0:
        return {metric: float("nan") for metric in requested}
    radians = values[:, 0]
    weights = np.clip(values[:, 1], 0.0, 1.0)
    weight_sum = float(np.sum(weights))
    if weight_sum <= 1e-12:
        empty = {
            "circular_mean_deg": float("nan"),
            "circular_resultant_length": 0.0,
            "circular_variance": 1.0,
            "circular_std_deg": float("nan"),
            "circular_entropy": float("nan"),
        }
        return {metric: empty[metric] for metric in requested}
    sin_mean = float(np.sum(weights * np.sin(radians)) / weight_sum)
    cos_mean = float(np.sum(weights * np.cos(radians)) / weight_sum)
    resultant = float(np.clip(np.hypot(sin_mean, cos_mean), 0.0, 1.0))
    out: Dict[str, float] = {}
    if wants("circular_mean_deg"):
        out["circular_mean_deg"] = float(
            (np.rad2deg(np.arctan2(sin_mean, cos_mean)) + 360.0) % 360.0
        )
    if wants("circular_resultant_length"):
        out["circular_resultant_length"] = resultant
    if wants("circular_variance"):
        out["circular_variance"] = float(max(0.0, 1.0 - resultant))
    if wants("circular_std_deg"):
        out["circular_std_deg"] = (
            float(np.rad2deg(np.sqrt(-2.0 * np.log(resultant))))
            if resultant > 1e-12
            else float("nan")
        )
    if wants("circular_entropy"):
        hist, _ = np.histogram(
            radians, bins=36, range=(0.0, 2.0 * np.pi), weights=weights
        )
        probabilities = (
            hist[hist > 0] / float(np.sum(hist))
            if np.sum(hist) > 0
            else np.asarray([], dtype=np.float64)
        )
        out["circular_entropy"] = (
            float(entropy(probabilities, base=2))
            if probabilities.size
            else float("nan")
        )
    return out


def _rgb_multivariate_statistics(
    color_data: np.ndarray,
    histogram_ranges: Tuple[Tuple[int, int], ...],
    *,
    selected_metrics: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    selection = RequestedFeatures.from_optional(selected_metrics)

    def wants(metric: str) -> bool:
        return selection.wants(metric)

    requested = selection.names_from(RGB_MULTIVARIATE_METRICS)
    color_data = color_data.astype(np.float32)
    color_data = color_data[np.all(np.isfinite(color_data), axis=1)]
    if color_data.shape[0] < 2:
        return {key: float("nan") for key in requested}

    stats: Dict[str, float] = {}
    cov_matrix = None
    if any(
        wants(metric)
        for metric in (
            "cov_trace",
            "cov_det",
            "eigval_1",
            "eigval_2",
            "eigval_3",
            "mahalanobis_mean",
        )
    ):
        cov_matrix = np.cov(color_data, rowvar=False)
    if cov_matrix is not None:
        if wants("cov_trace"):
            stats["cov_trace"] = float(np.trace(cov_matrix))
        if wants("cov_det"):
            stats["cov_det"] = float(np.linalg.det(cov_matrix))
        if any(wants(f"eigval_{idx}") for idx in range(1, 4)):
            eig_vals, _ = np.linalg.eig(cov_matrix)
            eig_vals_sorted = np.sort(eig_vals)[::-1]
            for idx, value in enumerate(eig_vals_sorted):
                key = f"eigval_{idx+1}"
                if wants(key):
                    stats[key] = float(np.real(value))
        if wants("mahalanobis_mean"):
            mean_vec = np.mean(color_data, axis=0)
            inv_cov = np.linalg.pinv(cov_matrix + np.eye(cov_matrix.shape[0]) * 1e-6)
            centered = color_data - mean_vec
            mahal_sq = np.sum(centered @ inv_cov * centered, axis=1)
            stats["mahalanobis_mean"] = float(np.mean(np.sqrt(mahal_sq)))
    if wants("colorfulness"):
        rg = color_data[:, 0] - color_data[:, 1]
        yb = 0.5 * (color_data[:, 0] + color_data[:, 1]) - color_data[:, 2]
        stats["colorfulness"] = float(
            np.sqrt(np.var(rg) + np.var(yb))
            + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
        )
    if wants("entropy_3d"):
        hist_3d, _ = np.histogramdd(color_data, bins=16, range=histogram_ranges)
        hist_flat = hist_3d.flatten()
        total = float(np.sum(hist_flat))
        if total <= 0:
            stats["entropy_3d"] = float("nan")
        else:
            probabilities = hist_flat[hist_flat > 0] / total
            stats["entropy_3d"] = float(-np.sum(probabilities * np.log2(probabilities)))
    if wants("variance_sum"):
        stats["variance_sum"] = float(np.sum(np.var(color_data, axis=0)))

    return stats


def compute_rgb_first_order_features(
    image_bgr: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    proof_artifacts: dict[str, np.ndarray] | None = None,
    selected_features: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    """Compute scalar summary statistics from an OpenCV BGR image."""

    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            "RGB global features require an OpenCV BGR image with three channels."
        )
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != image_bgr.shape[:2]:
            raise ValueError("valid_mask must match the RGB image height and width.")

    selection = RequestedFeatures.from_optional(selected_features)

    def wants(name: str) -> bool:
        return selection.wants(name)

    def requested_suffixes(
        prefix: str, metrics: tuple[str, ...]
    ) -> frozenset[str] | None:
        return selection.suffixes(prefix, metrics)

    features: Dict[str, float] = {}
    if wants("image_width"):
        features["image_width"] = float(image_bgr.shape[1])
    if wants("image_height"):
        features["image_height"] = float(image_bgr.shape[0])

    for config in COLOR_SPACES:
        if not selection.all:
            channel_needed = any(
                selection.wants_prefix(f"{config.name}_{label}_")
                for label in config.channel_labels
            )
            circular_needed = config.name == "hsv" and any(
                selection.wants(f"hsv_h_{metric}") for metric in CIRCULAR_HUE_METRICS
            )
            multivariate_needed = any(
                selection.wants(f"{config.name}_{metric}")
                for metric in RGB_MULTIVARIATE_METRICS
            )
            if not (channel_needed or circular_needed or multivariate_needed):
                continue
        logger.debug("Computing %s statistics", config.name.upper())
        converted = cv2.cvtColor(image_bgr, config.conversion_code)
        circular = hsv_circular_components(converted) if config.name == "hsv" else None
        if proof_artifacts is not None and config.name == "hsv":
            hsv_visual = converted.copy()
            hsv_visual[:, :, 2] = 255
            proof_artifacts["rgb_first_order_hs_full_value_image"] = hsv_visual
        if config.name == "hsv" and circular is not None:
            channels = (converted[:, :, 1], converted[:, :, 2])
            hsv_vector = np.stack(
                (circular["hue_sat_cos"], circular["hue_sat_sin"], circular["value"]),
                axis=2,
            )
            flattened = (
                hsv_vector[valid_mask]
                if valid_mask is not None
                else hsv_vector.reshape(-1, hsv_vector.shape[2])
            )
        else:
            channels = cv2.split(converted)
            flattened = (
                converted[valid_mask]
                if valid_mask is not None
                else converted.reshape(-1, converted.shape[2])
            )
        for label, channel, histogram_range in zip(
            config.channel_labels, channels, config.histogram_ranges
        ):
            prefix = f"{config.name}_{label}"
            if not selection.wants_prefix(f"{prefix}_"):
                continue
            for metric, value in _rgb_channel_statistics(
                channel[valid_mask] if valid_mask is not None else channel,
                histogram_range=histogram_range,
                selected_metrics=requested_suffixes(prefix, CHANNEL_STATISTICS),
            ).items():
                key = f"{prefix}_{metric}"
                if wants(key):
                    features[key] = value
        if config.name == "hsv" and circular is not None:
            hue_values = np.stack(
                (circular["hue_angle"], circular["saturation"]), axis=2
            )
            hue_values = (
                hue_values[valid_mask]
                if valid_mask is not None
                else hue_values.reshape(-1, hue_values.shape[2])
            )
            for metric, value in _hue_circular_statistics(
                hue_values,
                selected_metrics=requested_suffixes("hsv_h", CIRCULAR_HUE_METRICS),
            ).items():
                key = f"hsv_h_{metric}"
                if wants(key):
                    features[key] = value
        for label, channel in zip(config.channel_labels, channels):
            prefix = f"{config.name}_{label}"
            if any(
                wants(f"{prefix}_{metric}")
                for metric in ("otsu_threshold", "otsu_foreground_fraction")
            ):
                features.update(
                    {
                        key: value
                        for key, value in compute_otsu_metrics(
                            channel[valid_mask] if valid_mask is not None else channel,
                            prefix=prefix,
                        ).items()
                        if wants(key)
                    }
                )
        multivariate_selected = requested_suffixes(
            config.name, RGB_MULTIVARIATE_METRICS
        )
        if selection.all or multivariate_selected:
            multivariate_ranges = (
                ((-1, 1), (-1, 1), (0, 1))
                if config.name == "hsv"
                else config.histogram_ranges
            )
            for metric, value in _rgb_multivariate_statistics(
                flattened,
                multivariate_ranges,
                selected_metrics=multivariate_selected,
            ).items():
                key = f"{config.name}_{metric}"
                if wants(key):
                    features[key] = value

    if selection.wants_prefix("gray_"):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        logger.debug("Computing grayscale statistics")
        gray_values = gray[valid_mask] if valid_mask is not None else gray
        lum_stats = _rgb_channel_statistics(
            gray_values,
            histogram_range=(0, 255),
            selected_metrics=requested_suffixes("gray", CHANNEL_STATISTICS),
        )
        features.update(
            {
                f"gray_{metric}": value
                for metric, value in lum_stats.items()
                if wants(f"gray_{metric}")
            }
        )
        if wants("gray_otsu_threshold") or wants("gray_otsu_foreground_fraction"):
            features.update(
                {
                    key: value
                    for key, value in compute_otsu_metrics(
                        gray_values, prefix="gray"
                    ).items()
                    if wants(key)
                }
            )

    logger.debug("Global feature computation complete.")
    return features


def _ms_valid_values(channel: ArrayLike) -> np.ndarray:
    arr = np.asarray(channel, dtype=np.float32).reshape(-1)
    return arr[np.isfinite(arr)]


def _reflectance_entropy_range(values: np.ndarray) -> tuple[float, float] | None:
    """Use fixed reflectance entropy bins when values are on the expected 0-1 scale."""

    finite = np.asarray(values, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size and float(np.min(finite)) >= 0.0 and float(np.max(finite)) <= 1.0:
        return (0.0, 1.0)
    return None


def _ms_channel_statistics(
    channel: ArrayLike,
    *,
    selected_metrics: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    selection = RequestedFeatures.from_optional(selected_metrics)

    def wants(metric: str) -> bool:
        return selection.wants(metric)

    requested = selection.names_from(CHANNEL_STATISTICS)
    values = _ms_valid_values(channel)
    if values.size == 0:
        return {key: float("nan") for key in requested}

    stats: Dict[str, float] = {}
    if wants("mean"):
        stats["mean"] = float(np.mean(values))
    if wants("median") or wants("mad"):
        median = float(np.median(values))
        if wants("median"):
            stats["median"] = median
        if wants("mad"):
            stats["mad"] = float(np.median(np.abs(values - median)))
    if wants("std") or wants("skew") or wants("kurtosis"):
        std = float(np.std(values))
        if wants("std"):
            stats["std"] = std
        if wants("skew") or wants("kurtosis"):
            if std <= 1e-12:
                if wants("skew"):
                    stats["skew"] = 0.0
                if wants("kurtosis"):
                    stats["kurtosis"] = 0.0
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    if wants("skew"):
                        stats["skew"] = float(skew(values))
                    if wants("kurtosis"):
                        stats["kurtosis"] = float(kurtosis(values))
    for metric, pct in (("p05", 5), ("p25", 25), ("p75", 75), ("p95", 95)):
        if wants(metric):
            stats[metric] = float(np.percentile(values, pct))
    if wants("min") or wants("range"):
        min_value = float(np.min(values))
        if wants("min"):
            stats["min"] = min_value
    else:
        min_value = None
    if wants("max") or wants("range"):
        max_value = float(np.max(values))
        if wants("max"):
            stats["max"] = max_value
    else:
        max_value = None
    if wants("range"):
        if min_value is None:
            min_value = float(np.min(values))
        if max_value is None:
            max_value = float(np.max(values))
        stats["range"] = max_value - min_value
    if wants("entropy"):
        stats["entropy"] = histogram_entropy(
            values, value_range=_reflectance_entropy_range(values)
        )
    if wants("energy"):
        stats["energy"] = float(np.mean(values**2))
    if wants("trimmed_mean"):
        sorted_vals = np.sort(values)
        trim = int(TRIM_FRACTION * sorted_vals.size)
        stats["trimmed_mean"] = (
            float(np.mean(sorted_vals[trim:-trim]))
            if trim > 0 and trim * 2 < sorted_vals.size
            else float(np.mean(values))
        )
    if wants("interdecile_range"):
        stats["interdecile_range"] = float(
            np.percentile(values, 90) - np.percentile(values, 10)
        )
    moment_orders = [order for order in (5, 6) if wants(f"moment_standardized_{order}")]
    if moment_orders:
        stats.update(
            compute_standardized_moments(values, prefix=None, orders=moment_orders)
        )
    return stats


def _ms_multivariate_statistics(
    data: np.ndarray,
    *,
    selected_metrics: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    selection = RequestedFeatures.from_optional(selected_metrics)

    def wants(metric: str) -> bool:
        return selection.wants(metric)

    requested = selection.names_from(MS_MULTIVARIATE_METRICS)
    values = data.reshape(-1, data.shape[-1]).astype(np.float32)
    finite_mask = np.all(np.isfinite(values), axis=1)
    values = values[finite_mask]
    if values.shape[0] < 2:
        return {key: float("nan") for key in requested}

    stats: Dict[str, float] = {}
    cov_matrix = None
    if any(
        wants(metric)
        for metric in (
            "cov_trace",
            "cov_det",
            "eigval_1",
            "eigval_2",
            "eigval_3",
            "eigval_4",
            "mahalanobis_mean",
        )
    ):
        cov_matrix = np.cov(values, rowvar=False)
    if cov_matrix is not None:
        if wants("cov_trace"):
            stats["cov_trace"] = float(np.trace(cov_matrix))
        if wants("cov_det"):
            stats["cov_det"] = float(np.linalg.det(cov_matrix))
        if any(wants(f"eigval_{idx}") for idx in range(1, 5)):
            eig_vals, _ = np.linalg.eig(cov_matrix)
            eig_vals = np.sort(np.real(eig_vals))[::-1]
            for idx, val in enumerate(eig_vals):
                key = f"eigval_{idx+1}"
                if wants(key):
                    stats[key] = float(val)
            if eig_vals.size < 4:
                for idx in range(eig_vals.size, 4):
                    key = f"eigval_{idx+1}"
                    if wants(key):
                        stats[key] = float("nan")
        if wants("mahalanobis_mean"):
            mean_vec = np.mean(values, axis=0)
            inv_cov = np.linalg.pinv(cov_matrix + np.eye(cov_matrix.shape[0]) * 1e-6)
            centered = values - mean_vec
            mahal_sq = np.sum(centered @ inv_cov * centered, axis=1)
            stats["mahalanobis_mean"] = float(np.mean(np.sqrt(mahal_sq)))
    if wants("colorfulness"):
        red_green = values[:, 1] - values[:, 0]
        nir_red_edge = values[:, 3] - values[:, 2]
        stats["colorfulness"] = float(
            np.sqrt(np.var(red_green) + np.var(nir_red_edge))
            + 0.3 * np.sqrt(np.mean(red_green) ** 2 + np.mean(nir_red_edge) ** 2)
        )
    if wants("entropy_4d"):
        fixed_reflectance_ranges = bool(np.all((values >= 0.0) & (values <= 1.0)))
        histogram_ranges = []
        for idx in range(values.shape[1]):
            if fixed_reflectance_ranges:
                min_val, max_val = 0.0, 1.0
            else:
                min_val = float(np.min(values[:, idx]))
                max_val = float(np.max(values[:, idx]))
                if np.isclose(min_val, max_val):
                    min_val -= 0.5
                    max_val += 0.5
            histogram_ranges.append((min_val, max_val))
        hist_4d, _ = np.histogramdd(
            values, bins=16, range=histogram_ranges, density=False
        )
        hist_flat = hist_4d.flatten()
        total = float(np.sum(hist_flat))
        if total <= 0:
            stats["entropy_4d"] = float("nan")
        else:
            probabilities = hist_flat[hist_flat > 0] / total
            stats["entropy_4d"] = float(-np.sum(probabilities * np.log2(probabilities)))
    if wants("variance_sum"):
        stats["variance_sum"] = float(np.sum(np.var(values, axis=0)))
    return stats


def _apply_ms_valid_mask(
    image: np.ndarray, valid_mask: np.ndarray | None
) -> np.ndarray:
    if valid_mask is None:
        return image
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if valid_mask.shape != image.shape[:2]:
        raise ValueError(
            "valid_mask must match the multispectral image height and width."
        )
    return np.where(valid_mask[:, :, None], image, np.nan).astype(np.float32)


def _pixel_band_mean(image: np.ndarray) -> np.ndarray:
    finite = np.isfinite(image)
    counts = np.sum(finite, axis=2)
    sums = np.nansum(image, axis=2)
    return np.divide(
        sums,
        counts,
        out=np.full(counts.shape, np.nan, dtype=np.float32),
        where=counts > 0,
    )


def compute_ms_first_order_features(
    image: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    selected_features: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    """Compute per-band, grayscale, and multivariate statistics for G, R, RE, NIR input."""

    if image.ndim != 3 or image.shape[2] != len(MS_BAND_NAMES):
        raise ValueError("Expected multispectral image with four bands (G,R,RE,NIR).")
    analysis_image = _apply_ms_valid_mask(
        image.astype(np.float32, copy=False), valid_mask
    )
    selection = RequestedFeatures.from_optional(selected_features)

    def wants(name: str) -> bool:
        return selection.wants(name)

    def requested_suffixes(
        prefix: str, metrics: tuple[str, ...]
    ) -> frozenset[str] | None:
        return selection.suffixes(prefix, metrics)

    features: Dict[str, float] = {}
    if wants("image_width"):
        features["image_width"] = float(image.shape[1])
    if wants("image_height"):
        features["image_height"] = float(image.shape[0])

    for idx, band_name in enumerate(MS_BAND_NAMES):
        if not selection.wants_prefix(f"{band_name}_"):
            continue
        stats = _ms_channel_statistics(
            analysis_image[:, :, idx],
            selected_metrics=requested_suffixes(band_name, CHANNEL_STATISTICS),
        )
        features.update(
            {
                f"{band_name}_{key}": value
                for key, value in stats.items()
                if wants(f"{band_name}_{key}")
            }
        )
        if wants(f"{band_name}_otsu_threshold") or wants(
            f"{band_name}_otsu_foreground_fraction"
        ):
            features.update(
                {
                    key: value
                    for key, value in compute_otsu_metrics(
                        analysis_image[:, :, idx], prefix=f"{band_name}"
                    ).items()
                    if wants(key)
                }
            )

    if selection.wants_prefix("gray_"):
        gray = _pixel_band_mean(analysis_image)
        gray_stats = _ms_channel_statistics(
            gray, selected_metrics=requested_suffixes("gray", CHANNEL_STATISTICS)
        )
        features.update(
            {
                f"gray_{key}": value
                for key, value in gray_stats.items()
                if wants(f"gray_{key}")
            }
        )
        if wants("gray_otsu_threshold") or wants("gray_otsu_foreground_fraction"):
            features.update(
                {
                    key: value
                    for key, value in compute_otsu_metrics(gray, prefix="gray").items()
                    if wants(key)
                }
            )

    multi_selected = requested_suffixes("multi", MS_MULTIVARIATE_METRICS)
    if selection.all or multi_selected:
        features.update(
            {
                f"multi_{key}": value
                for key, value in _ms_multivariate_statistics(
                    analysis_image,
                    selected_metrics=multi_selected,
                ).items()
                if wants(f"multi_{key}")
            }
        )
    return features


__all__ = [
    "compute_ms_first_order_features",
    "compute_rgb_first_order_features",
]
