"""RGB/MS up-front segmentation gates using sensor-specific features."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict

import numpy as np

from .features.segmentation import (
    build_valid_mask,
    compute_ms_segmentation_features,
    compute_rgb_segmentation_features,
)

logger = logging.getLogger(__name__)


DEFAULT_DELTA_E_MIN = 16.0
DEFAULT_LOW_SIDE_PERCENT_MIN = 6.5
DEFAULT_SPECTRAL_DISTANCE_MIN = 2.65
DEFAULT_NONPLANT_PERCENT_MIN = 8.0


@dataclass(frozen=True)
class RGBSegmentationGateResult:
    status: str
    keep_mask: np.ndarray
    candidate_mask: np.ndarray
    source_map: np.ndarray
    features: Dict[str, float]


@dataclass(frozen=True)
class MSSegmentationGateResult:
    status: str
    keep_mask: np.ndarray
    candidate_mask: np.ndarray
    source_map: np.ndarray
    features: Dict[str, float]


def compute_rgb_segmentation_gate(
    image: np.ndarray,
    *,
    delta_e_min: float = DEFAULT_DELTA_E_MIN,
    low_side_percent_min: float = DEFAULT_LOW_SIDE_PERCENT_MIN,
    valid_mask: np.ndarray | None = None,
) -> RGBSegmentationGateResult:
    """Return the RGB segmentation gate decision, mask, proof maps, and diagnostics."""

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("RGB segmentation gate requires a three-channel BGR image.")

    valid = build_valid_mask(image) if valid_mask is None else valid_mask.astype(bool)
    features, candidate_mask, dgci = compute_rgb_segmentation_features(
        image, valid_mask=valid
    )
    low_percent = features["seg_rgb_low_side_percent"]
    lab_delta_e = features["seg_rgb_lab_delta_e"]

    if not np.isfinite(lab_delta_e) or lab_delta_e < delta_e_min:
        status = "allgrass"
    elif low_percent < low_side_percent_min:
        status = "small_nonplant_pixels"
    else:
        status = "needssegment"

    keep_mask = candidate_mask if status == "needssegment" else valid
    logger.debug(
        "RGB segmentation gate status=%s deltaE=%.3f low_side=%.3f%%",
        status,
        lab_delta_e,
        low_percent,
    )
    return RGBSegmentationGateResult(status, keep_mask, candidate_mask, dgci, features)


def compute_ms_segmentation_gate(
    image: np.ndarray,
    *,
    spectral_distance_min: float = DEFAULT_SPECTRAL_DISTANCE_MIN,
    nonplant_percent_min: float = DEFAULT_NONPLANT_PERCENT_MIN,
    valid_mask: np.ndarray | None = None,
) -> MSSegmentationGateResult:
    """Return the MS segmentation gate decision, mask, proof maps, and diagnostics."""

    if image.ndim != 3 or image.shape[2] < 4:
        raise ValueError(
            "MS segmentation gate requires at least four bands G/R/RE/NIR."
        )

    valid = (
        build_valid_mask(image[:, :, :4])
        if valid_mask is None
        else valid_mask.astype(bool)
    )
    features, candidate_mask, ndvi = compute_ms_segmentation_features(
        image, valid_mask=valid
    )
    low_percent = features["seg_ms_low_side_percent"]
    spectral_distance = features["seg_ms_spectral_distance"]

    if not np.isfinite(spectral_distance) or spectral_distance < spectral_distance_min:
        status = "allplant"
    elif low_percent < nonplant_percent_min:
        status = "small_nonplant_pixels"
    else:
        status = "needssegment"

    keep_mask = candidate_mask if status == "needssegment" else valid
    logger.debug(
        "MS segmentation gate status=%s spectral_distance=%.3f low_side=%.3f%%",
        status,
        spectral_distance,
        low_percent,
    )
    return MSSegmentationGateResult(status, keep_mask, candidate_mask, ndvi, features)


__all__ = [
    "DEFAULT_DELTA_E_MIN",
    "DEFAULT_LOW_SIDE_PERCENT_MIN",
    "DEFAULT_NONPLANT_PERCENT_MIN",
    "DEFAULT_SPECTRAL_DISTANCE_MIN",
    "MSSegmentationGateResult",
    "RGBSegmentationGateResult",
    "compute_ms_segmentation_gate",
    "compute_rgb_segmentation_gate",
]
