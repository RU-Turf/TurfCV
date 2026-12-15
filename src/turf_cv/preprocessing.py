"""Preprocessing helpers for plot normalization."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreprocessResult:
    image: np.ndarray
    valid_mask: np.ndarray
    rotation_angle: float
    margin_ratio: float
    crop_bounds: tuple[int, int, int, int] | None = None


def _resolve_alpha_index(image: np.ndarray, sensor: str) -> Optional[int]:
    if image.ndim != 3:
        return None
    channels = image.shape[2]
    sensor_l = sensor.lower()
    if sensor_l == "rgb" and channels >= 4:
        return 3
    if sensor_l == "ms" and channels >= 5:
        return 4
    return None


def _build_valid_mask(
    image: np.ndarray,
    *,
    sensor: str,
    alpha_mask: np.ndarray | None,
) -> np.ndarray:
    alpha_idx = _resolve_alpha_index(image, sensor)
    if alpha_idx is not None:
        return (image[:, :, alpha_idx] > 0).astype(np.uint8) * 255
    if alpha_mask is not None:
        return (alpha_mask > 0).astype(np.uint8) * 255
    if image.ndim == 2:
        return (image != 0).astype(np.uint8) * 255
    return np.any(image != 0, axis=2).astype(np.uint8) * 255


def _get_rotation_angle_from_mask(mask: np.ndarray) -> Optional[float]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 1e2:
        return None
    rect = cv2.minAreaRect(contour)
    return float(rect[2])


def _rotate_image_and_mask(
    image: np.ndarray,
    mask: np.ndarray,
    angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    if image.ndim == 2:
        rotated_image = cv2.warpAffine(
            image,
            matrix,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    else:
        rotated_image = np.stack(
            [
                cv2.warpAffine(
                    image[:, :, idx],
                    matrix,
                    (w, h),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                for idx in range(image.shape[2])
            ],
            axis=2,
        )

    rotated_mask = cv2.warpAffine(
        mask,
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rotated_image, rotated_mask


def _crop_to_visible_content(
    image: np.ndarray, mask: np.ndarray, *, sensor: str
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        nonzero_pixels = int(np.count_nonzero(image))
        raise ValueError(
            "No visible content found after preprocessing "
            f"(sensor={sensor}, image_shape={image.shape}, mask_positive_pixels=0, "
            f"nonzero_image_values={nonzero_pixels})."
        )
    ymin, ymax = ys.min(), ys.max()
    xmin, xmax = xs.min(), xs.max()
    if image.ndim == 2:
        return (
            image[ymin : ymax + 1, xmin : xmax + 1],
            mask[ymin : ymax + 1, xmin : xmax + 1],
            (ymin, ymax + 1, xmin, xmax + 1),
        )
    return (
        image[ymin : ymax + 1, xmin : xmax + 1, :],
        mask[ymin : ymax + 1, xmin : xmax + 1],
        (ymin, ymax + 1, xmin, xmax + 1),
    )


def crop_margin(image: np.ndarray, margin_ratio: float) -> np.ndarray:
    """Crop a uniform margin around all sides."""

    if margin_ratio <= 0:
        return image.copy()

    h, w = image.shape[:2]
    margin_y = int(round(h * margin_ratio))
    margin_x = int(round(w * margin_ratio))

    if margin_y * 2 >= h or margin_x * 2 >= w:
        raise ValueError(
            f"Margin {margin_ratio} is too large for image shape {image.shape}"
        )

    if image.ndim == 2:
        return image[margin_y : h - margin_y, margin_x : w - margin_x]
    return image[margin_y : h - margin_y, margin_x : w - margin_x, :]


def _crop_mask_margin(mask: np.ndarray, margin_ratio: float) -> np.ndarray:
    if margin_ratio <= 0:
        return mask.copy()
    h, w = mask.shape[:2]
    margin_y = int(round(h * margin_ratio))
    margin_x = int(round(w * margin_ratio))
    return mask[margin_y : h - margin_y, margin_x : w - margin_x]


def preprocess_image(
    image: np.ndarray,
    *,
    sensor: str,
    straighten: bool,
    margin_ratio: float,
    alpha_mask: np.ndarray | None = None,
) -> PreprocessResult:
    """Return a preprocessed copy of the image plus metadata."""

    processed = image.copy()
    angle = 0.0
    mask = _build_valid_mask(processed, sensor=sensor, alpha_mask=alpha_mask)

    if straighten:
        rotation = _get_rotation_angle_from_mask(mask)
        if rotation is not None and abs(rotation) > 1e-2:
            pre_shape = processed.shape
            processed, mask = _rotate_image_and_mask(processed, mask, rotation)
            angle = rotation
            logger.debug(
                "Applied rotation %.2f degrees (sensor=%s, shape=%s -> %s).",
                rotation,
                sensor,
                pre_shape,
                processed.shape,
            )
        else:
            logger.debug("No rotation applied (sensor=%s).", sensor)

    pre_shape = processed.shape
    processed, mask, crop_bounds = _crop_to_visible_content(
        processed, mask, sensor=sensor
    )
    logger.debug(
        "Applied content crop (sensor=%s, shape=%s -> %s).",
        sensor,
        pre_shape,
        processed.shape,
    )

    if margin_ratio > 0:
        pre_shape = processed.shape
        processed = crop_margin(processed, margin_ratio)
        mask = _crop_mask_margin(mask, margin_ratio)
        logger.debug(
            "Applied margin crop %.2f (shape %s -> %s).",
            margin_ratio,
            pre_shape,
            processed.shape,
        )

    return PreprocessResult(
        image=processed,
        valid_mask=mask > 0,
        rotation_angle=angle,
        margin_ratio=margin_ratio if margin_ratio > 0 else 0.0,
        crop_bounds=crop_bounds,
    )
