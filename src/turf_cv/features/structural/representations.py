"""Input representation preparation for structural feature families."""

from __future__ import annotations

import cv2
import numpy as np

RGB_REPRESENTATIONS = ("hue_cos", "hue_sin", "grayscale", "dgci")
RGB_CLUSTER_REPRESENTATIONS = ("rgb_lab",)
MS_REPRESENTATIONS = ("ndvi", "ms_grayscale")
MS_CLUSTER_REPRESENTATIONS = ("ms_bands",)


def _fixed_dgci_to_u8(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    out = (np.clip(arr, -1.0 / 3.0, 7.0 / 3.0) + (1.0 / 3.0)) / (8.0 / 3.0)
    out[~np.isfinite(out)] = 0.0
    return np.round(out * 255.0).astype(np.uint8)


def _fixed_signed_to_u8(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    out = (np.clip(arr, -1.0, 1.0) + 1.0) * 127.5
    out[~np.isfinite(out)] = 0.0
    return np.round(out).astype(np.uint8)


def rgb_layers(image: np.ndarray, *, channel_order: str) -> dict[str, np.ndarray]:
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(
            "RGB texture features require an image with at least three channels."
        )
    image = np.asarray(image[:, :, :3])
    if channel_order == "rgb":
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif channel_order == "bgr":
        bgr = image
    else:
        raise ValueError("channel_order must be 'rgb' or 'bgr'.")

    bgr = bgr.astype(np.uint8, copy=False)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hue = hsv[:, :, 0].astype(np.float32)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0
    angle = (2.0 * np.pi * hue) / 180.0
    hue_sat_cos = saturation * np.cos(angle)
    hue_sat_sin = saturation * np.sin(angle)
    dgci = (((hue * 2.0 - 60.0) / 60.0) + (1.0 - saturation) + (1.0 - value)) / 3.0
    return {
        "hue_angle": angle.astype(np.float32),
        "hue_sat_cos": hue_sat_cos.astype(np.float32),
        "hue_sat_sin": hue_sat_sin.astype(np.float32),
        "saturation": saturation.astype(np.float32),
        "value": value.astype(np.float32),
        "hue_cos": np.round((hue_sat_cos + 1.0) * 127.5).astype(np.uint8),
        "hue_sin": np.round((hue_sat_sin + 1.0) * 127.5).astype(np.uint8),
        "grayscale": gray.astype(np.uint8),
        "dgci": _fixed_dgci_to_u8(dgci),
        "rgb_lab": lab.astype(np.float32),
    }


def _fixed_01_to_u8(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    out = np.clip(arr, 0.0, 1.0)
    out[~np.isfinite(out)] = 0.0
    return (out * 255.0).astype(np.uint8)


def _fixed_ndvi_to_u8(values: np.ndarray) -> np.ndarray:
    return _fixed_signed_to_u8(values)


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.true_divide(numerator, denominator)
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


def ms_layers(
    image: np.ndarray, *, band_order: tuple[str, ...]
) -> dict[str, np.ndarray]:
    if image.ndim != 3:
        raise ValueError("MS texture features require a 3D band cube.")
    names = {name.lower(): idx for idx, name in enumerate(band_order)}
    required = {"green", "red", "red_edge", "nir"}
    if image.shape[2] < len(band_order) or not required.issubset(names):
        raise ValueError(
            "band_order must identify green, red, red_edge, and nir bands."
        )

    cube = np.asarray(image, dtype=np.float32)
    red = cube[:, :, names["red"]]
    nir = cube[:, :, names["nir"]]
    ndvi = _safe_divide(nir - red, nir + red)
    ms_gray = np.nanmean(cube, axis=2).astype(np.float32)
    return {
        "ndvi": _fixed_ndvi_to_u8(ndvi),
        "ms_grayscale": _fixed_01_to_u8(ms_gray),
        "ms_bands": cube,
    }


__all__ = [
    "RGB_CLUSTER_REPRESENTATIONS",
    "RGB_REPRESENTATIONS",
    "MS_CLUSTER_REPRESENTATIONS",
    "MS_REPRESENTATIONS",
    "ms_layers",
    "rgb_layers",
]
