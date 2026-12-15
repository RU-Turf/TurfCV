"""Structural descriptors for texture, coverage, uniformity, and patch geometry."""

from __future__ import annotations

import numpy as np

from .representations import (
    MS_CLUSTER_REPRESENTATIONS,
    MS_REPRESENTATIONS,
    RGB_CLUSTER_REPRESENTATIONS,
    RGB_REPRESENTATIONS,
    ms_layers,
    rgb_layers,
)
from .runner import compute_structural_features


def compute_rgb_structural_features(
    image: np.ndarray,
    *,
    pixel_size_cm: float | None = None,
    channel_order: str = "bgr",
    cluster_max_pixels: int | None = 20_000,
    valid_mask: np.ndarray | None = None,
    families: tuple[str, ...] | None = None,
    scale_basis: str = "both",
    feature_profile: str = "extended",
    strict: bool = False,
    diagnostics_enabled: bool = False,
    proof_artifacts: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Compute RGB structural features from the manifest-driven runner."""

    layers = rgb_layers(image, channel_order=channel_order)
    return compute_structural_features(
        sensor="rgb",
        sensor_label="RGB",
        layers=layers,
        scalar_representations=RGB_REPRESENTATIONS,
        cluster_representations=RGB_CLUSTER_REPRESENTATIONS,
        primary_representation="grayscale",
        pixel_size_cm=pixel_size_cm,
        cluster_max_pixels=cluster_max_pixels,
        valid_mask=valid_mask,
        families=families,
        scale_basis=scale_basis,
        feature_profile=feature_profile,
        strict=strict,
        diagnostics_enabled=diagnostics_enabled,
        proof_artifacts=proof_artifacts,
    )


def compute_ms_structural_features(
    image: np.ndarray,
    *,
    pixel_size_cm: float | None = None,
    band_order: tuple[str, ...] = ("green", "red", "red_edge", "nir"),
    cluster_max_pixels: int | None = 20_000,
    valid_mask: np.ndarray | None = None,
    families: tuple[str, ...] | None = None,
    scale_basis: str = "both",
    feature_profile: str = "extended",
    strict: bool = False,
    diagnostics_enabled: bool = False,
    proof_artifacts: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Compute multispectral structural features from the manifest-driven runner."""

    layers = ms_layers(image, band_order=band_order)
    if proof_artifacts is not None:
        proof_artifacts["ms_spatial_ms_grayscale"] = layers["ms_grayscale"].copy()
    return compute_structural_features(
        sensor="ms",
        sensor_label="Multispectral",
        layers=layers,
        scalar_representations=MS_REPRESENTATIONS,
        cluster_representations=MS_CLUSTER_REPRESENTATIONS,
        primary_representation="ms_grayscale",
        pixel_size_cm=pixel_size_cm,
        cluster_max_pixels=cluster_max_pixels,
        valid_mask=valid_mask,
        families=families,
        scale_basis=scale_basis,
        feature_profile=feature_profile,
        strict=strict,
        diagnostics_enabled=diagnostics_enabled,
        proof_artifacts=proof_artifacts,
    )


__all__ = [
    "compute_ms_structural_features",
    "compute_rgb_structural_features",
]
