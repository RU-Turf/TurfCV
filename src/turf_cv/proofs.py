"""Proof image collage rendering for feature extraction runs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

RGB_PROOF_SPECS = (
    {"caption": "Preprocessed RGB", "artifact": None, "mode": "base"},
    {
        "caption": "Hue and saturation",
        "artifact": "rgb_first_order_hs_full_value_image",
        "mode": "hsv",
    },
    {
        "caption": "Vegetation keep mask",
        "artifact": "rgb_gate_keep_mask",
        "mode": "mask",
    },
    {"caption": "DGCI greenness map", "artifact": "rgb_index_dgci", "mode": "gray"},
    {
        "caption": "Excess green map",
        "artifact": "rgb_index_excess_green",
        "mode": "gray",
    },
    {
        "caption": "Color groups",
        "artifact": "rgb_cluster_rgb_lab_labels",
        "mode": "rgb_cluster",
    },
    {
        "caption": "Bright-pixel blobs",
        "artifact": "rgb_density_grayscale_mask",
        "mode": "gray_mask",
    },
    {
        "caption": "Local texture contrast",
        "artifact": "rgb_glcm_grayscale_d1px_w3px_contrast",
        "mode": "heatmap",
    },
    {
        "caption": "Selected texture scale",
        "artifact": "rgb_tamura_grayscale_selected_scale",
        "mode": "gray",
    },
)

MS_PROOF_SPECS = (
    {"caption": "Preprocessed MS view", "artifact": None, "mode": "base"},
    {
        "caption": "Mean band intensity",
        "artifact": "ms_spatial_ms_grayscale",
        "mode": "gray",
    },
    {
        "caption": "Vegetation keep mask",
        "artifact": "ms_gate_keep_mask",
        "mode": "mask",
    },
    {"caption": "NIR band", "artifact": "ms_band_nir", "mode": "gray"},
    {"caption": "Red-edge band", "artifact": "ms_band_red_edge", "mode": "gray"},
    {"caption": "EVI2 vigor map", "artifact": "ms_index_evi2", "mode": "gray"},
    {"caption": "NDRE vigor map", "artifact": "ms_index_ndre", "mode": "gray"},
    {"caption": "NDVI greenness map", "artifact": "ms_index_ndvi", "mode": "gray"},
    {
        "caption": "Spectral color groups",
        "artifact": "ms_cluster_ms_bands_labels",
        "mode": "ms_cluster",
    },
    {
        "caption": "Bright-pixel blobs",
        "artifact": "ms_density_ms_grayscale_mask",
        "mode": "gray_mask",
    },
    {
        "caption": "Local texture contrast",
        "artifact": "ms_glcm_ms_grayscale_d1px_w3px_contrast",
        "mode": "heatmap",
    },
    {
        "caption": "Selected texture scale",
        "artifact": "ms_tamura_ms_grayscale_selected_scale",
        "mode": "gray",
    },
)


def _normalize_to_uint8(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.zeros(values.shape, dtype=np.uint8)
    lo = float(np.percentile(values[finite], 2))
    hi = float(np.percentile(values[finite], 98))
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    scaled[~finite] = 0.0
    return (scaled * 255).astype(np.uint8)


def _proof_base_image(image: np.ndarray, sensor: str) -> np.ndarray:
    if sensor == "rgb":
        base = image[:, :, :3] if image.ndim == 3 else image
        if base.dtype != np.uint8:
            base = _normalize_to_uint8(base)
        return cv2.resize(base, (240, 180), interpolation=cv2.INTER_AREA)

    if image.ndim != 3 or image.shape[2] < 4:
        gray = _normalize_to_uint8(image[:, :, 0] if image.ndim == 3 else image)
        return cv2.cvtColor(
            cv2.resize(gray, (240, 180), interpolation=cv2.INTER_AREA),
            cv2.COLOR_GRAY2BGR,
        )
    # Loaded MS order is G, R, RE, NIR. Use G/NIR/R as the proof pseudo-RGB view.
    pseudo = np.stack((image[:, :, 0], image[:, :, 3], image[:, :, 1]), axis=2)
    pseudo_u8 = _normalize_to_uint8(pseudo)
    return cv2.resize(pseudo_u8, (240, 180), interpolation=cv2.INTER_AREA)


def _proof_grayscale_tile(
    array: np.ndarray, label: str, size: tuple[int, int] = (240, 180)
) -> np.ndarray:
    gray = _normalize_to_uint8(array)
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    tile = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    _draw_tile_label(tile, label)
    return tile


def _proof_heatmap_tile(
    array: np.ndarray, label: str, size: tuple[int, int] = (240, 180)
) -> np.ndarray:
    gray = _normalize_to_uint8(array)
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    tile = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    _draw_tile_label(tile, label)
    return tile


def _proof_hsv_visual_tile(
    hsv_image: np.ndarray, label: str, size: tuple[int, int] = (240, 180)
) -> np.ndarray:
    hsv_u8 = hsv_image.astype(np.uint8, copy=False)
    tile = cv2.cvtColor(hsv_u8, cv2.COLOR_HSV2BGR)
    tile = cv2.resize(tile, size, interpolation=cv2.INTER_AREA)
    _draw_tile_label(tile, label)
    return tile


def _proof_mask_tile(
    base_image: np.ndarray,
    mask: np.ndarray,
    label: str,
    size: tuple[int, int] = (240, 180),
) -> np.ndarray:
    base = _proof_base_image(
        base_image, "rgb" if base_image.ndim == 3 and base_image.shape[2] == 3 else "ms"
    )
    mask_u8 = cv2.resize(
        mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    overlay = base.copy()
    overlay[mask_u8] = (40, 190, 80)
    overlay[~mask_u8] = (40, 40, 180)
    tile = cv2.addWeighted(base, 0.55, overlay, 0.45, 0)
    kept_fraction = float(np.mean(mask_u8) * 100.0) if mask_u8.size else float("nan")
    kept_text = f"{label} | kept {kept_fraction:.1f}%"
    _draw_tile_label(tile, kept_text)
    return tile


def _proof_grayscale_mask_tile(
    base_array: np.ndarray,
    mask: np.ndarray,
    label: str,
    size: tuple[int, int] = (240, 180),
) -> np.ndarray:
    gray = _normalize_to_uint8(base_array)
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    mask_u8 = cv2.resize(
        mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    overlay = base.copy()
    overlay[mask_u8] = (255, 255, 255)
    tile = cv2.addWeighted(base, 0.65, overlay, 0.35, 0)
    contours, _ = cv2.findContours(
        mask_u8.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(tile, contours, -1, (0, 255, 255), 1)
    _draw_tile_label(tile, label)
    return tile


def _proof_cluster_tile(
    source: np.ndarray,
    labels: np.ndarray,
    label: str,
    *,
    mode: str,
    size: tuple[int, int] = (240, 180),
) -> np.ndarray:
    labels_i = np.asarray(labels, dtype=np.int32)
    if mode == "rgb_lab":
        source_u8 = np.clip(source, 0, 255).astype(np.uint8)
        display_source = cv2.cvtColor(source_u8, cv2.COLOR_LAB2BGR)
    elif mode == "ms_bands":
        pseudo = np.stack((source[:, :, 0], source[:, :, 3], source[:, :, 1]), axis=2)
        display_source = _normalize_to_uint8(pseudo)
    else:
        display_source = _proof_base_image(source, "rgb")

    painted = np.zeros_like(display_source, dtype=np.uint8)
    for cluster_id in sorted(int(value) for value in np.unique(labels_i) if value >= 0):
        cluster_mask = labels_i == cluster_id
        if not np.any(cluster_mask):
            continue
        mean_color = np.mean(display_source[cluster_mask].astype(np.float32), axis=0)
        painted[cluster_mask] = np.clip(mean_color, 0, 255).astype(np.uint8)
    tile = cv2.resize(painted, size, interpolation=cv2.INTER_NEAREST)
    _draw_tile_label(tile, label)
    return tile


def _draw_tile_label(tile: np.ndarray, label: str) -> None:
    cv2.rectangle(
        tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), (180, 180, 180), 1
    )
    x = 8
    y = 22
    for part in _wrap_label(label, max_chars=30)[:2]:
        cv2.putText(
            tile,
            part,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            tile,
            part,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        y += 20


def _placeholder_tile(label: str, size: tuple[int, int] = (240, 180)) -> np.ndarray:
    width, height = size
    tile = np.full((height, width, 3), 242, dtype=np.uint8)
    cv2.rectangle(tile, (0, 0), (width - 1, height - 1), (180, 180, 180), 1)
    cv2.putText(
        tile,
        "placeholder",
        (14, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )
    y = 68
    for part in _wrap_label(label, max_chars=28):
        cv2.putText(
            tile,
            part,
            (14, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )
        y += 22
    return tile


def _wrap_label(label: str, *, max_chars: int) -> list[str]:
    words = label.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines[:4]


def _proof_tile_for_spec(
    image: np.ndarray,
    spec: dict[str, str | None],
    *,
    sensor: str,
    artifacts: dict[str, np.ndarray] | None,
) -> np.ndarray:
    artifacts = artifacts or {}
    caption = str(spec["caption"])
    artifact = spec.get("artifact")
    mode = spec.get("mode")
    if mode == "base":
        tile = _proof_base_image(image, sensor)
        _draw_tile_label(tile, caption)
        return tile
    if artifact is None or artifact not in artifacts:
        return _placeholder_tile(caption)
    if mode == "hsv":
        return _proof_hsv_visual_tile(artifacts[artifact], caption)
    if mode == "rgb_cluster" and "rgb_cluster_rgb_lab_source" in artifacts:
        return _proof_cluster_tile(
            artifacts["rgb_cluster_rgb_lab_source"],
            artifacts[artifact],
            caption,
            mode="rgb_lab",
        )
    if mode == "ms_cluster" and "ms_cluster_ms_bands_source" in artifacts:
        return _proof_cluster_tile(
            artifacts["ms_cluster_ms_bands_source"],
            artifacts[artifact],
            caption,
            mode="ms_bands",
        )
    if mode == "heatmap":
        return _proof_heatmap_tile(artifacts[artifact], caption)
    if mode == "gray_mask":
        input_key = artifact.removesuffix("_mask") + "_input"
        if input_key in artifacts:
            return _proof_grayscale_mask_tile(
                artifacts[input_key], artifacts[artifact], caption
            )
        return _proof_mask_tile(image, artifacts[artifact], caption)
    if mode == "mask":
        return _proof_mask_tile(image, artifacts[artifact], caption)
    return _proof_grayscale_tile(artifacts[artifact], caption)


def _write_placeholder_proof_collage(
    image: np.ndarray,
    output_path: Path,
    *,
    sensor: str,
    artifacts: dict[str, np.ndarray] | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    specs = RGB_PROOF_SPECS if sensor == "rgb" else MS_PROOF_SPECS
    tiles = []
    for spec in specs:
        tiles.append(
            _proof_tile_for_spec(image, spec, sensor=sensor, artifacts=artifacts)
        )
    cols = 3
    rows = int(np.ceil(len(tiles) / cols))
    blank = np.full_like(tiles[0], 255)
    while len(tiles) < rows * cols:
        tiles.append(blank.copy())
    collage_rows = [np.hstack(tiles[i * cols : (i + 1) * cols]) for i in range(rows)]
    collage = np.vstack(collage_rows)
    if not cv2.imwrite(str(output_path), collage):
        raise ValueError(f"Failed to save proof collage: {output_path}")


write_proof_collage = _write_placeholder_proof_collage


__all__ = ["MS_PROOF_SPECS", "RGB_PROOF_SPECS", "write_proof_collage"]
