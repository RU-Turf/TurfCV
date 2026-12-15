"""Texture structural kernels: GLCM, LBP, and edge."""

from __future__ import annotations

import cv2
import numpy as np
from skimage import feature

from .utils import (
    EDGE_ORIENTATION_BINS,
    EDGE_SCALES_CM,
    GLCM_DISTANCE_PX,
    GLCM_FEATURES,
    GLCM_LEVELS,
    GLCM_NATIVE_WINDOW_PX,
    GLCM_OFFSETS,
    GLCM_WINDOW_SCALES_CM,
    LBP_RADIUS_SCALES_CM,
    FeatureItem,
    ProductionKeys,
    _production_values,
    _texture_valid_mask,
    _wants_scale,
    cm_to_px,
    entropy_from_probs,
    fixed_cm_scale_label,
    pixel_scale_values_only,
    production_values_for_scale,
    px_label,
    selected_finite_values,
    shifted_pairs,
    support_eroded_summary_mask,
    wants_feature,
)


def glcm_quantize(layer_u8: np.ndarray) -> np.ndarray:
    return np.clip(
        (layer_u8.astype(np.float32) * GLCM_LEVELS / 256.0).astype(np.int16),
        0,
        GLCM_LEVELS - 1,
    )


def glcm_local_counts(mask: np.ndarray, window: int) -> np.ndarray:
    return cv2.boxFilter(
        mask.astype(np.float32),
        ddepth=-1,
        ksize=(window, window),
        normalize=False,
        borderType=cv2.BORDER_REFLECT,
    )


def glcm_local_mean(values: np.ndarray, window: int) -> np.ndarray:
    return cv2.boxFilter(
        values.astype(np.float32),
        ddepth=-1,
        ksize=(window, window),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )


def glcm_local_maps_for_offset(
    q: np.ndarray,
    window: int,
    distance: int,
    dy: int,
    dx: int,
    valid_mask: np.ndarray | None = None,
    requested_features: set[str] | frozenset[str] | None = None,
) -> dict[str, np.ndarray]:
    first, second, pad = shifted_pairs(q, dy * distance, dx * distance)
    if first.size == 0 or second.size == 0:
        raise ValueError(f"Distance {distance} is too large for layer shape {q.shape}.")

    pair_valid = np.ones(first.shape, dtype=bool)
    if valid_mask is not None:
        mask_a, mask_b, _mask_pad = shifted_pairs(
            valid_mask, dy * distance, dx * distance
        )
        pair_valid = mask_a & mask_b

    pair_codes = first * GLCM_LEVELS + second
    total = glcm_local_counts(pair_valid.astype(np.float32), window)
    has_pairs = total > 0
    safe_total = np.maximum(total, 1.0)
    diff2 = (first.astype(np.float32) - second.astype(np.float32)) ** 2

    requested = (
        set(GLCM_FEATURES) if requested_features is None else set(requested_features)
    )
    invalid_windows = ~has_pairs

    maps: dict[str, np.ndarray] = {}
    if "contrast" in requested:
        maps["contrast"] = (
            glcm_local_counts(diff2 * pair_valid.astype(np.float32), window)
            / safe_total
        )
    if "homogeneity" in requested:
        maps["homogeneity"] = (
            glcm_local_counts(
                (1.0 / (1.0 + diff2)) * pair_valid.astype(np.float32), window
            )
            / safe_total
        )
    loop_features = requested & {"energy", "entropy", "correlation"}
    if loop_features:
        entropy = (
            np.zeros(pair_codes.shape, dtype=np.float32)
            if "entropy" in loop_features
            else None
        )
        asm = (
            np.zeros(pair_codes.shape, dtype=np.float32)
            if "energy" in loop_features
            else None
        )
        sum_i = (
            np.zeros(pair_codes.shape, dtype=np.float32)
            if "correlation" in loop_features
            else None
        )
        sum_j = (
            np.zeros(pair_codes.shape, dtype=np.float32)
            if "correlation" in loop_features
            else None
        )
        sum_i2 = (
            np.zeros(pair_codes.shape, dtype=np.float32)
            if "correlation" in loop_features
            else None
        )
        sum_j2 = (
            np.zeros(pair_codes.shape, dtype=np.float32)
            if "correlation" in loop_features
            else None
        )
        sum_ij = (
            np.zeros(pair_codes.shape, dtype=np.float32)
            if "correlation" in loop_features
            else None
        )
        for code in np.unique(pair_codes):
            i = float(code // GLCM_LEVELS)
            j = float(code % GLCM_LEVELS)
            p = (
                glcm_local_counts((pair_codes == code) & pair_valid, window)
                / safe_total
            )
            if asm is not None:
                asm += p * p
            if entropy is not None:
                positive = p > 0
                entropy[positive] -= p[positive] * np.log2(p[positive])
            if (
                sum_i is not None
                and sum_j is not None
                and sum_i2 is not None
                and sum_j2 is not None
                and sum_ij is not None
            ):
                sum_i += p * i
                sum_j += p * j
                sum_i2 += p * (i**2)
                sum_j2 += p * (j**2)
                sum_ij += p * (i * j)
        if asm is not None:
            maps["energy"] = np.sqrt(np.maximum(asm, 0.0))
        if entropy is not None:
            maps["entropy"] = entropy
        if (
            sum_i is not None
            and sum_j is not None
            and sum_i2 is not None
            and sum_j2 is not None
            and sum_ij is not None
        ):
            var_i = np.maximum(sum_i2 - sum_i**2, 0.0)
            var_j = np.maximum(sum_j2 - sum_j**2, 0.0)
            denom = np.sqrt(var_i * var_j)
            correlation = np.zeros_like(denom, dtype=np.float32)
            valid = denom > 1e-6
            correlation[valid] = (sum_ij[valid] - sum_i[valid] * sum_j[valid]) / denom[
                valid
            ]
            maps["correlation"] = correlation
    for values in maps.values():
        values[invalid_windows] = np.nan
    return {
        name: np.pad(values, ((pad[0], pad[1]), (pad[2], pad[3])), mode="edge")
        for name, values in maps.items()
    }


def _nanmean_maps(
    per_direction: list[dict[str, np.ndarray]], feature_names: tuple[str, ...]
) -> dict[str, np.ndarray]:
    averaged: dict[str, np.ndarray] = {}
    for feature_name in feature_names:
        stack = np.stack([maps[feature_name] for maps in per_direction], axis=0).astype(
            np.float32
        )
        finite = np.isfinite(stack)
        counts = np.sum(finite, axis=0)
        summed = np.sum(np.where(finite, stack, 0.0), axis=0)
        out = np.full(stack.shape[1:], np.nan, dtype=np.float32)
        np.divide(summed, counts, out=out, where=counts > 0)
        averaged[feature_name] = out
    return averaged


def glcm_direction_averaged_local_maps(
    layer_u8: np.ndarray,
    window: int,
    distance: int,
    valid_mask: np.ndarray | None = None,
    requested_features: set[str] | frozenset[str] | None = None,
) -> dict[str, np.ndarray]:
    q = glcm_quantize(layer_u8)
    mask = _texture_valid_mask(valid_mask, q.shape)
    features = tuple(
        GLCM_FEATURES
        if requested_features is None
        else tuple(name for name in GLCM_FEATURES if name in requested_features)
    )
    per_direction = [
        glcm_local_maps_for_offset(
            q, window, distance, dy, dx, mask, requested_features=features
        )
        for dy, dx in GLCM_OFFSETS
    ]
    return _nanmean_maps(per_direction, features)


def glcm_global_features_for_offset(
    q: np.ndarray,
    distance: int,
    dy: int,
    dx: int,
    valid_mask: np.ndarray | None = None,
    requested_features: set[str] | frozenset[str] | None = None,
) -> dict[str, float]:
    a, b, _pad = shifted_pairs(q, dy * distance, dx * distance)
    if a.size == 0 or b.size == 0:
        raise ValueError(
            f"Global distance {distance} is too large for layer shape {q.shape}."
        )

    if valid_mask is not None:
        mask_a, mask_b, _mask_pad = shifted_pairs(
            valid_mask, dy * distance, dx * distance
        )
        pair_valid = mask_a & mask_b
        a = a[pair_valid]
        b = b[pair_valid]

    if a.size == 0 or b.size == 0:
        requested = (
            GLCM_FEATURES
            if requested_features is None
            else tuple(name for name in GLCM_FEATURES if name in requested_features)
        )
        return {name: float("nan") for name in requested}

    requested = (
        set(GLCM_FEATURES) if requested_features is None else set(requested_features)
    )
    i = a.ravel().astype(np.float64)
    j = b.ravel().astype(np.float64)
    diff2 = (i - j) ** 2
    out: dict[str, float] = {}
    if "contrast" in requested:
        out["contrast"] = float(np.mean(diff2))
    if "homogeneity" in requested:
        out["homogeneity"] = float(np.mean(1.0 / (1.0 + diff2)))
    if requested & {"energy", "entropy", "correlation"}:
        codes = (i.astype(np.int64) * GLCM_LEVELS) + j.astype(np.int64)
        counts = np.bincount(codes, minlength=GLCM_LEVELS * GLCM_LEVELS).astype(
            np.float64
        )
        p = counts / counts.sum()
        if "energy" in requested:
            out["energy"] = float(np.sqrt(np.sum(p * p)))
        if "entropy" in requested:
            positive = p > 0
            out["entropy"] = float(-np.sum(p[positive] * np.log2(p[positive])))
        if "correlation" in requested:
            ii = np.repeat(np.arange(GLCM_LEVELS, dtype=np.float64), GLCM_LEVELS)
            jj = np.tile(np.arange(GLCM_LEVELS, dtype=np.float64), GLCM_LEVELS)
            mean_i = np.sum(p * ii)
            mean_j = np.sum(p * jj)
            var_i = np.sum(p * (ii - mean_i) ** 2)
            var_j = np.sum(p * (jj - mean_j) ** 2)
            denom = np.sqrt(var_i * var_j)
            out["correlation"] = (
                float(np.sum(p * (ii - mean_i) * (jj - mean_j)) / denom)
                if denom > 1e-12
                else 0.0
            )
    return out


def glcm_direction_averaged_global_features(
    layer_u8: np.ndarray,
    distance: int,
    valid_mask: np.ndarray | None = None,
    requested_features: set[str] | frozenset[str] | None = None,
) -> dict[str, float]:
    q = glcm_quantize(layer_u8)
    mask = _texture_valid_mask(valid_mask, q.shape)
    features = tuple(
        GLCM_FEATURES
        if requested_features is None
        else tuple(name for name in GLCM_FEATURES if name in requested_features)
    )
    per_direction = [
        glcm_global_features_for_offset(
            q, distance, dy, dx, mask, requested_features=features
        )
        for dy, dx in GLCM_OFFSETS
    ]
    averaged: dict[str, float] = {}
    for feature_name in features:
        values = np.array(
            [direction[feature_name] for direction in per_direction], dtype=np.float64
        )
        finite = values[np.isfinite(values)]
        averaged[feature_name] = float(np.mean(finite)) if finite.size else float("nan")
    return averaged


def glcm_feature_means(maps: dict[str, np.ndarray]) -> dict[str, float]:
    out: dict[str, float] = {}
    for feature_name in maps:
        values = maps[feature_name]
        finite = values[np.isfinite(values)]
        out[feature_name] = float(np.mean(finite)) if finite.size else float("nan")
    return out


def glcm_records(
    layer_u8: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    proof_artifacts: dict[str, np.ndarray] | None = None,
    artifact_prefix: str | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    records: list[FeatureItem] = []
    valid_mask = _texture_valid_mask(valid_mask, layer_u8.shape)
    window_specs: list[tuple[str, int | None, float]] = [
        (
            f"d{px_label(GLCM_DISTANCE_PX)}_w{px_label(GLCM_NATIVE_WINDOW_PX)}",
            GLCM_NATIVE_WINDOW_PX,
            GLCM_NATIVE_WINDOW_PX * pixel_size_cm,
        )
    ]
    for window_cm in GLCM_WINDOW_SCALES_CM:
        window_specs.append(
            (
                f"w{fixed_cm_scale_label(window_cm)}",
                cm_to_px(window_cm, pixel_size_cm, minimum=3, odd=True),
                window_cm,
            )
        )
    for physical_scale, window_px, window_cm in window_specs:
        requested_features = {
            name
            for name in GLCM_FEATURES
            if wants_feature(production_keys, physical_scale, name)
        }
        if "px" not in physical_scale:
            requested_features.discard("contrast")
        if production_keys is not None and not requested_features:
            continue
        if window_px is None or window_px >= min(layer_u8.shape):
            values = {name: float("nan") for name in requested_features}
        else:
            maps = glcm_direction_averaged_local_maps(
                layer_u8,
                window=window_px,
                distance=GLCM_DISTANCE_PX,
                valid_mask=valid_mask,
                requested_features=requested_features,
            )
            values = glcm_feature_means(maps)
            if (
                proof_artifacts is not None
                and artifact_prefix is not None
                and window_px == GLCM_NATIVE_WINDOW_PX
            ):
                proof_artifacts[f"{artifact_prefix}_input"] = layer_u8.copy()
                proof_artifacts[f"{artifact_prefix}_d1px_w3px_contrast"] = maps[
                    "contrast"
                ].copy()
        records.extend(
            (physical_scale, name, value)
            for name, value in production_values_for_scale(
                pixel_scale_values_only(values, physical_scale, {"contrast"}),
                production_keys,
                physical_scale,
            ).items()
        )

    global_scale = "global"
    if production_keys is None or _wants_scale(production_keys, global_scale):
        requested_features = {
            name
            for name in GLCM_FEATURES
            if name != "contrast" and wants_feature(production_keys, "global", name)
        }
        global_status = (
            "supported" if GLCM_DISTANCE_PX < min(layer_u8.shape) else "unsupported"
        )
        global_values = (
            glcm_direction_averaged_global_features(
                layer_u8,
                distance=GLCM_DISTANCE_PX,
                valid_mask=valid_mask,
                requested_features=requested_features,
            )
            if global_status != "unsupported"
            else {name: float("nan") for name in requested_features}
        )
        records.extend(
            (global_scale, name, global_values[name]) for name in requested_features
        )
    return records


def lbp_valid_centers(
    shape: tuple[int, int], valid_mask: np.ndarray | None, radius_px: int
) -> np.ndarray:
    if radius_px < 1:
        raise ValueError("radius_px must be positive")
    if len(shape) != 2:
        raise ValueError(f"LBP requires a 2D layer shape, got {shape}")

    valid = (
        np.ones(shape, dtype=bool)
        if valid_mask is None
        else _texture_valid_mask(valid_mask, shape).copy()
    )
    centers = valid.copy()
    centers[:radius_px, :] = False
    centers[-radius_px:, :] = False
    centers[:, :radius_px] = False
    centers[:, -radius_px:] = False

    offsets: set[tuple[int, int]] = set()
    for point in range(8):
        angle = 2.0 * np.pi * point / 8.0
        y = radius_px * np.sin(angle)
        x = radius_px * np.cos(angle)
        for dy in (int(np.floor(y)), int(np.ceil(y))):
            for dx in (int(np.floor(x)), int(np.ceil(x))):
                if dy != 0 or dx != 0:
                    offsets.add((dy, dx))
    for dy, dx in offsets:
        shifted = np.zeros(shape, dtype=bool)
        src_y0 = max(0, -dy)
        src_y1 = min(shape[0], shape[0] - dy)
        src_x0 = max(0, -dx)
        src_x1 = min(shape[1], shape[1] - dx)
        shifted[src_y0 + dy : src_y1 + dy, src_x0 + dx : src_x1 + dx] = valid[
            src_y0:src_y1, src_x0:src_x1
        ]
        centers &= shifted
    return centers


def lbp_records(
    layer_u8: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    radius_specs: list[tuple[str, int | None]] = [(f"r{px_label(1)}", 1)]
    radius_specs.extend(
        (f"r{fixed_cm_scale_label(radius_cm)}", cm_to_px(radius_cm, pixel_size_cm))
        for radius_cm in LBP_RADIUS_SCALES_CM
    )
    points = 8
    method = "uniform"
    bins = points + 2
    lbp_features = tuple(f"bin_{idx:02d}" for idx in range(bins)) + (
        "entropy",
        "dominant_fraction",
        "uniform_fraction",
        "nonuniform_fraction",
    )
    records: list[FeatureItem] = []
    for scale, radius_px in radius_specs:
        requested = {
            name for name in lbp_features if wants_feature(production_keys, scale, name)
        }
        if production_keys is not None and not requested:
            continue
        if radius_px is None or radius_px >= min(layer_u8.shape) / 2:
            values = {name: float("nan") for name in requested}
        else:
            lbp = feature.local_binary_pattern(
                layer_u8, P=points, R=radius_px, method=method
            )
            valid_centers = lbp_valid_centers(layer_u8.shape, valid_mask, radius_px)
            valid_codes = lbp[valid_centers]
            if valid_codes.size == 0:
                values = {name: float("nan") for name in requested}
            else:
                hist, _ = np.histogram(
                    valid_codes,
                    bins=np.arange(bins + 1),
                    range=(0, bins),
                    density=False,
                )
                probs = (
                    hist.astype(np.float64) / float(hist.sum())
                    if hist.sum() > 0
                    else np.zeros(bins)
                )
                values = {}
                for idx, value in enumerate(probs):
                    name = f"bin_{idx:02d}"
                    if name in requested:
                        values[name] = float(value)
                if "entropy" in requested:
                    values["entropy"] = entropy_from_probs(probs)
                if "dominant_fraction" in requested:
                    values["dominant_fraction"] = (
                        float(np.max(probs)) if probs.size else float("nan")
                    )
                if (
                    "uniform_fraction" in requested
                    or "nonuniform_fraction" in requested
                ):
                    nonuniform_fraction = (
                        float(probs[-1]) if probs.size else float("nan")
                    )
                    if "uniform_fraction" in requested:
                        values["uniform_fraction"] = float(1.0 - nonuniform_fraction)
                    if "nonuniform_fraction" in requested:
                        values["nonuniform_fraction"] = nonuniform_fraction
        values = production_values_for_scale(values, production_keys, scale)
        records.extend((scale, name, value) for name, value in values.items())
    return records


def edge_summary_records(
    layer: np.ndarray,
    *,
    scale: str,
    valid_mask: np.ndarray | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    edge_features = (
        "sobel_mean",
        "sobel_std",
        "sobel_p95",
        "edge_density_fraction",
        "orientation_entropy",
        "orientation_dominant_fraction",
        *(f"orientation_bin_{idx:02d}" for idx in range(EDGE_ORIENTATION_BINS)),
    )
    requested = {
        name for name in edge_features if wants_feature(production_keys, scale, name)
    }
    if production_keys is not None and not requested:
        return []
    gray = layer.astype(np.uint8)
    summary_mask = _texture_valid_mask(valid_mask, gray.shape)
    wants_sobel = bool(requested & {"sobel_mean", "sobel_std", "sobel_p95"})
    wants_orientation = bool(
        requested
        & {
            "orientation_entropy",
            "orientation_dominant_fraction",
            *(f"orientation_bin_{idx:02d}" for idx in range(EDGE_ORIENTATION_BINS)),
        }
    )
    wants_density = "edge_density_fraction" in requested
    magnitude = None
    angles = None
    if wants_sobel or wants_orientation:
        gray_f = gray.astype(np.float32)
        gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        if wants_orientation:
            angles = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
    edges = None
    if wants_density:
        valid_values = gray[summary_mask] if summary_mask is not None else gray.ravel()
        valid_values = valid_values[np.isfinite(valid_values)]
        median = float(np.median(valid_values)) if valid_values.size else float("nan")
        lower = int(max(0, 0.66 * median)) if np.isfinite(median) else 0
        upper = int(min(255, 1.33 * median)) if np.isfinite(median) else 0
        edges = cv2.Canny(gray, lower, upper)

    summary_count = (
        int(np.sum(summary_mask)) if summary_mask is not None else int(gray.size)
    )
    selected_magnitude = (
        selected_finite_values(magnitude, summary_mask)
        if magnitude is not None
        else np.asarray([], dtype=np.float32)
    )
    if summary_count == 0:
        probs = (
            np.full(EDGE_ORIENTATION_BINS, np.nan, dtype=np.float64)
            if wants_orientation
            else np.asarray([], dtype=np.float64)
        )
        values = {}
        for name in (
            "sobel_mean",
            "sobel_std",
            "sobel_p95",
            "orientation_entropy",
            "orientation_dominant_fraction",
        ):
            if name in requested:
                values[name] = float("nan")
        if wants_density:
            values["edge_density_fraction"] = float("nan")
    else:
        values = {}
        if selected_magnitude.size == 0:
            for name in (
                "sobel_mean",
                "sobel_std",
                "sobel_p95",
                "orientation_entropy",
                "orientation_dominant_fraction",
            ):
                if name in requested:
                    values[name] = float("nan")
            probs = (
                np.full(EDGE_ORIENTATION_BINS, np.nan, dtype=np.float64)
                if wants_orientation
                else np.asarray([], dtype=np.float64)
            )
        elif "sobel_mean" in requested:
            values["sobel_mean"] = float(np.mean(selected_magnitude))
            if "sobel_std" in requested:
                values["sobel_std"] = float(np.std(selected_magnitude))
            if "sobel_p95" in requested:
                values["sobel_p95"] = float(np.percentile(selected_magnitude, 95))
        else:
            if "sobel_std" in requested:
                values["sobel_std"] = float(np.std(selected_magnitude))
            if "sobel_p95" in requested:
                values["sobel_p95"] = float(np.percentile(selected_magnitude, 95))
        if wants_density and edges is not None:
            selected_edges = (
                edges[summary_mask] if summary_mask is not None else edges.ravel()
            )
            values["edge_density_fraction"] = float(np.mean(selected_edges > 0))
        if wants_orientation and angles is not None and selected_magnitude.size > 0:
            selected_angles = (
                angles[summary_mask] if summary_mask is not None else angles.ravel()
            )
            hist, _ = np.histogram(
                selected_angles,
                bins=EDGE_ORIENTATION_BINS,
                range=(0.0, 180.0),
                weights=selected_magnitude,
            )
            probs = (
                hist.astype(np.float64) / float(hist.sum())
                if hist.sum() > 0
                else np.zeros(EDGE_ORIENTATION_BINS)
            )
            if "orientation_entropy" in requested:
                values["orientation_entropy"] = entropy_from_probs(probs)
            if "orientation_dominant_fraction" in requested:
                values["orientation_dominant_fraction"] = (
                    float(np.max(probs)) if probs.size else float("nan")
                )
        else:
            probs = np.asarray([], dtype=np.float64)
    for idx, value in enumerate(probs):
        name = f"orientation_bin_{idx:02d}"
        if name in requested:
            values[name] = float(value)
    values = _production_values(values, production_keys, scale)
    return [(scale, name, value) for name, value in values.items()]


def edge_records(
    layer: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    records: list[FeatureItem] = []
    edge_features = (
        "sobel_mean",
        "sobel_std",
        "sobel_p95",
        "edge_density_fraction",
        "orientation_entropy",
        "orientation_dominant_fraction",
        *(f"orientation_bin_{idx:02d}" for idx in range(EDGE_ORIENTATION_BINS)),
    )
    specs: list[tuple[str, int | None]] = [("smooth1px", 1)]
    specs.extend(
        (
            f"smooth{fixed_cm_scale_label(scale_cm)}",
            cm_to_px(scale_cm, pixel_size_cm, minimum=3, odd=True),
        )
        for scale_cm in EDGE_SCALES_CM
    )
    for scale, kernel_px in specs:
        if production_keys is not None and not any(
            wants_feature(production_keys, scale, name) for name in edge_features
        ):
            continue
        if kernel_px is None or kernel_px >= min(layer.shape):
            values = {
                name: float("nan")
                for name in edge_features
                if wants_feature(production_keys, scale, name)
            }
            records.extend(
                (scale, name, value)
                for name, value in production_values_for_scale(
                    pixel_scale_values_only(values, scale, {"edge_density_fraction"}),
                    production_keys,
                    scale,
                ).items()
            )
            continue
        source = layer if kernel_px == 1 else cv2.blur(layer, (kernel_px, kernel_px))
        support_radius_px = 1 if kernel_px == 1 else kernel_px // 2 + 1
        pixel_records = edge_summary_records(
            source,
            scale=scale,
            valid_mask=support_eroded_summary_mask(
                valid_mask, layer.shape, radius_px=support_radius_px
            ),
            production_keys=production_keys,
        )
        for _scale, name, value in pixel_records:
            if scale != "smooth1px" and name == "edge_density_fraction":
                continue
            if wants_feature(production_keys, scale, name):
                records.append((scale, name, value))
    return records
