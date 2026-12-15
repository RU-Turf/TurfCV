"""Organization structural kernels: density, grids, and clusters."""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from skimage import measure
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from . import utils as _shared
from .utils import (
    CLUSTER_UNIFORMITY_K,
    CLUSTER_UNIFORMITY_RANDOM_STATE,
    CLUSTER_UNIFORMITY_STABILITY_RUNS,
    GRID_CELL_SCALES_CM,
    QUANTILE_PATCH_DENSITY_LOW_QUANTILE,
    QUANTILE_PATCH_DENSITY_MIN_COMPONENT_PIXELS,
    QUANTILE_PATCH_DENSITY_SMALL_COMPONENT_MAX_AREA_FRAC,
    FeatureItem,
    ProductionKeys,
    _production_values,
    _texture_valid_mask,
    cm_to_px,
    entropy_from_probs,
    fixed_cm_scale_label,
    production_values_for_scale,
    wants_feature,
)


def _box_count(mask: np.ndarray) -> float:
    sizes = []
    counts = []
    n = min(mask.shape)
    if n < 2:
        return float("nan")
    for k in range(1, int(np.log2(n)) + 1):
        step = 2**k
        if step > n:
            break
        reduced = mask[::step, ::step]
        counts.append(np.count_nonzero(reduced))
        sizes.append(step)
    sizes = np.asarray(sizes, dtype=float)
    counts = np.asarray(counts, dtype=float)
    valid = (counts > 0) & (sizes > 1)
    if valid.sum() < 2:
        return float("nan")
    log_sizes = np.log(1.0 / sizes[valid])
    log_counts = np.log(counts[valid])
    slope, _ = np.polyfit(log_sizes, log_counts, 1)
    return float(slope)


def compute_patch_metrics(mask: np.ndarray, *, prefix: str) -> Dict[str, float]:
    """Compute area/perimeter descriptors for connected patches."""

    features: Dict[str, float] = {
        f"{prefix}_count": 0.0,
        f"{prefix}_area_total_fraction": 0.0,
        f"{prefix}_area_mean": float("nan"),
        f"{prefix}_area_std": float("nan"),
        f"{prefix}_perimeter_mean": float("nan"),
        f"{prefix}_perimeter_std": float("nan"),
        f"{prefix}_compactness_mean": float("nan"),
        f"{prefix}_fractal_dimension": float("nan"),
    }

    if mask.size == 0:
        return features

    mask = mask.astype(bool)
    total_pixels = mask.size
    features[f"{prefix}_area_total_fraction"] = float(np.sum(mask) / total_pixels)

    labeled = measure.label(mask, connectivity=2)
    regions = measure.regionprops(labeled)
    if not regions:
        return features

    areas = np.array([region.area for region in regions], dtype=float)
    perimeters = np.array([region.perimeter for region in regions], dtype=float)
    compactness = np.where(areas > 0, (perimeters**2) / (4 * np.pi * areas), np.nan)

    features[f"{prefix}_count"] = float(len(regions))
    features[f"{prefix}_area_mean"] = float(np.mean(areas))
    features[f"{prefix}_area_std"] = float(np.std(areas))
    features[f"{prefix}_perimeter_mean"] = float(np.mean(perimeters))
    features[f"{prefix}_perimeter_std"] = float(np.std(perimeters))
    features[f"{prefix}_compactness_mean"] = float(np.nanmean(compactness))
    features[f"{prefix}_fractal_dimension"] = _box_count(mask)
    return features


def compute_component_area_stats(mask: np.ndarray, *, prefix: str) -> Dict[str, float]:
    """Summarize connected-component areas for a binary mask."""

    labels_count, _, stats_array, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if labels_count <= 1:
        return {
            f"{prefix}_count": 0.0,
            f"{prefix}_area_mean": 0.0,
            f"{prefix}_area_std": 0.0,
            f"{prefix}_area_max": 0.0,
        }

    areas = stats_array[1:, cv2.CC_STAT_AREA].astype(np.float32)
    return {
        f"{prefix}_count": float(len(areas)),
        f"{prefix}_area_mean": float(np.mean(areas)),
        f"{prefix}_area_std": float(np.std(areas)),
        f"{prefix}_area_max": float(np.max(areas)),
    }


def compute_cluster_uniformity_features(
    vectors: np.ndarray, *, n_clusters: int
) -> Dict[str, float]:
    """Cluster per-pixel vectors and return generic uniformity descriptors."""

    empty = {
        "uniformity_num_clusters": float(n_clusters),
        "uniformity_largest_fraction": float("nan"),
        "uniformity_smallest_fraction": float("nan"),
        "uniformity_cluster_std": float("nan"),
        "uniformity_cluster_entropy": float("nan"),
        "uniformity_mean_intra_variance": float("nan"),
        "uniformity_center_distance_max": float("nan"),
        "uniformity_center_distance_mean": float("nan"),
        "uniformity_silhouette": float("nan"),
    }

    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        return empty

    finite_mask = np.all(np.isfinite(vectors), axis=1)
    vectors = vectors[finite_mask]
    if vectors.shape[0] == 0:
        return empty

    distinct_vectors = int(np.unique(vectors, axis=0).shape[0])
    n_clusters = min(int(n_clusters), vectors.shape[0], distinct_vectors)
    if n_clusters < 1:
        return empty

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = kmeans.fit_predict(vectors)
    centers = kmeans.cluster_centers_

    counts = np.bincount(labels, minlength=n_clusters).astype(np.float32)
    fractions = counts / counts.sum()

    features: Dict[str, float] = {
        "uniformity_num_clusters": float(n_clusters),
        "uniformity_largest_fraction": float(np.max(fractions)),
        "uniformity_smallest_fraction": float(np.min(fractions)),
        "uniformity_cluster_std": float(np.std(fractions)),
        "uniformity_cluster_entropy": float(
            -np.sum(fractions * np.log2(fractions + 1e-12))
        ),
    }

    intra_variances = []
    for idx in range(n_clusters):
        mask = labels == idx
        if np.any(mask):
            intra_variances.append(np.mean(np.var(vectors[mask], axis=0)))
    features["uniformity_mean_intra_variance"] = (
        float(np.mean(intra_variances)) if intra_variances else float("nan")
    )

    center_distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    features["uniformity_center_distance_max"] = float(np.max(center_distances))
    features["uniformity_center_distance_mean"] = float(np.mean(center_distances))

    if n_clusters > 1 and len(np.unique(labels)) > 1:
        try:
            features["uniformity_silhouette"] = float(
                silhouette_score(vectors, labels, metric="euclidean")
            )
        except ValueError:
            features["uniformity_silhouette"] = float("nan")
    else:
        features["uniformity_silhouette"] = float("nan")
    return features


def otsu_mask_u8(
    layer: np.ndarray, valid_mask: np.ndarray | None = None
) -> tuple[float, np.ndarray, str]:
    values = np.asarray(layer, dtype=np.uint8)
    valid = _texture_valid_mask(valid_mask, values.shape)
    if valid is None:
        valid = np.ones(values.shape, dtype=bool)
    selected = values[valid]
    if selected.size == 0 or int(np.min(selected)) == int(np.max(selected)):
        return float("nan"), np.zeros(values.shape, dtype=bool), "unsupported_constant"
    threshold, _mask = cv2.threshold(
        selected.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    mask = (values > float(threshold)) & valid
    return float(threshold), mask, "supported"


def density_records(
    layer: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    proof_artifacts: dict[str, np.ndarray] | None = None,
    artifact_prefix: str | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    scale = "global"
    density_features = (
        "otsu_threshold_u8",
        "high_fraction",
        "low_fraction",
        "blob_count",
        "blob_area_mean_cm2",
        "blob_area_std_cm2",
        "blob_area_max_cm2",
        "largest_blob_fraction",
        "blob_density_per_m2",
        "effective_blob_density_per_m2",
    )
    requested = {
        name for name in density_features if wants_feature(production_keys, scale, name)
    }
    if production_keys is not None and not requested:
        return []
    valid_mask = _texture_valid_mask(valid_mask, layer.shape)
    valid_area_px = (
        int(np.sum(valid_mask)) if valid_mask is not None else int(layer.size)
    )
    threshold, mask, status = otsu_mask_u8(layer, valid_mask=valid_mask)
    if proof_artifacts is not None and artifact_prefix is not None:
        proof_artifacts[f"{artifact_prefix}_input"] = np.asarray(layer).copy()
        proof_artifacts[f"{artifact_prefix}_mask"] = mask.copy()
    pixel_area_cm2 = pixel_size_cm**2
    plot_area_cm2 = float(valid_area_px) * pixel_area_cm2

    if status != "supported" or valid_area_px == 0:
        values = {
            "otsu_threshold_u8": threshold,
            "high_fraction": float("nan"),
            "low_fraction": float("nan"),
            "blob_count": 0.0,
            "blob_area_mean_cm2": float("nan"),
            "blob_area_std_cm2": float("nan"),
            "blob_area_max_cm2": float("nan"),
            "largest_blob_fraction": float("nan"),
            "blob_density_per_m2": float("nan"),
            "effective_blob_density_per_m2": float("nan"),
        }
        status = "unsupported_no_valid_pixels" if valid_area_px == 0 else status
        values = _production_values(values, production_keys, "global")
        return [(scale, name, value) for name, value in values.items()]

    values: dict[str, float] = {}
    high_fraction = None
    if "otsu_threshold_u8" in requested:
        values["otsu_threshold_u8"] = threshold
    if "high_fraction" in requested or "low_fraction" in requested:
        high_fraction = (
            float(np.sum(mask) / valid_area_px) if valid_area_px > 0 else float("nan")
        )
        if "high_fraction" in requested:
            values["high_fraction"] = high_fraction
        if "low_fraction" in requested:
            values["low_fraction"] = float(1.0 - high_fraction)
    blob_requested = requested & {
        "blob_count",
        "blob_area_mean_cm2",
        "blob_area_std_cm2",
        "blob_area_max_cm2",
        "largest_blob_fraction",
        "blob_density_per_m2",
        "effective_blob_density_per_m2",
    }
    if blob_requested:
        labels_count, _labels, stats_array, _centroids = (
            cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        )
        areas_px = (
            np.asarray([], dtype=np.float64)
            if labels_count <= 1
            else stats_array[1:, cv2.CC_STAT_AREA].astype(np.float64)
        )
        areas_cm2 = areas_px * pixel_area_cm2
        if "blob_count" in requested:
            values["blob_count"] = float(areas_px.size)
        if "blob_area_mean_cm2" in requested:
            values["blob_area_mean_cm2"] = (
                float(np.mean(areas_cm2)) if areas_cm2.size else 0.0
            )
        if "blob_area_std_cm2" in requested:
            values["blob_area_std_cm2"] = (
                float(np.std(areas_cm2)) if areas_cm2.size else 0.0
            )
        if "blob_area_max_cm2" in requested:
            values["blob_area_max_cm2"] = (
                float(np.max(areas_cm2)) if areas_cm2.size else 0.0
            )
        if "largest_blob_fraction" in requested:
            values["largest_blob_fraction"] = (
                float(np.max(areas_cm2) / plot_area_cm2)
                if areas_cm2.size and plot_area_cm2 > 0
                else 0.0
            )
        if "blob_density_per_m2" in requested:
            values["blob_density_per_m2"] = (
                float(areas_px.size / (plot_area_cm2 / 10000.0))
                if plot_area_cm2 > 0
                else float("nan")
            )
        if "effective_blob_density_per_m2" in requested:
            total_high_area_cm2 = float(np.sum(areas_cm2)) if areas_cm2.size else 0.0
            median_blob_area_cm2 = (
                float(np.median(areas_cm2)) if areas_cm2.size else 0.0
            )
            plot_area_m2 = plot_area_cm2 / 10000.0
            values["effective_blob_density_per_m2"] = (
                float((total_high_area_cm2 / median_blob_area_cm2) / plot_area_m2)
                if median_blob_area_cm2 > 0 and plot_area_m2 > 0
                else 0.0
            )
    values = _production_values(values, production_keys, "global")
    return [(scale, name, value) for name, value in values.items()]


def quantile_patch_density_records(
    layer: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    scale = "global"
    patch_features = (
        "low_quantile_threshold_u8",
        "low_fraction",
        "component_count",
        "small_component_count",
        "small_component_fraction",
        "small_component_area_sum_cm2",
        "component_area_mean_cm2",
        "component_area_std_cm2",
        "component_area_max_cm2",
        "patch_density_index",
        "effective_component_density_per_m2",
    )
    requested = {
        name for name in patch_features if wants_feature(production_keys, scale, name)
    }
    if production_keys is not None and not requested:
        return []
    values_u8 = np.asarray(layer, dtype=np.uint8)
    pixel_area_cm2 = pixel_size_cm**2
    valid_mask = _texture_valid_mask(valid_mask, values_u8.shape)
    if valid_mask is None:
        valid_mask = np.ones(values_u8.shape, dtype=bool)
    finite = values_u8[valid_mask]
    valid_area_px = int(np.sum(valid_mask))
    empty = {
        "low_quantile_threshold_u8": float("nan"),
        "low_fraction": float("nan"),
        "component_count": 0.0,
        "small_component_count": 0.0,
        "small_component_fraction": float("nan"),
        "small_component_area_sum_cm2": float("nan"),
        "component_area_mean_cm2": float("nan"),
        "component_area_std_cm2": float("nan"),
        "component_area_max_cm2": float("nan"),
        "patch_density_index": float("nan"),
        "effective_component_density_per_m2": float("nan"),
    }
    if finite.size == 0 or int(np.min(finite)) == int(np.max(finite)):
        empty = _production_values(empty, production_keys, "global")
        return [(scale, name, value) for name, value in empty.items()]

    threshold = float(np.quantile(finite, QUANTILE_PATCH_DENSITY_LOW_QUANTILE))
    image_area_px = float(valid_area_px)
    values: dict[str, float] = {}
    if "low_quantile_threshold_u8" in requested:
        values["low_quantile_threshold_u8"] = threshold
    needs_mask = requested & {
        "low_fraction",
        "component_count",
        "small_component_count",
        "small_component_fraction",
        "small_component_area_sum_cm2",
        "component_area_mean_cm2",
        "component_area_std_cm2",
        "component_area_max_cm2",
        "patch_density_index",
        "effective_component_density_per_m2",
    }
    if needs_mask:
        low_mask = ((values_u8 <= threshold) & valid_mask).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        low_mask = cv2.morphologyEx(low_mask, cv2.MORPH_OPEN, kernel)
        low_mask = (low_mask.astype(bool) & valid_mask).astype(np.uint8)
        low_mask = cv2.morphologyEx(low_mask, cv2.MORPH_CLOSE, kernel)
        low_mask = (low_mask.astype(bool) & valid_mask).astype(np.uint8)
        mask_area_px = int(np.sum(low_mask))
        if "low_fraction" in requested:
            values["low_fraction"] = (
                float(mask_area_px / image_area_px) if image_area_px else float("nan")
            )
        component_requested = needs_mask - {"low_fraction"}
        if component_requested:
            labels_count, _labels, stats_array, _centroids = (
                cv2.connectedComponentsWithStats(low_mask, connectivity=8)
            )
            cutoff_px = max(
                1,
                int(
                    round(
                        valid_area_px
                        * QUANTILE_PATCH_DENSITY_SMALL_COMPONENT_MAX_AREA_FRAC
                    )
                ),
            )
            component_areas_px = []
            small_areas_px = []
            for label_id in range(1, labels_count):
                area = int(stats_array[label_id, cv2.CC_STAT_AREA])
                if area < QUANTILE_PATCH_DENSITY_MIN_COMPONENT_PIXELS:
                    continue
                component_areas_px.append(area)
                if area <= cutoff_px:
                    small_areas_px.append(area)
            component_areas_cm2 = (
                np.asarray(component_areas_px, dtype=np.float64) * pixel_area_cm2
            )
            small_area_sum_px = float(np.sum(small_areas_px)) if small_areas_px else 0.0
            if "component_count" in requested:
                values["component_count"] = float(len(component_areas_px))
            if "small_component_count" in requested:
                values["small_component_count"] = float(len(small_areas_px))
            if "small_component_fraction" in requested:
                values["small_component_fraction"] = (
                    float(small_area_sum_px / image_area_px)
                    if image_area_px
                    else float("nan")
                )
            if "small_component_area_sum_cm2" in requested:
                values["small_component_area_sum_cm2"] = (
                    small_area_sum_px * pixel_area_cm2
                )
            if "component_area_mean_cm2" in requested:
                values["component_area_mean_cm2"] = (
                    float(np.mean(component_areas_cm2))
                    if component_areas_cm2.size
                    else 0.0
                )
            if "component_area_std_cm2" in requested:
                values["component_area_std_cm2"] = (
                    float(np.std(component_areas_cm2))
                    if component_areas_cm2.size
                    else 0.0
                )
            if "component_area_max_cm2" in requested:
                values["component_area_max_cm2"] = (
                    float(np.max(component_areas_cm2))
                    if component_areas_cm2.size
                    else 0.0
                )
            if "patch_density_index" in requested:
                values["patch_density_index"] = float(
                    (len(small_areas_px) / (image_area_px + 1e-6)) * 1e5
                    + (small_area_sum_px / (image_area_px + 1e-6))
                )
            if "effective_component_density_per_m2" in requested:
                total_component_area_cm2 = (
                    float(np.sum(component_areas_cm2))
                    if component_areas_cm2.size
                    else 0.0
                )
                median_component_area_cm2 = (
                    float(np.median(component_areas_cm2))
                    if component_areas_cm2.size
                    else 0.0
                )
                valid_area_m2 = (image_area_px * pixel_area_cm2) / 10000.0
                values["effective_component_density_per_m2"] = (
                    float(
                        (total_component_area_cm2 / median_component_area_cm2)
                        / valid_area_m2
                    )
                    if median_component_area_cm2 > 0 and valid_area_m2 > 0
                    else 0.0
                )
    values = _production_values(values, production_keys, "global")
    return [(scale, name, value) for name, value in values.items()]


def grid_uniformity_records(
    layer: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    grid_features = (
        "cell_mean_variance",
        "cell_mean_std",
        "cell_mean_range",
        "cell_mean_interdecile_range",
        "cell_coverage_variance",
        "cell_coverage_std",
        "cell_coverage_range",
        "grid_heterogeneity_raw",
        "grid_uniformity_raw",
        "n_cells_used",
    )
    values_u8 = np.asarray(layer, dtype=np.float32) / 255.0
    valid_mask = _texture_valid_mask(valid_mask, values_u8.shape)
    if valid_mask is None:
        valid_mask = np.ones(values_u8.shape, dtype=bool)
    empty = {
        "cell_mean_variance": float("nan"),
        "cell_mean_std": float("nan"),
        "cell_mean_range": float("nan"),
        "cell_mean_interdecile_range": float("nan"),
        "cell_coverage_variance": float("nan"),
        "cell_coverage_std": float("nan"),
        "cell_coverage_range": float("nan"),
        "grid_heterogeneity_raw": float("nan"),
        "grid_uniformity_raw": float("nan"),
        "n_cells_used": 0.0,
    }
    h, w = values_u8.shape
    grid_specs: list[tuple[str, int | None, int | None]] = []
    for cell_cm in GRID_CELL_SCALES_CM:
        cell_px = cm_to_px(cell_cm, pixel_size_cm)
        if cell_px is None:
            rows = cols = None
        else:
            rows = int(round((h * pixel_size_cm) / cell_cm))
            cols = int(round((w * pixel_size_cm) / cell_cm))
            if rows < 2 or cols < 2:
                rows = cols = None
        grid_specs.append((f"cell{fixed_cm_scale_label(cell_cm)}", rows, cols))
    valid_values = values_u8[valid_mask]
    if valid_values.size == 0:
        return [
            (
                scale,
                name,
                value,
            )
            for scale, _rows, _cols in grid_specs
            for name, value in production_values_for_scale(
                empty, production_keys, scale
            ).items()
        ]
    if float(np.nanmin(valid_values)) == float(np.nanmax(valid_values)):
        return [
            (
                scale,
                name,
                value,
            )
            for scale, _rows, _cols in grid_specs
            for name, value in production_values_for_scale(
                empty, production_keys, scale
            ).items()
        ]

    needs_coverage_any = any(
        wants_feature(production_keys, scale, name)
        for scale, _rows, _cols in grid_specs
        for name in (
            "cell_coverage_variance",
            "cell_coverage_std",
            "cell_coverage_range",
            "grid_heterogeneity_raw",
            "grid_uniformity_raw",
        )
    )
    high_mask = None
    threshold = float("nan")
    if needs_coverage_any:
        threshold, high_mask, status = otsu_mask_u8(layer, valid_mask=valid_mask)
    else:
        status = "supported"
    if needs_coverage_any and status != "supported":
        return [
            (
                scale,
                name,
                value,
            )
            for scale, _rows, _cols in grid_specs
            for name, value in production_values_for_scale(
                empty, production_keys, scale
            ).items()
        ]

    records: list[FeatureItem] = []
    for scale, rows, cols in grid_specs:
        requested = {
            name
            for name in grid_features
            if wants_feature(production_keys, scale, name)
        }
        if production_keys is not None and not requested:
            continue
        if rows is None or cols is None:
            records.extend(
                (scale, name, value)
                for name, value in production_values_for_scale(
                    empty, production_keys, scale
                ).items()
            )
            continue
        row_edges = np.linspace(0, h, rows + 1).astype(int)
        col_edges = np.linspace(0, w, cols + 1).astype(int)
        cell_means = []
        cell_coverages = []
        needs_coverage = bool(
            requested
            & {
                "cell_coverage_variance",
                "cell_coverage_std",
                "cell_coverage_range",
                "grid_heterogeneity_raw",
                "grid_uniformity_raw",
            }
        )
        for i in range(rows):
            for j in range(cols):
                rs = slice(row_edges[i], row_edges[i + 1])
                cs = slice(col_edges[j], col_edges[j + 1])
                cell = values_u8[rs, cs]
                cell_valid = valid_mask[rs, cs]
                if cell.size == 0 or not np.any(cell_valid):
                    continue
                cell_means.append(float(np.mean(cell[cell_valid])))
                if needs_coverage and high_mask is not None:
                    cell_coverages.append(
                        float(
                            np.sum(high_mask[rs, cs] & cell_valid) / np.sum(cell_valid)
                        )
                    )
        if len(cell_means) < 2:
            values = dict(empty)
        else:
            means = np.asarray(cell_means, dtype=np.float64)
            values = {}
            mean_var = None
            if (
                "cell_mean_variance" in requested
                or "grid_heterogeneity_raw" in requested
                or "grid_uniformity_raw" in requested
            ):
                mean_var = float(np.var(means, ddof=1))
                if "cell_mean_variance" in requested:
                    values["cell_mean_variance"] = mean_var
            if "cell_mean_std" in requested:
                values["cell_mean_std"] = float(np.std(means, ddof=1))
            if "cell_mean_range" in requested:
                values["cell_mean_range"] = float(np.max(means) - np.min(means))
            if "cell_mean_interdecile_range" in requested:
                values["cell_mean_interdecile_range"] = float(
                    np.percentile(means, 90) - np.percentile(means, 10)
                )
            if needs_coverage:
                coverages = np.asarray(cell_coverages, dtype=np.float64)
                coverage_var = None
                if (
                    "cell_coverage_variance" in requested
                    or "grid_heterogeneity_raw" in requested
                    or "grid_uniformity_raw" in requested
                ):
                    coverage_var = float(np.var(coverages, ddof=1))
                    if "cell_coverage_variance" in requested:
                        values["cell_coverage_variance"] = coverage_var
                if "cell_coverage_std" in requested:
                    values["cell_coverage_std"] = float(np.std(coverages, ddof=1))
                if "cell_coverage_range" in requested:
                    values["cell_coverage_range"] = float(
                        np.max(coverages) - np.min(coverages)
                    )
                if (
                    "grid_heterogeneity_raw" in requested
                    or "grid_uniformity_raw" in requested
                ):
                    if mean_var is None:
                        mean_var = float(np.var(means, ddof=1))
                    if coverage_var is None:
                        coverage_var = float(np.var(coverages, ddof=1))
                    heterogeneity = mean_var + coverage_var
                    if "grid_heterogeneity_raw" in requested:
                        values["grid_heterogeneity_raw"] = heterogeneity
                    if "grid_uniformity_raw" in requested:
                        values["grid_uniformity_raw"] = float(-heterogeneity)
            if "n_cells_used" in requested:
                values["n_cells_used"] = float(len(means))
        values = production_values_for_scale(values, production_keys, scale)
        records.extend((scale, name, value) for name, value in values.items())
    return records


def standardized_pixel_sample(
    layer: np.ndarray,
    max_pixels: int | None,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    vectors = np.asarray(layer, dtype=np.float32).reshape(-1, layer.shape[-1])
    if valid_mask is not None:
        mask = _texture_valid_mask(valid_mask, layer.shape[:2]).reshape(-1)
        vectors = vectors[mask]
    finite = np.all(np.isfinite(vectors), axis=1)
    vectors = vectors[finite]
    total_finite = int(vectors.shape[0])
    if max_pixels is not None and vectors.shape[0] > max_pixels:
        rng = np.random.default_rng(CLUSTER_UNIFORMITY_RANDOM_STATE)
        idx = rng.choice(vectors.shape[0], size=max_pixels, replace=False)
        vectors = vectors[idx]
    sampled = int(vectors.shape[0])
    means = np.mean(vectors, axis=0)
    stds = np.std(vectors, axis=0)
    valid_dims = stds > 1e-12
    if not np.any(valid_dims):
        return np.empty((vectors.shape[0], 0), dtype=np.float32), total_finite, sampled
    standardized = (vectors[:, valid_dims] - means[valid_dims]) / stds[valid_dims]
    return standardized.astype(np.float32), total_finite, sampled


def gini_coefficient(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or np.sum(arr) <= 0:
        return float("nan")
    arr = np.sort(np.maximum(arr, 0.0))
    n = arr.size
    weights = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * weights - n - 1.0) * arr) / (n * np.sum(arr)))


def minimum_spanning_tree_length(points: np.ndarray) -> float:
    coords = np.asarray(points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] < 2:
        return float("nan")
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    n = coords.shape[0]
    selected = np.zeros(n, dtype=bool)
    selected[0] = True
    total = 0.0
    for _ in range(n - 1):
        remaining = np.flatnonzero(~selected)
        edges = distances[selected][:, remaining]
        if edges.size == 0:
            return float("nan")
        _row, col = np.unravel_index(int(np.argmin(edges)), edges.shape)
        edge = float(edges[_row, col])
        total += edge
        selected[remaining[col]] = True
    return total


def convex_hull_volume(points: np.ndarray) -> float:
    coords = np.asarray(points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] <= coords.shape[1] or coords.shape[1] < 2:
        return float("nan")
    try:
        return float(ConvexHull(coords, qhull_options="QJ").volume)
    except (QhullError, ValueError):
        return float("nan")


def effective_spectral_rank(centers: np.ndarray, fractions: np.ndarray) -> float:
    coords = np.asarray(centers, dtype=np.float64)
    weights = np.asarray(fractions, dtype=np.float64).reshape(-1)
    if (
        coords.ndim != 2
        or coords.shape[0] < 2
        or coords.shape[1] < 1
        or np.sum(weights) <= 0
    ):
        return float("nan")
    weights = weights / np.sum(weights)
    mean = np.sum(coords * weights[:, None], axis=0)
    centered = coords - mean
    covariance = (centered * weights[:, None]).T @ centered
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    if eigenvalues.size == 0:
        return float("nan")
    return float((np.sum(eigenvalues) ** 2) / np.sum(eigenvalues**2))


def cluster_stability_ari(
    vectors: np.ndarray, labels: np.ndarray, n_clusters: int
) -> float:
    if n_clusters < 2:
        return float("nan")
    scores = []
    for offset in range(1, CLUSTER_UNIFORMITY_STABILITY_RUNS + 1):
        model = KMeans(
            n_clusters=n_clusters,
            n_init=1,
            random_state=CLUSTER_UNIFORMITY_RANDOM_STATE + offset,
        )
        other_labels = model.fit_predict(vectors)
        scores.append(float(adjusted_rand_score(labels, other_labels)))
    return float(np.mean(scores)) if scores else float("nan")


def cluster_uniformity_records(
    layer: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    proof_artifacts: dict[str, np.ndarray] | None = None,
    artifact_prefix: str | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    scale = "global"
    if layer.ndim != 3 or layer.shape[2] not in (3, 4):
        n_clusters = 0
    else:
        n_clusters = CLUSTER_UNIFORMITY_K
    if valid_mask is not None and layer.ndim == 3:
        valid_mask = _texture_valid_mask(valid_mask, layer.shape[:2])
    max_pixels = _shared.CLUSTER_UNIFORMITY_MAX_PIXELS
    empty = {
        "largest_fraction": float("nan"),
        "smallest_fraction": float("nan"),
        "cluster_entropy": float("nan"),
        "mean_intra_variance": float("nan"),
        "center_distance_mean": float("nan"),
        "center_distance_max": float("nan"),
        "cluster_separation_silhouette": float("nan"),
        "effective_num_clusters": float("nan"),
        "gini_cluster_size": float("nan"),
        "centroid_convex_hull_volume": float("nan"),
        "centroid_mst_length": float("nan"),
        "centroid_effective_rank": float("nan"),
        "cluster_stability_ari_mean": float("nan"),
    }
    empty = {
        name: value
        for name, value in empty.items()
        if wants_feature(production_keys, "global", name)
    }
    if production_keys is not None and not empty:
        return []
    if n_clusters == 0:
        return [(scale, name, value) for name, value in empty.items()]
    flat_vectors = np.asarray(layer, dtype=np.float32).reshape(-1, layer.shape[-1])
    valid_flat = np.ones(flat_vectors.shape[0], dtype=bool)
    if valid_mask is not None:
        valid_flat &= valid_mask.reshape(-1)
    finite_flat = np.all(np.isfinite(flat_vectors), axis=1)
    usable_flat = valid_flat & finite_flat
    usable_vectors = flat_vectors[usable_flat]
    total_finite = int(usable_vectors.shape[0])
    if max_pixels is not None and usable_vectors.shape[0] > max_pixels:
        rng = np.random.default_rng(CLUSTER_UNIFORMITY_RANDOM_STATE)
        sample_idx = rng.choice(usable_vectors.shape[0], size=max_pixels, replace=False)
        sample_vectors = usable_vectors[sample_idx]
    else:
        sample_vectors = usable_vectors
    if sample_vectors.size:
        means = np.mean(sample_vectors, axis=0)
        stds = np.std(sample_vectors, axis=0)
        valid_dims = stds > 1e-12
        vectors = (
            (
                (sample_vectors[:, valid_dims] - means[valid_dims]) / stds[valid_dims]
            ).astype(np.float32)
            if np.any(valid_dims)
            else np.empty((sample_vectors.shape[0], 0), dtype=np.float32)
        )
    else:
        means = np.zeros(layer.shape[-1], dtype=np.float32)
        stds = np.ones(layer.shape[-1], dtype=np.float32)
        valid_dims = np.zeros(layer.shape[-1], dtype=bool)
        vectors = np.empty((0, 0), dtype=np.float32)
    if total_finite == 0:
        return [(scale, name, value) for name, value in empty.items()]
    distinct_vectors = (
        1
        if sample_vectors.size and vectors.shape[1] == 0
        else int(np.unique(vectors, axis=0).shape[0])
    )
    n_clusters = min(n_clusters, total_finite, distinct_vectors)
    if n_clusters < 1:
        return [(scale, name, value) for name, value in empty.items()]
    if n_clusters == 1:
        if proof_artifacts is not None and artifact_prefix is not None:
            label_image = np.full(flat_vectors.shape[0], -1, dtype=np.int32)
            label_image[np.flatnonzero(usable_flat)] = 0
            label_image = label_image.reshape(layer.shape[:2])
            proof_artifacts[f"{artifact_prefix}_labels"] = label_image.copy()
            proof_artifacts[f"{artifact_prefix}_source"] = np.asarray(layer).copy()
        values = {
            "largest_fraction": 1.0,
            "smallest_fraction": 1.0,
            "cluster_entropy": 0.0,
            "mean_intra_variance": 0.0,
            "center_distance_mean": 0.0,
            "center_distance_max": 0.0,
            "cluster_separation_silhouette": float("nan"),
            "effective_num_clusters": 1.0,
            "gini_cluster_size": 0.0,
            "centroid_convex_hull_volume": float("nan"),
            "centroid_mst_length": float("nan"),
            "centroid_effective_rank": float("nan"),
            "cluster_stability_ari_mean": float("nan"),
        }
        values = {
            name: value
            for name, value in values.items()
            if wants_feature(production_keys, "global", name)
        }
        return [(scale, name, value) for name, value in values.items()]

    kmeans = KMeans(
        n_clusters=n_clusters, n_init=10, random_state=CLUSTER_UNIFORMITY_RANDOM_STATE
    )
    labels = kmeans.fit_predict(vectors)
    if (
        proof_artifacts is not None
        and artifact_prefix is not None
        and np.any(valid_dims)
    ):
        all_standardized = (
            (usable_vectors[:, valid_dims] - means[valid_dims]) / stds[valid_dims]
        ).astype(np.float32)
        all_labels = kmeans.predict(all_standardized)
        label_image = np.full(flat_vectors.shape[0], -1, dtype=np.int32)
        label_image[np.flatnonzero(usable_flat)] = all_labels
        label_image = label_image.reshape(layer.shape[:2])
        proof_artifacts[f"{artifact_prefix}_labels"] = label_image.copy()
        proof_artifacts[f"{artifact_prefix}_source"] = np.asarray(layer).copy()
    counts = np.bincount(labels, minlength=n_clusters).astype(np.float64)
    fractions = counts / counts.sum()
    centers = kmeans.cluster_centers_
    values: dict[str, float] = {}
    if wants_feature(production_keys, "global", "largest_fraction"):
        values["largest_fraction"] = float(np.max(fractions))
    if wants_feature(production_keys, "global", "smallest_fraction"):
        values["smallest_fraction"] = float(np.min(fractions))
    if wants_feature(production_keys, "global", "cluster_entropy"):
        values["cluster_entropy"] = entropy_from_probs(fractions)
    if wants_feature(production_keys, "global", "mean_intra_variance"):
        intra_variances = []
        for idx in range(n_clusters):
            cluster_vectors = vectors[labels == idx]
            if cluster_vectors.size:
                intra_variances.append(float(np.mean(np.var(cluster_vectors, axis=0))))
        values["mean_intra_variance"] = (
            float(np.mean(intra_variances)) if intra_variances else float("nan")
        )
    if wants_feature(
        production_keys, "global", "center_distance_mean"
    ) or wants_feature(production_keys, "global", "center_distance_max"):
        center_distances = np.linalg.norm(
            centers[:, None, :] - centers[None, :, :], axis=2
        )
        if wants_feature(production_keys, "global", "center_distance_mean"):
            values["center_distance_mean"] = float(np.mean(center_distances))
        if wants_feature(production_keys, "global", "center_distance_max"):
            values["center_distance_max"] = float(np.max(center_distances))
    if wants_feature(production_keys, "global", "cluster_separation_silhouette"):
        if n_clusters > 1 and len(np.unique(labels)) > 1:
            values["cluster_separation_silhouette"] = float(
                silhouette_score(vectors, labels, metric="euclidean")
            )
        else:
            values["cluster_separation_silhouette"] = float("nan")
    if wants_feature(production_keys, "global", "effective_num_clusters"):
        values["effective_num_clusters"] = (
            float(1.0 / np.sum(fractions**2))
            if np.sum(fractions**2) > 0
            else float("nan")
        )
    if wants_feature(production_keys, "global", "gini_cluster_size"):
        values["gini_cluster_size"] = gini_coefficient(fractions)
    if wants_feature(production_keys, "global", "centroid_convex_hull_volume"):
        values["centroid_convex_hull_volume"] = convex_hull_volume(centers)
    if wants_feature(production_keys, "global", "centroid_mst_length"):
        values["centroid_mst_length"] = minimum_spanning_tree_length(centers)
    if wants_feature(production_keys, "global", "centroid_effective_rank"):
        values["centroid_effective_rank"] = effective_spectral_rank(centers, fractions)
    if wants_feature(production_keys, "global", "cluster_stability_ari_mean"):
        values["cluster_stability_ari_mean"] = cluster_stability_ari(
            vectors, labels, n_clusters
        )
    values = _production_values(values, production_keys, "global")
    return [(scale, name, value) for name, value in values.items()]
