"""Spatial-lag structural kernels."""

from __future__ import annotations

import numpy as np

from .utils import (
    SPATIAL_LAG_SCALES_CM,
    FeatureItem,
    ProductionKeys,
    _texture_valid_mask,
    cm_to_px,
    fixed_cm_scale_label,
    production_values_for_scale,
    px_label,
    shifted_pairs,
    wants_feature,
)


def lag_autocorr(
    layer: np.ndarray,
    lag_px: int,
    valid_mask: np.ndarray | None = None,
    requested_features: set[str] | frozenset[str] | None = None,
) -> dict[str, float]:
    requested = (
        {"lag_moran_i", "lag_geary_c"}
        if requested_features is None
        else set(requested_features)
    )
    values = layer.astype(np.float64) / 255.0
    mask = _texture_valid_mask(valid_mask, values.shape)
    finite = np.isfinite(values)
    value_mask = finite if mask is None else (mask & finite)
    valid_values = values[value_mask]
    if valid_values.size == 0:
        return {name: float("nan") for name in requested}

    mean = float(np.mean(valid_values))
    var = float(np.mean((valid_values - mean) ** 2))
    if var <= 1e-12:
        return {name: float("nan") for name in requested}

    moran_parts = []
    geary_parts = []
    for dy, dx in ((0, lag_px), (lag_px, 0), (lag_px, lag_px), (lag_px, -lag_px)):
        a, b, _pad = shifted_pairs(values, dy, dx)
        if a.size == 0 or b.size == 0:
            continue
        mask_a, mask_b, _mask_pad = shifted_pairs(value_mask, dy, dx)
        pair_valid = mask_a & mask_b
        if not np.any(pair_valid):
            continue
        a_valid = a[pair_valid]
        b_valid = b[pair_valid]
        if "lag_moran_i" in requested:
            moran_parts.append(
                float(np.mean((a_valid - mean) * (b_valid - mean)) / var)
            )
        if "lag_geary_c" in requested:
            geary_parts.append(float(np.mean((a_valid - b_valid) ** 2) / (2.0 * var)))

    out: dict[str, float] = {}
    if "lag_moran_i" in requested:
        moran_values = np.asarray(moran_parts, dtype=np.float64)
        moran_values = moran_values[np.isfinite(moran_values)]
        out["lag_moran_i"] = (
            float(np.mean(moran_values)) if moran_values.size else float("nan")
        )
    if "lag_geary_c" in requested:
        geary_values = np.asarray(geary_parts, dtype=np.float64)
        geary_values = geary_values[np.isfinite(geary_values)]
        out["lag_geary_c"] = (
            float(np.mean(geary_values)) if geary_values.size else float("nan")
        )
    return out


def spatial_lag_autocorr_records(
    layer: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    valid_mask = _texture_valid_mask(valid_mask, layer.shape)
    records: list[FeatureItem] = []
    lag_specs: list[tuple[str, int | None]] = [(f"lag{px_label(1)}", 1)]
    lag_specs.extend(
        (f"lag{fixed_cm_scale_label(lag_cm)}", cm_to_px(lag_cm, pixel_size_cm))
        for lag_cm in SPATIAL_LAG_SCALES_CM
    )
    for scale, lag_px in lag_specs:
        requested = {
            name
            for name in ("lag_moran_i", "lag_geary_c")
            if wants_feature(production_keys, scale, name)
        }
        if production_keys is not None and not requested:
            continue
        status = (
            "supported"
            if lag_px is not None and lag_px < min(layer.shape)
            else "unsupported"
        )
        values = (
            lag_autocorr(
                layer, lag_px, valid_mask=valid_mask, requested_features=requested
            )
            if status != "unsupported"
            else {name: float("nan") for name in requested}
        )
        if status == "supported" and not any(
            np.isfinite(value) for value in values.values()
        ):
            status = "unsupported_no_valid_pairs"
        values = production_values_for_scale(values, production_keys, scale)
        records.extend((scale, name, value) for name, value in values.items())
    return records
