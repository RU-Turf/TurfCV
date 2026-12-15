"""One-image feature row extraction."""

from __future__ import annotations

import logging
from typing import Callable, Dict, Iterable, Literal, Mapping, Optional

import numpy as np

from .config import validate_sensor_config
from .features import (
    compute_ms_first_order_features,
    compute_ms_index_features,
    compute_ms_structural_features,
    compute_rgb_first_order_features,
    compute_rgb_index_features,
    compute_rgb_structural_features,
)
from .inputs import resolve_gsd
from .preprocessing import preprocess_image
from .schema import (
    HandcraftedFeaturePlan,
    build_feature_plan,
    canonical_feature_row,
    normalize_profile,
)
from .segmentation_gate import (
    compute_ms_segmentation_gate,
    compute_rgb_segmentation_gate,
)

Sensor = Literal["rgb", "ms"]

logger = logging.getLogger(__name__)


def _category_nan_features(names: Iterable[str]) -> Dict[str, float]:
    return {name: float("nan") for name in names}


def _safe_feature_category(
    *,
    sensor: Sensor,
    category: str,
    compute: Callable[[], Mapping[str, float]],
    expected_features: Iterable[str] = (),
    strict: bool = False,
) -> tuple[Dict[str, float], Dict[str, str]]:
    try:
        return dict(compute()), {}
    except Exception as exc:
        if strict:
            raise
        logger.exception("%s %s feature category failed.", sensor.upper(), category)
        diagnostics = {
            f"feature_status_{sensor}_{category}": "failed",
            f"feature_error_{sensor}_{category}": str(exc),
        }
        return _category_nan_features(expected_features), diagnostics


def _skip_families(config: Mapping) -> tuple[str, ...]:
    structural_cfg = config.get("structural", {})
    if not isinstance(structural_cfg, Mapping):
        return ()
    skip_families = structural_cfg.get("skip_families", ())
    if skip_families is None:
        return ()
    return tuple(str(name) for name in skip_families)


def _scale_basis(config: Mapping) -> str:
    structural_cfg = config.get("structural", {})
    if not isinstance(structural_cfg, Mapping):
        return "both"
    scale_basis = str(structural_cfg.get("scale_basis", "both")).lower()
    if scale_basis not in {"physical", "pixel", "both"}:
        raise ValueError(
            "structural.scale_basis must be one of: physical, pixel, both."
        )
    return scale_basis


def _strict_features(config: Mapping) -> bool:
    structural_cfg = config.get("structural", {})
    return bool(
        isinstance(structural_cfg, Mapping) and structural_cfg.get("strict", False)
    )


def _build_plan(
    sensor: Sensor,
    config: Mapping,
    gsd_cm_per_px: float | None,
    image_shape: tuple[int, int],
) -> HandcraftedFeaturePlan:
    return build_feature_plan(
        sensor=sensor,
        profile=normalize_profile(config.get("feature_profile", "extended")),
        pixel_size_cm=gsd_cm_per_px,
        image_shape=image_shape,
        scale_basis=_scale_basis(config),
        skipped_families=_skip_families(config),
    )


def compute_rgb_feature_row(
    image: np.ndarray,
    *,
    config: Optional[Mapping] = None,
    pixel_size_cm: float | None = None,
    return_preprocessed: bool = False,
    proof_artifacts: dict[str, np.ndarray] | None = None,
) -> Dict[str, float] | tuple[Dict[str, float], np.ndarray]:
    """Compute final canonical RGB feature columns for one plot image."""

    config = dict(config or {})
    validate_sensor_config(config, "rgb")
    gsd_config = (
        {
            **config,
            "gsd": {**dict(config.get("gsd", {})), "override_cm_per_px": pixel_size_cm},
        }
        if pixel_size_cm is not None
        else config
    )
    gsd = resolve_gsd(config=gsd_config)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(
            f"RGB feature extraction requires at least 3 color channels; got shape {image.shape}"
        )

    preprocess_cfg = config.get("preprocess", {})
    prep_result = preprocess_image(
        image,
        sensor="rgb",
        straighten=bool(preprocess_cfg.get("straighten", False)),
        margin_ratio=float(preprocess_cfg.get("margin_ratio", 0.0)),
    )
    working_image = (
        prep_result.image[:, :, :3]
        if prep_result.image.ndim == 3 and prep_result.image.shape[2] > 3
        else prep_result.image
    )
    plan = _build_plan("rgb", config, gsd.cm_per_px, working_image.shape[:2])

    features: Dict[str, float | str] = {
        "metadata_gsd_cm_per_px": (
            float("nan") if gsd.cm_per_px is None else gsd.cm_per_px
        ),
        "metadata_gsd_source": gsd.source,
    }
    if gsd.warning:
        features["metadata_gsd_warning"] = gsd.warning

    diagnostics: Dict[str, str] = {}
    analysis_mask: np.ndarray | None = prep_result.valid_mask
    seg_cfg = config.get("segmentation_gate", {})
    if isinstance(seg_cfg, Mapping) and seg_cfg.get("enabled", False):
        try:
            seg_result = compute_rgb_segmentation_gate(
                working_image,
                delta_e_min=float(seg_cfg.get("delta_e_min", 16.0)),
                low_side_percent_min=float(seg_cfg.get("low_side_percent_min", 6.5)),
                valid_mask=prep_result.valid_mask,
            )
            features["metadata_segmentation_status"] = seg_result.status
            features["metadata_segmentation_needssegment"] = (
                1.0 if seg_result.status == "needssegment" else 0.0
            )
            features.update(
                {
                    key: value
                    for key, value in seg_result.features.items()
                    if key in plan.segmentation_local_names
                }
            )
            if proof_artifacts is not None:
                proof_artifacts["rgb_gate_keep_mask"] = seg_result.keep_mask
                proof_artifacts["rgb_gate_candidate_mask"] = seg_result.candidate_mask
                proof_artifacts["rgb_gate_source_map"] = seg_result.source_map
            if seg_cfg.get("apply_mask", False):
                analysis_mask = seg_result.keep_mask.astype(bool)
        except Exception as exc:
            if _strict_features(config):
                raise
            logger.exception("RGB segmentation gate failed.")
            diagnostics["feature_status_rgb_segmentation"] = "failed"
            diagnostics["feature_error_rgb_segmentation"] = str(exc)
            features.update(_category_nan_features(plan.segmentation_local_names))

    strict = _strict_features(config)
    category_features, category_diagnostics = _safe_feature_category(
        sensor="rgb",
        category="first_order",
        compute=lambda: compute_rgb_first_order_features(
            working_image,
            valid_mask=analysis_mask,
            proof_artifacts=proof_artifacts,
            selected_features=plan.first_order_local_names,
        ),
        expected_features=plan.first_order_local_names,
        strict=strict,
    )
    features.update(category_features)
    diagnostics.update(category_diagnostics)

    category_features, category_diagnostics = _safe_feature_category(
        sensor="rgb",
        category="indices",
        compute=lambda: compute_rgb_index_features(
            working_image,
            valid_mask=analysis_mask,
            proof_artifacts=proof_artifacts,
            selected_features=plan.index_local_names,
        ),
        expected_features=plan.index_local_names,
        strict=strict,
    )
    features.update(category_features)
    diagnostics.update(category_diagnostics)

    category_features, category_diagnostics = _safe_feature_category(
        sensor="rgb",
        category="structural",
        compute=lambda: compute_rgb_structural_features(
            working_image,
            pixel_size_cm=gsd.cm_per_px,
            valid_mask=analysis_mask,
            families=(
                None
                if not _skip_families(config)
                else tuple(
                    f
                    for f in (
                        "glcm",
                        "lbp",
                        "edge",
                        "density",
                        "quantile_patch_density",
                        "grid_uniformity",
                        "cluster_uniformity",
                        "frequency",
                        "gabor",
                        "wavelet",
                        "tamura",
                        "spatial_lag_autocorr",
                    )
                    if f not in _skip_families(config)
                )
            ),
            scale_basis=plan.scale_basis,
            feature_profile=plan.profile,
            strict=strict,
            diagnostics_enabled=bool(
                dict(config.get("structural", {})).get("diagnostics_enabled", False)
            ),
            proof_artifacts=proof_artifacts,
        ),
        expected_features=plan.structural_local_names,
        strict=strict,
    )
    features.update(category_features)
    diagnostics.update(category_diagnostics)

    canonical = canonical_feature_row("rgb", features)
    canonical.update(diagnostics)
    if return_preprocessed:
        return canonical, working_image
    return canonical


def compute_ms_feature_row(
    image: np.ndarray,
    *,
    config: Optional[Mapping] = None,
    alpha_mask: Optional[np.ndarray] = None,
    pixel_size_cm: float | None = None,
    return_preprocessed: bool = False,
    proof_artifacts: dict[str, np.ndarray] | None = None,
) -> Dict[str, float] | tuple[Dict[str, float], np.ndarray]:
    """Compute final canonical multispectral feature columns for one plot image."""

    config = dict(config or {})
    validate_sensor_config(config, "ms")
    gsd_config = (
        {
            **config,
            "gsd": {**dict(config.get("gsd", {})), "override_cm_per_px": pixel_size_cm},
        }
        if pixel_size_cm is not None
        else config
    )
    gsd = resolve_gsd(config=gsd_config)
    preprocess_cfg = config.get("preprocess", {})
    prep_result = preprocess_image(
        image,
        sensor="ms",
        straighten=bool(preprocess_cfg.get("straighten", False)),
        margin_ratio=float(preprocess_cfg.get("margin_ratio", 0.0)),
        alpha_mask=alpha_mask,
    )
    working_image = prep_result.image
    plan = _build_plan("ms", config, gsd.cm_per_px, working_image.shape[:2])

    features: Dict[str, float | str] = {
        "metadata_gsd_cm_per_px": (
            float("nan") if gsd.cm_per_px is None else gsd.cm_per_px
        ),
        "metadata_gsd_source": gsd.source,
    }
    if gsd.warning:
        features["metadata_gsd_warning"] = gsd.warning

    diagnostics: Dict[str, str] = {}
    analysis_mask: np.ndarray | None = prep_result.valid_mask
    seg_cfg = config.get("segmentation_gate", {})
    if isinstance(seg_cfg, Mapping) and seg_cfg.get("enabled", False):
        try:
            seg_result = compute_ms_segmentation_gate(
                working_image,
                spectral_distance_min=float(seg_cfg.get("spectral_distance_min", 2.65)),
                nonplant_percent_min=float(seg_cfg.get("nonplant_percent_min", 8.0)),
                valid_mask=prep_result.valid_mask,
            )
            features["metadata_segmentation_status"] = seg_result.status
            features["metadata_segmentation_needssegment"] = (
                1.0 if seg_result.status == "needssegment" else 0.0
            )
            features.update(
                {
                    key: value
                    for key, value in seg_result.features.items()
                    if key in plan.segmentation_local_names
                }
            )
            if proof_artifacts is not None:
                proof_artifacts["ms_gate_keep_mask"] = seg_result.keep_mask
                proof_artifacts["ms_gate_candidate_mask"] = seg_result.candidate_mask
                proof_artifacts["ms_gate_source_map"] = seg_result.source_map
            if seg_cfg.get("apply_mask", False):
                analysis_mask = seg_result.keep_mask.astype(bool)
        except Exception as exc:
            if _strict_features(config):
                raise
            logger.exception("MS segmentation gate failed.")
            diagnostics["feature_status_ms_segmentation"] = "failed"
            diagnostics["feature_error_ms_segmentation"] = str(exc)
            features.update(_category_nan_features(plan.segmentation_local_names))

    strict = _strict_features(config)
    category_features, category_diagnostics = _safe_feature_category(
        sensor="ms",
        category="first_order",
        compute=lambda: compute_ms_first_order_features(
            working_image,
            valid_mask=analysis_mask,
            selected_features=plan.first_order_local_names,
        ),
        expected_features=plan.first_order_local_names,
        strict=strict,
    )
    features.update(category_features)
    diagnostics.update(category_diagnostics)

    category_features, category_diagnostics = _safe_feature_category(
        sensor="ms",
        category="indices",
        compute=lambda: compute_ms_index_features(
            working_image,
            valid_mask=analysis_mask,
            proof_artifacts=proof_artifacts,
            selected_features=plan.index_local_names,
        ),
        expected_features=plan.index_local_names,
        strict=strict,
    )
    features.update(category_features)
    diagnostics.update(category_diagnostics)

    category_features, category_diagnostics = _safe_feature_category(
        sensor="ms",
        category="structural",
        compute=lambda: compute_ms_structural_features(
            working_image,
            pixel_size_cm=gsd.cm_per_px,
            valid_mask=analysis_mask,
            families=(
                None
                if not _skip_families(config)
                else tuple(
                    f
                    for f in (
                        "glcm",
                        "lbp",
                        "edge",
                        "density",
                        "quantile_patch_density",
                        "grid_uniformity",
                        "cluster_uniformity",
                        "frequency",
                        "gabor",
                        "wavelet",
                        "tamura",
                        "spatial_lag_autocorr",
                    )
                    if f not in _skip_families(config)
                )
            ),
            scale_basis=plan.scale_basis,
            feature_profile=plan.profile,
            strict=strict,
            diagnostics_enabled=bool(
                dict(config.get("structural", {})).get("diagnostics_enabled", False)
            ),
            proof_artifacts=proof_artifacts,
        ),
        expected_features=plan.structural_local_names,
        strict=strict,
    )
    features.update(category_features)
    diagnostics.update(category_diagnostics)

    canonical = canonical_feature_row("ms", features)
    canonical.update(diagnostics)
    if return_preprocessed:
        return canonical, working_image
    return canonical


__all__ = ["compute_ms_feature_row", "compute_rgb_feature_row"]
