"""Structural feature orchestration and failure handling."""

from __future__ import annotations

import logging

import numpy as np

from . import utils as kernels
from .manifest import (
    StructuralFeatureSpec,
    StructuralScaleClass,
    resolve_physical_scale,
    structural_production_plan,
)

logger = logging.getLogger(__name__)


def _layer_key(
    family: str, representation: str, scalar_representations: tuple[str, ...]
) -> str:
    if representation in scalar_representations:
        return representation
    return representation


def _diagnostic_output_map(family: str, representation: str) -> dict[str, str]:
    """Return production keys that describe computation support, not phenotypes."""

    if family == "frequency":
        return {
            f"wl{kernels.fixed_cm_scale_label(cm)}_bin_count": (
                f"diagnostic_structural_{family}_{representation}_wl{kernels.fixed_cm_scale_label(cm)}_bin_count"
            )
            for cm in kernels.FREQUENCY_WAVELENGTHS_CM
        }
    if family == "tamura":
        return {
            f"adaptive_scale_{int(candidate_px):02d}px_px": (
                f"diagnostic_structural_{family}_{representation}_adaptive_scale_{int(candidate_px):02d}px_px"
            )
            for candidate_px in kernels.TAMURA_CANDIDATE_SCALES_PX
        }
    if family == "grid_uniformity":
        return {
            f"cell{kernels.fixed_cm_scale_label(cm)}_n_cells_used": (
                f"diagnostic_structural_{family}_{representation}_cell{kernels.fixed_cm_scale_label(cm)}_n_cells_used"
            )
            for cm in kernels.GRID_CELL_SCALES_CM
        }
    return {}


def _diagnostic_prefix(spec: StructuralFeatureSpec) -> str:
    feature_id = spec.feature_id
    return (
        "diagnostic_structural_"
        f"{feature_id.family}_{feature_id.representation}_{feature_id.scale_label}_{feature_id.metric}"
    )


def _valid_values(layer: np.ndarray, valid_mask: np.ndarray | None) -> np.ndarray:
    values = np.asarray(layer, dtype=np.float64)
    if values.ndim == 3:
        finite = np.all(np.isfinite(values), axis=2)
        selected = values[finite]
        if valid_mask is not None:
            selected = values[np.asarray(valid_mask, dtype=bool) & finite]
    else:
        selected = (
            values[np.asarray(valid_mask, dtype=bool)]
            if valid_mask is not None
            else values.ravel()
        )
    selected = np.asarray(selected, dtype=np.float64).reshape(-1)
    return selected[np.isfinite(selected)]


def _diagnose_missing_value(
    spec: StructuralFeatureSpec,
    *,
    layer: np.ndarray | None,
    valid_mask: np.ndarray | None,
    pixel_size_cm: float | None,
) -> tuple[str, str]:
    if spec.requires_gsd_for_calculation and pixel_size_cm is None:
        return "missing_gsd", "Physical fixed-scale calculation requires GSD."
    if spec.requires_gsd_for_units and pixel_size_cm is None:
        return "missing_gsd_for_unit_conversion", "Physical-unit output requires GSD."
    if layer is None:
        return "missing_representation", "Required representation was not available."
    values = _valid_values(layer, valid_mask)
    if values.size == 0:
        return "insufficient_valid_support", "No finite valid pixels were available."
    if float(np.nanmax(values)) == float(np.nanmin(values)):
        return "zero_variance", "Valid pixels have zero variance."
    if (
        spec.feature_id.scale_class == StructuralScaleClass.PHYSICAL_FIXED
        and pixel_size_cm is not None
    ):
        family = spec.family
        minimum = 3 if family in {"glcm", "edge"} else 1
        odd = family in {"glcm", "edge"}
        resolved = resolve_physical_scale(
            float(spec.requested_value),
            pixel_size_cm,
            minimum=minimum,
            odd=odd,
        )  # type: ignore[arg-type]
        if resolved.resolved_px is None:
            return (
                resolved.status,
                f"Requested {spec.requested_value:g} cm scale is below supported pixel size.",
            )
        min_extent = int(min(layer.shape[:2]))
        if family == "lbp" and resolved.resolved_px >= min_extent / 2:
            return "exceeds_image_extent", "Resolved LBP radius exceeds image extent."
        if (
            family in {"glcm", "edge", "spatial_lag_autocorr"}
            and resolved.resolved_px >= min_extent
        ):
            return (
                "exceeds_image_extent",
                "Resolved pixel support exceeds image extent.",
            )
        if family == "frequency" and resolved.raw_px < 2:
            return "no_frequency_bins", "Requested wavelength is below FFT bin support."
    return "insufficient_valid_support", "Kernel returned NaN for the requested output."


def _feature_diagnostics(
    specs: tuple[StructuralFeatureSpec, ...],
    *,
    mapped: dict[str, float],
    layer: np.ndarray | None,
    valid_mask: np.ndarray | None,
    pixel_size_cm: float | None,
) -> dict[str, float | str]:
    diagnostics: dict[str, float | str] = {}
    for spec in specs:
        name = spec.public_name
        prefix = _diagnostic_prefix(spec)
        value = mapped.get(name, float("nan"))
        status, reason = (
            ("computed", "")
            if isinstance(value, (int, float, np.floating))
            and np.isfinite(float(value))
            else _diagnose_missing_value(
                spec, layer=layer, valid_mask=valid_mask, pixel_size_cm=pixel_size_cm
            )
        )
        diagnostics[f"{prefix}_status"] = status
        if reason:
            diagnostics[f"{prefix}_reason"] = reason
        if spec.requested_unit == "px":
            diagnostics[f"{prefix}_resolved_scale_px"] = float(spec.requested_value)  # type: ignore[arg-type]
        elif spec.requested_unit == "cm" and pixel_size_cm is not None:
            resolved = resolve_physical_scale(float(spec.requested_value), pixel_size_cm)  # type: ignore[arg-type]
            if resolved.raw_px is not None and np.isfinite(resolved.raw_px):
                diagnostics[f"{prefix}_raw_resolved_scale_px"] = resolved.raw_px
            if resolved.resolved_px is not None:
                diagnostics[f"{prefix}_resolved_scale_px"] = float(resolved.resolved_px)
                diagnostics[f"{prefix}_realized_scale_cm"] = float(resolved.realized_cm)  # type: ignore[arg-type]
    return diagnostics


def compute_structural_features(
    *,
    sensor: str,
    sensor_label: str,
    layers: dict[str, np.ndarray],
    scalar_representations: tuple[str, ...],
    cluster_representations: tuple[str, ...],
    primary_representation: str,
    pixel_size_cm: float | None,
    cluster_max_pixels: int | None,
    valid_mask: np.ndarray | None,
    families: tuple[str, ...] | None,
    scale_basis: str,
    feature_profile: str,
    strict: bool,
    diagnostics_enabled: bool = False,
    proof_artifacts: dict[str, np.ndarray] | None,
) -> dict[str, float | str]:
    if pixel_size_cm is not None and pixel_size_cm <= 0:
        raise ValueError("pixel_size_cm must be positive.")

    output: dict[str, float] = {}
    requested_families = set(families) if families is not None else None

    previous_cluster_max = kernels.CLUSTER_UNIFORMITY_MAX_PIXELS
    kernels.CLUSTER_UNIFORMITY_MAX_PIXELS = cluster_max_pixels
    try:
        skipped_families = tuple(
            family
            for family in kernels.FAMILY_FUNCTIONS
            if requested_families is not None and family not in requested_families
        )
        plan = structural_production_plan(
            sensor=sensor,
            profile=str(feature_profile).lower(),
            pixel_size_cm=pixel_size_cm,
            image_shape=layers[primary_representation].shape,
            scale_basis=scale_basis,
            skipped_families=skipped_families,
        )
        for family in plan.families:
            if requested_families is not None and family not in requested_families:
                continue
            if family == "cluster_uniformity":
                representations = cluster_representations
            else:
                representations = scalar_representations
            for representation in representations:
                target = (family, representation)
                specs = plan.specs_by_target.get(target, ())
                production_keys = plan.production_keys_by_target.get(target)
                expected_names = plan.expected_names_by_target.get(target, ())
                output_map = plan.output_name_by_production_key.get(target, {})
                diagnostic_output_map = (
                    _diagnostic_output_map(family, representation)
                    if diagnostics_enabled
                    else {}
                )
                if not expected_names:
                    continue
                if not production_keys and not diagnostic_output_map:
                    output.update({name: float("nan") for name in expected_names})
                    if diagnostics_enabled:
                        output.update(
                            _feature_diagnostics(
                                specs,
                                mapped={},
                                layer=layers.get(
                                    _layer_key(
                                        family, representation, scalar_representations
                                    )
                                ),
                                valid_mask=valid_mask,
                                pixel_size_cm=pixel_size_cm,
                            )
                        )
                    continue
                layer = layers.get(
                    _layer_key(family, representation, scalar_representations)
                )
                if layer is None:
                    output.update({name: float("nan") for name in expected_names})
                    if diagnostics_enabled:
                        output.update(
                            _feature_diagnostics(
                                specs,
                                mapped={},
                                layer=None,
                                valid_mask=valid_mask,
                                pixel_size_cm=pixel_size_cm,
                            )
                        )
                    continue
                artifact_prefix = (
                    f"{sensor}_{family}_{primary_representation}"
                    if proof_artifacts is not None
                    and representation == primary_representation
                    and family in {"glcm", "density", "tamura"}
                    else None
                )
                if (
                    proof_artifacts is not None
                    and family == "cluster_uniformity"
                    and representation in cluster_representations
                ):
                    artifact_prefix = f"{sensor}_cluster_{representation}"
                try:
                    kernel_pixel_size_cm = (
                        pixel_size_cm
                        if family == "gabor"
                        else 1.0 if pixel_size_cm is None else pixel_size_cm
                    )
                    computed = kernels.family_feature_dict(
                        family,
                        representation,
                        layer,
                        kernel_pixel_size_cm,
                        valid_mask=valid_mask,
                        proof_artifacts=proof_artifacts,
                        artifact_prefix=artifact_prefix,
                        production_keys=set(production_keys or ())
                        | set(diagnostic_output_map),
                    )
                    prefix = f"{family}_{representation}_"
                    mapped = {
                        output_map[name.removeprefix(prefix)]: value
                        for name, value in computed.items()
                        if name.removeprefix(prefix) in output_map
                    }
                    output.update(
                        {
                            name: mapped.get(name, float("nan"))
                            for name in expected_names
                        }
                    )
                    if diagnostics_enabled:
                        output.update(
                            _feature_diagnostics(
                                specs,
                                mapped={
                                    name: mapped.get(name, float("nan"))
                                    for name in expected_names
                                },
                                layer=layer,
                                valid_mask=valid_mask,
                                pixel_size_cm=pixel_size_cm,
                            )
                        )
                    diagnostic_mapped = {
                        diagnostic_output_map[name.removeprefix(prefix)]: value
                        for name, value in computed.items()
                        if name.removeprefix(prefix) in diagnostic_output_map
                    }
                    output.update(diagnostic_mapped)
                except Exception as exc:
                    if strict:
                        raise
                    logger.warning(
                        "%s texture computation failed for family=%s representation=%s: %s",
                        sensor_label,
                        family,
                        representation,
                        exc,
                    )
                    output.update({name: float("nan") for name in expected_names})
                    if diagnostics_enabled:
                        output.update(
                            _feature_diagnostics(
                                specs,
                                mapped={},
                                layer=layer,
                                valid_mask=valid_mask,
                                pixel_size_cm=pixel_size_cm,
                            )
                        )
                    continue
    finally:
        kernels.CLUSTER_UNIFORMITY_MAX_PIXELS = previous_cluster_max

    final_output = {
        name: output.get(name, float("nan")) for name in plan.expected_names
    }
    final_output.update(
        {
            name: value
            for name, value in output.items()
            if name.startswith("diagnostic_")
        }
    )
    return final_output


__all__ = ["compute_structural_features"]
