"""Configuration loading, validation, and run-time overrides for TurfCV."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "rgb": {
        "bands": {"red": 1, "green": 2, "blue": 3, "alpha": 4},
        "dtype_policy": "uint",
        "feature_profile": "extended",
        "preprocess": {"straighten": True, "margin_ratio": 0.1},
        "gsd": {
            "override_cm_per_px": None,
            "allow_nominal_fallback": False,
            "nominal_cm_per_px": 1.0,
        },
        "segmentation_gate": {
            "enabled": True,
            "apply_mask": False,
            "delta_e_min": 16.0,
            "low_side_percent_min": 6.5,
        },
        "structural": {
            "scale_basis": "both",
            "strict": False,
            "diagnostics_enabled": False,
            "skip_families": [],
        },
    },
    "ms": {
        "bands": {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": 5},
        "dtype_policy": "float",
        "radiometry": {"units": "unknown", "scale": None},
        "feature_profile": "extended",
        "preprocess": {"straighten": True, "margin_ratio": 0.1},
        "gsd": {
            "override_cm_per_px": None,
            "allow_nominal_fallback": False,
            "nominal_cm_per_px": 1.0,
        },
        "segmentation_gate": {
            "enabled": True,
            "apply_mask": False,
            "spectral_distance_min": 2.65,
            "nonplant_percent_min": 8.0,
        },
        "structural": {
            "scale_basis": "both",
            "strict": False,
            "diagnostics_enabled": False,
            "skip_families": [],
        },
    },
}


class ConfigValidationError(ValueError):
    """Raised when the configuration does not match the supported contract."""


_SENSORS = ("rgb", "ms")
_FEATURE_PROFILES = ("minimal", "core", "extended")
_DTYPE_POLICIES = {"any", "uint", "int", "float", "float_or_uint", "number"}
_STRUCTURAL_FAMILIES = {
    "glcm",
    "lbp",
    "gabor",
    "wavelet",
    "frequency",
    "tamura",
    "edge",
    "spatial_lag_autocorr",
    "density",
    "quantile_patch_density",
    "cluster_uniformity",
    "grid_uniformity",
}
_SENSOR_KEYS = {
    "rgb": {
        "bands",
        "dtype_policy",
        "preprocess",
        "gsd",
        "segmentation_gate",
        "structural",
        "feature_profile",
    },
    "ms": {
        "bands",
        "dtype_policy",
        "radiometry",
        "preprocess",
        "gsd",
        "segmentation_gate",
        "structural",
        "feature_profile",
    },
}
_PREPROCESS_KEYS = {"straighten", "margin_ratio"}
_GSD_KEYS = {"override_cm_per_px", "allow_nominal_fallback", "nominal_cm_per_px"}
_STRUCTURAL_KEYS = {"skip_families", "scale_basis", "strict", "diagnostics_enabled"}
_RADIOMETRY_KEYS = {"units", "scale"}
_SEGMENTATION_KEYS = {
    "rgb": {"enabled", "apply_mask", "delta_e_min", "low_side_percent_min"},
    "ms": {"enabled", "apply_mask", "spectral_distance_min", "nonplant_percent_min"},
}
_BAND_KEYS = {
    "rgb": {"red", "green", "blue", "alpha"},
    "ms": {"green", "red", "red_edge", "nir", "alpha"},
}


def _as_mapping(value: object, *, path: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ConfigValidationError(f"{path} must be a JSON object.")
    return value


def _validate_unknown_nested_keys(
    section: Mapping, *, path: str, allowed: set[str]
) -> None:
    unknown = sorted(str(key) for key in section if str(key) not in allowed)
    if unknown:
        raise ConfigValidationError(
            "; ".join(f"{path}.{key}: Unknown configuration key." for key in unknown)
        )


def _validate_positive_number(value: object, *, path: str) -> None:
    if value is None:
        return
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{path} must be numeric.") from exc
    if not math.isfinite(number) or number <= 0:
        raise ConfigValidationError(f"{path} must be positive.")


def validate_sensor_config(config: Mapping | None, sensor: str) -> None:
    """Validate one sensor's configuration against the final contract."""

    if sensor not in _SENSORS:
        raise ConfigValidationError(f"Unknown sensor: {sensor}")
    config = _as_mapping(config or {}, path=sensor)
    unknown_top = sorted(
        str(key) for key in config if str(key) not in _SENSOR_KEYS[sensor]
    )
    if unknown_top:
        raise ConfigValidationError(
            "; ".join(
                f"{sensor}.{key}: Unknown configuration key." for key in unknown_top
            )
        )

    profile = str(config.get("feature_profile", "extended")).lower()
    if profile not in _FEATURE_PROFILES:
        raise ConfigValidationError(
            f"{sensor}.feature_profile must be one of {', '.join(_FEATURE_PROFILES)}; got {profile!r}."
        )

    dtype_policy = str(
        config.get("dtype_policy", DEFAULT_CONFIG[sensor]["dtype_policy"])
    ).lower()
    if dtype_policy not in _DTYPE_POLICIES:
        raise ConfigValidationError(
            f"{sensor}.dtype_policy must be one of {', '.join(sorted(_DTYPE_POLICIES))}."
        )

    if "bands" in config:
        _validate_unknown_nested_keys(
            _as_mapping(config["bands"], path=f"{sensor}.bands"),
            path=f"{sensor}.bands",
            allowed=_BAND_KEYS[sensor],
        )
    if "radiometry" in config:
        radiometry = _as_mapping(config["radiometry"], path=f"{sensor}.radiometry")
        _validate_unknown_nested_keys(
            radiometry, path=f"{sensor}.radiometry", allowed=_RADIOMETRY_KEYS
        )
        if "scale" in radiometry:
            _validate_positive_number(
                radiometry["scale"], path=f"{sensor}.radiometry.scale"
            )
    if "preprocess" in config:
        _validate_unknown_nested_keys(
            _as_mapping(config["preprocess"], path=f"{sensor}.preprocess"),
            path=f"{sensor}.preprocess",
            allowed=_PREPROCESS_KEYS,
        )
        if "margin_ratio" in config["preprocess"]:
            _validate_positive_or_zero(
                config["preprocess"]["margin_ratio"],
                path=f"{sensor}.preprocess.margin_ratio",
            )
    if "gsd" in config:
        gsd = _as_mapping(config["gsd"], path=f"{sensor}.gsd")
        _validate_unknown_nested_keys(gsd, path=f"{sensor}.gsd", allowed=_GSD_KEYS)
        if "override_cm_per_px" in gsd:
            _validate_positive_number(
                gsd["override_cm_per_px"], path=f"{sensor}.gsd.override_cm_per_px"
            )
        if "nominal_cm_per_px" in gsd:
            _validate_positive_number(
                gsd["nominal_cm_per_px"], path=f"{sensor}.gsd.nominal_cm_per_px"
            )
    if "structural" in config:
        structural = _as_mapping(config["structural"], path=f"{sensor}.structural")
        if "naming_mode" in structural:
            raise ConfigValidationError(
                "Unknown structural configuration field: naming_mode. "
                "Use structural.scale_basis with one of: physical, pixel, both."
            )
        _validate_unknown_nested_keys(
            structural, path=f"{sensor}.structural", allowed=_STRUCTURAL_KEYS
        )
        scale_basis = str(structural.get("scale_basis", "both")).lower()
        if scale_basis not in {"physical", "pixel", "both"}:
            raise ConfigValidationError(
                f"{sensor}.structural.scale_basis must be one of: physical, pixel, both."
            )
        skip_families = structural.get("skip_families", ())
        if skip_families is None:
            skip_families = ()
        if isinstance(skip_families, str) or not isinstance(skip_families, Iterable):
            raise ConfigValidationError(
                f"{sensor}.structural.skip_families must be a list of family names."
            )
        unknown = sorted(
            str(name) for name in skip_families if str(name) not in _STRUCTURAL_FAMILIES
        )
        if unknown:
            raise ConfigValidationError(
                f"{sensor}.structural.skip_families contains unknown families: {', '.join(unknown)}."
            )
    if "segmentation_gate" in config:
        _validate_unknown_nested_keys(
            _as_mapping(
                config["segmentation_gate"], path=f"{sensor}.segmentation_gate"
            ),
            path=f"{sensor}.segmentation_gate",
            allowed=_SEGMENTATION_KEYS[sensor],
        )


def _validate_positive_or_zero(value: object, *, path: str) -> None:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigValidationError(f"{path} must be numeric.") from exc
    if not math.isfinite(number) or number < 0:
        raise ConfigValidationError(f"{path} must be zero or positive.")


def validate_config(config: Mapping) -> None:
    """Validate the complete TurfCV configuration object."""

    config = _as_mapping(config, path="config")
    unknown_top = sorted(str(key) for key in config if str(key) not in _SENSORS)
    if unknown_top:
        raise ConfigValidationError(
            "; ".join(
                f"{key}: Unknown top-level configuration key." for key in unknown_top
            )
        )
    for sensor in _SENSORS:
        if sensor in config:
            validate_sensor_config(config[sensor], sensor)


def load_config(path: Path | None) -> dict[str, dict[str, Any]]:
    """Load a JSON or YAML configuration file, or return the default config."""

    if path is None:
        return copy.deepcopy(DEFAULT_CONFIG)
    with path.open("r", encoding="utf-8") as fh:
        if path.suffix.lower() in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore[import-untyped]
            except ImportError as exc:
                raise ValueError(
                    "YAML config files require PyYAML to be installed."
                ) from exc
            data = yaml.safe_load(fh)
        else:
            data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("Config file must contain an object.")
    validate_config(data)
    return data


def _merge_mapping(
    default: Mapping[str, Any], provided: Mapping[str, Any]
) -> dict[str, Any]:
    merged = copy.deepcopy(dict(default))
    for key, value in provided.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _merge_mapping(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def build_effective_config(
    config: Mapping[str, Mapping[str, Any]] | None, overrides: object | None = None
) -> dict[str, dict[str, Any]]:
    """Merge defaults, file config, and command-line overrides into one validated config."""

    raw_config = dict(config or {})
    validate_config(raw_config)
    effective = copy.deepcopy(DEFAULT_CONFIG)
    for sensor, sensor_cfg in raw_config.items():
        effective[sensor] = _merge_mapping(DEFAULT_CONFIG[sensor], sensor_cfg)

    overrides = overrides or object()
    for sensor in _SENSORS:
        sensor_cfg = effective.setdefault(sensor, {})
        profile = getattr(overrides, "profile", None)
        if profile is not None:
            sensor_cfg["feature_profile"] = profile
        gsd_override = getattr(overrides, "gsd_cm_per_px", None)
        if gsd_override is not None:
            sensor_cfg.setdefault("gsd", {})["override_cm_per_px"] = gsd_override
        gsd_cfg = sensor_cfg.setdefault("gsd", {})
        if getattr(overrides, "allow_nominal_gsd_fallback", False):
            gsd_cfg["allow_nominal_fallback"] = True
        nominal_gsd = getattr(overrides, "nominal_gsd_cm_per_px", None)
        if nominal_gsd is not None:
            gsd_cfg["nominal_cm_per_px"] = nominal_gsd

        structural_cfg = sensor_cfg.setdefault("structural", {})
        scale_basis = getattr(overrides, "structural_scale_basis", None)
        if scale_basis is not None:
            structural_cfg["scale_basis"] = scale_basis
        if hasattr(overrides, "strict"):
            structural_cfg["strict"] = bool(getattr(overrides, "strict"))
        if getattr(overrides, "include_diagnostics", False):
            structural_cfg["diagnostics_enabled"] = True
        skip_families = list(structural_cfg.get("skip_families", []))
        for family in getattr(overrides, "exclude_family", []) or []:
            if family not in skip_families:
                skip_families.append(family)
        structural_cfg["skip_families"] = skip_families

    validate_config(effective)
    return effective


def feature_extraction_config(
    config: Mapping[str, Any], *, sensor: str, segmentation_mode: str
) -> dict[str, Any]:
    """Return a sensor config with the segmentation gate set for one run mode."""

    configured = copy.deepcopy(dict(config or {}))
    gate_cfg = configured.setdefault("segmentation_gate", {})
    if segmentation_mode == "off":
        gate_cfg["enabled"] = False
        gate_cfg["apply_mask"] = False
    elif segmentation_mode == "whole_image":
        gate_cfg["enabled"] = True
        gate_cfg["apply_mask"] = False
    elif segmentation_mode == "segmented":
        gate_cfg["enabled"] = True
        gate_cfg["apply_mask"] = True
    else:
        raise ValueError(f"Unknown segmentation mode: {segmentation_mode}")
    validate_sensor_config(configured, sensor)
    return configured


__all__ = [
    "DEFAULT_CONFIG",
    "ConfigValidationError",
    "build_effective_config",
    "feature_extraction_config",
    "load_config",
    "validate_config",
    "validate_sensor_config",
]
