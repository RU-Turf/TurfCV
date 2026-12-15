"""Image type detection and RGB/MS loading for TurfCV inputs."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Tuple

import cv2
import numpy as np
import rasterio

from .config import validate_sensor_config

MS_BAND_MAP: Dict[str, int] = {"G": 1, "R": 2, "RE": 3, "NIR": 4}
BAND_NAMES: Tuple[str, ...] = ("G", "R", "RE", "NIR")

DEFAULT_RGB_BANDS = {"red": 1, "green": 2, "blue": 3, "alpha": 4}
DEFAULT_MS_BANDS = {"green": 1, "red": 2, "red_edge": 3, "nir": 4, "alpha": 5}

logger = logging.getLogger(__name__)
NOMINAL_PIXEL_SIZE_CM = 1.0
GSD_CM_PER_PX_DECIMALS = 6


class UnknownImageTypeError(Exception):
    """Raised when an image type cannot be determined."""


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating an image against one sensor schema."""

    ok: bool
    errors: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class GsdResolution:
    """Resolved physical ground sampling distance and provenance."""

    cm_per_px: float | None
    source: str
    warning: str | None = None


def _positive_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(resolved) or resolved <= 0:
        return None
    return resolved


def normalize_gsd_cm_per_px(value: float) -> float:
    return round(float(value), GSD_CM_PER_PX_DECIMALS)


def _gsd_config(config: Mapping | None) -> Mapping:
    config = config or {}
    gsd_cfg = config.get("gsd", {})
    return gsd_cfg if isinstance(gsd_cfg, Mapping) else {}


def configured_gsd_override(config: Mapping | None) -> float | None:
    value = _positive_float(_gsd_config(config).get("override_cm_per_px"))
    return normalize_gsd_cm_per_px(value) if value is not None else None


def configured_nominal_gsd(config: Mapping | None) -> float:
    value = _positive_float(
        _gsd_config(config).get("nominal_cm_per_px", NOMINAL_PIXEL_SIZE_CM)
    )
    return normalize_gsd_cm_per_px(
        value if value is not None else NOMINAL_PIXEL_SIZE_CM
    )


def nominal_gsd_fallback_allowed(config: Mapping | None) -> bool:
    return bool(_gsd_config(config).get("allow_nominal_fallback", False))


def pixel_size_cm_from_raster(path: Path) -> GsdResolution | None:
    with rasterio.open(path) as src:
        x_size = abs(float(src.transform.a))
        y_size = abs(float(src.transform.e))
        if (
            not math.isfinite(x_size)
            or not math.isfinite(y_size)
            or x_size <= 0
            or y_size <= 0
        ):
            return None

        crs = src.crs
        if crs is None:
            return None
        units = (getattr(crs, "linear_units", None) or "").lower()
        unit_to_cm = {
            "metre": 100.0,
            "meter": 100.0,
            "metres": 100.0,
            "meters": 100.0,
            "centimetre": 1.0,
            "centimeter": 1.0,
            "centimetres": 1.0,
            "centimeters": 1.0,
            "foot": 30.48,
            "feet": 30.48,
            "us survey foot": 1200.0 / 3937.0 * 100.0,
        }
        multiplier = unit_to_cm.get(units)
        if multiplier is None:
            return GsdResolution(
                cm_per_px=float("nan"),
                source="unresolved_metadata",
                warning=f"Unsupported raster CRS linear units for GSD: {units or 'unknown'}",
            )

        cm_per_px = normalize_gsd_cm_per_px(((x_size + y_size) / 2.0) * multiplier)
        return GsdResolution(cm_per_px=cm_per_px, source="metadata")


def resolve_gsd(
    path: Path | None = None, config: Mapping | None = None
) -> GsdResolution:
    override = configured_gsd_override(config)
    if override is not None:
        return GsdResolution(cm_per_px=override, source="override")

    metadata_warning = None
    if path is not None:
        try:
            metadata = pixel_size_cm_from_raster(path)
        except Exception as exc:
            metadata = None
            metadata_warning = f"Failed to read raster GSD metadata: {exc}"
        if metadata is not None:
            if math.isfinite(metadata.cm_per_px) and metadata.cm_per_px > 0:
                return metadata
            metadata_warning = metadata.warning

    if nominal_gsd_fallback_allowed(config):
        return GsdResolution(
            cm_per_px=configured_nominal_gsd(config),
            source="nominal_fallback",
            warning="Physical-scale outputs use a user-authorized nominal GSD.",
        )

    return GsdResolution(
        cm_per_px=None,
        source="unavailable",
        warning=metadata_warning
        or "No GSD override or usable geospatial metadata was available.",
    )


def _validation_ok(*, warnings: Tuple[str, ...] = ()) -> ValidationResult:
    return ValidationResult(ok=True, warnings=warnings)


def _validation_error(*errors: str, warnings: Tuple[str, ...] = ()) -> ValidationResult:
    return ValidationResult(ok=False, errors=tuple(errors), warnings=warnings)


def _band_map(
    config: Mapping | None, defaults: Mapping[str, int | None]
) -> dict[str, int | None]:
    configured = dict((config or {}).get("bands", {}))
    resolved = {}
    for name, default in defaults.items():
        value = configured.get(name, default)
        resolved[name] = None if value is None else int(value)
    return resolved


def _is_binary_alpha(values: np.ndarray) -> bool:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False
    unique = np.unique(finite)
    if unique.size > 4:
        return False
    return set(float(v) for v in unique).issubset({0.0, 1.0, 255.0})


def _read_alpha(
    src: rasterio.io.DatasetReader, band_index: int | None
) -> np.ndarray | None:
    if band_index is None or band_index < 1 or band_index > src.count:
        return None
    return src.read(band_index)


def _dtype_family(dtype: str) -> str:
    dtype_l = str(dtype).lower()
    if dtype_l.startswith("uint"):
        return "uint"
    if dtype_l.startswith("int"):
        return "int"
    if dtype_l.startswith("float"):
        return "float"
    return "other"


def _dtype_matches_policy(dtype: str, policy: str) -> bool:
    family = _dtype_family(dtype)
    policy_l = str(policy).lower()
    if policy_l == "any":
        return True
    if policy_l == "uint":
        return family == "uint"
    if policy_l == "int":
        return family == "int"
    if policy_l == "float":
        return family == "float"
    if policy_l == "float_or_uint":
        return family in {"float", "uint"}
    if policy_l == "number":
        return family in {"float", "uint", "int"}
    raise ValueError(f"Unknown dtype_policy: {policy}")


def _sensor_dtype_policy(config: Mapping | None, default: str) -> str:
    return str((config or {}).get("dtype_policy", default)).lower()


def _validate_band_indices(
    src: rasterio.io.DatasetReader,
    bands: Mapping[str, int | None],
    required_names: Tuple[str, ...],
) -> ValidationResult:
    errors = []
    for name in required_names:
        index = bands.get(name)
        if index is None:
            errors.append(f"Required band '{name}' is not configured.")
        elif index < 1 or index > src.count:
            errors.append(
                f"Configured band '{name}'={index} is outside raster band count {src.count}."
            )
    alpha = bands.get("alpha")
    if alpha is not None and (alpha < 1 or alpha > src.count):
        errors.append(
            f"Configured alpha band {alpha} is outside raster band count {src.count}."
        )
    if errors:
        return _validation_error(*errors)
    return _validation_ok()


def _validate_dtype_policy(
    src: rasterio.io.DatasetReader,
    bands: Mapping[str, int | None],
    names: Tuple[str, ...],
    *,
    dtype_policy: str,
) -> ValidationResult:
    errors = []
    for name in names:
        index = bands[name]
        dtype = src.dtypes[index - 1]
        if not _dtype_matches_policy(dtype, dtype_policy):
            errors.append(
                f"Band '{name}' dtype {dtype} does not match dtype_policy '{dtype_policy}'."
            )
    if errors:
        return _validation_error(*errors)
    return _validation_ok()


def _validate_alpha(
    src: rasterio.io.DatasetReader, band_index: int | None
) -> ValidationResult:
    if band_index is None:
        return _validation_ok()
    alpha = _read_alpha(src, band_index)
    if alpha is None:
        return _validation_error(
            f"Configured alpha band {band_index} could not be read."
        )
    if not _is_binary_alpha(alpha):
        return _validation_error(
            f"Configured alpha band {band_index} is not binary-like."
        )
    return _validation_ok()


def validate_rgb_dataset(
    src: rasterio.io.DatasetReader, config: Mapping | None = None
) -> ValidationResult:
    """Validate an open raster against the configured RGB schema."""

    validate_sensor_config(config, "rgb")
    bands = _band_map(config, DEFAULT_RGB_BANDS)
    required_names = ("red", "green", "blue")
    band_validation = _validate_band_indices(src, bands, required_names)
    if not band_validation.ok:
        return band_validation
    dtype_validation = _validate_dtype_policy(
        src,
        bands,
        required_names,
        dtype_policy=_sensor_dtype_policy(config, "uint"),
    )
    if not dtype_validation.ok:
        return dtype_validation
    return _validate_alpha(src, bands["alpha"])


def validate_ms_dataset(
    src: rasterio.io.DatasetReader, config: Mapping | None = None
) -> ValidationResult:
    """Validate an open raster against the configured multispectral schema."""

    validate_sensor_config(config, "ms")
    bands = _band_map(config, DEFAULT_MS_BANDS)
    required_names = ("green", "red", "red_edge", "nir")
    band_validation = _validate_band_indices(src, bands, required_names)
    if not band_validation.ok:
        return band_validation
    dtype_validation = _validate_dtype_policy(
        src,
        bands,
        required_names,
        dtype_policy=_sensor_dtype_policy(config, "float"),
    )
    if not dtype_validation.ok:
        return dtype_validation
    return _validate_alpha(src, bands["alpha"])


def validate_rgb_image(
    path: Path, *, config: Mapping | None = None
) -> ValidationResult:
    """Validate a raster file against the configured RGB schema."""

    with rasterio.Env():
        with rasterio.open(path) as src:
            return validate_rgb_dataset(src, config)


def validate_ms_image(path: Path, *, config: Mapping | None = None) -> ValidationResult:
    """Validate a raster file against the configured multispectral schema."""

    with rasterio.Env():
        with rasterio.open(path) as src:
            return validate_ms_dataset(src, config)


def _validation_summary(result: ValidationResult) -> str:
    if result.ok:
        return "ok"
    return "; ".join(result.errors) if result.errors else "failed validation"


def classify_image_type(
    path: Path, *, rgb_config: Mapping | None = None, ms_config: Mapping | None = None
) -> str:
    """Classify a mixed-folder raster as RGB or MS using configured schemas."""

    logger.debug("Classifying image type for %s", path)
    with rasterio.Env():
        with rasterio.open(path) as src:
            band_count = src.count
            dtypes = src.dtypes
            rgb_result = validate_rgb_dataset(src, rgb_config)
            ms_result = validate_ms_dataset(src, ms_config)

    if ms_result.ok and not rgb_result.ok:
        return "ms"
    if rgb_result.ok and not ms_result.ok:
        return "rgb"
    if rgb_result.ok and ms_result.ok:
        raise UnknownImageTypeError(
            f"Ambiguous RGB/MS classification for image '{path}'."
        )

    logger.warning(
        "Unable to classify %s with %d bands (%s)", path.name, band_count, dtypes
    )
    raise UnknownImageTypeError(
        "Unable to classify image "
        f"'{path}' with configured schemas. RGB: {_validation_summary(rgb_result)}. "
        f"MS: {_validation_summary(ms_result)}."
    )


def load_rgb_image(path: Path, *, config: Mapping | None = None) -> np.ndarray:
    """Load an RGB plot image using configured bands or OpenCV's native BGR channel order."""

    validate_sensor_config(config, "rgb")
    bands = _band_map(config, DEFAULT_RGB_BANDS)
    if (config or {}).get("bands"):
        with rasterio.open(path) as src:
            required = [bands["red"], bands["green"], bands["blue"]]
            all_required = required + (
                [] if bands["alpha"] is None else [bands["alpha"]]
            )
            if max(all_required) > src.count:
                raise ValueError(
                    f"Configured RGB bands exceed raster band count for {path}"
                )
            red = src.read(bands["red"])
            green = src.read(bands["green"])
            blue = src.read(bands["blue"])
            if bands["alpha"] is None:
                return np.stack([blue, green, red], axis=-1)
            alpha = src.read(bands["alpha"])
            return np.stack([blue, green, red, alpha], axis=-1)

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read RGB image: {path}")
    return image


def _resolve_ms_band_map(config: Mapping | None) -> dict[str, int]:
    configured = dict((config or {}).get("bands", {}))
    return {
        "G": int(configured.get("green", MS_BAND_MAP["G"])),
        "R": int(configured.get("red", MS_BAND_MAP["R"])),
        "RE": int(configured.get("red_edge", MS_BAND_MAP["RE"])),
        "NIR": int(configured.get("nir", MS_BAND_MAP["NIR"])),
    }


def _resolve_ms_alpha_band(config: Mapping | None) -> int | None:
    configured = dict((config or {}).get("bands", {}))
    value = configured.get("alpha", 5)
    return None if value is None else int(value)


def _radiometry_config(config: Mapping | None) -> Mapping:
    config = config or {}
    radiometry = config.get("radiometry", {})
    return dict(radiometry) if isinstance(radiometry, Mapping) else {}


def _configured_ms_scale(config: Mapping | None) -> float | None:
    radiometry = _radiometry_config(config)
    value = radiometry.get("scale")
    if value is None:
        return None
    scale = float(value)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Configured MS scale must be positive, got {scale}")
    return scale


def _finite_min_max(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(np.min(finite)), float(np.max(finite))


def _apply_ms_radiometry(
    data: np.ndarray, config: Mapping | None
) -> tuple[np.ndarray, dict]:
    radiometry = _radiometry_config(config)
    units = str(radiometry.get("units", "unknown"))
    input_min, input_max = _finite_min_max(data)
    scale = _configured_ms_scale(config)
    warning = None

    if scale is not None:
        data = data / scale
        status = "configured_scale_to_reflectance"
        output_units = "reflectance"
        applied_scale = scale
    elif (
        math.isfinite(input_min)
        and math.isfinite(input_max)
        and input_min >= 0.0
        and input_max <= 1.0
    ):
        status = "inferred_reflectance_0_1"
        output_units = "reflectance" if units == "unknown" else units
        applied_scale = 1.0
    else:
        status = "unknown_scale_retained"
        output_units = units
        applied_scale = None
        warning = (
            "MS radiometry scale was not configured and values are not confined to [0, 1]; "
            "band-value, constant-based index, and fixed-scale structural features retain the supplied scale "
            "and may not be comparable across images."
        )

    canonical_min, canonical_max = _finite_min_max(data)
    if scale is not None and (
        (math.isfinite(canonical_min) and canonical_min < -1e-6)
        or (math.isfinite(canonical_max) and canonical_max > 1.0 + 1e-6)
    ):
        warning = (
            f"Configured MS scale {scale:g} was applied, but resulting values span "
            f"[{canonical_min:g}, {canonical_max:g}] rather than reflectance [0, 1]."
        )

    meta = {
        "radiometry_units": output_units,
        "radiometry_scale": applied_scale,
        "radiometry_status": status,
        "radiometry_warning": warning,
        "radiometry_input_min": input_min,
        "radiometry_input_max": input_max,
        "radiometry_loaded_min": canonical_min,
        "radiometry_loaded_max": canonical_max,
    }
    return data.astype(np.float32, copy=False), meta


def load_ms_image(
    path: Path, *, config: Mapping | None = None
) -> Tuple[np.ndarray, dict]:
    """Load a multispectral raster as an ``(H, W, 4)`` float32 array."""

    validate_sensor_config(config, "ms")
    band_map = _resolve_ms_band_map(config)
    alpha_band = _resolve_ms_alpha_band(config)
    with rasterio.open(path) as src:
        bands = []
        for band_name in BAND_NAMES:
            index = band_map[band_name]
            if index < 1 or index > src.count:
                raise ValueError(
                    f"Configured MS band {band_name}={index} is outside raster band count {src.count}"
                )
            bands.append(src.read(index))
        data = np.stack(bands, axis=-1).astype(np.float32)
        data, radiometry_meta = _apply_ms_radiometry(data, config)
        alpha_mask = None
        if alpha_band is not None and 1 <= alpha_band <= src.count:
            alpha_mask = (src.read(alpha_band) > 0).astype(np.uint8)
        meta = {
            "transform": src.transform,
            "crs": src.crs,
            "profile": src.profile,
            "nodata": src.nodata,
            "alpha_mask": alpha_mask,
            "band_map": band_map,
            "alpha_band": alpha_band,
            "scale": radiometry_meta["radiometry_scale"],
            **radiometry_meta,
        }
    return data, meta


__all__ = [
    "BAND_NAMES",
    "DEFAULT_MS_BANDS",
    "DEFAULT_RGB_BANDS",
    "GsdResolution",
    "MS_BAND_MAP",
    "UnknownImageTypeError",
    "ValidationResult",
    "classify_image_type",
    "configured_gsd_override",
    "load_ms_image",
    "load_rgb_image",
    "normalize_gsd_cm_per_px",
    "pixel_size_cm_from_raster",
    "resolve_gsd",
    "validate_ms_image",
    "validate_rgb_image",
]
