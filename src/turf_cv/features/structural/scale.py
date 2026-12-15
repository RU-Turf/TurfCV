"""Scale structural kernels: Gabor, wavelet, FFT, and Tamura."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pywt
from skimage.filters import gabor

from .utils import (
    FREQUENCY_WAVELENGTHS_CM,
    GABOR_NATIVE_WAVELENGTH_PX,
    GABOR_SUMMARY_FEATURES,
    TAMURA_CANDIDATE_SCALES_PX,
    THETAS_DEG,
    WAVELET_SCALES_CM,
    FeatureItem,
    ProductionKeys,
    _production_values,
    _wants,
    _wants_scale,
    entropy_from_probs,
    fixed_cm_scale_label,
    production_values_for_scale,
    px_label,
    selected_finite_values,
    support_eroded_summary_mask,
    wants_feature,
)

WAVELET_SCALE_FEATURES = (
    "approx_scale_cm",
    "detail_energy_mean",
    "detail_energy_std",
    "detail_energy_median",
    "detail_energy_p75",
    "detail_energy_p95",
    "directionality_fraction",
    "horizontal_fraction",
    "vertical_fraction",
    "diagonal_fraction",
)
WAVELET_APPROX_FEATURES = (
    "approximation_energy_mean",
    "approximation_energy_std",
    "approximation_energy_median",
    "approximation_energy_p75",
    "approximation_energy_p95",
)
FREQUENCY_SCALE_FEATURES = ("energy_fraction", "mean_power", "bin_count")
FREQUENCY_ADAPTIVE_FEATURES = (
    "peak_wavelength_cm",
    "energy_weighted_mean_wavelength_cm",
    "spectral_entropy",
)


def _valid_mask_array(
    valid_mask: np.ndarray | None, shape: tuple[int, int]
) -> np.ndarray:
    if valid_mask is None:
        return np.ones(shape, dtype=bool)
    return np.asarray(valid_mask, dtype=bool) & np.ones(shape, dtype=bool)


def _mean_filled_layer(
    layer: np.ndarray, valid_mask: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    working = np.asarray(layer, dtype=np.float32)
    mask = _valid_mask_array(valid_mask, working.shape)
    valid_values = working[mask]
    valid_values = valid_values[np.isfinite(valid_values)]
    if valid_values.size == 0:
        return working.astype(np.float32), np.zeros(working.shape, dtype=bool)
    filled = working.copy()
    filled[~np.isfinite(filled)] = float(np.mean(valid_values))
    filled[~mask] = float(np.mean(valid_values))
    return filled.astype(np.float32), mask


def _valid_bbox(mask: np.ndarray) -> tuple[slice, slice] | None:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return slice(int(y0), int(y1)), slice(int(x0), int(x1))


def _bounded_tamura_response(
    blur: np.ndarray, support_mask: np.ndarray, scale_px: int
) -> tuple[np.ndarray, np.ndarray]:
    response = np.full(blur.shape, np.nan, dtype=np.float32)
    valid = np.zeros(blur.shape, dtype=bool)
    if blur.shape[0] <= 2 * scale_px or blur.shape[1] <= 2 * scale_px:
        return response, valid
    center = (slice(scale_px, -scale_px), slice(scale_px, -scale_px))
    left = (slice(scale_px, -scale_px), slice(0, -2 * scale_px))
    right = (slice(scale_px, -scale_px), slice(2 * scale_px, None))
    up = (slice(0, -2 * scale_px), slice(scale_px, -scale_px))
    down = (slice(2 * scale_px, None), slice(scale_px, -scale_px))
    horizontal_valid = support_mask[left] & support_mask[right]
    vertical_valid = support_mask[up] & support_mask[down]
    horizontal = np.full(blur[center].shape, np.nan, dtype=np.float32)
    vertical = np.full(blur[center].shape, np.nan, dtype=np.float32)
    horizontal[horizontal_valid] = np.abs(
        blur[right][horizontal_valid] - blur[left][horizontal_valid]
    )
    vertical[vertical_valid] = np.abs(
        blur[down][vertical_valid] - blur[up][vertical_valid]
    )
    local_valid = horizontal_valid | vertical_valid
    local = np.fmax(horizontal, vertical)
    response_center = response[center]
    valid_center = valid[center]
    response_center[local_valid] = local[local_valid]
    valid_center[:] = local_valid
    return response, valid


def direction_averaged_gabor_energy(layer: np.ndarray, frequency: float) -> np.ndarray:
    maps = []
    for theta_deg in THETAS_DEG:
        real, imag = gabor(layer, frequency=frequency, theta=np.deg2rad(theta_deg))
        maps.append(real**2 + imag**2)
    return np.mean(maps, axis=0).astype(np.float32)


def gabor_pixel_scale_label(pixel_size_cm: float | None) -> str:
    return f"wl{px_label(GABOR_NATIVE_WAVELENGTH_PX)}"


def gabor_records(
    layer: np.ndarray,
    pixel_size_cm: float | None,
    valid_mask: np.ndarray | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    layer_f, support_mask = _mean_filled_layer(layer, valid_mask)
    records: list[FeatureItem] = []
    max_wavelength_px = min(layer.shape)
    wavelength_px = GABOR_NATIVE_WAVELENGTH_PX
    scale = gabor_pixel_scale_label(pixel_size_cm)
    if production_keys is not None and not any(
        wants_feature(production_keys, scale, name) for name in GABOR_SUMMARY_FEATURES
    ):
        return records
    if wavelength_px > max_wavelength_px:
        for name in GABOR_SUMMARY_FEATURES:
            if wants_feature(production_keys, scale, name):
                records.append((scale, name, float("nan")))
        return records

    frequency = 1.0 / float(wavelength_px)
    energy = direction_averaged_gabor_energy(layer_f, frequency)
    wavelength_mask = support_eroded_summary_mask(
        support_mask, layer.shape, radius_px=max(1, wavelength_px // 2)
    )
    selected_energy = selected_finite_values(energy, wavelength_mask)
    values: dict[str, float] = {}
    if selected_energy.size == 0:
        for name in GABOR_SUMMARY_FEATURES:
            if wants_feature(production_keys, scale, name):
                values[name] = float("nan")
    else:
        if wants_feature(production_keys, scale, "energy_mean"):
            values["energy_mean"] = float(np.mean(selected_energy))
        if wants_feature(production_keys, scale, "energy_std"):
            values["energy_std"] = float(np.std(selected_energy))
        if wants_feature(production_keys, scale, "energy_median"):
            values["energy_median"] = float(np.median(selected_energy))
        if wants_feature(production_keys, scale, "energy_p75"):
            values["energy_p75"] = float(np.percentile(selected_energy, 75))
        if wants_feature(production_keys, scale, "energy_p95"):
            values["energy_p95"] = float(np.percentile(selected_energy, 95))
    values = production_values_for_scale(values, production_keys, scale)
    records.extend((scale, name, value) for name, value in values.items())
    return records


def wavelet_records(
    layer: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    layer_f_full, support_mask = _mean_filled_layer(layer, valid_mask)
    bbox = _valid_bbox(support_mask)
    layer_f = layer_f_full if bbox is None else layer_f_full[bbox]
    wavelet = "db2"
    max_level = pywt.dwtn_max_level(layer_f.shape, wavelet)
    requested_targets: list[tuple[str, float, int]] = []
    for scale_cm in WAVELET_SCALES_CM:
        scale_name = f"scale{fixed_cm_scale_label(scale_cm)}"
        if production_keys is not None and not any(
            wants_feature(production_keys, scale_name, name)
            for name in WAVELET_SCALE_FEATURES
        ):
            continue
        target_px = scale_cm / pixel_size_cm
        level = int(round(math.log2(target_px))) if target_px >= 2 else 0
        requested_targets.append((scale_name, scale_cm, level))
    adaptive_requested = _wants_scale(production_keys, "adaptive")
    effective_texture_requested = _wants(
        production_keys, "adaptive", "effective_texture_scale_cm"
    )
    if effective_texture_requested:
        for scale_cm in WAVELET_SCALES_CM:
            scale_name = f"scale{fixed_cm_scale_label(scale_cm)}"
            if any(target[0] == scale_name for target in requested_targets):
                continue
            target_px = scale_cm / pixel_size_cm
            level = int(round(math.log2(target_px))) if target_px >= 2 else 0
            requested_targets.append((scale_name, scale_cm, level))
    if production_keys is not None and not requested_targets and not adaptive_requested:
        return []
    levels = max(
        (level for _name, _cm, level in requested_targets if level > 0), default=0
    )
    levels = min(levels, max_level)
    if levels < 1:
        records: list[FeatureItem] = []
        for scale_name, _scale_cm, _level in requested_targets:
            scale = scale_name
            values = production_values_for_scale(
                {
                    "approx_scale_cm": float("nan"),
                    "detail_energy_mean": float("nan"),
                    "detail_energy_std": float("nan"),
                    "detail_energy_median": float("nan"),
                    "detail_energy_p75": float("nan"),
                    "detail_energy_p95": float("nan"),
                    "directionality_fraction": float("nan"),
                    "horizontal_fraction": float("nan"),
                    "vertical_fraction": float("nan"),
                    "diagonal_fraction": float("nan"),
                },
                production_keys,
                scale,
            )
            records.extend((scale, name, value) for name, value in values.items())
        if _wants_scale(production_keys, "adaptive"):
            values = _production_values(
                {"effective_texture_scale_cm": float("nan")},
                production_keys,
                "adaptive",
            )
            records.extend(("adaptive", name, value) for name, value in values.items())
        return records

    records: list[FeatureItem] = []
    coeffs = pywt.wavedec2(layer_f, wavelet=wavelet, level=levels)
    detail_coeffs_by_level = list(reversed(coeffs[1:]))
    detail_by_level = {
        level: detail_coeffs
        for level, detail_coeffs in enumerate(detail_coeffs_by_level, start=1)
    }
    detail_energy_means: list[tuple[int, float]] = []
    for scale_name, requested_scale_cm, level in requested_targets:
        scale = scale_name
        if level < 1 or level > levels or level not in detail_by_level:
            values = {
                name: float("nan")
                for name in WAVELET_SCALE_FEATURES
                if wants_feature(production_keys, scale, name)
            }
            values = production_values_for_scale(values, production_keys, scale)
            records.extend((scale, name, value) for name, value in values.items())
            continue
        detail_coeffs = detail_by_level[level]
        h, v, d = detail_coeffs
        wants_detail_summary = (
            any(
                wants_feature(production_keys, scale, name)
                for name in (
                    "detail_energy_mean",
                    "detail_energy_std",
                    "detail_energy_median",
                    "detail_energy_p75",
                    "detail_energy_p95",
                )
            )
            or effective_texture_requested
        )
        wants_directionality = any(
            wants_feature(production_keys, scale, name)
            for name in (
                "directionality_fraction",
                "horizontal_fraction",
                "vertical_fraction",
                "diagonal_fraction",
            )
        )
        total_energy = None
        detail_energy_mean = float("nan")
        h_energy = v_energy = d_energy = None
        if wants_detail_summary or wants_directionality:
            h_energy = h.astype(np.float32) ** 2
            v_energy = v.astype(np.float32) ** 2
            d_energy = d.astype(np.float32) ** 2
        if (
            wants_detail_summary
            and h_energy is not None
            and v_energy is not None
            and d_energy is not None
        ):
            total_energy = h_energy + v_energy + d_energy
            detail_energy_mean = float(np.mean(total_energy))
        detail_energy_means.append((level, detail_energy_mean))
        values = {}
        if wants_feature(production_keys, scale, "approx_scale_cm"):
            values["approx_scale_cm"] = float((2**level) * pixel_size_cm)
        if total_energy is not None:
            if wants_feature(production_keys, scale, "detail_energy_mean"):
                values["detail_energy_mean"] = detail_energy_mean
            if wants_feature(production_keys, scale, "detail_energy_std"):
                values["detail_energy_std"] = float(np.std(total_energy))
            if wants_feature(production_keys, scale, "detail_energy_median"):
                values["detail_energy_median"] = float(np.median(total_energy))
            if wants_feature(production_keys, scale, "detail_energy_p75"):
                values["detail_energy_p75"] = float(np.percentile(total_energy, 75))
            if wants_feature(production_keys, scale, "detail_energy_p95"):
                values["detail_energy_p95"] = float(np.percentile(total_energy, 95))
        if (
            wants_directionality
            and h_energy is not None
            and v_energy is not None
            and d_energy is not None
        ):
            means = np.asarray(
                [np.mean(h_energy), np.mean(v_energy), np.mean(d_energy)],
                dtype=np.float64,
            )
            total_mean = float(means.sum())
            if wants_feature(production_keys, scale, "directionality_fraction"):
                values["directionality_fraction"] = (
                    float(np.max(means) / total_mean)
                    if total_mean > 0
                    else float("nan")
                )
            if wants_feature(production_keys, scale, "horizontal_fraction"):
                values["horizontal_fraction"] = (
                    float(means[0] / total_mean) if total_mean > 0 else float("nan")
                )
            if wants_feature(production_keys, scale, "vertical_fraction"):
                values["vertical_fraction"] = (
                    float(means[1] / total_mean) if total_mean > 0 else float("nan")
                )
            if wants_feature(production_keys, scale, "diagonal_fraction"):
                values["diagonal_fraction"] = (
                    float(means[2] / total_mean) if total_mean > 0 else float("nan")
                )
        values = production_values_for_scale(values, production_keys, scale)
        records.extend((scale, name, value) for name, value in values.items())
    if _wants_scale(production_keys, "adaptive"):
        requested_approx = {
            name
            for name in WAVELET_APPROX_FEATURES
            if _wants(production_keys, "adaptive", name)
        }
        approx_energy = coeffs[0].astype(np.float32) ** 2 if requested_approx else None
        values = {}
        if approx_energy is not None:
            if "approximation_energy_mean" in requested_approx:
                values["approximation_energy_mean"] = float(np.mean(approx_energy))
            if "approximation_energy_std" in requested_approx:
                values["approximation_energy_std"] = float(np.std(approx_energy))
            if "approximation_energy_median" in requested_approx:
                values["approximation_energy_median"] = float(np.median(approx_energy))
            if "approximation_energy_p75" in requested_approx:
                values["approximation_energy_p75"] = float(
                    np.percentile(approx_energy, 75)
                )
            if "approximation_energy_p95" in requested_approx:
                values["approximation_energy_p95"] = float(
                    np.percentile(approx_energy, 95)
                )
        values = _production_values(values, production_keys, "adaptive")
        records.extend(("adaptive", name, value) for name, value in values.items())
    if effective_texture_requested:
        numerator = 0.0
        denominator = 0.0
        for level, energy_mean in detail_energy_means:
            if not np.isfinite(energy_mean) or energy_mean <= 0:
                continue
            scale_cm = float((2**level) * pixel_size_cm)
            numerator += energy_mean * scale_cm
            denominator += energy_mean
        values = {
            "effective_texture_scale_cm": (
                float(numerator / denominator) if denominator > 0 else float("nan")
            ),
        }
        values = _production_values(values, production_keys, "adaptive")
        records.extend(("adaptive", name, value) for name, value in values.items())
    return records


def frequency_records(
    layer: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    requested_scales = [
        f"wl{fixed_cm_scale_label(center_cm)}"
        for center_cm in FREQUENCY_WAVELENGTHS_CM
        if any(
            wants_feature(production_keys, f"wl{fixed_cm_scale_label(center_cm)}", name)
            for name in FREQUENCY_SCALE_FEATURES
        )
    ]
    adaptive_requested = _wants_scale(production_keys, "adaptive")
    if production_keys is not None and not requested_scales and not adaptive_requested:
        return []
    layer_f_full, support_mask = _mean_filled_layer(layer, valid_mask)
    bbox = _valid_bbox(support_mask)
    if bbox is None:
        layer_f = layer_f_full
        local_mask = np.zeros(layer_f.shape, dtype=bool)
    else:
        layer_f = layer_f_full[bbox]
        local_mask = support_mask[bbox]
    rows, cols = layer_f.shape
    fy = np.fft.fftshift(np.fft.fftfreq(rows))
    fx = np.fft.fftshift(np.fft.fftfreq(cols))
    freq_x, freq_y = np.meshgrid(fx, fy)
    radial_cycles_per_px = np.sqrt(freq_x**2 + freq_y**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        wavelength_px = 1.0 / radial_cycles_per_px
        wavelength_cm = wavelength_px * pixel_size_cm
    valid = np.isfinite(wavelength_px) & (radial_cycles_per_px > 0)
    valid &= wavelength_px >= 2.0
    needs_power = adaptive_requested or any(
        wants_feature(production_keys, scale, name)
        for scale in requested_scales
        for name in ("energy_fraction", "mean_power")
    )
    power = None
    total = float("nan")
    if needs_power:
        valid_values = layer_f[local_mask]
        valid_values = valid_values[np.isfinite(valid_values)]
        valid_mean = float(np.mean(valid_values)) if valid_values.size else float("nan")
        centered = (
            layer_f - valid_mean
            if np.isfinite(valid_mean)
            else np.full(layer_f.shape, np.nan, dtype=np.float32)
        )
        centered = np.nan_to_num(centered, nan=0.0).astype(np.float32)
        spectrum = np.fft.fftshift(np.fft.fft2(centered))
        power = np.abs(spectrum) ** 2
        total = float(np.sum(power[valid]))
    records: list[FeatureItem] = []
    for center_cm in FREQUENCY_WAVELENGTHS_CM:
        center_px = center_cm / pixel_size_cm
        low_cm = center_cm / math.sqrt(2.0)
        high_cm = center_cm * math.sqrt(2.0)
        low_px = low_cm / pixel_size_cm
        high_px = high_cm / pixel_size_cm
        scale = f"wl{fixed_cm_scale_label(center_cm)}"
        if production_keys is not None and not any(
            wants_feature(production_keys, scale, name)
            for name in ("energy_fraction", "mean_power", "bin_count")
        ):
            continue
        mask = (
            (wavelength_px >= low_px) & (wavelength_px < high_px) & valid
            if center_px >= 2.0
            else np.zeros_like(valid, dtype=bool)
        )
        selected = (
            power[mask] if power is not None else np.asarray([], dtype=np.float64)
        )
        fraction = (
            float(np.sum(selected) / total)
            if power is not None and total > 0 and selected.size
            else float("nan")
        )
        if wants_feature(production_keys, scale, "energy_fraction"):
            records.append((scale, "energy_fraction", fraction))
        if wants_feature(production_keys, scale, "mean_power"):
            records.append(
                (
                    scale,
                    "mean_power",
                    float(np.mean(selected)) if selected.size else float("nan"),
                )
            )
        if wants_feature(production_keys, scale, "bin_count"):
            records.append((scale, "bin_count", float(selected.size)))
    if adaptive_requested:
        if power is not None and total > 0 and np.any(valid):
            valid_power = power[valid]
            valid_wavelength = wavelength_cm[valid]
            peak_wavelength = float(valid_wavelength[np.argmax(valid_power)])
            energy_sum = float(np.sum(valid_power))
            energy_weighted = float(np.sum(valid_power * valid_wavelength) / energy_sum)
            probs = valid_power / energy_sum
        else:
            valid_power = None
            peak_wavelength = float("nan")
            energy_weighted = float("nan")
        values = {}
        if _wants(production_keys, "adaptive", "peak_wavelength_cm"):
            values["peak_wavelength_cm"] = peak_wavelength
        if _wants(production_keys, "adaptive", "energy_weighted_mean_wavelength_cm"):
            values["energy_weighted_mean_wavelength_cm"] = energy_weighted
        if _wants(production_keys, "adaptive", "spectral_entropy"):
            values["spectral_entropy"] = (
                entropy_from_probs(probs) if valid_power is not None else float("nan")
            )
        values = _production_values(values, production_keys, "adaptive")
        records.extend(("adaptive", name, value) for name, value in values.items())
    return records


def tamura_records(
    layer: np.ndarray,
    pixel_size_cm: float,
    valid_mask: np.ndarray | None = None,
    proof_artifacts: dict[str, np.ndarray] | None = None,
    artifact_prefix: str | None = None,
    production_keys: ProductionKeys = None,
) -> list[FeatureItem]:
    tamura_features = (
        "selected_scale_px_mean",
        "selected_scale_px_std",
        "selected_scale_px_min",
        "selected_scale_px_max",
        "selected_scale_px_median",
        "selected_scale_px_p25",
        "selected_scale_px_p75",
        "selected_scale_px_p95",
        "response_mean",
        "response_std",
        "response_min",
        "response_max",
        "response_median",
        "response_p25",
        "response_p75",
        "response_p95",
        "dominant_scale_px",
        "dominant_scale_fraction",
        *(
            f"scale_{int(candidate_px):02d}px_fraction"
            for candidate_px in TAMURA_CANDIDATE_SCALES_PX
        ),
        *(
            f"scale_{int(candidate_px):02d}px_px"
            for candidate_px in TAMURA_CANDIDATE_SCALES_PX
        ),
    )
    requested = {
        name for name in tamura_features if _wants(production_keys, "adaptive", name)
    }
    if production_keys is not None and not requested:
        return []
    layer_f, support_mask = _mean_filled_layer(layer, valid_mask)
    candidates_px = TAMURA_CANDIDATE_SCALES_PX
    scale_pairs = []
    max_supported_px = max(0, min(layer.shape) // 2 - 1)
    for candidate_px in candidates_px:
        px = int(candidate_px)
        if px < 1 or px > max_supported_px:
            continue
        scale_pairs.append((float(candidate_px), px))
    candidate_px_by_scale = {
        candidate_px: (
            candidate_px if 1 <= candidate_px <= max_supported_px else float("nan")
        )
        for candidate_px in candidates_px
    }
    if not scale_pairs:
        missing = {
            "selected_scale_px_mean",
            "selected_scale_px_std",
            "selected_scale_px_min",
            "selected_scale_px_max",
            "selected_scale_px_median",
            "selected_scale_px_p25",
            "selected_scale_px_p75",
            "selected_scale_px_p95",
            "response_mean",
            "response_std",
            "response_min",
            "response_max",
            "response_median",
            "response_p25",
            "response_p75",
            "response_p95",
            "dominant_scale_px",
            "dominant_scale_fraction",
        }
        for candidate_px in candidates_px:
            missing.add(f"scale_{int(candidate_px):02d}px_fraction")
            missing.add(f"scale_{int(candidate_px):02d}px_px")
        missing = {
            name for name in missing if _wants(production_keys, "adaptive", name)
        }
        return [("adaptive", name, float("nan")) for name in sorted(missing)]
    responses = []
    response_masks = []
    for _scale_cm, scale_px in scale_pairs:
        blur = cv2.blur(layer_f, (scale_px, scale_px))
        blur_support = support_eroded_summary_mask(
            support_mask, layer.shape, radius_px=max(1, scale_px // 2)
        )
        response, response_mask = _bounded_tamura_response(blur, blur_support, scale_px)
        responses.append(response)
        response_masks.append(response_mask)
    stack = np.stack(responses, axis=0)
    valid_stack = np.stack(response_masks, axis=0)
    stack_for_argmax = np.where(valid_stack, stack, -np.inf)
    best_idx = np.argmax(stack_for_argmax, axis=0)
    scale_values = np.asarray(
        [scale_px for scale_px, _px in scale_pairs], dtype=np.float32
    )
    selected_scale = np.take(scale_values, best_idx)
    any_valid = np.any(valid_stack, axis=0)
    max_response = np.max(stack_for_argmax, axis=0)
    max_response[~any_valid] = np.nan
    if proof_artifacts is not None and artifact_prefix is not None:
        proof_artifacts[f"{artifact_prefix}_selected_scale"] = selected_scale.copy()
    selected_scale_valid = selected_scale[any_valid]
    max_response_valid = selected_finite_values(max_response, any_valid)
    if selected_scale_valid.size == 0 or max_response_valid.size == 0:
        out = {name: float("nan") for name in requested}
        out = _production_values(out, production_keys, "adaptive")
        return [("adaptive", name, value) for name, value in out.items()]

    values, counts = np.unique(selected_scale_valid, return_counts=True)
    fractions = {
        float(value): float(count / counts.sum())
        for value, count in zip(values, counts)
    }
    out = {}
    if "selected_scale_px_mean" in requested:
        out["selected_scale_px_mean"] = float(np.mean(selected_scale_valid))
    if "selected_scale_px_std" in requested:
        out["selected_scale_px_std"] = float(np.std(selected_scale_valid))
    if "selected_scale_px_min" in requested:
        out["selected_scale_px_min"] = float(np.min(selected_scale_valid))
    if "selected_scale_px_max" in requested:
        out["selected_scale_px_max"] = float(np.max(selected_scale_valid))
    if "selected_scale_px_median" in requested:
        out["selected_scale_px_median"] = float(np.median(selected_scale_valid))
    if "selected_scale_px_p25" in requested:
        out["selected_scale_px_p25"] = float(np.percentile(selected_scale_valid, 25))
    if "selected_scale_px_p75" in requested:
        out["selected_scale_px_p75"] = float(np.percentile(selected_scale_valid, 75))
    if "selected_scale_px_p95" in requested:
        out["selected_scale_px_p95"] = float(np.percentile(selected_scale_valid, 95))
    if "response_mean" in requested:
        out["response_mean"] = float(np.mean(max_response_valid))
    if "response_std" in requested:
        out["response_std"] = float(np.std(max_response_valid))
    if "response_min" in requested:
        out["response_min"] = float(np.min(max_response_valid))
    if "response_max" in requested:
        out["response_max"] = float(np.max(max_response_valid))
    if "response_median" in requested:
        out["response_median"] = float(np.median(max_response_valid))
    if "response_p25" in requested:
        out["response_p25"] = float(np.percentile(max_response_valid, 25))
    if "response_p75" in requested:
        out["response_p75"] = float(np.percentile(max_response_valid, 75))
    if "response_p95" in requested:
        out["response_p95"] = float(np.percentile(max_response_valid, 95))
    if "dominant_scale_px" in requested or "dominant_scale_fraction" in requested:
        dominant_scale = max(fractions, key=fractions.get)
        if "dominant_scale_px" in requested:
            out["dominant_scale_px"] = float(dominant_scale)
        if "dominant_scale_fraction" in requested:
            out["dominant_scale_fraction"] = float(fractions[dominant_scale])
    for candidate_px in candidates_px:
        key = f"scale_{int(candidate_px):02d}px"
        if f"{key}_fraction" in requested:
            out[f"{key}_fraction"] = fractions.get(float(np.float32(candidate_px)), 0.0)
        if f"{key}_px" in requested:
            out[f"{key}_px"] = float(
                candidate_px_by_scale.get(candidate_px, float("nan"))
            )
    out = _production_values(out, production_keys, "adaptive")
    return [("adaptive", name, value) for name, value in out.items()]
