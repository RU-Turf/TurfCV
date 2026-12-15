"""RGB and multispectral index feature measurements."""

from __future__ import annotations

import logging
from typing import Dict

import cv2
import numpy as np

from .common import (
    RequestedFeatures,
    compute_distribution_summary,
    compute_otsu_metrics,
    hsv_circular_components,
)

MS_BAND_NAMES = ("G", "R", "RE", "NIR")
logger = logging.getLogger(__name__)


def _safe_div(numerator: float, denominator: float) -> float:
    if abs(denominator) <= 1e-6:
        return float("nan")
    return float(numerator / denominator)


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.true_divide(numerator, denominator)
        result[~np.isfinite(result)] = np.nan
    return result


def _finite_mean(values: np.ndarray) -> float:
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return float("nan")
    return float(np.mean(flat))


def _apply_rgb_valid_mask(
    values: np.ndarray, valid_mask: np.ndarray | None
) -> np.ndarray:
    if valid_mask is None:
        return values
    return np.where(valid_mask, values, np.nan)


def compute_rgb_index_features(
    image: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    proof_artifacts: dict[str, np.ndarray] | None = None,
    selected_features: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    """Compute vegetation/greenness indices for an OpenCV BGR image."""

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "RGB index features require an OpenCV BGR image with three channels."
        )
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != image.shape[:2]:
            raise ValueError("valid_mask must match the RGB image height and width.")

    selection = RequestedFeatures.from_optional(selected_features)

    def wants(name: str) -> bool:
        return selection.wants(name)

    def requested_suffixes(prefix: str) -> frozenset[str] | None:
        return selection.suffixes(prefix)

    eps = 1e-6
    rgb: np.ndarray | None = None
    hsv: np.ndarray | None = None
    lab: np.ndarray | None = None

    def get_rgb() -> np.ndarray:
        nonlocal rgb
        if rgb is None:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        return rgb

    def get_hsv() -> np.ndarray:
        nonlocal hsv
        if hsv is None:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        return hsv

    def get_lab() -> np.ndarray:
        nonlocal lab
        if lab is None:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        return lab

    rgb_channels: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    hsv_channels: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    lab_channels: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    hue_components: dict[str, np.ndarray] | None = None

    def get_rgb_channels() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal rgb_channels
        if rgb_channels is None:
            rgb_channels = tuple(get_rgb()[:, :, i] for i in range(3))  # type: ignore[assignment]
        return rgb_channels

    def get_hsv_channels() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal hsv_channels
        if hsv_channels is None:
            hsv_channels = tuple(get_hsv()[:, :, i] for i in range(3))  # type: ignore[assignment]
        return hsv_channels

    def get_lab_channels() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal lab_channels
        if lab_channels is None:
            lab_channels = tuple(get_lab()[:, :, i] for i in range(3))  # type: ignore[assignment]
        return lab_channels

    def get_hue_components() -> dict[str, np.ndarray]:
        nonlocal hue_components
        if hue_components is None:
            hue_components = hsv_circular_components(get_hsv())
        return hue_components

    def rgb_sum_components() -> (
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ):
        r, g, b = get_rgb_channels()
        rgb_sum = r + g + b + eps
        return r, g, b, r / rgb_sum, g / rgb_sum, b / rgb_sum

    def exg_map() -> np.ndarray:
        r, g, b = get_rgb_channels()
        return 2 * g - r - b

    def exr_map() -> np.ndarray:
        _r, _g, _b, norm_r, norm_g, _norm_b = rgb_sum_components()
        return 1.4 * norm_r - norm_g

    def exg_chromatic_map() -> np.ndarray:
        _r, _g, _b, norm_r, norm_g, norm_b = rgb_sum_components()
        return 2 * norm_g - norm_r - norm_b

    index_builders = {
        "tgi": lambda: -0.5
        * (
            (0.75 * (get_rgb_channels()[1] - get_rgb_channels()[0]))
            - (0.47 * (get_rgb_channels()[0] - get_rgb_channels()[2]))
        ),
        "exg": exg_map,
        "exg_chromatic": exg_chromatic_map,
        "exr": exr_map,
        "exb": lambda: 1.4 * rgb_sum_components()[5] - rgb_sum_components()[4],
        "exr_raw": lambda: 1.4 * get_rgb_channels()[0] - get_rgb_channels()[1],
        "exb_raw": lambda: 1.4 * get_rgb_channels()[2] - get_rgb_channels()[1],
        "gcc": lambda: get_rgb_channels()[1]
        / (get_rgb_channels()[0] + get_rgb_channels()[1] + get_rgb_channels()[2] + eps),
        "gli": lambda: (
            2 * get_rgb_channels()[1] - get_rgb_channels()[0] - get_rgb_channels()[2]
        )
        / (
            2 * get_rgb_channels()[1]
            + get_rgb_channels()[0]
            + get_rgb_channels()[2]
            + eps
        ),
        "mg_rvi": lambda: ((get_rgb_channels()[1] ** 2) - (get_rgb_channels()[0] ** 2))
        / ((get_rgb_channels()[1] ** 2) + (get_rgb_channels()[0] ** 2) + eps),
        "rgbvi": lambda: (
            get_rgb_channels()[1] ** 2 - get_rgb_channels()[2] * get_rgb_channels()[0]
        )
        / (
            get_rgb_channels()[1] ** 2
            + get_rgb_channels()[2] * get_rgb_channels()[0]
            + eps
        ),
        "ratio_g_r": lambda: get_rgb_channels()[1] / (get_rgb_channels()[0] + eps),
        "ratio_g_b": lambda: get_rgb_channels()[1] / (get_rgb_channels()[2] + eps),
        "ratio_r_g": lambda: get_rgb_channels()[0] / (get_rgb_channels()[1] + eps),
        "ratio_b_r": lambda: get_rgb_channels()[2] / (get_rgb_channels()[0] + eps),
        "diff_g_r": lambda: get_rgb_channels()[1] - get_rgb_channels()[0],
        "diff_g_b": lambda: get_rgb_channels()[1] - get_rgb_channels()[2],
        "diff_b_r": lambda: get_rgb_channels()[2] - get_rgb_channels()[0],
        "ngrd": lambda: (get_rgb_channels()[1] - get_rgb_channels()[0])
        / (get_rgb_channels()[1] + get_rgb_channels()[0] + eps),
        "nbrd": lambda: (get_rgb_channels()[2] - get_rgb_channels()[0])
        / (get_rgb_channels()[2] + get_rgb_channels()[0] + eps),
        "ngbd": lambda: (get_rgb_channels()[1] - get_rgb_channels()[2])
        / (get_rgb_channels()[1] + get_rgb_channels()[2] + eps),
        "hsv_s_over_v": lambda: _safe_divide(
            get_hsv_channels()[1], get_hsv_channels()[2]
        ),
        "hsv_v_over_s": lambda: _safe_divide(
            get_hsv_channels()[2], get_hsv_channels()[1]
        ),
        "hsv_sv_product": lambda: get_hsv_channels()[1] * get_hsv_channels()[2],
        "hsv_vs_diff": lambda: get_hsv_channels()[2] - get_hsv_channels()[1],
        "hsv_nvsd": lambda: (get_hsv_channels()[2] - get_hsv_channels()[1])
        / (get_hsv_channels()[2] + get_hsv_channels()[1] + eps),
        "hue_sat_cos": lambda: get_hue_components()["hue_sat_cos"],
        "hue_sat_sin": lambda: get_hue_components()["hue_sat_sin"],
        "lab_a_over_l": lambda: _safe_divide(
            get_lab_channels()[1], get_lab_channels()[0]
        ),
        "lab_b_over_l": lambda: _safe_divide(
            get_lab_channels()[2], get_lab_channels()[0]
        ),
        "lab_a_over_b": lambda: _safe_divide(
            get_lab_channels()[1], get_lab_channels()[2]
        ),
        "lab_b_over_a": lambda: _safe_divide(
            get_lab_channels()[2], get_lab_channels()[1]
        ),
        "lab_l_over_a": lambda: _safe_divide(
            get_lab_channels()[0], get_lab_channels()[1]
        ),
        "lab_l_over_b": lambda: _safe_divide(
            get_lab_channels()[0], get_lab_channels()[2]
        ),
        "lab_a_minus_l": lambda: get_lab_channels()[1] - get_lab_channels()[0],
        "lab_b_minus_l": lambda: get_lab_channels()[2] - get_lab_channels()[0],
        "lab_b_minus_a": lambda: get_lab_channels()[2] - get_lab_channels()[1],
        "lab_nald": lambda: (get_lab_channels()[1] - get_lab_channels()[0])
        / (get_lab_channels()[1] + get_lab_channels()[0] + eps),
        "lab_nbld": lambda: (get_lab_channels()[2] - get_lab_channels()[0])
        / (get_lab_channels()[2] + get_lab_channels()[0] + eps),
        "lab_nbad": lambda: (get_lab_channels()[2] - get_lab_channels()[1])
        / (get_lab_channels()[2] + get_lab_channels()[1] + eps),
        "lab_a_times_l": lambda: get_lab_channels()[1] * get_lab_channels()[0],
        "lab_b_times_a": lambda: get_lab_channels()[2] * get_lab_channels()[1],
        "exgr": lambda: exg_map() - exr_map(),
        "exgr_chromatic": lambda: exg_chromatic_map() - exr_map(),
        "exgr_raw": lambda: exg_map()
        - (1.4 * get_rgb_channels()[0] - get_rgb_channels()[1]),
    }

    logger.debug("Computing RGB index maps and mean-channel nonlinear indices.")
    requested_indices = (
        set(index_builders)
        if selection.all
        else {name for name in index_builders if selection.wants_prefix(f"idx_{name}_")}
    )
    if proof_artifacts is not None:
        proof_artifacts["rgb_index_excess_green"] = _apply_rgb_valid_mask(
            exg_map(), valid_mask
        )

    features: Dict[str, float] = {}

    for name in requested_indices:
        prefix = f"idx_{name}"
        if not selection.wants_prefix(f"{prefix}_"):
            continue
        values = index_builders[name]()
        values = _apply_rgb_valid_mask(values, valid_mask)
        features.update(
            {
                key: value
                for key, value in compute_distribution_summary(
                    values,
                    prefix,
                    selected_metrics=requested_suffixes(prefix),
                ).items()
                if wants(key)
            }
        )
        if wants(f"{prefix}_otsu_threshold") or wants(
            f"{prefix}_otsu_foreground_fraction"
        ):
            features.update(
                {
                    key: value
                    for key, value in compute_otsu_metrics(
                        values, prefix=prefix
                    ).items()
                    if wants(key)
                }
            )

    if selection.wants_prefix("idx_mean_channel_"):
        rgb_means: tuple[float, float, float] | None = None
        hsv_means: tuple[float, float] | None = None
        lab_means: tuple[float, float, float] | None = None

        def get_rgb_means() -> tuple[float, float, float]:
            nonlocal rgb_means
            if rgb_means is None:
                rgb_array = get_rgb()
                rgb_means = tuple(
                    _finite_mean(_apply_rgb_valid_mask(rgb_array[:, :, i], valid_mask))
                    for i in range(3)
                )  # type: ignore[assignment]
            return rgb_means

        def get_hsv_means() -> tuple[float, float]:
            nonlocal hsv_means
            if hsv_means is None:
                hsv_array = get_hsv()
                hsv_means = tuple(
                    _finite_mean(_apply_rgb_valid_mask(hsv_array[:, :, i], valid_mask))
                    for i in (1, 2)
                )  # type: ignore[assignment]
            return hsv_means

        def get_lab_means() -> tuple[float, float, float]:
            nonlocal lab_means
            if lab_means is None:
                lab_array = get_lab()
                lab_means = tuple(
                    _finite_mean(_apply_rgb_valid_mask(lab_array[:, :, i], valid_mask))
                    for i in range(3)
                )  # type: ignore[assignment]
            return lab_means

        def mean_norms() -> tuple[float, float, float, float, float, float]:
            mean_r, mean_g, mean_b = get_rgb_means()
            mean_sum = mean_r + mean_g + mean_b + eps
            return (
                mean_r,
                mean_g,
                mean_b,
                mean_r / mean_sum,
                mean_g / mean_sum,
                mean_b / mean_sum,
            )

        def mean_channel_exg() -> float:
            mean_r, mean_g, mean_b = get_rgb_means()
            return float(2 * mean_g - mean_r - mean_b)

        def mean_channel_exr() -> float:
            _mean_r, _mean_g, _mean_b, mean_norm_r, mean_norm_g, _mean_norm_b = (
                mean_norms()
            )
            return float(1.4 * mean_norm_r - mean_norm_g)

        def mean_channel_exg_chromatic() -> float:
            _mean_r, _mean_g, _mean_b, mean_norm_r, mean_norm_g, mean_norm_b = (
                mean_norms()
            )
            return float(2 * mean_norm_g - mean_norm_r - mean_norm_b)

        mean_channel_builders = {
            "exg_chromatic": mean_channel_exg_chromatic,
            "exr": mean_channel_exr,
            "exb": lambda: float(1.4 * mean_norms()[5] - mean_norms()[4]),
            "exr_raw": lambda: float(1.4 * get_rgb_means()[0] - get_rgb_means()[1]),
            "exb_raw": lambda: float(1.4 * get_rgb_means()[2] - get_rgb_means()[1]),
            "gcc": lambda: float(
                get_rgb_means()[1]
                / (get_rgb_means()[0] + get_rgb_means()[1] + get_rgb_means()[2] + eps)
            ),
            "gli": lambda: float(
                (2 * get_rgb_means()[1] - get_rgb_means()[0] - get_rgb_means()[2])
                / (
                    2 * get_rgb_means()[1]
                    + get_rgb_means()[0]
                    + get_rgb_means()[2]
                    + eps
                )
            ),
            "mg_rvi": lambda: float(
                ((get_rgb_means()[1] ** 2) - (get_rgb_means()[0] ** 2))
                / ((get_rgb_means()[1] ** 2) + (get_rgb_means()[0] ** 2) + eps)
            ),
            "rgbvi": lambda: float(
                (get_rgb_means()[1] ** 2 - get_rgb_means()[2] * get_rgb_means()[0])
                / (
                    get_rgb_means()[1] ** 2
                    + get_rgb_means()[2] * get_rgb_means()[0]
                    + eps
                )
            ),
            "ratio_g_r": lambda: float(get_rgb_means()[1] / (get_rgb_means()[0] + eps)),
            "ratio_g_b": lambda: float(get_rgb_means()[1] / (get_rgb_means()[2] + eps)),
            "ratio_r_g": lambda: float(get_rgb_means()[0] / (get_rgb_means()[1] + eps)),
            "ratio_b_r": lambda: float(get_rgb_means()[2] / (get_rgb_means()[0] + eps)),
            "ngrd": lambda: float(
                (get_rgb_means()[1] - get_rgb_means()[0])
                / (get_rgb_means()[1] + get_rgb_means()[0] + eps)
            ),
            "nbrd": lambda: float(
                (get_rgb_means()[2] - get_rgb_means()[0])
                / (get_rgb_means()[2] + get_rgb_means()[0] + eps)
            ),
            "ngbd": lambda: float(
                (get_rgb_means()[1] - get_rgb_means()[2])
                / (get_rgb_means()[1] + get_rgb_means()[2] + eps)
            ),
            "hsv_s_over_v": lambda: _safe_div(get_hsv_means()[0], get_hsv_means()[1]),
            "hsv_v_over_s": lambda: _safe_div(get_hsv_means()[1], get_hsv_means()[0]),
            "hsv_sv_product": lambda: float(get_hsv_means()[0] * get_hsv_means()[1]),
            "hsv_nvsd": lambda: float(
                (get_hsv_means()[1] - get_hsv_means()[0])
                / (get_hsv_means()[1] + get_hsv_means()[0] + eps)
            ),
            "lab_a_over_l": lambda: _safe_div(get_lab_means()[1], get_lab_means()[0]),
            "lab_b_over_l": lambda: _safe_div(get_lab_means()[2], get_lab_means()[0]),
            "lab_a_over_b": lambda: _safe_div(get_lab_means()[1], get_lab_means()[2]),
            "lab_b_over_a": lambda: _safe_div(get_lab_means()[2], get_lab_means()[1]),
            "lab_l_over_a": lambda: _safe_div(get_lab_means()[0], get_lab_means()[1]),
            "lab_l_over_b": lambda: _safe_div(get_lab_means()[0], get_lab_means()[2]),
            "lab_nald": lambda: float(
                (get_lab_means()[1] - get_lab_means()[0])
                / (get_lab_means()[1] + get_lab_means()[0] + eps)
            ),
            "lab_nbld": lambda: float(
                (get_lab_means()[2] - get_lab_means()[0])
                / (get_lab_means()[2] + get_lab_means()[0] + eps)
            ),
            "lab_nbad": lambda: float(
                (get_lab_means()[2] - get_lab_means()[1])
                / (get_lab_means()[2] + get_lab_means()[1] + eps)
            ),
            "lab_a_times_l": lambda: float(get_lab_means()[1] * get_lab_means()[0]),
            "lab_b_times_a": lambda: float(get_lab_means()[2] * get_lab_means()[1]),
            "exgr": lambda: float(mean_channel_exg() - mean_channel_exr()),
            "exgr_chromatic": lambda: float(
                mean_channel_exg_chromatic() - mean_channel_exr()
            ),
            "exgr_raw": lambda: float(
                mean_channel_exg() - (1.4 * get_rgb_means()[0] - get_rgb_means()[1])
            ),
        }
        for name, builder in mean_channel_builders.items():
            key = f"idx_mean_channel_{name}"
            if wants(key):
                features[key] = builder()
    if selection.wants_prefix("dgci_"):
        dgci_map = _dgci_from_hsv(get_hsv())
        if proof_artifacts is not None:
            proof_artifacts["rgb_index_dgci"] = _apply_rgb_valid_mask(
                dgci_map, valid_mask
            )
        features.update(
            {
                key: value
                for key, value in _compute_dgci_features_from_map(
                    dgci_map,
                    valid_mask=valid_mask,
                    selected_metrics=requested_suffixes("dgci"),
                ).items()
                if wants(key)
            }
        )

    logger.debug("RGB indices computed.")
    return features


def _dgci_from_hsv(hsv: np.ndarray) -> np.ndarray:
    hue = hsv[:, :, 0].astype(np.float32) * 2
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0
    value = hsv[:, :, 2].astype(np.float32) / 255.0
    return ((hue - 60.0) / 60.0 + (1.0 - saturation) + (1.0 - value)) / 3.0


def compute_dgci_map(image: np.ndarray) -> np.ndarray:
    """Return the DGCI map for an OpenCV BGR image."""

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return _dgci_from_hsv(hsv)


def _compute_dgci_features_from_map(
    dgci: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    selected_metrics: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    flattened = dgci[valid_mask] if valid_mask is not None else dgci.reshape(-1)
    flattened = flattened[np.isfinite(flattened)]
    selection = RequestedFeatures.from_optional(selected_metrics)
    features = compute_distribution_summary(
        flattened, prefix="dgci", selected_metrics=selection.keys
    )
    otsu_metrics = ("otsu_threshold", "otsu_foreground_fraction")
    if selection.all or any(selection.wants(metric) for metric in otsu_metrics):
        features.update(
            {
                key: value
                for key, value in compute_otsu_metrics(flattened, prefix="dgci").items()
                if selection.wants(key.removeprefix("dgci_"))
            }
        )
    if "dgci_mean" in features:
        logger.debug("DGCI features computed. Mean=%.4f", features["dgci_mean"])
    return features


def _safe_divide_scalar(numerator: float, denominator: float) -> float:
    if (
        not np.isfinite(numerator)
        or not np.isfinite(denominator)
        or abs(denominator) <= 1e-6
    ):
        return float("nan")
    return float(numerator / denominator)


def _apply_ms_valid_mask(
    image: np.ndarray, valid_mask: np.ndarray | None
) -> np.ndarray:
    if valid_mask is None:
        return image
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if valid_mask.shape != image.shape[:2]:
        raise ValueError(
            "valid_mask must match the multispectral image height and width."
        )
    return np.where(valid_mask[:, :, None], image, np.nan).astype(np.float32)


def compute_ms_index_features(
    image: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    proof_artifacts: dict[str, np.ndarray] | None = None,
    selected_features: set[str] | frozenset[str] | None = None,
) -> Dict[str, float]:
    """Compute multispectral indices for G, R, RE, NIR input and summarize them."""

    if image.ndim != 3 or image.shape[2] != len(MS_BAND_NAMES):
        raise ValueError("Expected multispectral image with four bands (G,R,RE,NIR).")
    analysis_image = _apply_ms_valid_mask(
        image.astype(np.float32, copy=False), valid_mask
    )
    selection = RequestedFeatures.from_optional(selected_features)

    def wants(name: str) -> bool:
        return selection.wants(name)

    def requested_suffixes(prefix: str) -> frozenset[str] | None:
        return selection.suffixes(prefix)

    g = analysis_image[:, :, 0]
    r = analysis_image[:, :, 1]
    re = analysis_image[:, :, 2]
    nir = analysis_image[:, :, 3]
    if proof_artifacts is not None:
        proof_artifacts["ms_band_nir"] = nir
        proof_artifacts["ms_band_red_edge"] = re

    candidate_builders = {
        "ndvi": lambda: _safe_divide(nir - r, nir + r),
        "ndre": lambda: _safe_divide(nir - re, nir + re),
        "gndvi": lambda: _safe_divide(nir - g, nir + g),
        "ndg_re": lambda: _safe_divide(g - re, g + re),
        "ndr_re": lambda: _safe_divide(r - re, r + re),
        "ci_red_edge": lambda: _safe_divide(nir, re) - 1.0,
        "savi": lambda: _safe_divide(1.5 * (nir - r), nir + r + 0.5),
        "osavi": lambda: _safe_divide(nir - r, nir + r + 0.16),
        "osavi_gain": lambda: 1.16 * _safe_divide(nir - r, nir + r + 0.16),
        "mtci": lambda: _safe_divide(nir - re, re - r),
        "evi2": lambda: 2.5 * _safe_divide(nir - r, nir + 2.4 * r + 1.0),
        "ndwi": lambda: _safe_divide(g - nir, g + nir),
        "re_minus_g": lambda: re.astype(np.float32) - g.astype(np.float32),
        "nir_minus_r": lambda: nir.astype(np.float32) - r.astype(np.float32),
        "ratio_nir_r": lambda: _safe_divide(nir, r),
        "ratio_nir_g": lambda: _safe_divide(nir, g),
        "ratio_nir_re": lambda: _safe_divide(nir, re),
        "ratio_re_r": lambda: _safe_divide(re, r),
        "ratio_re_g": lambda: _safe_divide(re, g),
        "ratio_g_r": lambda: _safe_divide(g, r),
    }
    requested_indices = (
        set(candidate_builders)
        if selection.all
        else {name for name in candidate_builders if selection.wants_prefix(f"{name}_")}
    )
    indices = {name: candidate_builders[name]() for name in requested_indices}
    if proof_artifacts is not None:
        proof_artifacts["ms_index_evi2"] = candidate_builders["evi2"]()
        proof_artifacts["ms_index_ndre"] = candidate_builders["ndre"]()
        proof_artifacts["ms_index_ndvi"] = candidate_builders["ndvi"]()

    features: Dict[str, float] = {}
    for name, values in indices.items():
        if not selection.wants_prefix(f"{name}_"):
            continue
        features.update(
            {
                key: value
                for key, value in compute_distribution_summary(
                    values,
                    name,
                    selected_metrics=requested_suffixes(name),
                ).items()
                if wants(key)
            }
        )
        if wants(f"{name}_otsu_threshold") or wants(f"{name}_otsu_foreground_fraction"):
            features.update(
                {
                    key: value
                    for key, value in compute_otsu_metrics(values, prefix=name).items()
                    if wants(key)
                }
            )

    if selection.wants_prefix("mean_band_"):
        mean_g = _finite_mean(g)
        mean_r = _finite_mean(r)
        mean_re = _finite_mean(re)
        mean_nir = _finite_mean(nir)
        mean_band_builders = {
            "mean_band_ndvi": lambda: _safe_divide_scalar(
                mean_nir - mean_r, mean_nir + mean_r
            ),
            "mean_band_ndre": lambda: _safe_divide_scalar(
                mean_nir - mean_re, mean_nir + mean_re
            ),
            "mean_band_gndvi": lambda: _safe_divide_scalar(
                mean_nir - mean_g, mean_nir + mean_g
            ),
            "mean_band_ndg_re": lambda: _safe_divide_scalar(
                mean_g - mean_re, mean_g + mean_re
            ),
            "mean_band_ndr_re": lambda: _safe_divide_scalar(
                mean_r - mean_re, mean_r + mean_re
            ),
            "mean_band_ci_red_edge": lambda: _safe_divide_scalar(mean_nir, mean_re)
            - 1.0,
            "mean_band_savi": lambda: _safe_divide_scalar(
                1.5 * (mean_nir - mean_r), mean_nir + mean_r + 0.5
            ),
            "mean_band_osavi": lambda: _safe_divide_scalar(
                mean_nir - mean_r, mean_nir + mean_r + 0.16
            ),
            "mean_band_osavi_gain": lambda: 1.16
            * _safe_divide_scalar(mean_nir - mean_r, mean_nir + mean_r + 0.16),
            "mean_band_mtci": lambda: _safe_divide_scalar(
                mean_nir - mean_re, mean_re - mean_r
            ),
            "mean_band_evi2": lambda: 2.5
            * _safe_divide_scalar(mean_nir - mean_r, mean_nir + 2.4 * mean_r + 1.0),
            "mean_band_ndwi": lambda: _safe_divide_scalar(
                mean_g - mean_nir, mean_g + mean_nir
            ),
            "mean_band_ratio_nir_r": lambda: _safe_divide_scalar(mean_nir, mean_r),
            "mean_band_ratio_nir_g": lambda: _safe_divide_scalar(mean_nir, mean_g),
            "mean_band_ratio_nir_re": lambda: _safe_divide_scalar(mean_nir, mean_re),
            "mean_band_ratio_re_r": lambda: _safe_divide_scalar(mean_re, mean_r),
            "mean_band_ratio_re_g": lambda: _safe_divide_scalar(mean_re, mean_g),
            "mean_band_ratio_g_r": lambda: _safe_divide_scalar(mean_g, mean_r),
        }
        for key, builder in mean_band_builders.items():
            if wants(key):
                features[key] = builder()
    return features


__all__ = [
    "compute_dgci_map",
    "compute_ms_index_features",
    "compute_rgb_index_features",
]
