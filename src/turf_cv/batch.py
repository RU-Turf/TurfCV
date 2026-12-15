"""Batch feature row collection for TurfCV inputs."""

from __future__ import annotations

import logging
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import cv2
import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from .extraction import compute_ms_feature_row, compute_rgb_feature_row
from .inputs import (
    GsdResolution,
    UnknownImageTypeError,
    ValidationResult,
    classify_image_type,
    load_ms_image,
    load_rgb_image,
    resolve_gsd,
    validate_ms_image,
    validate_rgb_image,
)
from .proofs import write_proof_collage

RGB_IMAGE_SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RASTER_IMAGE_SUFFIXES = {".tif", ".tiff"}


@dataclass(frozen=True)
class ResolvedInputs:
    rgb_paths: list[Path]
    ms_paths: list[Path]
    validation_failure_rows: list[dict[str, Any]]
    validation_failure_feature_rows: list[dict[str, Any]]


def _add_image_metadata(
    row: Dict, path: Path, *, sensor: str, gsd: GsdResolution | None = None
) -> None:
    prefix = f"metadata_{sensor}_"
    row[f"{prefix}image_path"] = str(path)
    row[f"{prefix}image_name"] = path.name
    row[f"{prefix}image_extension"] = path.suffix.lower()
    try:
        with rasterio.open(path) as src:
            gsd_x = float(abs(src.transform.a))
            gsd_y = float(abs(src.transform.e))
            row[f"{prefix}image_resolution_x"] = gsd_x
            row[f"{prefix}image_resolution_y"] = gsd_y
            row[f"{prefix}image_gsd_x"] = gsd_x
            row[f"{prefix}image_gsd_y"] = gsd_y
            row[f"{prefix}image_gsd_mean"] = float((gsd_x + gsd_y) / 2.0)
    except Exception:
        row[f"{prefix}image_resolution_x"] = float("nan")
        row[f"{prefix}image_resolution_y"] = float("nan")
        row[f"{prefix}image_gsd_x"] = float("nan")
        row[f"{prefix}image_gsd_y"] = float("nan")
        row[f"{prefix}image_gsd_mean"] = float("nan")
    if gsd is not None:
        row[f"{prefix}gsd_cm_per_px"] = (
            float("nan") if gsd.cm_per_px is None else gsd.cm_per_px
        )
        row[f"{prefix}gsd_source"] = gsd.source
        if gsd.warning:
            row[f"{prefix}gsd_warning"] = gsd.warning


def _add_ms_radiometry_metadata(row: Dict, meta: Dict) -> None:
    for name in (
        "radiometry_units",
        "radiometry_scale",
        "radiometry_status",
        "radiometry_warning",
        "radiometry_input_min",
        "radiometry_input_max",
        "radiometry_loaded_min",
        "radiometry_loaded_max",
    ):
        row[f"metadata_ms_{name}"] = meta.get(name)


def collect_rgb_feature_rows(
    paths: Iterable[Path],
    config: Dict,
    *,
    preprocessed_output_dir: Path | None = None,
    proof_output_dir: Path | None = None,
    preprocess_only: bool = False,
    fail_fast: bool = False,
    workers: int = 1,
    phase_label: str = "RGB extraction",
) -> Tuple[List[Dict], List[Dict]]:
    rows: List[Dict] = []
    failures: List[Dict] = []
    logger = logging.getLogger(__name__)
    jobs = [
        (
            path,
            config,
            preprocessed_output_dir,
            proof_output_dir,
            preprocess_only,
            fail_fast,
        )
        for path in paths
    ]
    results = _run_jobs(
        _process_rgb_path, jobs, workers=workers, phase_label=phase_label, sensor="RGB"
    )
    for result in results:
        if result["ok"]:
            row = result.get("row")
            if row is not None:
                rows.append(row)
        else:
            failure = result["failure"]
            logger.error(
                "Skipping RGB image %s after processing error: %s",
                failure["file_name"],
                failure["error_message"],
            )
            failures.append(failure)
            rows.append(result["row"])
    return rows, failures


def collect_ms_feature_rows(
    paths: Iterable[Path],
    config: Dict,
    *,
    preprocessed_output_dir: Path | None = None,
    pseudocolor_preprocessed_output_dir: Path | None = None,
    proof_output_dir: Path | None = None,
    preprocess_only: bool = False,
    fail_fast: bool = False,
    workers: int = 1,
    phase_label: str = "MS extraction",
) -> Tuple[List[Dict], List[Dict]]:
    rows: List[Dict] = []
    failures: List[Dict] = []
    logger = logging.getLogger(__name__)
    jobs = [
        (
            path,
            config,
            preprocessed_output_dir,
            pseudocolor_preprocessed_output_dir,
            proof_output_dir,
            preprocess_only,
            fail_fast,
        )
        for path in paths
    ]
    results = _run_jobs(
        _process_ms_path, jobs, workers=workers, phase_label=phase_label, sensor="MS"
    )
    for result in results:
        if result["ok"]:
            row = result.get("row")
            if row is not None:
                rows.append(row)
        else:
            failure = result["failure"]
            logger.error(
                "Skipping MS image %s after processing error: %s",
                failure["file_name"],
                failure["error_message"],
            )
            failures.append(failure)
            rows.append(result["row"])
    return rows, failures


def _progress_interval(total: int) -> int:
    if total <= 50:
        return 1
    if total <= 500:
        return 25
    if total <= 5_000:
        return 100
    return 250


def _format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {remainder}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m {remainder}s"


def _format_eta(elapsed: float, completed: int, total: int) -> str:
    if completed <= 0:
        return "unknown"
    remaining = max(total - completed, 0)
    return _format_elapsed((elapsed / completed) * remaining)


def _job_path(job: tuple) -> Path:
    return job[0]


def _log_progress(
    logger: logging.Logger,
    *,
    phase_label: str,
    completed: int,
    total: int,
    elapsed: float,
    item_seconds: float | None = None,
    path: Path | None = None,
) -> None:
    percent = (completed / total) * 100.0 if total else 100.0
    if path is not None and item_seconds is not None:
        logger.info(
            "%s %d/%d complete (%.1f%%): %s in %.1fs; elapsed %s; ETA %s.",
            phase_label,
            completed,
            total,
            percent,
            path.name,
            item_seconds,
            _format_elapsed(elapsed),
            _format_eta(elapsed, completed, total),
        )
    else:
        logger.info(
            "%s %d/%d complete (%.1f%%); elapsed %s; ETA %s.",
            phase_label,
            completed,
            total,
            percent,
            _format_elapsed(elapsed),
            _format_eta(elapsed, completed, total),
        )


def _run_jobs(
    function, jobs: list[tuple], *, workers: int, phase_label: str, sensor: str
) -> list[dict[str, Any]]:
    logger = logging.getLogger(__name__)
    total = len(jobs)
    if total == 0:
        logger.info("%s skipped: no %s images.", phase_label, sensor)
        return []

    interval = _progress_interval(total)
    logger.info(
        "%s started: %d %s images, workers=%d.", phase_label, total, sensor, workers
    )
    phase_start = time.perf_counter()

    if workers <= 1 or len(jobs) <= 1:
        results: list[dict[str, Any]] = []
        for index, job in enumerate(jobs, start=1):
            path = _job_path(job)
            logger.info("%s %d/%d started: %s.", phase_label, index, total, path.name)
            item_start = time.perf_counter()
            results.append(function(job))
            elapsed = time.perf_counter() - phase_start
            item_seconds = time.perf_counter() - item_start
            _log_progress(
                logger,
                phase_label=phase_label,
                completed=index,
                total=total,
                elapsed=elapsed,
                item_seconds=item_seconds,
                path=path,
            )
        logger.info(
            "%s finished in %s.",
            phase_label,
            _format_elapsed(time.perf_counter() - phase_start),
        )
        return results

    try:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(function, job): (index, job)
                for index, job in enumerate(jobs)
            }
            ordered_results: list[dict[str, Any] | None] = [None] * total
            for completed, future in enumerate(as_completed(futures), start=1):
                index, job = futures[future]
                ordered_results[index] = future.result()
                elapsed = time.perf_counter() - phase_start
                if completed == 1 or completed == total or completed % interval == 0:
                    _log_progress(
                        logger,
                        phase_label=phase_label,
                        completed=completed,
                        total=total,
                        elapsed=elapsed,
                        path=_job_path(job),
                    )
            logger.info(
                "%s finished in %s.",
                phase_label,
                _format_elapsed(time.perf_counter() - phase_start),
            )
            return [result for result in ordered_results if result is not None]
    except OSError as exc:
        logger.warning(
            "Process workers unavailable (%s); falling back to thread workers.", exc
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(function, job): (index, job)
                for index, job in enumerate(jobs)
            }
            ordered_results: list[dict[str, Any] | None] = [None] * total
            for completed, future in enumerate(as_completed(futures), start=1):
                index, job = futures[future]
                ordered_results[index] = future.result()
                elapsed = time.perf_counter() - phase_start
                if completed == 1 or completed == total or completed % interval == 0:
                    _log_progress(
                        logger,
                        phase_label=phase_label,
                        completed=completed,
                        total=total,
                        elapsed=elapsed,
                        path=_job_path(job),
                    )
            logger.info(
                "%s finished in %s.",
                phase_label,
                _format_elapsed(time.perf_counter() - phase_start),
            )
            return [result for result in ordered_results if result is not None]


def _process_rgb_path(job: tuple) -> dict[str, Any]:
    (
        path,
        config,
        preprocessed_output_dir,
        proof_output_dir,
        preprocess_only,
        fail_fast,
    ) = job
    try:
        image = load_rgb_image(path, config=config)
        gsd = resolve_gsd(path, config)
        if preprocessed_output_dir is not None or proof_output_dir is not None:
            proof_artifacts: dict[str, np.ndarray] | None = (
                {} if proof_output_dir is not None else None
            )
            feature_row, preprocessed_image = compute_rgb_feature_row(
                image,
                config=config or None,
                pixel_size_cm=gsd.cm_per_px,
                return_preprocessed=True,
                proof_artifacts=proof_artifacts,
            )
            if preprocessed_output_dir is not None:
                _save_rgb_preprocessed_image(
                    preprocessed_image, preprocessed_output_dir / path.name
                )
            if proof_output_dir is not None:
                write_proof_collage(
                    preprocessed_image,
                    proof_output_dir / "rgb" / f"{path.stem}_proof.png",
                    sensor="rgb",
                    artifacts=proof_artifacts,
                )
            if preprocess_only:
                return {"ok": True, "row": None}
        else:
            feature_row = compute_rgb_feature_row(
                image, config=config or None, pixel_size_cm=gsd.cm_per_px
            )
        feature_row["file_name"] = path.name
        _add_image_metadata(feature_row, path, sensor="rgb", gsd=gsd)
        feature_row["metadata_input_path"] = str(path)
        feature_row["metadata_input_name"] = path.name
        feature_row["metadata_input_extension"] = path.suffix.lower()
        feature_row["metadata_input_sensor"] = "rgb"
        feature_row["metadata_input_valid_format"] = True
        feature_row["metadata_input_processing_status"] = "ok"
        feature_row["metadata_rgb_valid_format"] = True
        feature_row["metadata_rgb_processing_status"] = "ok"
        return {"ok": True, "row": feature_row}
    except Exception as exc:
        if fail_fast:
            raise
        return {
            "ok": False,
            "failure": failure_summary_row(path, "rgb", exc),
            "row": failure_feature_row(path, "rgb", exc),
        }


def _process_ms_path(job: tuple) -> dict[str, Any]:
    (
        path,
        config,
        preprocessed_output_dir,
        pseudocolor_preprocessed_output_dir,
        proof_output_dir,
        preprocess_only,
        fail_fast,
    ) = job
    try:
        image, meta = load_ms_image(path, config=config)
        gsd = resolve_gsd(path, config)
        if (
            preprocessed_output_dir is not None
            or pseudocolor_preprocessed_output_dir is not None
            or proof_output_dir is not None
        ):
            proof_artifacts: dict[str, np.ndarray] | None = (
                {} if proof_output_dir is not None else None
            )
            feature_row, preprocessed_image = compute_ms_feature_row(
                image,
                config=config or None,
                alpha_mask=meta.get("alpha_mask"),
                pixel_size_cm=gsd.cm_per_px,
                return_preprocessed=True,
                proof_artifacts=proof_artifacts,
            )
            if preprocessed_output_dir is not None:
                _save_ms_preprocessed_image(
                    preprocessed_image, preprocessed_output_dir / path.name
                )
            if pseudocolor_preprocessed_output_dir is not None:
                _save_ms_pseudocolor_preprocessed_image(
                    preprocessed_image,
                    pseudocolor_preprocessed_output_dir / f"{path.stem}_pseudo.png",
                )
            if proof_output_dir is not None:
                write_proof_collage(
                    preprocessed_image,
                    proof_output_dir / "ms" / f"{path.stem}_proof.png",
                    sensor="ms",
                    artifacts=proof_artifacts,
                )
            if preprocess_only:
                return {"ok": True, "row": None}
        else:
            feature_row = compute_ms_feature_row(
                image,
                config=config or None,
                alpha_mask=meta.get("alpha_mask"),
                pixel_size_cm=gsd.cm_per_px,
            )
        feature_row["file_name"] = path.name
        _add_image_metadata(feature_row, path, sensor="ms", gsd=gsd)
        feature_row["metadata_input_path"] = str(path)
        feature_row["metadata_input_name"] = path.name
        feature_row["metadata_input_extension"] = path.suffix.lower()
        feature_row["metadata_input_sensor"] = "ms"
        feature_row["metadata_input_valid_format"] = True
        feature_row["metadata_input_processing_status"] = "ok"
        feature_row["metadata_ms_valid_format"] = True
        feature_row["metadata_ms_processing_status"] = "ok"
        _add_ms_radiometry_metadata(feature_row, meta)
        return {"ok": True, "row": feature_row}
    except Exception as exc:
        if fail_fast:
            raise
        return {
            "ok": False,
            "failure": failure_summary_row(path, "ms", exc),
            "row": failure_feature_row(path, "ms", exc),
        }


def failure_summary_row(path: Path, sensor: str, exc: Exception) -> Dict:
    return {
        "file_name": path.name,
        "sensor": sensor,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }


def failure_feature_row(path: Path, sensor: str, exc: Exception | str) -> Dict:
    if isinstance(exc, Exception):
        error_type = type(exc).__name__
        error_message = str(exc)
    else:
        error_type = "ValidationError"
        error_message = str(exc)
    row: Dict = {
        "file_name": path.name,
        "metadata_input_path": str(path),
        "metadata_input_name": path.name,
        "metadata_input_extension": path.suffix.lower(),
        "metadata_input_sensor": sensor,
        "metadata_input_valid_format": False,
        "metadata_input_processing_status": "failed",
        "feature_status_input": "failed",
        "feature_error_input": error_message,
        f"feature_status_{sensor}_processing": "failed",
        f"feature_error_{sensor}_processing": error_message,
        f"metadata_{sensor}_image_path": str(path),
        f"metadata_{sensor}_image_name": path.name,
        f"metadata_{sensor}_image_extension": path.suffix.lower(),
    }
    try:
        _add_image_metadata(row, path, sensor=sensor)
    except Exception:
        pass
    row[f"metadata_{sensor}_valid_format"] = False
    row[f"metadata_{sensor}_processing_status"] = "failed"
    row[f"metadata_{sensor}_error_type"] = error_type
    row[f"metadata_{sensor}_error_message"] = error_message
    return row


def _save_rgb_preprocessed_image(image: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise ValueError(f"Failed to save RGB preprocessed image: {output_path}")


def _save_ms_preprocessed_image(image: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim != 3:
        raise ValueError(f"Expected 3D MS image, got shape={image.shape}")
    image = np.ascontiguousarray(image)
    height, width, bands = image.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": bands,
        "dtype": str(image.dtype),
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
        with rasterio.open(output_path, "w", **profile) as dst:
            for band_idx in range(bands):
                dst.write(image[:, :, band_idx], band_idx + 1)


def _save_ms_pseudocolor_preprocessed_image(
    image: np.ndarray, output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim != 3 or image.shape[2] < 4:
        raise ValueError(
            f"Expected preprocessed MS image with at least 4 bands, got shape={image.shape}"
        )
    # Loaded MS order is G, R, RE, NIR. Match proof pseudo-RGB: G/NIR/R.
    pseudo = np.stack((image[:, :, 0], image[:, :, 3], image[:, :, 1]), axis=2)
    finite = np.isfinite(pseudo)
    if not np.any(finite):
        pseudo_u8 = np.zeros(pseudo.shape, dtype=np.uint8)
    else:
        valid = pseudo[finite]
        lo = float(np.percentile(valid, 2))
        hi = float(np.percentile(valid, 98))
        if hi <= lo:
            hi = lo + 1.0
        scaled = np.clip((pseudo - lo) / (hi - lo), 0.0, 1.0)
        scaled[~finite] = 0.0
        pseudo_u8 = (scaled * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(output_path), pseudo_u8):
        raise ValueError(
            f"Failed to save MS pseudo-color preprocessed image: {output_path}"
        )


def _candidate_paths(input_path: Path, *, suffixes: set[str]) -> Iterable[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() in suffixes:
            yield input_path
        return
    if not input_path.is_dir():
        raise ValueError(f"Input path is neither a file nor a directory: {input_path}")
    for path in sorted(input_path.iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            yield path


def iter_valid_paths(
    folder: Path, *, expected_type: str, config: Dict | None = None
) -> Iterable[Path]:
    """Yield image paths that validate against the declared sensor schema."""

    logger = logging.getLogger(__name__)
    suffixes = RGB_IMAGE_SUFFIXES if expected_type == "rgb" else RASTER_IMAGE_SUFFIXES
    for path in _candidate_paths(folder, suffixes=suffixes):
        sensor_config = (config or {}).get(expected_type, {})
        if expected_type == "rgb":
            validation = _validate_rgb_path(path, sensor_config)
        elif expected_type == "ms":
            validation = validate_ms_image(path, config=sensor_config)
        else:
            raise ValueError(f"Unknown expected_type: {expected_type}")
        if not validation.ok:
            logger.error(
                "Skipping %s: %s validation failed: %s",
                path.name,
                expected_type,
                "; ".join(validation.errors),
            )
            continue
        yield path


def iter_path_validation_results(
    folder: Path, *, expected_type: str, config: Dict | None = None
) -> Iterable[tuple[Path, ValidationResult]]:
    suffixes = RGB_IMAGE_SUFFIXES if expected_type == "rgb" else RASTER_IMAGE_SUFFIXES
    paths = list(_candidate_paths(folder, suffixes=suffixes))
    total = len(paths)
    logger = logging.getLogger(__name__)
    logger.info(
        "Validating %d %s candidate images from %s.",
        total,
        expected_type.upper(),
        folder,
    )
    interval = _progress_interval(total)
    valid_count = 0
    failure_count = 0
    start = time.perf_counter()
    for index, path in enumerate(paths, start=1):
        sensor_config = (config or {}).get(expected_type, {})
        if expected_type == "rgb":
            validation = _validate_rgb_path(path, sensor_config)
        elif expected_type == "ms":
            validation = validate_ms_image(path, config=sensor_config)
        else:
            raise ValueError(f"Unknown expected_type: {expected_type}")
        if validation.ok:
            valid_count += 1
        else:
            failure_count += 1
        if index == 1 or index == total or index % interval == 0:
            logger.info(
                "Validated %s %d/%d candidates: %d valid, %d failed; elapsed %s; ETA %s.",
                expected_type.upper(),
                index,
                total,
                valid_count,
                failure_count,
                _format_elapsed(time.perf_counter() - start),
                _format_eta(time.perf_counter() - start, index, total),
            )
        yield path, validation


def _validate_input_sources(
    input_path: Path | None, rgb_input: Path | None, ms_input: Path | None
) -> None:
    if input_path is not None and (rgb_input is not None or ms_input is not None):
        raise ValueError("Use either --input or --rgb-input/--ms-input, not both.")
    if input_path is None and rgb_input is None and ms_input is None:
        raise ValueError("At least one input source is required.")


def resolve_input_paths(
    args: object, config: Dict | None = None
) -> tuple[list[Path], list[Path]]:
    """Resolve valid RGB and MS input paths for a run."""

    input_path = getattr(args, "input", None)
    rgb_input = getattr(args, "rgb_input", None)
    ms_input = getattr(args, "ms_input", None)
    _validate_input_sources(input_path, rgb_input, ms_input)
    if input_path is not None:
        rgb_paths, ms_paths = split_mixed_image_paths(input_path, config=config)
        return list(rgb_paths), list(ms_paths)
    rgb_paths = (
        list(iter_valid_paths(rgb_input, expected_type="rgb", config=config))
        if rgb_input
        else []
    )
    ms_paths = (
        list(iter_valid_paths(ms_input, expected_type="ms", config=config))
        if ms_input
        else []
    )
    return rgb_paths, ms_paths


def resolve_inputs_with_validation_rows(
    args: object, config: Dict | None = None
) -> ResolvedInputs:
    """Resolve inputs and return validation rows for unprocessable files."""

    input_path = getattr(args, "input", None)
    rgb_input = getattr(args, "rgb_input", None)
    ms_input = getattr(args, "ms_input", None)
    logger = logging.getLogger(__name__)
    _validate_input_sources(input_path, rgb_input, ms_input)
    if input_path is not None:
        logger.info("Resolving mixed input source: %s.", input_path)
        rgb_paths, ms_paths, failure_rows, feature_rows = (
            split_mixed_image_paths_with_failures(input_path, config=config)
        )
        logger.info(
            "Resolved mixed input source: %d RGB, %d MS, %d validation failures.",
            len(rgb_paths),
            len(ms_paths),
            len(failure_rows),
        )
        return ResolvedInputs(rgb_paths, ms_paths, failure_rows, feature_rows)

    rgb_paths: list[Path] = []
    ms_paths: list[Path] = []
    failure_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    for expected_type, folder, paths in (
        ("rgb", rgb_input, rgb_paths),
        ("ms", ms_input, ms_paths),
    ):
        if folder is None:
            continue
        logger.info("Resolving %s input source: %s.", expected_type.upper(), folder)
        for path, validation in iter_path_validation_results(
            folder, expected_type=expected_type, config=config
        ):
            if validation.ok:
                paths.append(path)
                continue
            message = (
                "; ".join(validation.errors)
                if validation.errors
                else "failed validation"
            )
            exc = ValueError(message)
            failure_rows.append(failure_summary_row(path, expected_type, exc))
            feature_rows.append(failure_feature_row(path, expected_type, exc))
        logger.info(
            "Resolved %s input source: %d valid, %d cumulative validation failures.",
            expected_type.upper(),
            len(paths),
            len(failure_rows),
        )
    return ResolvedInputs(rgb_paths, ms_paths, failure_rows, feature_rows)


def _validate_rgb_path(path: Path, sensor_config: Dict | None) -> ValidationResult:
    if path.suffix.lower() in RASTER_IMAGE_SUFFIXES or (sensor_config or {}).get(
        "bands"
    ):
        return validate_rgb_image(path, config=sensor_config)
    try:
        image = load_rgb_image(path, config=sensor_config)
    except Exception as exc:
        return ValidationResult(ok=False, errors=(str(exc),))
    if image.ndim != 3:
        return ValidationResult(
            ok=False, errors=(f"Unsupported RGB image shape {image.shape}.",)
        )
    if image.shape[2] < 3:
        return ValidationResult(
            ok=False,
            errors=(f"RGB image requires at least 3 channels, got {image.shape[2]}.",),
        )
    return ValidationResult(ok=True)


def split_mixed_image_paths(
    folder: Path, *, config: Dict | None = None
) -> Tuple[List[Path], List[Path]]:
    """Return RGB and multispectral paths from a mixed image folder."""

    logger = logging.getLogger(__name__)
    rgb_paths: List[Path] = []
    ms_paths: List[Path] = []
    suffixes = RGB_IMAGE_SUFFIXES | RASTER_IMAGE_SUFFIXES
    for path in _candidate_paths(folder, suffixes=suffixes):
        try:
            if path.suffix.lower() not in RASTER_IMAGE_SUFFIXES:
                validation = _validate_rgb_path(path, (config or {}).get("rgb", {}))
                if not validation.ok:
                    raise UnknownImageTypeError("; ".join(validation.errors))
                image_type = "rgb"
            else:
                image_type = classify_image_type(
                    path,
                    rgb_config=(config or {}).get("rgb", {}),
                    ms_config=(config or {}).get("ms", {}),
                )
        except UnknownImageTypeError as exc:
            logger.warning("Skipping %s: %s", path.name, exc)
            continue

        if image_type == "rgb":
            rgb_paths.append(path)
        elif image_type == "ms":
            ms_paths.append(path)
    return rgb_paths, ms_paths


def split_mixed_image_paths_with_failures(
    folder: Path,
    *,
    config: Dict | None = None,
) -> tuple[List[Path], List[Path], List[Dict], List[Dict]]:
    logger = logging.getLogger(__name__)
    rgb_paths: List[Path] = []
    ms_paths: List[Path] = []
    failure_rows: List[Dict] = []
    feature_rows: List[Dict] = []
    suffixes = RGB_IMAGE_SUFFIXES | RASTER_IMAGE_SUFFIXES
    for path in _candidate_paths(folder, suffixes=suffixes):
        try:
            if path.suffix.lower() not in RASTER_IMAGE_SUFFIXES:
                validation = _validate_rgb_path(path, (config or {}).get("rgb", {}))
                if not validation.ok:
                    raise UnknownImageTypeError("; ".join(validation.errors))
                rgb_paths.append(path)
                continue
            image_type = classify_image_type(
                path,
                rgb_config=(config or {}).get("rgb", {}),
                ms_config=(config or {}).get("ms", {}),
            )
        except UnknownImageTypeError as exc:
            logger.warning("Recording unclassifiable input %s: %s", path.name, exc)
            failure_rows.append(failure_summary_row(path, "unknown", exc))
            feature_rows.append(failure_feature_row(path, "unknown", exc))
            continue

        if image_type == "rgb":
            rgb_paths.append(path)
        elif image_type == "ms":
            ms_paths.append(path)
    return rgb_paths, ms_paths, failure_rows, feature_rows


__all__ = [
    "ResolvedInputs",
    "collect_ms_feature_rows",
    "collect_rgb_feature_rows",
    "failure_feature_row",
    "failure_summary_row",
    "iter_path_validation_results",
    "iter_valid_paths",
    "resolve_input_paths",
    "resolve_inputs_with_validation_rows",
    "split_mixed_image_paths",
    "split_mixed_image_paths_with_failures",
]
