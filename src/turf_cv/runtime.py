"""Canonical TurfCV extraction runtime."""

from __future__ import annotations

import json
import logging
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .batch import (
    collect_ms_feature_rows,
    collect_rgb_feature_rows,
    failure_summary_row,
    resolve_inputs_with_validation_rows,
)
from .config import build_effective_config, feature_extraction_config, load_config
from .export import (
    pair_sensor_rows,
    write_combined_mode_profile_csvs,
    write_diagnostic_rows,
    write_embedding_rows,
    write_failure_rows,
    write_paired_profile_feature_csvs,
    write_profile_feature_csvs,
)
from .inputs import load_ms_image, load_rgb_image
from .logging_setup import setup_logging
from .preprocessing import preprocess_image
from .run_plan import print_run_plan


def _format_reproducible_command(argv: Iterable[str]) -> str:
    parts = [str(item) for item in argv]
    if os.name == "nt":
        return subprocess.list2cmdline(parts)
    return shlex.join(parts)


def collect_rgb_vit_rows(
    paths: Iterable[Path],
    config: dict[str, Any],
    *,
    extractor,
    batch_size: int,
    segmented: bool,
    feature_set: str = "cls",
    fail_fast: bool = False,
    return_failures: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    logger = logging.getLogger(__name__)
    batch_images = []
    batch_names = []
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    prefix = "rgb_segmented" if segmented else "rgb"

    def flush_batch() -> None:
        nonlocal batch_images, batch_names, rows
        if not batch_images:
            return
        from turf_cv.features import vit_outputs_to_rows

        logger.info("Embedding RGB ViT batch of %d images.", len(batch_images))
        outputs = extractor.embed_batch(batch_images)
        embedding_rows = vit_outputs_to_rows(outputs, feature_set=feature_set)
        for file_name, row in zip(batch_names, embedding_rows):
            prefixed = {f"{prefix}_{key}": value for key, value in row.items()}
            prefixed["file_name"] = file_name
            rows.append(prefixed)
        batch_images = []
        batch_names = []

    for path in paths:
        from turf_cv.features import bgr_array_to_pil

        logger.debug("Preparing RGB ViT image %s", path.name)
        try:
            image = load_rgb_image(path, config=config)
            preprocessed_image = _preprocess_rgb_for_vit(image, config)
        except Exception as exc:
            if fail_fast:
                raise
            logger.error(
                "Skipping RGB ViT image %s after processing error: %s", path.name, exc
            )
            failures.append(failure_summary_row(path, "rgb", exc))
            continue
        batch_images.append(bgr_array_to_pil(preprocessed_image))
        batch_names.append(path.name)
        if len(batch_images) >= max(batch_size, 1):
            flush_batch()
    flush_batch()
    if return_failures:
        return rows, failures
    return rows


def collect_ms_vit_rows(
    paths: Iterable[Path],
    config: dict[str, Any],
    *,
    extractor,
    batch_size: int,
    segmented: bool,
    feature_set: str = "cls",
    fail_fast: bool = False,
    return_failures: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    logger = logging.getLogger(__name__)
    batch_images = []
    batch_names = []
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    prefix = "ms_segmented" if segmented else "ms"

    def flush_batch() -> None:
        nonlocal batch_images, batch_names, rows
        if not batch_images:
            return
        from turf_cv.features import vit_outputs_to_rows

        logger.info("Embedding MS ViT batch of %d images.", len(batch_images))
        outputs = extractor.embed_batch(batch_images)
        embedding_rows = vit_outputs_to_rows(
            outputs,
            prefix="learned_representations_vit_nir_re_g",
            feature_set=feature_set,
        )
        for file_name, row in zip(batch_names, embedding_rows):
            prefixed = {f"{prefix}_{key}": value for key, value in row.items()}
            prefixed["file_name"] = file_name
            rows.append(prefixed)
        batch_images = []
        batch_names = []

    for path in paths:
        from turf_cv.features import ms_g_nir_r_to_pil

        logger.debug("Preparing MS ViT image %s", path.name)
        try:
            image, meta = load_ms_image(path, config=config)
            preprocessed_image = _preprocess_ms_for_vit(
                image, config, alpha_mask=meta.get("alpha_mask")
            )
        except Exception as exc:
            if fail_fast:
                raise
            logger.error(
                "Skipping MS ViT image %s after processing error: %s", path.name, exc
            )
            failures.append(failure_summary_row(path, "ms", exc))
            continue
        batch_images.append(ms_g_nir_r_to_pil(preprocessed_image))
        batch_names.append(path.name)
        if len(batch_images) >= max(batch_size, 1):
            flush_batch()
    flush_batch()
    if return_failures:
        return rows, failures
    return rows


def _preprocess_rgb_for_vit(image: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    preprocess_cfg = (config or {}).get("preprocess", {})
    return preprocess_image(
        image,
        sensor="rgb",
        straighten=bool(preprocess_cfg.get("straighten", False)),
        margin_ratio=float(preprocess_cfg.get("margin_ratio", 0.0)),
    ).image


def _preprocess_ms_for_vit(
    image: np.ndarray, config: dict[str, Any], *, alpha_mask: np.ndarray | None
) -> np.ndarray:
    preprocess_cfg = (config or {}).get("preprocess", {})
    return preprocess_image(
        image,
        sensor="ms",
        straighten=bool(preprocess_cfg.get("straighten", False)),
        margin_ratio=float(preprocess_cfg.get("margin_ratio", 0.0)),
        alpha_mask=alpha_mask,
    ).image


def _validate_embeddings_only_options(args: object) -> None:
    if not getattr(args, "embeddings_only", False):
        return
    if getattr(args, "embeddings", "none") == "none":
        raise ValueError(
            "--embeddings-only requires --embeddings to select a ViT feature set."
        )
    if getattr(args, "segmentation", "segmented") != "whole":
        raise ValueError(
            "--embeddings-only requires --segmentation whole because segmented ViT inputs are not supported."
        )
    incompatible = [
        flag
        for enabled, flag in (
            (getattr(args, "proofs", False), "--proofs"),
            (getattr(args, "save_preprocessed", False), "--save-preprocessed"),
            (
                getattr(args, "also_export_lower_profiles", False),
                "--also-export-lower-profiles",
            ),
            (getattr(args, "pair_sensors", False), "--pair-sensors"),
        )
        if enabled
    ]
    if incompatible:
        raise ValueError(
            f"--embeddings-only cannot be combined with {', '.join(incompatible)}."
        )


def _write_vit_embeddings(
    args: object,
    config: dict[str, dict[str, Any]],
    resolved: object,
    output: Path,
    *,
    include_validation_failures: bool = False,
) -> None:
    from turf_cv.features import ViTEmbeddingExtractor

    logger = logging.getLogger(__name__)
    logger.info(
        "Initializing ViT extractor feature_set=%s", getattr(args, "embeddings")
    )
    extractor = ViTEmbeddingExtractor(
        return_patch_tokens=getattr(args, "embeddings") != "cls"
    )
    logger.info("ViT extractor initialized on device=%s", extractor.device)
    vit_rows: list[dict[str, Any]] = []
    vit_failures: list[dict[str, Any]] = (
        list(getattr(resolved, "validation_failure_rows"))
        if include_validation_failures
        else []
    )
    if getattr(resolved, "rgb_paths"):
        rgb_vit_rows, rgb_vit_failures = collect_rgb_vit_rows(
            getattr(resolved, "rgb_paths"),
            feature_extraction_config(
                config.get("rgb", {}), sensor="rgb", segmentation_mode="whole_image"
            ),
            extractor=extractor,
            batch_size=8,
            segmented=False,
            feature_set=getattr(args, "embeddings"),
            fail_fast=bool(getattr(args, "strict", False)),
            return_failures=True,
        )
        vit_rows.extend(rgb_vit_rows)
        vit_failures.extend(rgb_vit_failures)
    if getattr(resolved, "ms_paths"):
        ms_vit_rows, ms_vit_failures = collect_ms_vit_rows(
            getattr(resolved, "ms_paths"),
            feature_extraction_config(
                config.get("ms", {}), sensor="ms", segmentation_mode="whole_image"
            ),
            extractor=extractor,
            batch_size=8,
            segmented=False,
            feature_set=getattr(args, "embeddings"),
            fail_fast=bool(getattr(args, "strict", False)),
            return_failures=True,
        )
        vit_rows.extend(ms_vit_rows)
        vit_failures.extend(ms_vit_failures)
    write_embedding_rows(
        vit_rows,
        output / "vit_embeddings.csv",
        include_metadata=bool(getattr(args, "include_metadata", False)),
    )
    if getattr(args, "include_diagnostics", False):
        write_diagnostic_rows(vit_rows, output / "vit_diagnostics.csv")
    logger.info("Wrote ViT embedding CSV to %s", output / "vit_embeddings.csv")
    write_failure_rows(vit_failures, output / "vit_processing_failures.csv")
    if vit_failures:
        logger.warning(
            "Wrote %d ViT processing failures to %s",
            len(vit_failures),
            output / "vit_processing_failures.csv",
        )


def run_extraction(args: object) -> int:
    """Execute one complete TurfCV extraction run."""

    run_start = time.perf_counter()
    os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "8")
    output = Path(getattr(args, "output"))
    log_dir = output / "logs"
    log_name = f"features_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_level = getattr(logging, str(getattr(args, "log_level", "INFO")).upper())
    command_argv = tuple(
        str(item) for item in getattr(args, "_turfcv_command_argv", sys.argv)
    )
    setup_logging(
        log_dir,
        log_name,
        level=log_level,
        command_line=_format_reproducible_command(command_argv),
        command_argv=command_argv,
    )
    logger = logging.getLogger(__name__)

    _validate_embeddings_only_options(args)
    config = build_effective_config(load_config(getattr(args, "config", None)), args)
    selected_profiles = {
        str(config.get(sensor, {}).get("feature_profile", "extended")).lower()
        for sensor in ("rgb", "ms")
    }
    if len(selected_profiles) != 1:
        raise ValueError(
            f"RGB and MS feature_profile must match for combined export; got {sorted(selected_profiles)}."
        )
    selected_profile = selected_profiles.pop()
    pair_sensors = bool(getattr(args, "pair_sensors", False))
    pairing_table = getattr(args, "pairing_table", None)

    logger.info("Starting TurfCV extraction setup.")
    resolved = resolve_inputs_with_validation_rows(args, config)
    if (
        not resolved.rgb_paths
        and not resolved.ms_paths
        and not resolved.validation_failure_feature_rows
    ):
        raise ValueError(
            "No classifiable plot images found in the supplied input source."
        )

    if getattr(args, "print_config", False):
        print(json.dumps(config, indent=2, sort_keys=True))
    if getattr(args, "dry_run", False):
        print_run_plan(args, config, resolved.rgb_paths, resolved.ms_paths)
        return 0

    if getattr(args, "embeddings_only", False):
        logger.info(
            "Detected %d RGB and %d MS plots with %d validation failures.",
            len(resolved.rgb_paths),
            len(resolved.ms_paths),
            len(resolved.validation_failure_rows),
        )
        _write_vit_embeddings(
            args, config, resolved, output, include_validation_failures=True
        )
        logger.info(
            "ViT-only extraction completed in %.1fs.", time.perf_counter() - run_start
        )
        return 0

    proof_output_dir: Path | None = (
        output / "proofs" if getattr(args, "proofs", False) else None
    )
    if proof_output_dir is not None:
        logger.info("Proof image export enabled under %s", proof_output_dir)
    save_preprocessed = bool(getattr(args, "save_preprocessed", False))
    rgb_preprocessed_output_dir: Path | None = (
        output / "preprocessed" / "rgb" if save_preprocessed else None
    )
    ms_preprocessed_output_dir: Path | None = (
        output / "preprocessed" / "ms" if save_preprocessed else None
    )
    ms_pseudocolor_preprocessed_output_dir: Path | None = (
        output / "preprocessed" / "ms_pseudocolor" if save_preprocessed else None
    )
    if save_preprocessed:
        logger.info(
            "Preprocessed image export enabled under %s", output / "preprocessed"
        )
    logger.info(
        "Detected %d RGB and %d MS plots with %d validation failures.",
        len(resolved.rgb_paths),
        len(resolved.ms_paths),
        len(resolved.validation_failure_rows),
    )

    extraction_mode = (
        "segmented"
        if getattr(args, "segmentation", "segmented") in {"segmented", "both"}
        else "whole_image"
    )
    feature_rows: list[dict[str, Any]] = list(resolved.validation_failure_feature_rows)
    failure_rows: list[dict[str, Any]] = list(resolved.validation_failure_rows)
    if resolved.rgb_paths:
        rgb_rows, rgb_failures = collect_rgb_feature_rows(
            resolved.rgb_paths,
            feature_extraction_config(
                config.get("rgb", {}), sensor="rgb", segmentation_mode=extraction_mode
            ),
            preprocessed_output_dir=rgb_preprocessed_output_dir,
            proof_output_dir=proof_output_dir,
            fail_fast=bool(getattr(args, "strict", False)),
            workers=max(int(getattr(args, "workers", 1)), 1),
            phase_label=(
                "RGB segmented extraction"
                if extraction_mode == "segmented"
                else "RGB whole-image extraction"
            ),
        )
        feature_rows.extend(rgb_rows)
        failure_rows.extend(rgb_failures)
    if resolved.ms_paths:
        ms_rows, ms_failures = collect_ms_feature_rows(
            resolved.ms_paths,
            feature_extraction_config(
                config.get("ms", {}), sensor="ms", segmentation_mode=extraction_mode
            ),
            preprocessed_output_dir=ms_preprocessed_output_dir,
            pseudocolor_preprocessed_output_dir=ms_pseudocolor_preprocessed_output_dir,
            proof_output_dir=proof_output_dir,
            fail_fast=bool(getattr(args, "strict", False)),
            workers=max(int(getattr(args, "workers", 1)), 1),
            phase_label=(
                "MS segmented extraction"
                if extraction_mode == "segmented"
                else "MS whole-image extraction"
            ),
        )
        feature_rows.extend(ms_rows)
        failure_rows.extend(ms_failures)

    write_failure_rows(failure_rows, output / "processing_failures.csv")
    if failure_rows:
        logger.warning(
            "Wrote %d processing failures to %s",
            len(failure_rows),
            output / "processing_failures.csv",
        )

    if getattr(args, "segmentation", "segmented") != "both":
        if pair_sensors:
            write_paired_profile_feature_csvs(
                feature_rows,
                output,
                include_metadata=bool(getattr(args, "include_metadata", False)),
                selected_profile=selected_profile,
                include_lower_profiles=bool(
                    getattr(args, "also_export_lower_profiles", False)
                ),
                pairing_table=pairing_table,
            )
        else:
            write_profile_feature_csvs(
                feature_rows,
                output,
                include_metadata=bool(getattr(args, "include_metadata", False)),
                selected_profile=selected_profile,
                include_lower_profiles=bool(
                    getattr(args, "also_export_lower_profiles", False)
                ),
            )
        if getattr(args, "include_diagnostics", False):
            diagnostic_rows = (
                pair_sensor_rows(feature_rows, pairing_table=pairing_table)
                if pair_sensors
                else feature_rows
            )
            write_diagnostic_rows(diagnostic_rows, output / "diagnostics.csv")
        logger.info("Wrote feature CSVs under %s.", output)

    if getattr(args, "segmentation", "segmented") == "both":
        whole_image_rows: list[dict[str, Any]] = list(
            resolved.validation_failure_feature_rows
        )
        whole_image_failures: list[dict[str, Any]] = list(
            resolved.validation_failure_rows
        )
        if resolved.rgb_paths:
            rgb_whole_image_rows, rgb_whole_image_failures = collect_rgb_feature_rows(
                resolved.rgb_paths,
                feature_extraction_config(
                    config.get("rgb", {}), sensor="rgb", segmentation_mode="whole_image"
                ),
                fail_fast=bool(getattr(args, "strict", False)),
                workers=max(int(getattr(args, "workers", 1)), 1),
                phase_label="RGB whole-image extraction",
            )
            whole_image_rows.extend(rgb_whole_image_rows)
            whole_image_failures.extend(rgb_whole_image_failures)
        if resolved.ms_paths:
            ms_whole_image_rows, ms_whole_image_failures = collect_ms_feature_rows(
                resolved.ms_paths,
                feature_extraction_config(
                    config.get("ms", {}), sensor="ms", segmentation_mode="whole_image"
                ),
                fail_fast=bool(getattr(args, "strict", False)),
                workers=max(int(getattr(args, "workers", 1)), 1),
                phase_label="MS whole-image extraction",
            )
            whole_image_rows.extend(ms_whole_image_rows)
            whole_image_failures.extend(ms_whole_image_failures)
        write_combined_mode_profile_csvs(
            feature_rows,
            whole_image_rows,
            output,
            include_metadata=bool(getattr(args, "include_metadata", False)),
            selected_profile=selected_profile,
            include_lower_profiles=bool(
                getattr(args, "also_export_lower_profiles", False)
            ),
            pair_sensors=pair_sensors,
            pairing_table=pairing_table,
        )
        if getattr(args, "include_diagnostics", False):
            segmented_diagnostic_rows = (
                pair_sensor_rows(feature_rows, pairing_table=pairing_table)
                if pair_sensors
                else feature_rows
            )
            whole_image_diagnostic_rows = (
                pair_sensor_rows(whole_image_rows, pairing_table=pairing_table)
                if pair_sensors
                else whole_image_rows
            )
            write_diagnostic_rows(
                segmented_diagnostic_rows, output / "segmented_diagnostics.csv"
            )
            write_diagnostic_rows(
                whole_image_diagnostic_rows, output / "whole_image_diagnostics.csv"
            )
        write_failure_rows(
            whole_image_failures, output / "processing_failures_whole_image.csv"
        )
        logger.info(
            "Wrote combined segmented/whole-image feature CSVs under %s.", output
        )
        if whole_image_failures:
            logger.warning(
                "Wrote %d whole-image processing failures to %s",
                len(whole_image_failures),
                output / "processing_failures_whole_image.csv",
            )

    if getattr(args, "embeddings", "none") != "none":
        _write_vit_embeddings(args, config, resolved, output)

    logger.info(
        "Auto feature extraction completed in %.1fs.", time.perf_counter() - run_start
    )
    return 0


__all__ = [
    "collect_ms_vit_rows",
    "collect_rgb_vit_rows",
    "run_extraction",
]
