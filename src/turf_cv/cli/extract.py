"""`turfcv extract` command."""

from __future__ import annotations

import argparse
from pathlib import Path

from turf_cv.runtime import run_extraction


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "extract",
        help="Run RGB/MS feature extraction.",
        description="Run profile-driven RGB/MS feature extraction.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    inputs = parser.add_argument_group("Inputs")
    inputs.add_argument(
        "--input", type=Path, default=None, help="Mixed RGB/MS directory."
    )
    inputs.add_argument(
        "--rgb-input",
        type=Path,
        default=None,
        help="Directory containing RGB plot images.",
    )
    inputs.add_argument(
        "--ms-input",
        type=Path,
        default=None,
        help="Directory containing multispectral plot images.",
    )
    inputs.add_argument(
        "--config", type=Path, default=None, help="JSON or YAML configuration file."
    )
    inputs.add_argument(
        "--pair-sensors",
        action="store_true",
        help="Export matching RGB/MS inputs as one sample row instead of one row per image.",
    )
    inputs.add_argument(
        "--pairing-table",
        type=Path,
        default=None,
        help="Optional CSV with record_key and rgb_file/ms_file or rgb_path/ms_path columns for --pair-sensors.",
    )

    outputs = parser.add_argument_group("Output")
    outputs.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/features"),
        help="Output directory.",
    )
    outputs.add_argument(
        "--include-metadata",
        action="store_true",
        help="Include metadata columns in feature CSVs.",
    )
    outputs.add_argument(
        "--include-diagnostics",
        "--diagnostic",
        dest="include_diagnostics",
        action="store_true",
        help="Write separate provenance and diagnostic CSVs.",
    )
    outputs.add_argument(
        "--proofs",
        action="store_true",
        help="Write proof collages under the output directory.",
    )
    outputs.add_argument(
        "--save-preprocessed",
        action="store_true",
        help=(
            "Write diagnostic preprocessed RGB/MS images under the output "
            "directory; MS rasters are saved on a pixel grid when "
            "georeferencing is unavailable."
        ),
    )
    outputs.add_argument(
        "--also-export-lower-profiles",
        action="store_true",
        help="Also write lower-profile CSV views from the computed profile.",
    )

    compute = parser.add_argument_group("Computation")
    compute.add_argument(
        "--profile",
        choices=["minimal", "core", "extended"],
        default=None,
        help="Handcrafted compute profile.",
    )
    compute.add_argument(
        "--segmentation",
        choices=["whole", "segmented", "both"],
        default="segmented",
        help="Whole-image, segmented, or both output modes.",
    )
    compute.add_argument(
        "--structural-scale-basis",
        choices=["physical", "pixel", "both"],
        default="both",
        help=(
            "Structural scale classes to export: physical includes physical fixed, adaptive, and global; "
            "pixel includes fixed pixel, adaptive, and global; both includes all structural scale classes."
        ),
    )
    compute.add_argument(
        "--gsd-cm-per-px",
        type=float,
        default=None,
        help="Run-level GSD override in cm per pixel.",
    )
    compute.add_argument(
        "--allow-nominal-gsd-fallback",
        action="store_true",
        help="Use the configured nominal GSD only when no override or metadata GSD is available.",
    )
    compute.add_argument(
        "--nominal-gsd-cm-per-px",
        type=float,
        default=None,
        help="Nominal GSD used only with --allow-nominal-gsd-fallback.",
    )
    compute.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        metavar="FAMILY",
        help="Repeatable structural family exclusion within the selected profile.",
    )
    compute.add_argument(
        "--embeddings",
        choices=["none", "cls", "cls_patch_mean", "cls_patch_mean_std"],
        default="none",
        help="Learned representation export mode.",
    )
    compute.add_argument(
        "--embeddings-only",
        action="store_true",
        help="Skip handcrafted feature extraction and export only the requested ViT embeddings.",
    )
    compute.add_argument(
        "--workers", type=int, default=1, help="Image-level worker processes."
    )
    strict_group = compute.add_mutually_exclusive_group()
    strict_group.add_argument(
        "--strict",
        dest="strict",
        action="store_true",
        help="Abort on unexpected image/feature failures.",
    )
    strict_group.add_argument(
        "--no-strict",
        dest="strict",
        action="store_false",
        help="Continue with diagnostics on recoverable failures.",
    )
    compute.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity.",
    )

    inspect = parser.add_argument_group("Inspection")
    inspect.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve the run plan without computing image features.",
    )
    inspect.add_argument(
        "--print-config",
        action="store_true",
        help="Print the final validated configuration.",
    )

    parser.set_defaults(func=run_extraction, strict=False)
