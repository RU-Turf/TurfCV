"""`turfcv validate-config` command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from turf_cv.batch import resolve_input_paths
from turf_cv.config import build_effective_config, load_config, validate_config


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "validate-config",
        help="Validate configuration and optional inputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="JSON configuration file."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional mixed RGB/MS input directory.",
    )
    parser.add_argument(
        "--rgb-input", type=Path, default=None, help="Optional RGB input directory."
    )
    parser.add_argument(
        "--ms-input", type=Path, default=None, help="Optional MS input directory."
    )
    parser.add_argument(
        "--print-effective",
        action="store_true",
        help="Print the effective validated configuration.",
    )
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    raw_config = load_config(args.config)
    validate_config(raw_config)
    effective = build_effective_config(
        raw_config,
        argparse.Namespace(
            profile=None,
            gsd_cm_per_px=None,
            structural_scale_basis="both",
            strict=False,
            exclude_family=[],
            allow_nominal_gsd_fallback=False,
            nominal_gsd_cm_per_px=None,
        ),
    )
    if (
        args.input is not None
        or args.rgb_input is not None
        or args.ms_input is not None
    ):
        rgb_paths, ms_paths = resolve_input_paths(args, effective)
        print(f"inputs: rgb={len(rgb_paths)} ms={len(ms_paths)}")
    if args.print_effective:
        print(json.dumps(effective, indent=2, sort_keys=True))
    else:
        print("configuration: valid")
    return 0
