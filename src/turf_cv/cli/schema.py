"""`turfcv schema` command."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from turf_cv.schema import describe_feature_schema


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "schema",
        help="Inspect expected feature columns.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--sensor",
        choices=["rgb", "ms", "both"],
        default="both",
        help="Sensor schema to inspect.",
    )
    parser.add_argument(
        "--profile",
        choices=["minimal", "core", "extended"],
        default="extended",
        help="Feature profile.",
    )
    parser.add_argument(
        "--gsd-cm-per-px", type=float, default=1.0, help="GSD context in cm per pixel."
    )
    parser.add_argument(
        "--image-height",
        type=int,
        default=32,
        help="Image height context for shape-dependent columns.",
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=32,
        help="Image width context for shape-dependent columns.",
    )
    parser.add_argument(
        "--structural-scale-basis",
        choices=["physical", "pixel", "both"],
        default="both",
        help=(
            "Structural scale classes to include: physical adds physical fixed plus adaptive/global; "
            "pixel adds fixed pixel plus adaptive/global; both includes all classes."
        ),
    )
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        metavar="FAMILY",
        help="Repeatable structural family exclusion.",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json", "csv"],
        default="text",
        help="Output format.",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional output path."
    )
    parser.set_defaults(func=run)


def _write_csv(payload: dict[str, Any], output: Path | None) -> None:
    rows = []
    for sensor, item in payload["sensors"].items():
        for column in item["columns"]:
            rows.append(
                {"sensor": sensor, "profile": payload["profile"], "column": column}
            )
    if output is None:
        writer = csv.DictWriter(
            __import__("sys").stdout, fieldnames=["sensor", "profile", "column"]
        )
        writer.writeheader()
        writer.writerows(rows)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sensor", "profile", "column"])
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> int:
    payload = describe_feature_schema(
        sensor=args.sensor,
        profile=args.profile,
        gsd_cm_per_px=args.gsd_cm_per_px,
        image_shape=(args.image_height, args.image_width),
        scale_basis=args.structural_scale_basis,
        excluded_families=tuple(args.exclude_family),
    )
    if args.format == "json":
        text = json.dumps(payload, indent=2, sort_keys=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
    elif args.format == "csv":
        _write_csv(payload, args.output)
    else:
        lines = [
            f"profile: {payload['profile']}",
            f"scale_basis: {payload['scale_basis']}",
            f"gsd_cm_per_px: {payload['gsd_cm_per_px']}",
        ]
        for sensor, item in payload["sensors"].items():
            lines.append(f"{sensor}: {item['total_feature_count']} columns")
            for family, count in item["counts_by_family"].items():
                lines.append(f"  {family}: {count}")
        text = "\n".join(lines)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
    return 0
