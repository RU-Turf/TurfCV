"""`turfcv audit-output` command."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from turf_cv.schema import describe_feature_schema


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "audit-output",
        help="Audit generated feature CSV tables.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Feature CSV to audit."
    )
    parser.add_argument(
        "--profile",
        choices=["minimal", "core", "extended"],
        default=None,
        help="Optional expected profile.",
    )
    parser.add_argument(
        "--sensor",
        choices=["rgb", "ms", "both"],
        default="both",
        help="Expected sensor schema.",
    )
    parser.add_argument(
        "--gsd-cm-per-px",
        type=float,
        default=1.0,
        help="GSD context for optional schema comparison.",
    )
    parser.add_argument(
        "--structural-scale-basis",
        choices=["physical", "pixel", "both"],
        default="both",
        help="Structural scale classes for schema comparison: physical, pixel, or both.",
    )
    parser.set_defaults(func=run)


def _duplicate_header_columns(path: Path) -> list[str]:
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        header = next(csv.reader(fh), [])
    return sorted({column for column in header if header.count(column) > 1})


def run(args: argparse.Namespace) -> int:
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    duplicate_columns = _duplicate_header_columns(args.input)
    df = pd.read_csv(args.input)
    numeric = df.select_dtypes(include=[np.number])
    all_nan = [
        column for column in numeric.columns if not np.isfinite(numeric[column]).any()
    ]
    infinite = [column for column in numeric.columns if np.isinf(numeric[column]).any()]
    constant = []
    for column in numeric.columns:
        finite = numeric[column][np.isfinite(numeric[column])]
        if not finite.empty and finite.nunique(dropna=True) <= 1:
            constant.append(column)
    missing: list[str] = []
    unexpected: list[str] = []
    if args.profile is not None:
        payload = describe_feature_schema(
            sensor=args.sensor,
            profile=args.profile,
            gsd_cm_per_px=args.gsd_cm_per_px,
            image_shape=(32, 32),
            scale_basis=args.structural_scale_basis,
            excluded_families=(),
        )
        expected = set()
        for item in payload["sensors"].values():
            expected.update(
                column
                for column in item["columns"]
                if not column.startswith("metadata_")
            )
        observed = {
            column
            for column in df.columns
            if column != "file_name" and not column.startswith("metadata_")
        }
        missing = sorted(expected - observed)
        unexpected = sorted(observed - expected)
    print(args.input)
    print(f"  rows: {df.shape[0]}")
    print(f"  columns: {df.shape[1]}")
    print(f"  duplicate_columns: {len(duplicate_columns)}")
    print(f"  missing_expected_columns: {len(missing)}")
    print(f"  unexpected_columns: {len(unexpected)}")
    print(f"  all_nan_columns: {len(all_nan)}")
    print(f"  infinite_columns: {len(infinite)}")
    print(f"  constant_columns: {len(constant)}")
    print(
        f"  metadata_columns: {sum(1 for column in df.columns if column.startswith('metadata_'))}"
    )
    for label, values in (
        ("missing_examples", missing),
        ("unexpected_examples", unexpected),
        ("all_nan_examples", all_nan),
        ("infinite_examples", infinite),
        ("constant_examples", constant),
    ):
        if values:
            print(f"  {label}: {', '.join(values[:10])}")
    return 1 if duplicate_columns or missing or infinite else 0
