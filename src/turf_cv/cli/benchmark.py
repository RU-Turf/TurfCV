"""`turfcv benchmark` command."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from turf_cv.features import (
    compute_ms_structural_features,
    compute_rgb_structural_features,
)
from turf_cv.features.structural.manifest import structural_production_plan


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "benchmark",
        help="Benchmark structural profile computation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--sensor",
        choices=["rgb", "ms", "both"],
        default="both",
        help="Sensor to benchmark.",
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=["minimal", "core", "extended"],
        default=["minimal", "core", "extended"],
        help="Profiles to benchmark.",
    )
    parser.add_argument(
        "--repetitions", type=int, default=3, help="Repeated measurements per profile."
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional JSON output path."
    )
    parser.set_defaults(func=run)


def _fixture(sensor: str) -> np.ndarray:
    rng = np.random.default_rng(301 if sensor == "rgb" else 302)
    if sensor == "rgb":
        return rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)
    return rng.random((48, 48, 4), dtype=np.float32)


def _measure(sensor: str, profile: str, repetitions: int) -> dict[str, Any]:
    image = _fixture(sensor)
    function = (
        compute_rgb_structural_features
        if sensor == "rgb"
        else compute_ms_structural_features
    )
    plan = structural_production_plan(
        sensor=sensor, profile=profile, pixel_size_cm=0.55, image_shape=image.shape[:2]
    )
    timings = []
    outputs = {}
    for _ in range(repetitions):
        start = time.perf_counter()
        outputs = function(
            image, pixel_size_cm=0.55, feature_profile=profile, cluster_max_pixels=400
        )
        timings.append(time.perf_counter() - start)
    return {
        "sensor": sensor,
        "profile": profile,
        "median_runtime_seconds": statistics.median(timings),
        "runtime_seconds_all": timings,
        "runtime_seconds_spread": max(timings) - min(timings),
        "feature_count": len(outputs),
        "family_count": len(plan.families),
        "selected_computation_targets": len(plan.production_keys_by_target),
    }


def run(args: argparse.Namespace) -> int:
    if args.repetitions < 1:
        raise ValueError("--repetitions must be at least 1.")
    sensors = ("rgb", "ms") if args.sensor == "both" else (args.sensor,)
    rows = [
        _measure(sensor, profile, args.repetitions)
        for sensor in sensors
        for profile in args.profiles
    ]
    payload = {"repetitions": args.repetitions, "results": rows}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )
    for row in rows:
        print(
            f"{row['sensor']} {row['profile']}: {row['median_runtime_seconds']:.4f}s median, "
            f"spread {row['runtime_seconds_spread']:.4f}s, {row['feature_count']} features, "
            f"{row['family_count']} families, {row['selected_computation_targets']} targets"
        )
    return 0
