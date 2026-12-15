"""Output planning for TurfCV extraction runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .schema import (
    FEATURE_PROFILES,
    PROFILE_RANK,
    build_feature_plan,
    normalize_profile,
)


def _image_shape_for(paths: Sequence[Path]) -> tuple[int, int]:
    if not paths:
        return (32, 32)
    import rasterio

    with rasterio.open(paths[0]) as src:
        return int(src.height), int(src.width)


def feature_counts(
    config: Mapping[str, Mapping[str, Any]],
    rgb_paths: Sequence[Path],
    ms_paths: Sequence[Path],
) -> dict[str, object]:
    """Return planned feature counts by sensor and family."""

    result: dict[str, object] = {}
    for sensor, paths in (("rgb", rgb_paths), ("ms", ms_paths)):
        sensor_config = dict(config.get(sensor, {}))
        gsd_value = dict(sensor_config.get("gsd", {})).get("override_cm_per_px")
        gsd = None if gsd_value is None else float(gsd_value)
        structural = dict(sensor_config.get("structural", {}))
        plan = build_feature_plan(
            sensor=sensor,  # type: ignore[arg-type]
            profile=sensor_config.get("feature_profile", "extended"),
            pixel_size_cm=gsd,
            image_shape=_image_shape_for(paths),
            scale_basis=str(structural.get("scale_basis", "both")),
            skipped_families=tuple(
                str(name) for name in structural.get("skip_families", ())
            ),
        )
        result[sensor] = {
            "count": len(plan.canonical_names),
            "by_family": {
                "first_order": len(plan.first_order_local_names),
                "indices": len(plan.index_local_names),
                "segmentation": len(plan.segmentation_local_names),
                "structural": len(plan.structural_local_names),
            },
        }
    return result


def planned_outputs(
    args: object, selected_profile: str
) -> dict[str, list[str] | str | None]:
    """Return the output files/directories an extraction run will create."""

    output = Path(getattr(args, "output"))
    selected = normalize_profile(selected_profile)
    export_profiles = (
        [
            profile
            for profile in FEATURE_PROFILES
            if PROFILE_RANK[profile] <= PROFILE_RANK[selected]
        ]
        if getattr(args, "also_export_lower_profiles", False)
        else [selected]
    )
    embeddings_only = bool(getattr(args, "embeddings_only", False))
    feature_csvs = (
        []
        if embeddings_only
        else [str(output / f"{profile}_features.csv") for profile in export_profiles]
    )
    diagnostic_csvs = []
    if getattr(args, "include_diagnostics", False) and not embeddings_only:
        diagnostic_csvs = (
            [
                str(output / "segmented_diagnostics.csv"),
                str(output / "whole_image_diagnostics.csv"),
            ]
            if getattr(args, "segmentation", "segmented") == "both"
            else [str(output / "diagnostics.csv")]
        )
    embedding_csvs = (
        []
        if getattr(args, "embeddings", "none") == "none"
        else [str(output / "vit_embeddings.csv")]
    )
    if (
        getattr(args, "include_diagnostics", False)
        and getattr(args, "embeddings", "none") != "none"
    ):
        diagnostic_csvs.append(str(output / "vit_diagnostics.csv"))
    preprocessed_directories = (
        [
            str(output / "preprocessed" / "rgb"),
            str(output / "preprocessed" / "ms"),
            str(output / "preprocessed" / "ms_pseudocolor"),
        ]
        if getattr(args, "save_preprocessed", False) and not embeddings_only
        else []
    )
    return {
        "feature_csvs": feature_csvs,
        "segmented_csvs": [],
        "diagnostic_csvs": diagnostic_csvs,
        "embedding_csvs": embedding_csvs,
        "preprocessed_directories": preprocessed_directories,
        "proof_directory": (
            str(output / "proofs")
            if getattr(args, "proofs", False) and not embeddings_only
            else None
        ),
    }


def print_run_plan(
    args: object,
    config: Mapping[str, Mapping[str, Any]],
    rgb_paths: Sequence[Path],
    ms_paths: Sequence[Path],
) -> None:
    """Print dry-run input, configuration, feature, and output details."""

    selected_profile = str(config["rgb"].get("feature_profile", "extended")).lower()
    counts = (
        None
        if getattr(args, "embeddings_only", False)
        else feature_counts(config, rgb_paths, ms_paths)
    )
    print("Detected inputs")
    print(f"  RGB images: {len(rgb_paths)}")
    print(f"  MS images: {len(ms_paths)}")
    print("")
    print("Configuration")
    config_path = getattr(args, "config", None)
    print(f"  config file: {config_path if config_path else '(defaults)'}")
    print(
        "  effective overrides: "
        f"profile={selected_profile}, "
        f"structural_scale_basis={getattr(args, 'structural_scale_basis', 'both')}, "
        f"gsd_cm_per_px={getattr(args, 'gsd_cm_per_px', None)}"
    )
    print("")
    print("Computation")
    print(f"  selected profile: {selected_profile}")
    print(f"  segmentation mode: {getattr(args, 'segmentation', 'segmented')}")
    print(
        f"  structural scale basis: {getattr(args, 'structural_scale_basis', 'both')}"
    )
    excluded = getattr(args, "exclude_family", []) or []
    print(f"  excluded families: {', '.join(excluded) if excluded else '(none)'}")
    print(f"  embeddings: {getattr(args, 'embeddings', 'none')}")
    print(f"  embeddings only: {bool(getattr(args, 'embeddings_only', False))}")
    print(f"  workers: {getattr(args, 'workers', 1)}")
    print(f"  strict mode: {bool(getattr(args, 'strict', False))}")
    print("")
    print("Expected outputs")
    for key, value in planned_outputs(args, selected_profile).items():
        if isinstance(value, list):
            print(f"  {key}:")
            for item in value:
                print(f"    {item}")
        else:
            print(f"  {key}: {value or '(none)'}")
    print("")
    if not getattr(args, "embeddings_only", False):
        print("Feature plan")
        for sensor in ("rgb", "ms"):
            sensor_counts = counts[sensor]  # type: ignore[index]
            print(f"  expected {sensor.upper()} feature count: {sensor_counts['count']}")  # type: ignore[index]
            for family, count in sensor_counts["by_family"].items():  # type: ignore[index]
                print(f"    {family}: {count}")


__all__ = [
    "feature_counts",
    "planned_outputs",
    "print_run_plan",
]
