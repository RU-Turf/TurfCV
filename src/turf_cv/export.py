"""CSV export for canonical feature rows."""

from __future__ import annotations

import csv
import logging
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from .schema import (
    FEATURE_PROFILES,
    PROFILE_RANK,
    build_feature_plan,
    normalize_profile,
)

_DIAGNOSTIC_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"^diagnostic_",
        r"^feature_(status|error)_",
        r"(^|_)(status|error)($|_)",
        r"valid_format$",
        r"processing_status$",
        r"segmentation_(needssegment|status)$",
        r"radiometry_(status|warning)$",
        r"gsd_(source|warning)$",
        r"(^|_)adaptive_scale.*px($|_)",
        r"(^|_)candidate_scale",
        r"(^|_)scale_available",
        r"(^|_)scale_count$",
        r"(^|_)bin_count$",
        r"(^|_)n_cells_used$",
    )
)


def _is_diagnostic_column(name: str) -> bool:
    """Return True for provenance/QC columns, not phenotyping measurements."""

    return any(pattern.search(name) for pattern in _DIAGNOSTIC_PATTERNS)


def _metadata_columns(
    columns: Iterable[str], *, profile: str | None = None
) -> list[str]:
    minimal_preferred = (
        "metadata_input_path",
        "metadata_input_name",
        "metadata_input_extension",
        "metadata_input_sensor",
        "metadata_rgb_image_path",
        "metadata_rgb_image_name",
        "metadata_rgb_image_extension",
        "metadata_ms_image_path",
        "metadata_ms_image_name",
        "metadata_ms_image_extension",
    )
    preferred = (
        *minimal_preferred,
        "metadata_rgb_image_resolution_x",
        "metadata_rgb_image_resolution_y",
        "metadata_rgb_image_gsd_x",
        "metadata_rgb_image_gsd_y",
        "metadata_rgb_image_gsd_mean",
        "metadata_rgb_image_width",
        "metadata_rgb_image_height",
        "metadata_rgb_gsd_cm_per_px",
        "metadata_ms_image_resolution_x",
        "metadata_ms_image_resolution_y",
        "metadata_ms_image_gsd_x",
        "metadata_ms_image_gsd_y",
        "metadata_ms_image_gsd_mean",
        "metadata_ms_image_width",
        "metadata_ms_image_height",
        "metadata_ms_gsd_cm_per_px",
        "metadata_ms_radiometry_units",
        "metadata_ms_radiometry_scale",
        "metadata_ms_radiometry_input_min",
        "metadata_ms_radiometry_input_max",
        "metadata_ms_radiometry_loaded_min",
        "metadata_ms_radiometry_loaded_max",
    )
    preferred = minimal_preferred if profile == "minimal" else preferred
    available = set(columns)
    ordered = [name for name in preferred if name in available]
    if profile != "minimal":
        ordered.extend(
            sorted(
                name
                for name in columns
                if name.startswith("metadata_")
                and name not in ordered
                and not _is_diagnostic_column(name)
            )
        )
    return ordered


_PAIR_TOKEN_RE = re.compile(r"(?i)(?:[_\-\s]*(rgb|ms))$")


def _auto_pair_key(name: str) -> str:
    stem = Path(str(name)).stem
    return _PAIR_TOKEN_RE.sub("", stem)


def _row_sensor(row: Dict) -> str | None:
    sensor = row.get("metadata_input_sensor")
    if sensor in {"rgb", "ms"}:
        return str(sensor)
    name = str(row.get("file_name", ""))
    lowered = Path(name).stem.lower()
    if lowered.endswith("_rgb") or lowered.endswith("-rgb") or lowered.endswith(" rgb"):
        return "rgb"
    if lowered.endswith("_ms") or lowered.endswith("-ms") or lowered.endswith(" ms"):
        return "ms"
    return None


def _minimal_pair_metadata(row: Dict, sensor: str) -> dict[str, object]:
    image_name = (
        row.get(f"metadata_{sensor}_image_name")
        or row.get("metadata_input_name")
        or row.get("file_name")
    )
    image_path = row.get(f"metadata_{sensor}_image_path") or row.get(
        "metadata_input_path"
    )
    metadata = {f"metadata_{sensor}_image_name": image_name}
    if image_path is not None:
        metadata[f"metadata_{sensor}_image_path"] = image_path
    return metadata


def _required_pair_identity_columns(columns: Iterable[str]) -> list[str]:
    available = set(columns)
    return [
        col
        for col in (
            "record_key",
            "metadata_rgb_image_name",
            "metadata_ms_image_name",
            "metadata_rgb_image_path",
            "metadata_ms_image_path",
        )
        if col in available
    ]


def _load_pairing_table(path: Path | None) -> dict[tuple[str, str], str]:
    if path is None:
        return {}
    mapping: dict[tuple[str, str], str] = {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or ())
        if "record_key" not in fieldnames:
            raise ValueError("--pairing-table must include a record_key column.")
        for sensor in ("rgb", "ms"):
            if (
                f"{sensor}_file" not in fieldnames
                and f"{sensor}_path" not in fieldnames
            ):
                raise ValueError(
                    "--pairing-table must include rgb_file/ms_file or rgb_path/ms_path columns."
                )
        for row in reader:
            record_key = str(row.get("record_key") or "").strip()
            if not record_key:
                raise ValueError(
                    "--pairing-table contains a row with an empty record_key."
                )
            for sensor in ("rgb", "ms"):
                value = str(
                    row.get(f"{sensor}_file") or row.get(f"{sensor}_path") or ""
                ).strip()
                if not value:
                    raise ValueError(
                        f"--pairing-table record {record_key!r} is missing {sensor}_file/{sensor}_path."
                    )
                mapping[(sensor, Path(value).name)] = record_key
    return mapping


def _record_key_for_row(row: Dict, *, pairing: dict[tuple[str, str], str]) -> str:
    sensor = _row_sensor(row)
    file_name = str(row.get("file_name") or row.get("metadata_input_name") or "")
    if sensor is None:
        return _auto_pair_key(file_name)
    return pairing.get((sensor, Path(file_name).name), _auto_pair_key(file_name))


def pair_sensor_rows(
    rows: List[Dict], *, pairing_table: Path | None = None
) -> List[Dict]:
    pairing = _load_pairing_table(pairing_table)
    paired: dict[str, dict[str, object]] = {}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        sensor = _row_sensor(row)
        record_key = _record_key_for_row(row, pairing=pairing)
        if not record_key:
            record_key = str(row.get("file_name", ""))
        output = paired.setdefault(
            record_key, {"file_name": record_key, "record_key": record_key}
        )
        if sensor in {"rgb", "ms"}:
            key = (record_key, sensor)
            if key in seen:
                raise ValueError(
                    f"Multiple {sensor.upper()} rows matched record_key "
                    f"{record_key!r}. Use --pairing-table to disambiguate."
                )
            seen.add(key)
            output.update(_minimal_pair_metadata(row, sensor))
            output.update(row)
            output["file_name"] = record_key
            output["record_key"] = record_key
        else:
            output.update(row)
            output["file_name"] = record_key
            output["record_key"] = record_key
    return list(paired.values())


def _diagnostic_columns(columns: Iterable[str]) -> list[str]:
    preferred = (
        "metadata_input_valid_format",
        "metadata_input_processing_status",
        "metadata_rgb_gsd_source",
        "metadata_rgb_gsd_warning",
        "metadata_rgb_valid_format",
        "metadata_rgb_processing_status",
        "metadata_rgb_error_type",
        "metadata_rgb_error_message",
        "metadata_rgb_segmentation_needssegment",
        "metadata_rgb_segmentation_status",
        "metadata_ms_gsd_source",
        "metadata_ms_gsd_warning",
        "metadata_ms_radiometry_status",
        "metadata_ms_radiometry_warning",
        "metadata_ms_valid_format",
        "metadata_ms_processing_status",
        "metadata_ms_error_type",
        "metadata_ms_error_message",
        "metadata_ms_segmentation_needssegment",
        "metadata_ms_segmentation_status",
    )
    available = set(columns)
    ordered = [name for name in preferred if name in available]
    ordered.extend(
        sorted(
            name
            for name in columns
            if name not in ordered and _is_diagnostic_column(name)
        )
    )
    return ordered


def _sensor_context(
    rows: list[Dict], sensor: str
) -> tuple[float | None, tuple[int, int]]:
    gsd_key = f"metadata_{sensor}_gsd_cm_per_px"
    height_key = f"metadata_{sensor}_image_height"
    width_key = f"metadata_{sensor}_image_width"
    for row in rows:
        if gsd_key in row and height_key in row and width_key in row:
            height = float(row[height_key])
            width = float(row[width_key])
            if not (
                math.isfinite(height)
                and math.isfinite(width)
                and height > 0
                and width > 0
            ):
                continue
            gsd = float(row[gsd_key])
            return (gsd if math.isfinite(gsd) and gsd > 0 else None), (
                int(height),
                int(width),
            )
    return None, (32, 32)


def _planned_feature_columns(
    rows: list[Dict], profile: str, columns: Iterable[str]
) -> list[str]:
    available = set(columns)
    selected: list[str] = []
    for sensor in ("rgb", "ms"):
        gsd_cm_per_px, image_shape = _sensor_context(rows, sensor)
        plan = build_feature_plan(
            sensor=sensor,  # type: ignore[arg-type]
            profile=profile,
            pixel_size_cm=gsd_cm_per_px,
            image_shape=image_shape,
            scale_basis="both",
        )
        selected.extend(
            name
            for name in plan.canonical_names
            if not name.startswith("metadata_") and not _is_diagnostic_column(name)
        )
    selected = [name for name in selected if name in available]
    return sorted(dict.fromkeys(selected))


def write_combined_rows(
    rows: List[Dict],
    output_path: Path,
    *,
    feature_profile: str = "extended",
    include_metadata: bool = False,
) -> None:
    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).set_index("file_name")
    profile = normalize_profile(feature_profile)
    metadata_cols = _metadata_columns(df.columns, profile=profile)
    feature_cols = _planned_feature_columns(rows, profile, df.columns)
    metadata_set = set(metadata_cols)
    ordered_cols = (metadata_cols if include_metadata else []) + [
        col for col in feature_cols if not (include_metadata and col in metadata_set)
    ]
    ordered_cols = list(dict.fromkeys(ordered_cols))
    df = df.reindex(columns=ordered_cols)
    df.to_csv(output_path)


def write_paired_rows(
    rows: List[Dict],
    output_path: Path,
    *,
    feature_profile: str = "extended",
    include_metadata: bool = False,
    pairing_table: Path | None = None,
) -> None:
    paired_rows = pair_sensor_rows(rows, pairing_table=pairing_table)
    if not paired_rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(paired_rows).set_index("file_name")
    profile = normalize_profile(feature_profile)
    required_identity_cols = _required_pair_identity_columns(df.columns)
    metadata_cols = (
        _metadata_columns(df.columns, profile=profile)
        if include_metadata
        else [col for col in required_identity_cols if col in df.columns]
    )
    feature_cols = _planned_feature_columns(paired_rows, profile, df.columns)
    metadata_set = set(metadata_cols)
    ordered_cols = metadata_cols + [
        col for col in feature_cols if col not in metadata_set
    ]
    df = df.reindex(columns=list(dict.fromkeys(ordered_cols)))
    df.to_csv(output_path)


def write_diagnostic_rows(rows: List[Dict], output_path: Path) -> None:
    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).set_index("file_name")
    diagnostic_cols = _diagnostic_columns(df.columns)
    df = df.reindex(columns=diagnostic_cols)
    df.to_csv(output_path)


def write_embedding_rows(
    rows: List[Dict],
    output_path: Path,
    *,
    include_metadata: bool = False,
) -> None:
    """Write learned embedding rows without handcrafted profile filtering."""

    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).set_index("file_name")
    metadata_cols = _metadata_columns(df.columns) if include_metadata else []
    embedding_cols = sorted(
        col
        for col in df.columns
        if col not in metadata_cols and not _is_diagnostic_column(col)
    )
    df = df.reindex(columns=[*metadata_cols, *embedding_cols])
    df.to_csv(output_path)


def write_profile_feature_csvs(
    rows: List[Dict],
    output_dir: Path,
    *,
    suffix: str = "features",
    include_metadata: bool = False,
    selected_profile: str = "extended",
    include_lower_profiles: bool = False,
) -> None:
    profile_logger = logging.getLogger(__name__)
    selected = normalize_profile(selected_profile)
    profiles = (
        tuple(
            profile
            for profile in FEATURE_PROFILES
            if PROFILE_RANK[profile] <= PROFILE_RANK[selected]
        )
        if include_lower_profiles
        else (selected,)
    )
    for profile in profiles:
        output_path = output_dir / f"{profile}_{suffix}.csv"
        write_combined_rows(
            rows,
            output_path,
            feature_profile=profile,
            include_metadata=include_metadata,
        )
        profile_logger.info("Wrote %s feature CSV to %s", profile, output_path)


def write_paired_profile_feature_csvs(
    rows: List[Dict],
    output_dir: Path,
    *,
    suffix: str = "features",
    include_metadata: bool = False,
    selected_profile: str = "extended",
    include_lower_profiles: bool = False,
    pairing_table: Path | None = None,
) -> None:
    profile_logger = logging.getLogger(__name__)
    selected = normalize_profile(selected_profile)
    profiles = (
        tuple(
            profile
            for profile in FEATURE_PROFILES
            if PROFILE_RANK[profile] <= PROFILE_RANK[selected]
        )
        if include_lower_profiles
        else (selected,)
    )
    for profile in profiles:
        output_path = output_dir / f"{profile}_{suffix}.csv"
        write_paired_rows(
            rows,
            output_path,
            feature_profile=profile,
            include_metadata=include_metadata,
            pairing_table=pairing_table,
        )
        profile_logger.info("Wrote paired %s feature CSV to %s", profile, output_path)


def _frame_by_file_name(rows: List[Dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame().rename_axis("file_name")
    return pd.DataFrame(rows).set_index("file_name")


def write_combined_mode_rows(
    segmented_rows: List[Dict],
    whole_image_rows: List[Dict],
    output_path: Path,
    *,
    feature_profile: str = "extended",
    include_metadata: bool = False,
    pair_sensors: bool = False,
    pairing_table: Path | None = None,
) -> None:
    if not segmented_rows and not whole_image_rows:
        return
    if pair_sensors:
        segmented_rows = pair_sensor_rows(segmented_rows, pairing_table=pairing_table)
        whole_image_rows = pair_sensor_rows(
            whole_image_rows, pairing_table=pairing_table
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile = normalize_profile(feature_profile)
    segmented_df = _frame_by_file_name(segmented_rows)
    whole_image_df = _frame_by_file_name(whole_image_rows)
    ordered_index = list(
        dict.fromkeys([*segmented_df.index.tolist(), *whole_image_df.index.tolist()])
    )
    output_parts: list[pd.DataFrame] = []

    if include_metadata:
        metadata_cols = _metadata_columns(
            [*segmented_df.columns.tolist(), *whole_image_df.columns.tolist()],
            profile=profile,
        )
        metadata_source = segmented_df.reindex(ordered_index).combine_first(
            whole_image_df.reindex(ordered_index)
        )
        output_parts.append(metadata_source.reindex(columns=metadata_cols))
    elif pair_sensors:
        identity_cols = _required_pair_identity_columns(
            [*segmented_df.columns.tolist(), *whole_image_df.columns.tolist()]
        )
        metadata_source = segmented_df.reindex(ordered_index).combine_first(
            whole_image_df.reindex(ordered_index)
        )
        output_parts.append(metadata_source.reindex(columns=identity_cols))

    for prefix, rows, df in (
        ("segmented", segmented_rows, segmented_df),
        ("whole_image", whole_image_rows, whole_image_df),
    ):
        if df.empty:
            continue
        feature_cols = _planned_feature_columns(rows, profile, df.columns)
        if feature_cols:
            output_parts.append(
                df.reindex(ordered_index)
                .reindex(columns=feature_cols)
                .rename(columns={col: f"{prefix}_{col}" for col in feature_cols})
            )

    output_df = (
        pd.concat(output_parts, axis=1)
        if output_parts
        else pd.DataFrame(index=ordered_index)
    )
    output_df.index.name = "file_name"
    output_df.to_csv(output_path)


def write_combined_mode_profile_csvs(
    segmented_rows: List[Dict],
    whole_image_rows: List[Dict],
    output_dir: Path,
    *,
    suffix: str = "features",
    include_metadata: bool = False,
    selected_profile: str = "extended",
    include_lower_profiles: bool = False,
    pair_sensors: bool = False,
    pairing_table: Path | None = None,
) -> None:
    profile_logger = logging.getLogger(__name__)
    selected = normalize_profile(selected_profile)
    profiles = (
        tuple(
            profile
            for profile in FEATURE_PROFILES
            if PROFILE_RANK[profile] <= PROFILE_RANK[selected]
        )
        if include_lower_profiles
        else (selected,)
    )
    for profile in profiles:
        output_path = output_dir / f"{profile}_{suffix}.csv"
        write_combined_mode_rows(
            segmented_rows,
            whole_image_rows,
            output_path,
            feature_profile=profile,
            include_metadata=include_metadata,
            pair_sensors=pair_sensors,
            pairing_table=pairing_table,
        )
        profile_logger.info("Wrote combined %s feature CSV to %s", profile, output_path)


def write_failure_rows(rows: List[Dict], output_path: Path) -> None:
    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)


__all__ = [
    "FEATURE_PROFILES",
    "pair_sensor_rows",
    "write_combined_mode_profile_csvs",
    "write_combined_mode_rows",
    "write_combined_rows",
    "write_diagnostic_rows",
    "write_embedding_rows",
    "write_failure_rows",
    "write_paired_profile_feature_csvs",
    "write_paired_rows",
    "write_profile_feature_csvs",
]
