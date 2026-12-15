import csv
import warnings
from pathlib import Path

import numpy as np

from turf_cv.features import (
    compute_ms_first_order_features,
    compute_ms_index_features,
    compute_ms_segmentation_features,
    compute_rgb_first_order_features,
    compute_rgb_index_features,
    compute_rgb_segmentation_features,
)
from turf_cv.features.structural.manifest import STRUCTURAL_FAMILIES
from turf_cv.inputs import classify_image_type, load_ms_image, load_rgb_image
from turf_cv.schema import build_feature_plan, canonical_feature_row

ROOT = Path(__file__).resolve().parents[1]
DATASET2_PROOFS_DIR = ROOT / "sample_datasets" / "dataset2_feature_proofs"
EXPECTED_VALUES_CSV = DATASET2_PROOFS_DIR / "expected_minimal_feature_values.csv"


def _minimal_nonstructural_plan(sensor: str):
    return build_feature_plan(
        sensor=sensor,  # type: ignore[arg-type]
        profile="minimal",
        pixel_size_cm=None,
        image_shape=(100, 100),
        skipped_families=tuple(STRUCTURAL_FAMILIES),
    )


def _minimal_nonstructural_row(sensor: str, path: Path) -> dict[str, float | str]:
    if sensor == "rgb":
        assert classify_image_type(path) == "rgb"
        image = load_rgb_image(path)
        if image.ndim == 3 and image.shape[2] > 3:
            image = image[:, :, :3]
        plan = _minimal_nonstructural_plan("rgb")
        row = {}
        row.update(
            compute_rgb_first_order_features(
                image, selected_features=plan.first_order_local_names
            )
        )
        row.update(
            compute_rgb_index_features(image, selected_features=plan.index_local_names)
        )
        segmentation, _mask, _source = compute_rgb_segmentation_features(
            image,
            selected_features=plan.segmentation_local_names,
        )
        row.update(segmentation)
        return canonical_feature_row("rgb", row)

    assert sensor == "ms"
    assert classify_image_type(path) == "ms"
    image, _meta = load_ms_image(path)
    plan = _minimal_nonstructural_plan("ms")
    row = {}
    row.update(
        compute_ms_first_order_features(
            image, selected_features=plan.first_order_local_names
        )
    )
    row.update(
        compute_ms_index_features(image, selected_features=plan.index_local_names)
    )
    segmentation, _mask, _source = compute_ms_segmentation_features(
        image,
        selected_features=plan.segmentation_local_names,
    )
    row.update(segmentation)
    return canonical_feature_row("ms", row)


def test_dataset2_feature_proofs_cover_current_minimal_nonstructural_features():
    with EXPECTED_VALUES_CSV.open(newline="", encoding="utf-8") as fh:
        expected_rows = list(csv.DictReader(fh))

    assert expected_rows
    expected_columns_by_sensor = {
        sensor: {
            row["target_column"] for row in expected_rows if row["sensor"] == sensor
        }
        for sensor in ("rgb", "ms")
    }
    for sensor in ("rgb", "ms"):
        plan = _minimal_nonstructural_plan(sensor)
        assert expected_columns_by_sensor[sensor] == set(plan.canonical_names)
        assert len(plan.structural_local_names) == 0

    computed_by_file: dict[tuple[str, str], dict[str, float | str]] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for record in expected_rows:
            sensor = record["sensor"]
            file_name = record["file_name"]
            key = (sensor, file_name)
            if key not in computed_by_file:
                computed_by_file[key] = _minimal_nonstructural_row(
                    sensor, DATASET2_PROOFS_DIR / sensor / file_name
                )

    assert not any(issubclass(item.category, RuntimeWarning) for item in caught)

    for record in expected_rows:
        row = computed_by_file[(record["sensor"], record["file_name"])]
        target = record["target_column"]
        assert target in row
        assert np.isclose(
            float(row[target]), float(record["expected_value"]), rtol=1e-6, atol=1e-6
        ), record
