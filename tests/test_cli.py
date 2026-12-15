import csv
import json
import shutil
from argparse import Namespace
from collections import Counter
from pathlib import Path

import pytest

from turf_cv.cli import main
from turf_cv.config import build_effective_config
from turf_cv.export import write_combined_rows
from turf_cv.run_plan import planned_outputs

ROOT = Path(__file__).resolve().parents[1]
DATASET1_TEST_DIR = ROOT / "sample_datasets" / "dataset1_minimal_test"


def test_invalid_command_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        main(["not-a-command"])

    assert exc.value.code != 0


def test_extract_missing_inputs_returns_nonzero(monkeypatch):
    import turf_cv.runtime as runtime

    monkeypatch.setattr(runtime, "setup_logging", lambda *_args, **_kwargs: None)

    assert main(["extract", "--profile", "minimal"]) == 2


def test_extract_log_records_reproducible_command():
    output = ROOT / "outputs" / "test_cli_command_log"
    shutil.rmtree(output, ignore_errors=True)

    result = main(["extract", "--profile", "minimal", "--output", str(output)])

    assert result == 2
    logs = sorted((output / "logs").glob("features_*.log"))
    assert len(logs) == 1
    content = logs[0].read_text(encoding="utf-8")
    assert content.startswith("# TurfCV reproducibility\ncommand: ")
    assert '"turfcv", "extract", "--profile", "minimal", "--output"' in content


def test_extract_invalid_profile_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        main(["extract", "--profile", "tiny"])

    assert exc.value.code != 0


def test_extract_unknown_structural_scale_basis_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        main(["extract", "--rgb-input", "unused", "--structural-scale-basis", "legacy"])

    assert exc.value.code != 0


def test_extract_help_uses_final_embedding_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["extract", "--help"])

    output = capsys.readouterr().out
    assert exc.value.code == 0
    assert "--embeddings" in output
    assert "--embeddings-only" in output
    assert "--save-preprocessed" in output
    assert "--include-diagnostics" in output
    assert "--diagnostic" in output
    assert "--write-vit-output" not in output
    assert "--vit-feature-set" not in output


def test_validate_config_unknown_key_returns_nonzero():
    config = ROOT / "outputs" / "test_cli_bad_config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps({"rgb": {"unused": True}}), encoding="utf-8")

    assert main(["validate-config", "--config", str(config)]) == 2


def test_extract_dry_run_prints_plan(monkeypatch, capsys):
    import turf_cv.runtime as runtime

    monkeypatch.setattr(runtime, "setup_logging", lambda *_args, **_kwargs: None)

    result = main(
        [
            "extract",
            "--rgb-input",
            str(DATASET1_TEST_DIR / "rgb"),
            "--ms-input",
            str(DATASET1_TEST_DIR / "ms"),
            "--config",
            str(ROOT / "configs" / "auto_template.json"),
            "--profile",
            "minimal",
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "Detected inputs" in output
    assert "Feature plan" in output
    assert "expected RGB feature count" in output


def test_embeddings_only_dry_run_omits_handcrafted_outputs(monkeypatch, capsys):
    import turf_cv.runtime as runtime

    monkeypatch.setattr(runtime, "setup_logging", lambda *_args, **_kwargs: None)

    result = main(
        [
            "extract",
            "--rgb-input",
            str(DATASET1_TEST_DIR / "rgb"),
            "--config",
            str(ROOT / "configs" / "auto_template.json"),
            "--segmentation",
            "whole",
            "--embeddings",
            "cls",
            "--embeddings-only",
            "--dry-run",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "embeddings only: True" in output
    assert "vit_embeddings.csv" in output
    assert "expected RGB feature count" not in output
    assert "extended_features.csv" not in output


def test_embeddings_only_requires_embedding_selection(monkeypatch):
    import turf_cv.runtime as runtime

    monkeypatch.setattr(runtime, "setup_logging", lambda *_args, **_kwargs: None)

    assert main(["extract", "--segmentation", "whole", "--embeddings-only"]) == 2


def test_explicit_and_mixed_inputs_are_rejected(monkeypatch):
    import turf_cv.runtime as runtime

    monkeypatch.setattr(runtime, "setup_logging", lambda *_args, **_kwargs: None)

    result = main(
        [
            "extract",
            "--input",
            str(DATASET1_TEST_DIR),
            "--rgb-input",
            str(DATASET1_TEST_DIR / "rgb"),
            "--dry-run",
        ]
    )

    assert result == 2


def test_profile_export_restrictions_only_allow_selected_or_lower():
    args = Namespace(
        output=Path("out"),
        also_export_lower_profiles=True,
        segmentation="whole",
        embeddings="none",
        proofs=False,
        save_preprocessed=False,
    )

    minimal = planned_outputs(args, "minimal")["feature_csvs"]
    core = planned_outputs(args, "core")["feature_csvs"]
    extended = planned_outputs(args, "extended")["feature_csvs"]

    assert minimal == ["out\\minimal_features.csv"] or minimal == [
        "out/minimal_features.csv"
    ]
    assert len(core) == 2
    assert any("minimal_features.csv" in name for name in core)
    assert any("core_features.csv" in name for name in core)
    assert len(extended) == 3
    assert not any("extended_features.csv" in name for name in core)


def test_diagnostic_outputs_are_planned_separately():
    args = Namespace(
        output=Path("out"),
        also_export_lower_profiles=False,
        segmentation="both",
        embeddings="none",
        proofs=False,
        save_preprocessed=False,
        include_diagnostics=True,
    )

    diagnostics = planned_outputs(args, "extended")["diagnostic_csvs"]

    assert len(diagnostics) == 2
    assert any("segmented_diagnostics.csv" in name for name in diagnostics)
    assert any("whole_image_diagnostics.csv" in name for name in diagnostics)


def test_save_preprocessed_is_included_in_planned_outputs():
    args = Namespace(
        output=Path("out"),
        also_export_lower_profiles=False,
        segmentation="segmented",
        embeddings="none",
        proofs=False,
        save_preprocessed=True,
    )

    directories = planned_outputs(args, "extended")["preprocessed_directories"]

    assert any("preprocessed" in name and "rgb" in name for name in directories)
    assert any("preprocessed" in name and "ms" in name for name in directories)
    assert any(
        "preprocessed" in name and "ms_pseudocolor" in name for name in directories
    )


def test_save_preprocessed_runtime_passes_output_directories(monkeypatch):
    import turf_cv.runtime as runtime

    calls = {}
    resolved = Namespace(
        rgb_paths=[Path("rgb_plot.tif")],
        ms_paths=[Path("ms_plot.tif")],
        validation_failure_rows=[],
        validation_failure_feature_rows=[],
    )

    monkeypatch.setattr(runtime, "setup_logging", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime, "load_config", lambda _path: {})
    monkeypatch.setattr(
        runtime,
        "build_effective_config",
        lambda _raw, _args: {
            "rgb": {"feature_profile": "extended"},
            "ms": {"feature_profile": "extended"},
        },
    )
    monkeypatch.setattr(
        runtime, "resolve_inputs_with_validation_rows", lambda _args, _config: resolved
    )
    monkeypatch.setattr(
        runtime,
        "feature_extraction_config",
        lambda _config, *, sensor, segmentation_mode: {
            "sensor": sensor,
            "segmentation_mode": segmentation_mode,
        },
    )

    def fake_collect_rgb(_paths, _config, **kwargs):
        calls["rgb"] = kwargs
        return [], []

    def fake_collect_ms(_paths, _config, **kwargs):
        calls["ms"] = kwargs
        return [], []

    monkeypatch.setattr(runtime, "collect_rgb_feature_rows", fake_collect_rgb)
    monkeypatch.setattr(runtime, "collect_ms_feature_rows", fake_collect_ms)
    monkeypatch.setattr(runtime, "write_failure_rows", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        runtime, "write_profile_feature_csvs", lambda *_args, **_kwargs: None
    )

    output = Path("out")
    result = runtime.run_extraction(
        Namespace(
            output=output,
            config=None,
            print_config=False,
            dry_run=False,
            proofs=False,
            save_preprocessed=True,
            segmentation="segmented",
            strict=False,
            workers=1,
            include_metadata=False,
            also_export_lower_profiles=False,
            embeddings="none",
            log_level="INFO",
        )
    )

    assert result == 0
    assert calls["rgb"]["preprocessed_output_dir"] == output / "preprocessed" / "rgb"
    assert calls["ms"]["preprocessed_output_dir"] == output / "preprocessed" / "ms"
    assert (
        calls["ms"]["pseudocolor_preprocessed_output_dir"]
        == output / "preprocessed" / "ms_pseudocolor"
    )


def test_embeddings_only_runtime_skips_handcrafted_extraction(monkeypatch):
    import turf_cv.features as features
    import turf_cv.runtime as runtime

    resolved = Namespace(
        rgb_paths=[Path("rgb_plot.tif")],
        ms_paths=[],
        validation_failure_rows=[],
        validation_failure_feature_rows=[],
    )
    written = {}

    class FakeExtractor:
        device = "cpu"

        def __init__(self, *, return_patch_tokens):
            assert return_patch_tokens is False

    monkeypatch.setattr(runtime, "setup_logging", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runtime, "load_config", lambda _path: {})
    monkeypatch.setattr(
        runtime,
        "build_effective_config",
        lambda _raw, _args: {
            "rgb": {"feature_profile": "extended"},
            "ms": {"feature_profile": "extended"},
        },
    )
    monkeypatch.setattr(
        runtime, "resolve_inputs_with_validation_rows", lambda _args, _config: resolved
    )
    monkeypatch.setattr(features, "ViTEmbeddingExtractor", FakeExtractor)
    monkeypatch.setattr(
        runtime,
        "collect_rgb_feature_rows",
        lambda *_args, **_kwargs: pytest.fail(
            "handcrafted RGB extraction must be skipped"
        ),
    )
    monkeypatch.setattr(
        runtime,
        "collect_rgb_vit_rows",
        lambda *_args, **_kwargs: (
            [{"file_name": "rgb_plot.tif", "rgb_vit_cls_000": 1.0}],
            [],
        ),
    )
    monkeypatch.setattr(
        runtime,
        "write_embedding_rows",
        lambda rows, path, **_kwargs: written.update(rows=rows, path=path),
    )
    monkeypatch.setattr(runtime, "write_failure_rows", lambda *_args, **_kwargs: None)

    result = runtime.run_extraction(
        Namespace(
            output=Path("out"),
            config=None,
            print_config=False,
            dry_run=False,
            proofs=False,
            save_preprocessed=False,
            also_export_lower_profiles=False,
            pair_sensors=False,
            segmentation="whole",
            strict=False,
            include_metadata=False,
            include_diagnostics=False,
            embeddings="cls",
            embeddings_only=True,
            log_level="INFO",
        )
    )

    assert result == 0
    assert written["path"] == Path("out") / "vit_embeddings.csv"
    assert written["rows"][0]["file_name"] == "rgb_plot.tif"


def test_repeated_family_exclusions_and_embedding_selection():
    args = Namespace(
        profile="core",
        gsd_cm_per_px=0.55,
        structural_scale_basis="pixel",
        strict=True,
        exclude_family=["gabor", "grid_uniformity", "gabor"],
    )

    config = build_effective_config({"rgb": {}, "ms": {}}, args)

    assert config["rgb"]["feature_profile"] == "core"
    assert config["rgb"]["gsd"]["override_cm_per_px"] == 0.55
    assert config["rgb"]["structural"]["scale_basis"] == "pixel"
    assert config["rgb"]["structural"]["skip_families"] == ["gabor", "grid_uniformity"]


def test_schema_json_output(capsys):
    result = main(
        ["schema", "--sensor", "rgb", "--profile", "minimal", "--format", "json"]
    )

    payload = json.loads(capsys.readouterr().out)
    assert result == 0
    assert payload["profile"] == "minimal"
    assert "rgb" in payload["sensors"]
    assert payload["sensors"]["rgb"]["total_feature_count"] > 0


def test_include_metadata_export_deduplicates_planned_metadata_columns():
    output = ROOT / "outputs" / "test_cli_metadata_dedup.csv"
    row = {
        "file_name": "plot.tif",
        "metadata_rgb_image_width": 32,
        "metadata_rgb_image_height": 32,
        "metadata_rgb_gsd_cm_per_px": 1.0,
        "rgb_first_order_green_mean": 0.42,
    }

    try:
        write_combined_rows(
            [row], output, feature_profile="minimal", include_metadata=True
        )
        with output.open(newline="", encoding="utf-8-sig") as fh:
            header = next(csv.reader(fh))
    finally:
        output.unlink(missing_ok=True)

    duplicates = sorted(name for name, count in Counter(header).items() if count > 1)
    assert duplicates == []
