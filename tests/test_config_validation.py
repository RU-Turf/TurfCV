import pytest

from turf_cv.config import ConfigValidationError, validate_config


def test_unsupported_algorithm_settings_raise() -> None:
    with pytest.raises(ConfigValidationError, match="rgb.texture"):
        validate_config(
            {"rgb": {"feature_profile": "extended", "texture": {"glcm_levels": 64}}}
        )


def test_invalid_structural_family_always_raises() -> None:
    with pytest.raises(ConfigValidationError, match="unknown_family"):
        validate_config(
            {
                "rgb": {
                    "feature_profile": "extended",
                    "structural": {"skip_families": ["unknown_family"]},
                }
            }
        )


def test_unknown_config_key_always_raises() -> None:
    with pytest.raises(ConfigValidationError, match="rgb.unused"):
        validate_config({"rgb": {"feature_profile": "extended", "unused": True}})


def test_collapsed_gsd_alias_is_rejected() -> None:
    with pytest.raises(ConfigValidationError, match="collapse"):
        validate_config(
            {
                "rgb": {
                    "feature_profile": "extended",
                    "gsd": {"override_cm_per_px": 0.55, "collapse": True},
                }
            }
        )


def test_structural_scale_basis_is_valid() -> None:
    assert validate_config({"rgb": {"structural": {"scale_basis": "physical"}}}) is None


def test_structural_naming_mode_is_rejected() -> None:
    with pytest.raises(
        ConfigValidationError,
        match="Unknown structural configuration field: naming_mode",
    ):
        validate_config({"rgb": {"structural": {"naming_mode": "harmonized"}}})


def test_ms_top_level_radiometry_alias_is_rejected() -> None:
    with pytest.raises(ConfigValidationError, match=r"ms[.]scale"):
        validate_config({"ms": {"sca" + "le": 10000}})


def test_ms_nested_radiometry_alias_is_rejected() -> None:
    with pytest.raises(ConfigValidationError, match=r"ms[.]radiometry[.]scale_"):
        validate_config({"ms": {"radiometry": {"scale" + "_factor": 10000}}})


def test_ms_radiometry_scale_is_valid() -> None:
    assert (
        validate_config(
            {"ms": {"radiometry": {"units": "scaled_reflectance", "scale": 10000}}}
        )
        is None
    )
