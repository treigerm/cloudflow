import numpy as np
import pytest

from cloudflow.normalization import (
    MODIS_L2_BOUNDS,
    denormalize_cams,
    denormalize_era5,
    denormalize_modis,
    load_cams_stats,
    load_era5_stats,
    load_l2_stats,
    load_modis_stats,
    normalize_cams,
    normalize_era5,
    normalize_modis,
    resolve_l2_bounds,
)

BANDS = ["1", "3", "4", "29", "31", "32"]
L2 = ["cloud_top_temperature", "cloud_top_pressure", "cloud_water_path", "cloud_optical_thickness"]


def test_bundled_modis_stats_cover_released_bands():
    stats = load_modis_stats(BANDS, L2, l2_bounds={"cloud_optical_thickness": [0, 150]})
    assert stats["min"].shape == stats["max"].shape == (10,)
    assert (stats["max"] > stats["min"]).all()
    # L2 channels use the physical bounds, with the COT override applied.
    assert stats["min"][-4:].tolist() == [150, 1, 0, 0]
    assert stats["max"][-4:].tolist() == [350, 1110, 9000, 150]


def test_unknown_band_raises():
    with pytest.raises(ValueError, match="No MODIS stats"):
        load_modis_stats(["2"])


def test_modis_roundtrip():
    stats = load_modis_stats(BANDS)
    x = np.random.default_rng(0).uniform(0, 50, (6, 4, 5))
    np.testing.assert_allclose(denormalize_modis(normalize_modis(x, stats), stats), x)


def test_era5_stats_layout_with_surface_variables():
    variables = ["vertical_velocity", "temperature"]
    levels = [500, 850, 1000]
    stats = load_era5_stats(variables, levels, ["sea_surface_temperature"])
    assert stats["mean"].shape == (7,)
    # Variable-major, one shared value per variable; surface last.
    assert len(set(stats["mean"][:3])) == 1 and len(set(stats["mean"][3:6])) == 1
    assert stats["mean"][0] != stats["mean"][3]
    x = np.random.default_rng(0).normal(size=(7, 11))  # compact (C, points) layout
    np.testing.assert_allclose(denormalize_era5(normalize_era5(x, stats), stats), x)


def test_era5_missing_variable_raises():
    with pytest.raises(ValueError, match="No ERA5 stats"):
        load_era5_stats(["not_a_variable"], [500])


def test_cams_log_transform_and_roundtrip():
    var = ["total_aerosol_optical_depth_550nm"]
    stats = load_cams_stats(var)
    aod = np.array([[0.05, 0.1, 0.5]])
    z = normalize_cams(aod, var, stats)
    expected = (np.log(aod) - stats["mean"][0]) / stats["std"][0]
    np.testing.assert_allclose(z, expected)
    np.testing.assert_allclose(denormalize_cams(z, var, stats), aod)


def test_cams_transform_mismatch_raises(tmp_path):
    path = tmp_path / "cams.json"
    path.write_text(
        '{"total_aerosol_optical_depth_550nm": {"transform": "none", "mean": 0, "std": 1}}'
    )
    with pytest.raises(ValueError, match="transform"):
        load_cams_stats(["total_aerosol_optical_depth_550nm"], stats_path=str(path))


def test_l2_bounds_override_and_validation():
    bounds = resolve_l2_bounds({"cloud_optical_thickness": [0, 150]})
    assert bounds["cloud_optical_thickness"] == (0, 150)
    assert bounds["cloud_top_pressure"] == MODIS_L2_BOUNDS["cloud_top_pressure"]
    with pytest.raises(ValueError, match="unknown L2 channel"):
        resolve_l2_bounds({"foo": [0, 1]})
    with pytest.raises(ValueError, match="min < max"):
        resolve_l2_bounds({"cloud_water_path": [5, 1]})


def test_l2_stats_bundled():
    stats = load_l2_stats()
    for ch in L2:
        assert {"mean", "min", "max"} <= set(stats[ch])
