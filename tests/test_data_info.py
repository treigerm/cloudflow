import pytest

from cloudflow.checkpoint import DataInfo, data_info_from_training_config, load_data_info

LEVELS = [1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350]
LEVELS += [400, 450, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950]
LEVELS += [975, 1000]

# Dataset section of the released model's training config.
TRAINING_CONFIG = {
    "dataset": {
        "type": "modis_preprocessed",
        "data_dir": "/data/train_modis_large",
        "output_bands": ["1", "3", "4", "29", "31", "32"],
        "era5_variables": [
            "vertical_velocity",
            "specific_humidity",
            "temperature",
            "u_component_of_wind",
            "v_component_of_wind",
        ],
        "era5_levels": LEVELS,
        "era5_surface_variables": ["sea_surface_temperature"],
        "omit_solar_zenith_angle": False,
        "l2_nan_mode": "discrete_flow",
        "modis_l2_channels": [
            "cloud_top_temperature",
            "cloud_top_pressure",
            "cloud_water_path",
            "cloud_optical_thickness",
        ],
        "l2_nan_fill": {
            "cloud_top_temperature": "tile_min",
            "cloud_top_pressure": "tile_min",
            "cloud_water_path": "min",
            "cloud_optical_thickness": "min",
        },
        "l2_bounds": {"cloud_optical_thickness": [0, 150]},
        "image_shape": [256, 256],
        "cams_variables": ["total_aerosol_optical_depth_550nm"],
        "load_modis_metadata": False,
        "destriped": False,  # legacy key, ignored
        "cot_saturated_state": True,
    },
    "training": {"hp": {"crop_size": 128}},
}


def test_from_training_config_matches_released_model():
    info = data_info_from_training_config(TRAINING_CONFIG)
    assert info.crop_size == 128
    assert info.n_era5_channels == 5 * 37 + 1
    # 185 pressure-level + SST + AOD channels, no MODIS metadata.
    assert info.n_input_channels == 187
    assert info.metadata_channels == []
    assert info.cot_saturated_state
    assert info.l2_bounds == {"cloud_optical_thickness": [0.0, 150.0]}


def test_save_load_roundtrip(tmp_path):
    info = data_info_from_training_config(TRAINING_CONFIG)
    path = tmp_path / "data_info.yaml"
    info.save(path)
    assert load_data_info(path) == info


def test_metadata_channels():
    base = dict(era5_variables=["temperature"], era5_levels=[500], output_bands=["1"], crop_size=8)
    assert DataInfo(**base, load_modis_metadata=True).metadata_channels == [
        "cos_solar_zenith_angle",
        "land_mask",
    ]
    info = DataInfo(**base, load_modis_metadata=True, omit_solar_zenith_angle=True)
    assert info.metadata_channels == ["land_mask"]
    assert info.n_input_channels == 2


def test_missing_keys(tmp_path):
    path = tmp_path / "data_info.yaml"
    path.write_text("era5_variables: [temperature]\n")
    with pytest.raises(ValueError, match="missing keys"):
        load_data_info(path)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"l2_nan_mode": "classifier"}, "l2_nan_mode"),
        ({"l2_nan_mode": "discrete_flow"}, "requires modis_l2_channels"),
        ({"cot_saturated_state": True}, "cot_saturated_state"),
        ({"l2_bounds": {"cloud_water_path": [1, 0]}}, "min < max"),
    ],
)
def test_validation(kwargs, match):
    base = dict(era5_variables=["temperature"], era5_levels=[500], output_bands=["1"], crop_size=8)
    with pytest.raises(ValueError, match=match):
        DataInfo(**base, **kwargs)


def test_legacy_destriped_key_is_ignored(tmp_path):
    path = tmp_path / "data_info.yaml"
    path.write_text(
        "era5_variables: [temperature]\nera5_levels: [500]\noutput_bands: ['1']\n"
        "crop_size: 8\ndestriped: true\n"
    )
    info = load_data_info(path)
    assert not hasattr(info, "destriped")
