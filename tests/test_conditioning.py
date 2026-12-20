"""Conditioning from raw inputs: CAMS colocation, normalization, output file."""

import dataclasses
import sys
import types
import zipfile

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from _tiles import make_tile_dir
from _tiny import BANDS, CAMS_VARS, LEVELS, H, make_data_info, make_model

from cloudflow import sample
from cloudflow.conditioning import (
    Conditioning,
    ERA5Columns,
    cams_on_era5_cells,
    colocate,
    download_cams_eac4,
    open_cams,
)
from cloudflow.conditioning.cams import cams_request
from cloudflow.data import TileDataset, prepare_batch
from cloudflow.data.tile_layout import tile_path
from cloudflow.generation import denormalize, denormalize_compact_inputs
from cloudflow.io import save_samples

CROP = H // 2
CAMS_LAT = 90.0 - 0.75 * np.arange(241)
CAMS_LON = 0.75 * np.arange(480)


def cams_field(times, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.05, 1.0, (len(times), len(CAMS_LAT), len(CAMS_LON)))
    return xr.DataArray(
        values.astype("f4"),
        dims=("time", "latitude", "longitude"),
        coords={"time": pd.DatetimeIndex(times), "latitude": CAMS_LAT, "longitude": CAMS_LON},
        name=CAMS_VARS[0],
    )


def test_colocate_matches_brute_force():
    grid_lat = np.arange(10.0, -10.25, -0.25)
    grid_lon = np.arange(0.0, 360.0, 0.25)
    rng = np.random.default_rng(0)
    lat = rng.uniform(-9, 9, (6, 5))
    lon = rng.uniform(-2, 2, (6, 5))  # straddles the dateline at 0 deg
    i, j, inverse = colocate(grid_lat, grid_lon, lat, lon)
    # Great-circle nearest cell by brute force.
    glat, glon = np.meshgrid(np.radians(grid_lat), np.radians(grid_lon), indexing="ij")
    for p, (a, b) in enumerate(zip(np.radians(lat).ravel(), np.radians(lon).ravel(), strict=True)):
        cos_d = np.sin(a) * np.sin(glat) + np.cos(a) * np.cos(glat) * np.cos(glon - b)
        k = np.unravel_index(np.argmax(cos_d), cos_d.shape)
        assert (i[inverse[p]], j[inverse[p]]) == k


def test_cams_time_interpolation_and_nesting():
    times = pd.date_range("2018-05-31 12:00", periods=5, freq="3h")
    cams = cams_field(times)
    # ERA5 cell centres (0.25 deg grid): the first five are nested in the CAMS
    # cell centred at 45N 0E (k=60, l=0), the last in the one at 45.75N 0.75E.
    era5_lat = np.array([45.0, 45.25, 44.75, 45.0, 45.25, 45.75], dtype="f4")
    era5_lon = np.array([-0.25, 0.0, 0.25, 359.75, 0.25, 0.75], dtype="f4")
    out = cams_on_era5_cells(cams, "2018-05-31 17:20", era5_lat, era5_lon)
    w = (pd.Timestamp("2018-05-31 17:20") - times[1]) / pd.Timedelta("3h")
    f0, f1 = cams.values[1].astype(float), cams.values[2].astype(float)
    expected = [((1 - w) * f0[k, j] + w * f1[k, j]).astype("f4") for k, j in [(60, 0), (59, 1)]]
    np.testing.assert_array_equal(out, [expected[0]] * 5 + [expected[1]])
    # At an analysis time the value is that analysis.
    exact = cams_on_era5_cells(cams, "2018-05-31 15:00", era5_lat[:1], era5_lon[:1])
    assert exact[0] == cams.values[1, 60, 0]


def test_cams_errors_and_extrapolation(caplog):
    times = pd.date_range("2018-05-31 12:00", periods=3, freq="3h")
    cams = cams_field(times)
    lat, lon = np.array([0.0]), np.array([10.0])
    with pytest.raises(ValueError, match="no analysis at 2018-05-31 09:00"):
        cams_on_era5_cells(cams, "2018-05-31 10:00", lat, lon)
    out = cams_on_era5_cells(cams, "2018-05-31 19:00", lat, lon)
    assert out[0] == cams.values[2, 120, round(10 / 0.75)]
    assert "extrapolation" in caplog.text
    with pytest.raises(ValueError, match="no analysis at 2018-05-31 15:00"):
        cams_on_era5_cells(cams.isel(time=[0, 2]), "2018-05-31 13:00", lat, lon)
    with pytest.raises(ValueError, match="not nested"):
        cams_on_era5_cells(cams, "2018-05-31 13:00", np.array([0.375]), lon)


def test_open_cams_ads_layout(tmp_path):
    # ADS netCDF: valid_time, short variable name, ascending latitude, lon in
    # [-180, 180), singleton extra dimension.
    times = pd.date_range("2019-05-20 21:00", periods=2, freq="3h")
    ref = cams_field(times)
    ads = ref.rename("aod550").rename({"time": "valid_time"}).expand_dims(number=[0])
    ads = ads.assign_coords(longitude=((ads.longitude + 180) % 360) - 180)
    ads = ads.sortby("longitude").sortby("latitude")
    path = tmp_path / "ads.nc"
    ads.to_dataset().to_netcdf(path)
    da = open_cams(path)
    np.testing.assert_array_equal(da.values, ref.values)
    np.testing.assert_array_equal(da.longitude.values, CAMS_LON)
    # Crossing midnight: 23:35 lies between 21:00 and 00:00 of the next day.
    out = cams_on_era5_cells(da, "2019-05-20 23:35", np.array([0.0]), np.array([0.0]))
    w = 155 / 180
    expected = (1 - w) * float(ref.values[0, 120, 0]) + w * float(ref.values[1, 120, 0])
    assert out[0] == np.float32(expected)
    assert cams_request("2019-05-20 23:35")["date"] == ["2019-05-20/2019-05-21"]
    assert cams_request("2019-05-20 17:20")["date"] == ["2019-05-20/2019-05-20"]


def test_download_cams_eac4(tmp_path, monkeypatch):
    requests = []

    class Result:
        def download(self, target):
            with zipfile.ZipFile(target, "w") as zf:
                zf.writestr("data.nc", b"netcdf bytes")

    class Client:
        url = "https://ads.atmosphere.copernicus.eu/api"

        def retrieve(self, dataset, request):
            requests.append((dataset, request))
            return Result()

    monkeypatch.setitem(sys.modules, "cdsapi", types.SimpleNamespace(Client=Client))
    monkeypatch.setenv("HOME", str(tmp_path))
    out = download_cams_eac4("2018-05-31 17:20", tmp_path / "sub" / "cams.nc")
    assert out.read_bytes() == b"netcdf bytes"
    assert requests == [("cams-global-reanalysis-eac4", cams_request("2018-05-31 17:20"))]
    assert sorted(p.name for p in out.parent.iterdir()) == ["cams.nc"]


@pytest.fixture(scope="module")
def tiles(tmp_path_factory):
    return make_tile_dir(tmp_path_factory.mktemp("tiles"), [3])


def columns_from_tile(tiles, tile_ix, ci, cj):
    """Raw inputs of a crop of a synthetic tile, as the HDF path builds them."""
    info = make_data_info(crop_size=CROP)
    era5 = xr.open_dataset(tile_path(tiles, tile_ix, "_era5"))
    values = np.concatenate(
        [era5[v].sel(level=LEVELS).values for v in info.era5_variables]
        + [era5[v].values[None] for v in info.era5_surface_variables]
    )
    cells = era5.new_indices.values.astype(int).reshape(H, H)[ci : ci + CROP, cj : cj + CROP]
    cams = xr.open_dataset(tile_path(tiles, tile_ix, "_cams"))
    aod = cams[CAMS_VARS[0]].values[cams.era5_to_cams.values][None]
    rad = xr.open_dataset(tile_path(tiles, tile_ix)).Rad.sel(band=BANDS).values
    columns = ERA5Columns(values, cells.ravel(), np.zeros(len(values[0])), np.zeros(len(values[0])))
    return info, columns, aod, rad[:, ci : ci + CROP, cj : cj + CROP]


def test_from_columns_matches_data_loader(tiles):
    ci, cj = 3, 5
    info, columns, aod, rad = columns_from_tile(tiles, 3, ci, cj)
    cond = Conditioning.from_columns(info, columns, cams=aod, radiances=rad)
    ds = TileDataset(tiles, info, max_unique_era5=32)
    item = ds[0]
    batch = {k: (v[None] if torch.is_tensor(v) else [v]) for k, v in item.items()}
    b = prepare_batch(batch, len(info.output_channels()), CROP, "cpu", crop_offset=(ci, cj))
    assert torch.equal(cond.y_lr, b.img_lr)
    assert torch.equal(cond.truth[0], b.img_clean[0, : len(BANDS)])
    assert cond.image_shape == (CROP, CROP)

    sst = columns.values.copy()
    sst[-1, columns.era52modis[0]] = np.nan
    with pytest.raises(ValueError, match="sea_surface_temperature"):
        Conditioning.from_columns(info, dataclasses.replace(columns, values=sst), cams=aod)
    with pytest.raises(ValueError, match="CAMS"):
        Conditioning.from_columns(info, columns)


def test_save_samples_roundtrip(tiles, tmp_path):
    ci, cj = 0, 8
    info, columns, aod, rad = columns_from_tile(tiles, 3, ci, cj)
    lat = np.linspace(-1, 1, CROP * CROP, dtype="f4").reshape(CROP, CROP)
    cond = Conditioning.from_columns(
        info,
        columns,
        cams=aod,
        radiances=rad,
        latitude=lat,
        longitude=lat + 5,
        timestamp="2018-05-31 17:20",
    )
    samples = sample(
        make_model(img_resolution=[CROP, CROP]), cond, num_ensembles=2, num_steps=2, seed=0
    )
    out = tmp_path / "s.nc"
    save_samples(out, cond, samples, attrs={"hdf_path": "x.hdf", "seed": None})
    with nc.Dataset(out) as f:
        assert f.units == "normalized" and f.hdf_path == "x.hdf" and "seed" not in f.ncattrs()
        assert f["time"][0] == "2018-05-31T17:20:00" and f["tile_ix"][0] is np.ma.masked
        np.testing.assert_array_equal(f["latitude"][0], lat)
        truth = f.groups["truth"]
        phys = denormalize(truth[f"MODIS_Band_{BANDS[1]}"][0], truth[f"MODIS_Band_{BANDS[1]}"])
        np.testing.assert_allclose(phys, rad[1], rtol=1e-5)
        assert np.isnan(np.ma.filled(truth["cloud_water_path"][0], np.nan)).all()
        pred = np.ma.filled(f.groups["prediction"]["MODIS_Band_1"][:], np.nan)
        np.testing.assert_array_equal(pred[:, 0], samples[:, 0].numpy())
        grp = f.groups["input"]
        phys_in = denormalize_compact_inputs(grp, grp["era5"][0])[:, grp["compact_inverse"][0]]
        pixel_cells = columns.era52modis
        np.testing.assert_allclose(
            phys_in[:-1], columns.values[:, pixel_cells], rtol=1e-5, atol=1e-4
        )
        np.testing.assert_allclose(phys_in[-1], aod[0, pixel_cells], rtol=1e-5)
