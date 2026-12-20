"""Generation on tile datasets: output file, resume, latent override, tile lists."""

from importlib.resources import files

import netCDF4 as nc
import numpy as np
import pytest
import xarray as xr
from _tiles import make_tile_dir
from _tiny import BANDS, L2_CHANNELS, H, make_data_info, make_model
from omegaconf import OmegaConf

from cloudflow.data.tile_layout import tile_path
from cloudflow.generation import (
    denormalize,
    denormalize_compact_inputs,
    generate,
    resolve_checkpoint,
    write_point_latents,
)
from cloudflow.training.checkpoints import PROTECTED_FILENAME
from cloudflow.training.schedule import write_cooldown_marker

CROP = H // 2
N_TILES = 6


@pytest.fixture(scope="module")
def tiles(tmp_path_factory):
    return make_tile_dir(tmp_path_factory.mktemp("tiles"), range(N_TILES))


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    d = tmp_path_factory.mktemp("ckpt")
    make_model().save(str(d / "UNet.0.8.mdlus"))
    make_data_info().save(d / "data_info.yaml")
    return d


def config(tiles, ckpt, out, **gen):
    cfg = OmegaConf.load(files("cloudflow") / "conf" / "generate.yaml")
    del cfg["hydra"]
    cfg.dataset.data_dir = str(tiles)
    cfg.dataset.max_unique_era5 = 32
    cfg.generation.update(
        num_ensembles=2, num_steps=3, batch_size=2, crop_size=CROP, capture_z_atmos=True
    )
    cfg.generation.perf.update(num_workers=0, device="cpu")
    cfg.generation.io.update(ckpt=str(ckpt), output_filename=str(out))
    cfg.generation = OmegaConf.merge(cfg.generation, gen)
    return cfg


def read(path):
    with nc.Dataset(path) as f:
        out = {
            f"{g}/{v}": np.ma.filled(f.groups[g][v][:].astype(np.float64), np.nan)
            for g in ("truth", "prediction")
            for v in f.groups[g].variables
        }
        for v in ("era5", "compact_inverse"):
            out[f"input/{v}"] = np.asarray(f.groups["input"][v][:])
        for v in ("z_compact", "attn_weights"):
            if "z_atmos" in f.groups and v in f.groups["z_atmos"].variables:
                out[f"z_atmos/{v}"] = np.asarray(f.groups["z_atmos"][v][:])
        for v in ("tile_ix", "crop_i", "crop_j", "time"):
            out[v] = np.asarray(f[v][:])
        out["samples_completed"] = f.samples_completed
    return out


def assert_same(a, b, keys=None):
    for k in keys or a:
        if k == "samples_completed":
            assert a[k] == b[k]
        else:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_output_file(tiles, ckpt, tmp_path):
    out = tmp_path / "samples.nc"
    generate(config(tiles, ckpt, out))
    r = read(out)
    assert r["samples_completed"] == N_TILES
    assert r["prediction/cloud_water_path"].shape == (2, N_TILES, CROP, CROP)
    assert list(r["tile_ix"]) == list(range(N_TILES))
    assert r["time"][1] == "2018-11-02T07:20:00"
    # One crop per batch of 2 tiles.
    assert (r["crop_i"][0::2] == r["crop_i"][1::2]).all()
    assert (ckpt / PROTECTED_FILENAME).read_text() == "UNet.0.8.mdlus\n"

    with nc.Dataset(out) as f:
        assert f.units == "normalized"
        assert list(f.groups["input"]["channel_name"][:3]) == [
            "temperature_500",
            "temperature_850",
            "temperature_1000",
        ]
        # Truth denormalizes to the tile's physical values in the crop.
        i, j = int(r["crop_i"][3]), int(r["crop_j"][3])
        rad = xr.open_dataset(tile_path(tiles, 3)).Rad.sel(band=BANDS[1]).values
        phys = denormalize(
            f.groups["truth"][f"MODIS_Band_{BANDS[1]}"][3],
            f.groups["truth"][f"MODIS_Band_{BANDS[1]}"],
        )
        np.testing.assert_allclose(phys, rad[i : i + CROP, j : j + CROP], rtol=1e-5)
        clouds = xr.open_dataset(tile_path(tiles, 3, "_clouds"))
        cot = denormalize(
            np.ma.filled(f.groups["truth"]["cloud_optical_thickness"][3], np.nan),
            f.groups["truth"]["cloud_optical_thickness"],
        )
        np.testing.assert_allclose(
            cot, clouds.cloud_optical_thickness.values[i : i + CROP, j : j + CROP], rtol=1e-5
        )
        # Compact inputs denormalize to the ERA5 / CAMS values of the cells.
        grp = f.groups["input"]
        phys_in = denormalize_compact_inputs(grp, grp["era5"][3])
        era5 = xr.open_dataset(tile_path(tiles, 3, "_era5"))
        cams = xr.open_dataset(tile_path(tiles, 3, "_cams"))
        cell_of_pixel = era5.new_indices.values.reshape(H, H)[i : i + CROP, j : j + CROP].ravel()
        inv = grp["compact_inverse"][3]
        pixel = 5
        cell = cell_of_pixel[pixel]
        np.testing.assert_allclose(
            phys_in[0, inv[pixel]], era5.temperature.sel(level=500).values[cell], atol=1e-3
        )
        aod = cams.total_aerosol_optical_depth_550nm.values[cams.era5_to_cams.values[cell]]
        np.testing.assert_allclose(phys_in[-1, inv[pixel]], aod, rtol=1e-5)

    # NaN truth where the L2 retrieval is missing; predicted NaN states present.
    l2 = r["prediction/cloud_water_path"]
    assert (
        np.isnan(r["truth/cloud_water_path"]).any() and not np.isnan(r["truth/MODIS_Band_1"]).any()
    )
    assert np.isfinite(r["prediction/MODIS_Band_1"]).all() and np.isnan(l2).any()


def test_deterministic_and_resume(tiles, ckpt, tmp_path):
    full = tmp_path / "full.nc"
    generate(config(tiles, ckpt, full))
    part = tmp_path / "part.nc"
    generate(config(tiles, ckpt, part, num_generations=3))
    assert read(part)["samples_completed"] == 3
    generate(config(tiles, ckpt, part))  # resumes after the completed batch
    assert_same(read(full), read(part))

    with pytest.raises(RuntimeError, match="noise_seed"):
        generate(config(tiles, ckpt, part, noise_seed=1))
    generate(config(tiles, ckpt, part, noise_seed=1, io={"overwrite": True}))
    assert not np.array_equal(
        read(part)["prediction/MODIS_Band_1"], read(full)["prediction/MODIS_Band_1"]
    )


def test_latent_override_and_tile_list(tiles, ckpt, tmp_path):
    # Encoder latents of every ERA5 cell of the full tiles (crop = tile).
    enc = tmp_path / "enc.nc"
    generate(config(tiles, ckpt, enc, crop_size=H, batch_size=1, crop_seed=None))
    order = [4, 1, 3]
    with nc.Dataset(enc) as f:
        z = f.groups["z_atmos"]["z_compact"][:]
        inv = f.groups["z_atmos"]["compact_inverse"][:]
        latents = []
        for ix in order:
            cells = xr.open_dataset(tile_path(tiles, ix, "_era5")).new_indices.values
            per_cell = np.zeros((cells.max() + 1, z.shape[1]), np.float32)
            per_cell[cells] = z[ix][:, inv[ix]].T
            latents.append(per_cell)
    points = tmp_path / "latents.nc"
    write_point_latents(points, order, latents, {"source": "test"})

    # Encoder run on the listed tiles vs override run with the encoder's latents.
    ref = tmp_path / "ref.nc"
    generate(config(tiles, ckpt, ref, tile_ixs_path=str(points)))
    ovr = tmp_path / "ovr.nc"
    generate(config(tiles, ckpt, ovr, z_atmos_override_path=str(points)))
    a, b = read(ref), read(ovr)
    assert list(a["tile_ix"]) == list(b["tile_ix"]) == order
    assert_same(a, b, ["truth/cloud_water_path", "crop_i", "crop_j", "input/era5"])
    for k in ("prediction/MODIS_Band_1", "prediction/cloud_optical_thickness", "z_atmos/z_compact"):
        np.testing.assert_allclose(a[k], b[k], atol=1e-4, err_msg=k)
    with nc.Dataset(ovr) as f:
        assert f.z_atmos_override_source == "test"
        assert "attn_weights" not in f.groups["z_atmos"].variables  # no encoder ran

    bad = tmp_path / "bad.nc"
    write_point_latents(bad, [0], [np.zeros((3, latents[0].shape[1]), np.float32)], {})
    with pytest.raises(ValueError, match="points"):
        generate(config(tiles, ckpt, tmp_path / "x.nc", z_atmos_override_path=str(bad)))


def test_resolve_checkpoint(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    for it in (8, 16):
        (run / f"UNet.0.{it}.mdlus").touch()
    assert resolve_checkpoint(str(run)) == str(run / "UNet.0.16.mdlus")
    cd = run / "cooldown_24"
    cd.mkdir()
    (cd / "UNet.0.24.mdlus").touch()
    write_cooldown_marker(str(cd), {"final_nimg": 24})
    assert resolve_checkpoint(str(run)) == str(cd / "UNet.0.24.mdlus")
    assert resolve_checkpoint(str(run), use_cooldown=False) == str(run / "UNet.0.16.mdlus")
    assert resolve_checkpoint(str(cd)) == str(cd / "UNet.0.24.mdlus")
    assert resolve_checkpoint(str(run / "UNet.0.8.mdlus")) == str(run / "UNet.0.8.mdlus")
    assert resolve_checkpoint("hf://owner/name") == "hf://owner/name"
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(str(tmp_path / "missing"))


def test_l2_channels_in_output(tiles, ckpt, tmp_path):
    out = tmp_path / "s.nc"
    generate(config(tiles, ckpt, out, num_generations=2, capture_z_atmos=False))
    with nc.Dataset(out) as f:
        assert list(f.groups["truth"].variables) == [f"MODIS_Band_{b}" for b in BANDS] + L2_CHANNELS
        assert "z_atmos" not in f.groups and "attn_proj" not in f.groups
        assert f.groups["truth"]["cloud_optical_thickness"].norm_max == 150
