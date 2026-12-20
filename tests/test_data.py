"""Tile layout, TileDataset, batch preparation and training samplers."""

import numpy as np
import pytest
import torch
import xarray as xr
from _tiles import era5_cells, make_tile_dir, write_labels, write_tile
from _tiny import BANDS, CAMS_VARS, L2_CHANNELS, H, make_data_info

from cloudflow.data import (
    BalancedInfiniteSampler,
    StratifiedInfiniteSampler,
    TileDataset,
    make_sampler,
    prepare_batch,
)
from cloudflow.data.tile_layout import read_layout, tile_indices, tile_path, write_marker
from cloudflow.normalization import (
    load_cams_stats,
    load_era5_stats,
    load_modis_stats,
    normalize_cams,
)

N_OUT = len(BANDS) + len(L2_CHANNELS)


# ----------------------------------------------------------------------------
# Tile layout
# ----------------------------------------------------------------------------


def test_tile_layout(tmp_path):
    assert read_layout(tmp_path) is None
    assert tile_path(tmp_path, 12345, "_era5") == tmp_path / "12345_era5.nc"
    write_marker(tmp_path, 1000)
    write_marker(tmp_path, 1000)  # idempotent
    assert read_layout(tmp_path) == 1000
    assert tile_path(tmp_path, 12345, "_era5") == tmp_path / "00012" / "12345_era5.nc"
    with pytest.raises(ValueError, match="shard_size"):
        write_marker(tmp_path, 10)


@pytest.mark.parametrize("shard_size", [None, 2])
def test_tile_indices(tmp_path, shard_size):
    make_tile_dir(tmp_path, [0, 3, 5], shard_size)
    assert tile_indices(tmp_path, "_era5") == {0, 3, 5}
    assert tile_indices(tmp_path, "") == {0, 3, 5}  # "{ix}.nc" only, not "{ix}_era5.nc"


# ----------------------------------------------------------------------------
# TileDataset
# ----------------------------------------------------------------------------


def test_valid_ixs_require_all_files(tmp_path):
    make_tile_dir(tmp_path, [0, 1])
    write_tile(tmp_path, 2, cams=False)
    write_tile(tmp_path, 3, clouds=False)
    assert TileDataset(tmp_path, make_data_info()).valid_ixs == [0, 1]
    no_cams = make_data_info(cams_variables=[])
    assert TileDataset(tmp_path, no_cams).valid_ixs == [0, 1, 2]


def test_rejects_non_discrete_flow(tmp_path):
    make_tile_dir(tmp_path, [0])
    with pytest.raises(ValueError, match="discrete_flow"):
        TileDataset(tmp_path, make_data_info(l2_nan_mode="sentinel", cot_saturated_state=False))


def test_item_contents(tmp_path):
    make_tile_dir(tmp_path, [4])
    info = make_data_info(
        l2_nan_fill={"cloud_water_path": "min", "cloud_optical_thickness": "tile_min"}
    )
    ds = TileDataset(tmp_path, info, max_unique_era5=32)
    item = ds[0]
    assert item["tile_ix"] == 4
    assert item["target"].shape == (N_OUT + len(L2_CHANNELS), H, H)
    assert item["era5"].shape == (info.n_input_channels, 32)
    assert item["era52modis"].dtype == torch.int64
    assert "metadata" not in item

    # L1: selected bands, min/max normalized.
    rad = xr.open_dataset(tile_path(tmp_path, 4)).Rad.sel(band=BANDS).values
    stats = load_modis_stats(BANDS)
    expected = (rad - stats["min"][:, None, None]) / (stats["max"] - stats["min"])[:, None, None]
    np.testing.assert_array_equal(item["target"][: len(BANDS)].numpy(), expected.astype("f4"))

    # L2 states: rows 0-3 NaN in both channels, rows 4-5 saturated COT.
    states = item["target"][N_OUT:]
    assert (states[:, :4] == 1).all()
    cot = L2_CHANNELS.index("cloud_optical_thickness")
    assert (states[cot, 4:6] == 2).all()
    assert (states[1 - cot, 4:] == 0).all() and (states[cot, 6:] == 0).all()
    # Saturated COT keeps its normalized value 150/150 = 1.
    assert (item["target"][len(BANDS) + cot, 4:6] == 1).all()

    # NaN fill: COT with the tile minimum of the normalized valid values,
    # CWP with the normalized dataset minimum.
    l2 = item["target"][len(BANDS) : N_OUT]
    np.testing.assert_allclose(l2[cot, :4], l2[cot, 4:].min(), rtol=0)
    assert torch.isfinite(item["target"]).all()

    # ERA5: compact values, zero-padded; mapping as on disk.
    np.testing.assert_array_equal(item["era52modis"].numpy(), era5_cells(4))
    n_cells = era5_cells(4).max() + 1
    assert (item["era5"][:, n_cells:] == 0).all()
    raw = xr.open_dataset(tile_path(tmp_path, 4, "_era5"))
    era5_stats = load_era5_stats(info.era5_variables, info.era5_levels, info.era5_surface_variables)
    t_lvl = info.era5_variables.index("temperature") * len(info.era5_levels) + 1
    expected = (
        raw.temperature.sel(level=info.era5_levels[1]).values - era5_stats["mean"][t_lvl]
    ) / (era5_stats["std"][t_lvl])
    np.testing.assert_allclose(item["era5"][t_lvl, :n_cells].numpy(), expected, rtol=1e-6)

    # CAMS: last channel, mapped from CAMS cells to ERA5 cells.
    cams = xr.open_dataset(tile_path(tmp_path, 4, "_cams"))
    raw_cams = cams[CAMS_VARS[0]].values[cams.era5_to_cams.values][None]
    expected = normalize_cams(raw_cams, CAMS_VARS, load_cams_stats(CAMS_VARS))[0]
    np.testing.assert_allclose(item["era5"][-1, :n_cells].numpy(), expected, rtol=1e-6)


def test_metadata_channels(tmp_path):
    make_tile_dir(tmp_path, [0])
    info = make_data_info(load_modis_metadata=True)
    item = TileDataset(tmp_path, info)[0]
    assert item["metadata"].shape == (2, H, H)
    assert len(info.input_channels()) == info.n_input_channels


def test_flat_and_sharded_identical(tmp_path):
    make_tile_dir(tmp_path / "flat", [0, 7])
    make_tile_dir(tmp_path / "sharded", [0, 7], shard_size=5)
    info = make_data_info()
    a, b = TileDataset(tmp_path / "flat", info), TileDataset(tmp_path / "sharded", info)
    assert a.valid_ixs == b.valid_ixs == [0, 7]
    for k in ("target", "era5", "era52modis"):
        assert torch.equal(a[1][k], b[1][k])


def test_era5_nan_raises(tmp_path):
    make_tile_dir(tmp_path, [0], sst_nan=True)
    ds = TileDataset(tmp_path, make_data_info())
    with pytest.raises(ValueError, match="sea_surface_temperature"):
        ds[0]


def test_too_many_era5_cells(tmp_path):
    make_tile_dir(tmp_path, [0])
    with pytest.raises(ValueError, match="max_unique_era5"):
        TileDataset(tmp_path, make_data_info(), max_unique_era5=4)[0]


# ----------------------------------------------------------------------------
# Batch preparation
# ----------------------------------------------------------------------------


def test_prepare_batch_crop(tmp_path):
    make_tile_dir(tmp_path, [0, 1])
    info = make_data_info()
    ds = TileDataset(tmp_path, info, max_unique_era5=32)
    raw = torch.utils.data.default_collate([ds[0], ds[1]])
    crop = 8
    b = prepare_batch(raw, N_OUT, crop, "cpu", crop_offset=(3, 5))
    assert b.img_clean.shape == (2, N_OUT, crop, crop)
    assert b.nan_states.shape == (2, len(L2_CHANNELS), crop, crop)
    assert b.img_lr.shape == (2, info.n_input_channels, crop, crop)
    torch.testing.assert_close(b.img_clean, raw["target"][:, :N_OUT, 3:11, 5:13], rtol=0, atol=0)
    # Conditioning at pixel (y, x) is the compact ERA5 column of its cell.
    y, x = 2, 6
    cell = raw["era52modis"][1].reshape(H, H)[3 + y, 5 + x]
    torch.testing.assert_close(b.img_lr[1, :, y, x], raw["era5"][1, :, cell], rtol=0, atol=0)
    # Compact indices reconstruct the cropped mapping.
    rep, inv = b.compact_representative, b.compact_inverse
    flat = b.era52modis
    assert torch.equal(torch.gather(flat, 1, torch.gather(rep, 1, inv)), flat)

    torch.manual_seed(0)
    b1 = prepare_batch(raw, N_OUT, crop, "cpu")
    torch.manual_seed(0)
    b2 = prepare_batch(raw, N_OUT, crop, "cpu")
    assert b1.crop_offset == b2.crop_offset
    assert prepare_batch(raw, N_OUT, H, "cpu").crop_offset == (0, 0)
    with pytest.raises(ValueError, match="out of range"):
        prepare_batch(raw, N_OUT, crop, "cpu", crop_offset=(9, 0))


# ----------------------------------------------------------------------------
# Samplers
# ----------------------------------------------------------------------------


class _Dummy:
    def __init__(self, n):
        self.valid_ixs = list(range(10, 10 + n))

    def __len__(self):
        return len(self.valid_ixs)


def _labels(tmp_path, n, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.choice([-1, 0, 1, 2, 3, 4, 5], size=n, p=[0.4, 0.05, 0.1, 0.02, 0.03, 0.2, 0.2])
    labels[:6] = np.arange(6)  # every class present
    return write_labels(tmp_path / "labels.nc", range(10, 10 + n), labels), labels


def _take(sampler, n):
    it = iter(sampler)
    return np.array([next(it) for _ in range(n)])


def _global_stream(world_size, n, start_idx=0, **cfg):
    ds = _Dummy(cfg.pop("n_ds"))
    per_rank = [
        _take(
            make_sampler(ds, rank=r, world_size=world_size, seed=3, start_idx=start_idx, **cfg), n
        )
        for r in range(world_size)
    ]
    return np.stack(per_rank, axis=1).reshape(-1)  # interleave round-robin


@pytest.mark.parametrize("mode", ["balanced", "guarantee"])
def test_sampler_world_size_and_resume_invariance(tmp_path, mode):
    labels_path, _ = _labels(tmp_path, 200)
    strat = {"mode": mode, "labels_path": labels_path, "global_batch_size": 16}
    one = _global_stream(1, 256, stratified=strat, n_ds=200)
    four = _global_stream(4, 64, stratified=strat, n_ds=200)
    np.testing.assert_array_equal(one, four)
    resumed = _global_stream(2, 64, start_idx=128, stratified=strat, n_ds=200)
    np.testing.assert_array_equal(one[128:], resumed)


def test_balanced_sampler_counts(tmp_path):
    labels_path, labels = _labels(tmp_path, 200)
    s = BalancedInfiniteSampler(
        _Dummy(200), labels_path, ["solid_stratus", "open_mcc"], global_batch_size=9
    )
    assert s.group_names == ["solid_stratus", "open_mcc", "unclassified"]
    stream = _take(s, 9 * 50).reshape(50, 9)
    for batch in stream:
        counts = np.bincount(
            np.where(np.isin(labels[batch], [0, 2]), labels[batch], 6), minlength=7
        )
        assert counts[0] == counts[2] == counts[6] == 3


def test_guarantee_sampler_counts(tmp_path):
    labels_path, labels = _labels(tmp_path, 200)
    s = StratifiedInfiniteSampler(
        _Dummy(200), labels_path, ["open_mcc", "disorganized_mcc"], 8, samples_per_class=2
    )
    for batch in _take(s, 8 * 50).reshape(50, 8):
        assert (labels[batch] == 2).sum() >= 2 and (labels[batch] == 3).sum() >= 2


def test_sampler_validation(tmp_path):
    labels_path, _ = _labels(tmp_path, 50)
    with pytest.raises(ValueError, match="no row"):
        make_sampler(
            _Dummy(60),
            stratified={"mode": "balanced", "labels_path": labels_path, "global_batch_size": 8},
        )
    with pytest.raises(ValueError, match="not in labels file"):
        StratifiedInfiniteSampler(_Dummy(50), labels_path, ["cirrus"], 8)
    with pytest.raises(ValueError, match="samples_per_class"):
        make_sampler(
            _Dummy(50),
            stratified={
                "mode": "balanced",
                "labels_path": labels_path,
                "global_batch_size": 8,
                "samples_per_class": 2,
            },
        )
    with pytest.raises(ValueError, match="divisible"):
        BalancedInfiniteSampler(_Dummy(50), labels_path, ["open_mcc"], 9, rank=0, num_replicas=2)
