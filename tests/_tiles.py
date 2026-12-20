"""Synthetic tile directories in the preprocessed on-disk format."""

from pathlib import Path

import numpy as np
import xarray as xr
from _tiny import ATMOS_VARS, BANDS, CAMS_VARS, L2_CHANNELS, LEVELS, SURFACE_VARS, H, W

from cloudflow.data.tile_layout import tile_path, write_marker

ALL_BANDS = ["1", "3", "4"]  # files hold more bands than the model uses


def era5_cells(tile_ix: int) -> np.ndarray:
    """(H*W,) pixel -> ERA5 cell mapping: 4x4-pixel cells, 16 cells."""
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    cells = (yy // 4) * (W // 4) + (xx // 4)
    # Permute cell ids per tile so the mapping is not trivially sorted.
    perm = np.random.default_rng(tile_ix).permutation(cells.max() + 1)
    return perm[cells].reshape(-1)


def write_tile(
    data_dir: Path,
    tile_ix: int,
    shard_size: int | None = None,
    cams: bool = True,
    clouds: bool = True,
    sst_nan: bool = False,
) -> None:
    rng = np.random.default_rng(100 + tile_ix)
    path = lambda suffix: tile_path(data_dir, tile_ix, suffix, shard_size)  # noqa: E731
    path("").parent.mkdir(parents=True, exist_ok=True)

    xr.Dataset(
        {
            "Rad": (("band", "y", "x"), rng.uniform(0, 50, (len(ALL_BANDS), H, W)).astype("f4")),
            "solar_zenith_angle": (("y", "x"), rng.uniform(0, 1, (H, W)).astype("f4")),
            "land_mask": (("y", "x"), np.zeros((H, W), "u1")),
        },
        coords={"band": ALL_BANDS, "time": [f"2018-11-{1 + tile_ix % 28:02d} 07:20"]},
    ).to_netcdf(path(""))

    new_indices = era5_cells(tile_ix)
    n_cells = new_indices.max() + 1
    era5 = {
        var: (("level", "dim_0"), rng.normal(0, 1, (len(LEVELS) + 1, n_cells)).astype("f4"))
        for var in ATMOS_VARS + ["geopotential"]
    }
    sst = rng.uniform(280, 300, n_cells).astype("f4")
    if sst_nan:
        sst[0] = np.nan
    era5["sea_surface_temperature"] = (("dim_0",), sst)
    era5["new_indices"] = (("modis_pixels",), new_indices.astype("i2"))
    # One extra level in the files that the dataset must not select.
    xr.Dataset(era5, coords={"level": sorted(LEVELS + [250])}).to_netcdf(path("_era5"))

    if clouds:
        cwp = rng.uniform(0, 500, (H, W)).astype("f4")
        cot = rng.uniform(0, 100, (H, W)).astype("f4")
        cwp[:4] = np.nan
        cot[:4] = np.nan
        cot[4:6] = 150.0  # saturated
        xr.Dataset(
            {
                "cloud_water_path": (("y", "x"), cwp),
                "cloud_optical_thickness": (("y", "x"), cot),
                "cloud_top_temperature": (("y", "x"), np.full((H, W), 280, "f4")),
            }
        ).to_netcdf(path("_clouds"))

    if cams:
        n_cams = 3
        xr.Dataset(
            {
                CAMS_VARS[0]: (("cams_points",), rng.uniform(0.05, 0.5, n_cams).astype("f4")),
                "era5_to_cams": (("dim_0",), (np.arange(n_cells) % n_cams).astype("i2")),
            }
        ).to_netcdf(path("_cams"))


def make_tile_dir(data_dir: Path, tile_ixs, shard_size: int | None = None, **kwargs) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    if shard_size is not None:
        write_marker(data_dir, shard_size)
    for ix in tile_ixs:
        write_tile(data_dir, ix, shard_size, **kwargs)
    return data_dir


def write_labels(path: Path, tile_ixs, labels) -> Path:
    from cloudflow.data.samplers import WU_CLASSES

    xr.Dataset(
        {"label": (("tile",), np.asarray(labels, dtype="i2"))},
        coords={"tile_index": ("tile", np.asarray(tile_ixs)), "class_name": WU_CLASSES},
    ).to_netcdf(path)
    return path


__all__ = ["ATMOS_VARS", "BANDS", "L2_CHANNELS", "SURFACE_VARS"]
