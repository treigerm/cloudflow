"""Find the candidate tiles of MODIS L1B granules (one CSV per day).

Every granule of ``<base-dir>/<year>/<month>/<day>/`` is cut into
non-overlapping ``tile-size`` x ``tile-size`` tiles; a tile is kept if it has
no NaN radiance or coordinate and passes the optional filters (land, sensor
and solar zenith angle, latitude, NaN ERA5 sea surface temperature). Each row
holds the granule path, its start time, the pixel window and the corner
coordinates of the tile.

The filters ``--max-solar-zenith 70 --max-abs-latitude 60 --era5-sst-zarr``
reproduce the tile repairs applied to the released splits after their
creation (corrdiff's resampling of tiles with a pixel outside +-60 deg
latitude or above 70 deg solar zenith angle, and of tiles with a NaN ERA5 SST
cell). The released splits were created with ``--tile-size 256
--max-zenith-angle 40 --filter-land --daytime-only --max-solar-zenith 81.4``
before that repair.
"""

import argparse
import concurrent.futures
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import tqdm
import xarray as xr
from modis_l2_utils import parse_daynight_flag

from cloudflow.conditioning.era5 import (
    ARCO_ERA5_URL,
    _closest_era5_time,
    _get_era5_tree,
    _unit_vectors,
)
from cloudflow.conditioning.modis import create_land_mask_cartopy, preprocess_fn_radiances

warnings.filterwarnings("ignore")


def check_latitude_bounds(ds, lat_min=-30, lat_max=30):
    """Check if swath lies within latitude bounds."""
    lats = ds.latitude.values
    swath_lat_min = np.nanmin(lats)
    swath_lat_max = np.nanmax(lats)

    # Check if swath is completely outside bounds
    if swath_lat_max < lat_min or swath_lat_min > lat_max:
        return False
    return True


def calculate_land_percentage(land_mask):
    """
    Calculate the percentage of land in the swath.
    Uses a simple heuristic: check if coordinates are over known ocean regions.
    """
    total_pixels = land_mask.size
    land_pixels = np.sum(land_mask == 1)
    land_percentage = (land_pixels / total_pixels) * 100
    return land_percentage


def tile_windows(ny: int, nx: int, tile_size: int):
    """(y_min, y_max, x_min, x_max) of the non-overlapping tile_size x tile_size
    tiles of an (ny, nx) swath, row-major (x fastest). Same tiles and order as
    the xrpatcher.XRDAPatcher with patches = strides = tile_size used to build
    the released splits."""
    n_y = max((ny - tile_size) // tile_size + 1, 0)
    n_x = max((nx - tile_size) // tile_size + 1, 0)
    for iy in range(n_y):
        for ix in range(n_x):
            y_min, x_min = iy * tile_size, ix * tile_size
            yield y_min, y_min + tile_size, x_min, x_min + tile_size


# Worker-process cache of the ERA5 SST store.
_SST = {}


def _era5_sst(zarr_url):
    if _SST.get("url") != zarr_url:
        options = {"token": "anon"} if zarr_url.startswith("gs://") else {}
        era5 = xr.open_zarr(zarr_url, chunks=None, storage_options=options)
        _SST.update(
            url=zarr_url, sst=era5["sea_surface_temperature"], field=None, time=None, tree=None
        )
    return _SST["sst"]


def has_nan_sst(sst, timestamp, lat, lon) -> bool:
    """Whether a nearest ERA5 cell of the pixels (``lat``/``lon``) has a NaN
    sea surface temperature (land or sea ice) at ``timestamp`` floored to the
    hour, the time the ERA5 inputs of the tile are read at."""
    time = _closest_era5_time(timestamp, sst["time"].values)
    if _SST.get("time") != time:
        _SST.update(field=sst.sel(time=time).values, time=time)
    if _SST.get("tree") is None:
        _SST["tree"] = _get_era5_tree(sst.latitude.values, sst.longitude.values)
    # Same nearest-cell assignment as cloudflow.conditioning.era5.colocate.
    _, cells = _SST["tree"].query(_unit_vectors(lat.flatten(), lon.flatten()))
    return bool(np.isnan(_SST["field"].reshape(-1)[np.unique(cells)]).any())


def process_file(args):
    """Process a single HDF file and extract ocean patches."""
    (
        filepath,
        bands,
        tile_size,
        max_zenith_angle,
        filter_land,
        check_latitude,
        daytime_only,
        max_solar_zenith,
        max_abs_latitude,
        era5_sst_zarr,
    ) = args
    output_records = []
    try:
        # print(f"Processing: {filepath}")

        # Check the granule day/night flag before the expensive satpy load.
        # NetCDF inputs have no CoreMetadata; rely on the solar zenith check.
        day_night_flag = "Unknown"
        if filepath.endswith(".hdf"):
            day_night_flag = parse_daynight_flag(filepath) or "Unknown"
            if daytime_only and day_night_flag == "Night":
                return output_records

        # Load and preprocess the data
        if filepath.endswith(".nc"):
            ds = xr.open_dataset(filepath)
        elif filepath.endswith(".hdf"):
            ds = preprocess_fn_radiances([filepath])
        else:
            raise ValueError("Unsupported file format. Only .hdf and .nc are supported.")

        if max_solar_zenith is not None and "solar_zenith_angle" not in ds:
            raise ValueError(
                f"--max-solar-zenith requires a solar_zenith_angle variable, missing in {filepath}"
            )

        # Check latitude bounds
        if check_latitude and not check_latitude_bounds(ds):
            # print("  Skipped: Outside latitude bounds")
            return output_records

        # Check land percentage
        if filter_land:
            land_mask = create_land_mask_cartopy(ds, resolution="110m")
            land_pct = calculate_land_percentage(land_mask)
            if land_pct > 80:
                # print(f"  Skipped: >80% land ({land_pct:.1f}%)")
                return output_records

        # Get timestamp
        timestamp = ds.coords["time"].values[0]

        rad = ds.sel(band=bands).Rad
        for y_min, y_max, x_min, x_max in tile_windows(rad.sizes["y"], rad.sizes["x"], tile_size):
            # Check if patch is 100% ocean
            if filter_land and calculate_land_percentage(land_mask[y_min:y_max, x_min:x_max]) > 0.0:
                continue

            # Check that there's no NaN values in the patch
            patch = rad.isel(y=slice(y_min, y_max), x=slice(x_min, x_max))
            if np.isnan(patch.values).any():
                continue

            if max_zenith_angle is not None:
                sat_zenith_patch = ds.satellite_zenith_angle.values[y_min:y_max, x_min:x_max]
                if np.any(sat_zenith_patch > max_zenith_angle):
                    continue

            if max_solar_zenith is not None:
                sol_zenith_patch = ds.solar_zenith_angle.values[y_min:y_max, x_min:x_max]
                # NaN-strict: a NaN solar zenith also drops the patch.
                if not np.all(sol_zenith_patch <= max_solar_zenith):
                    continue

            # Extract lat/lon boundaries for this patch
            patch_lats = ds.latitude.sel(y=slice(y_min, y_max), x=slice(x_min, x_max))
            patch_lons = ds.longitude.sel(y=slice(y_min, y_max), x=slice(x_min, x_max))
            if np.isnan(patch_lats).any() or np.isnan(patch_lons).any():
                continue

            if max_abs_latitude is not None and np.any(
                np.abs(patch_lats.values) > max_abs_latitude
            ):
                continue

            if era5_sst_zarr is not None and has_nan_sst(
                _era5_sst(era5_sst_zarr), timestamp, patch_lats.values, patch_lons.values
            ):
                continue

            # Extract corner coordinates
            corners = {
                "top_left_lat": float(patch_lats.values[0, 0]),
                "top_left_lon": float(patch_lons.values[0, 0]),
                "top_right_lat": float(patch_lats.values[0, -1]),
                "top_right_lon": float(patch_lons.values[0, -1]),
                "bottom_left_lat": float(patch_lats.values[-1, 0]),
                "bottom_left_lon": float(patch_lons.values[-1, 0]),
                "bottom_right_lat": float(patch_lats.values[-1, -1]),
                "bottom_right_lon": float(patch_lons.values[-1, -1]),
            }
            # Add record
            output_records.append(
                {
                    "filepath": filepath,
                    "timestamp": timestamp,
                    "x_min": x_min,
                    "x_max": x_max,
                    "y_min": y_min,
                    "y_max": y_max,
                    "day_night_flag": day_night_flag,
                }
                | corners
            )

    except Exception as e:
        print(f"  Error processing {filepath}: {str(e)}")

    return output_records


def main(
    base_dir,
    bands,
    output_prefix,
    year,
    month,
    day,
    tile_size,
    max_zenith_angle,
    filter_land,
    check_latitude,
    netcdf,
    num_parallel,
    daytime_only,
    max_solar_zenith,
    max_abs_latitude=None,
    era5_sst_zarr=None,
):
    base_path = Path(base_dir)
    output_records = []

    # Find all HDF files
    file_extension = "*.nc" if netcdf else "*.hdf"
    files = sorted(base_path.glob(f"{year}/*/*/{file_extension}"))
    files = [f for f in files if f"/{year}/{month}/{day}/" in str(f)]

    print(f"Found {len(files)} files to process")
    start_loop = time.time()
    args_list = [
        (
            str(f),
            bands,
            tile_size,
            max_zenith_angle,
            filter_land,
            check_latitude,
            daytime_only,
            max_solar_zenith,
            max_abs_latitude,
            era5_sst_zarr,
        )
        for f in files
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_parallel) as executor:
        for records in tqdm.tqdm(
            executor.map(process_file, args_list),
            total=len(args_list),
        ):
            output_records.extend(records)
    total_elapsed = time.time() - start_loop
    print(f"\nTotal processing time: {total_elapsed:.2f} seconds")

    # Create DataFrame and save
    out_file = f"{output_prefix}_{month}_{day}_size{tile_size}_maxzen{max_zenith_angle if max_zenith_angle is not None else 'None'}"
    output_csv = f"{out_file}.csv" if not netcdf else f"{out_file}_nc.csv"
    df = pd.DataFrame(output_records)
    df.to_csv(output_csv, index=False)

    print(f"Total patches saved: {len(df)}")
    print(f"Output saved to: {output_csv}")


if __name__ == "__main__":
    # Configuration
    parser = argparse.ArgumentParser(description="Create tile CSV from MODIS data")
    parser.add_argument(
        "--base-dir",
        help="Base directory containing MODIS HDF files",
        default="/neodc/modis/data/MYD021KM/collection61",
    )
    parser.add_argument(
        "--output-prefix",
        help="Output CSV file path",
        default="modis_ocean_patches_2019",
    )
    parser.add_argument(
        "--year",
        required=False,
        help="Year to process (e.g., '2019')",
        default="2019",
    )
    parser.add_argument(
        "--month",
        required=False,
        help="Month to process (e.g., '01' for January)",
        default="01",
        choices=[f"{i:02d}" for i in range(1, 13)],
    )
    parser.add_argument(
        "--day",
        required=False,
        help="Day to process (e.g., '01' for first day of month)",
        default="01",
        choices=[f"{i:02d}" for i in range(1, 32)],
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=64,
        help="Tile size for patches (default: 64)",
    )
    parser.add_argument(
        "--max-zenith-angle",
        type=float,
        default=None,
        help="Maximum satellite zenith angle for patches (degrees)",
    )
    parser.add_argument(
        "--filter-land",
        action="store_true",
        help="If set, filter out patches with >0% land coverage",
        default=False,
    )
    parser.add_argument(
        "--check-latitude",
        action="store_true",
        help="If set, check that patches are within latitude bounds",
        default=False,
    )
    parser.add_argument(
        "--num-parallel",
        type=int,
        default=32,
        help="Number of parallel processes to use",
    )
    parser.add_argument(
        "--netcdf",
        action="store_true",
        help="If set, files are in NetCDF format instead of HDF",
        default=False,
    )
    parser.add_argument(
        "--daytime-only",
        action="store_true",
        help="If set, skip granules whose Day/Night flag is 'Night' "
        "(HDF input only; combine with --max-solar-zenith to also drop "
        "night portions of 'Both' granules)",
        default=False,
    )
    parser.add_argument(
        "--max-solar-zenith",
        type=float,
        default=None,
        help="Maximum solar zenith angle for patches (degrees); 81.4 is the "
        "MOD06 daytime-retrieval cutoff",
    )
    parser.add_argument(
        "--max-abs-latitude",
        type=float,
        default=None,
        help="Drop patches with a pixel poleward of this latitude (degrees)",
    )
    parser.add_argument(
        "--era5-sst-zarr",
        nargs="?",
        const=ARCO_ERA5_URL,
        default=None,
        help="Drop patches whose nearest ERA5 cells have a NaN sea surface "
        "temperature (land, sea ice) in this ERA5 zarr store (ARCO-ERA5 if "
        "given without a value)",
    )

    args = parser.parse_args()
    BANDS = ["1", "4", "3"]  # RGB bands

    main(
        args.base_dir,
        BANDS,
        args.output_prefix,
        args.year,
        args.month,
        args.day,
        args.tile_size,
        args.max_zenith_angle,
        args.filter_land,
        args.check_latitude,
        args.netcdf,
        args.num_parallel,
        args.daytime_only,
        args.max_solar_zenith,
        args.max_abs_latitude,
        args.era5_sst_zarr,
    )
