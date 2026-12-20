import argparse
import concurrent.futures
import hashlib

import numpy as np
import pandas as pd
import scipy.spatial
import tqdm
import xarray as xr

from cloudflow.data import tile_layout

ERA5_VARIABLES = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
    "surface_pressure",
    "sea_surface_temperature",
]


def _to_radians(deg):
    return deg * np.pi / 180


def _get_era5_tree(latitudes, longitudes):
    # Create 2D meshgrid for ERA5 coordinates
    era5_lon_grid, era5_lat_grid = np.meshgrid(longitudes, latitudes)
    # Flatten ERA5 coordinates and convert to Cartesian coordinates
    # Using x, y, z on unit sphere for accurate distance calculation
    era5_lat_rad = _to_radians(era5_lat_grid.flatten())
    era5_lon_rad = _to_radians(era5_lon_grid.flatten())

    era5_x = np.cos(era5_lat_rad) * np.cos(era5_lon_rad)
    era5_y = np.cos(era5_lat_rad) * np.sin(era5_lon_rad)
    era5_z = np.sin(era5_lat_rad)
    era5_coords = np.column_stack([era5_x, era5_y, era5_z])
    # Build KDTree for fast nearest neighbor search
    return scipy.spatial.cKDTree(era5_coords)


def _closest_era5_time(timestamp: str, era5_times: list[pd.Timestamp]) -> pd.Timestamp:
    timestamp_dt = pd.to_datetime(timestamp)
    # Round down to the nearest hour
    timestamp_hourly = timestamp_dt.floor("h")
    era5_times = pd.to_datetime(era5_times)

    # Find exact match for the hourly timestamp
    matching_times = era5_times[era5_times == timestamp_hourly]
    if len(matching_times) == 0:
        raise ValueError(f"No ERA5 data available for timestamp {timestamp_hourly}")
    return matching_times[0]


def process_file(args):
    file_path, era5, era5_coord_tree = args
    modis = xr.open_dataset(file_path)
    timestamp = modis.time.values[0]
    modis_lat = modis.latitude.values
    modis_lon = modis.longitude.values

    modis_lat_rad = _to_radians(modis_lat.flatten())
    modis_lon_rad = _to_radians(modis_lon.flatten())

    modis_x = np.cos(modis_lat_rad) * np.cos(modis_lon_rad)
    modis_y = np.cos(modis_lat_rad) * np.sin(modis_lon_rad)
    modis_z = np.sin(modis_lat_rad)

    modis_coords = np.column_stack([modis_x, modis_y, modis_z])

    # Find nearest neighbors
    distances, indices = era5_coord_tree.query(modis_coords)

    unique_indices = np.unique(indices)
    old2new = {old_idx: new_idx for new_idx, old_idx in enumerate(unique_indices)}
    # int16 suffices: values index the unique ERA5 points of one tile
    # (a few hundred; the loader caps at max_unique_era5=2048).
    if len(unique_indices) > np.iinfo(np.int16).max:
        raise ValueError(f"{file_path}: {len(unique_indices)} unique ERA5 points exceed int16")
    new_indices = np.array([old2new[idx] for idx in indices], dtype=np.int16)

    # Convert flat indices back to 2D ERA5 grid indices
    era5_shape = (len(era5.latitude), len(era5.longitude))
    unique_era5_i = unique_indices // era5_shape[1]
    unique_era5_j = unique_indices % era5_shape[1]

    # Extract variable values at the nearest ERA5 grid points
    closest_time = _closest_era5_time(timestamp, era5["time"].values)
    era5_subset = era5.sel(time=closest_time).isel(
        latitude=xr.DataArray(unique_era5_i), longitude=xr.DataArray(unique_era5_j)
    )
    era5_subset = era5_subset.assign_coords(new_indices=("modis_pixels", new_indices))
    era5_subset.attrs = {}

    with open(file_path, "rb") as f:
        file_hash = hashlib.md5(f.read()).hexdigest()

    # Add information about the MODIS file to the ERA5 subset attributes for traceability.
    era5_subset.attrs["modis_checksum"] = file_hash
    era5_subset.attrs["modis_file"] = file_path.name

    output_path = file_path.parent / f"{file_path.stem}_era5.nc"
    era5_subset.to_netcdf(output_path, encoding={})


def main(tile_dir: str, start_ix: int, end_ix: int, num_workers: int = 8):
    era5 = xr.open_zarr(
        "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
        chunks=None,
        storage_options=dict(token="anon"),
    )
    era5 = era5[ERA5_VARIABLES]
    era5_coord_tree = _get_era5_tree(era5.latitude.values, era5.longitude.values)

    shard_size = tile_layout.read_layout(tile_dir)
    args_list = [
        (tile_layout.tile_path(tile_dir, tile_ix, "", shard_size), era5, era5_coord_tree)
        for tile_ix in range(start_ix, end_ix + 1)
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        for _ in tqdm.tqdm(
            executor.map(process_file, args_list),
            total=len(args_list),
        ):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tile-dir",
        required=True,
        help="Directory containing MODIS tile NetCDF files",
    )
    parser.add_argument(
        "--start-ix",
        type=int,
        required=True,
        help="Starting index of MODIS tiles to process",
    )
    parser.add_argument(
        "--end-ix",
        type=int,
        required=True,
        help="Ending index of MODIS tiles to process (inclusive)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of parallel workers to use",
    )
    args = parser.parse_args()
    main(**vars(args))
