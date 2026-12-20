"""ERA5 fetch + colocation onto a MODIS-style grid.

Every MODIS pixel is assigned its nearest ERA5 grid cell (great-circle
nearest neighbour), exactly as in the preprocessing that built the training
tiles; the ERA5 columns are read at the observation time floored to the hour.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.spatial
import xarray as xr

ARCO_ERA5_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"


def _to_radians(deg):
    return deg * np.pi / 180


def _unit_vectors(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_rad = _to_radians(lat)
    lon_rad = _to_radians(lon)
    return np.column_stack(
        [np.cos(lat_rad) * np.cos(lon_rad), np.cos(lat_rad) * np.sin(lon_rad), np.sin(lat_rad)]
    )


def _get_era5_tree(latitudes: np.ndarray, longitudes: np.ndarray):
    lon_grid, lat_grid = np.meshgrid(longitudes, latitudes)
    return scipy.spatial.cKDTree(_unit_vectors(lat_grid.flatten(), lon_grid.flatten()))


def _closest_era5_time(timestamp, era5_times):
    timestamp_hourly = pd.to_datetime(timestamp).floor("h")
    era5_times = pd.to_datetime(era5_times)
    matching = era5_times[era5_times == timestamp_hourly]
    if len(matching) == 0:
        raise ValueError(f"No ERA5 data available for timestamp {timestamp_hourly}")
    return matching[0]


def colocate(
    grid_lat: np.ndarray, grid_lon: np.ndarray, modis_lat: np.ndarray, modis_lon: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest ERA5 cell of every MODIS pixel.

    Returns the grid indices ``(i, j)`` of the unique cells (sorted by flat
    grid index) and the (H*W,) index of every pixel's cell among them.
    """
    tree = _get_era5_tree(grid_lat, grid_lon)
    _, indices = tree.query(_unit_vectors(modis_lat.flatten(), modis_lon.flatten()))
    unique_indices, era52modis = np.unique(indices, return_inverse=True)
    n_lon = len(grid_lon)
    return unique_indices // n_lon, unique_indices % n_lon, era52modis


@dataclass
class ERA5Columns:
    """ERA5 columns on the unique cells under a MODIS crop.

    Attributes
    ----------
    values
        (V*L + S, P) float32: pressure-level variables (variable-major, levels
        innermost), then the surface variables, on the P unique cells.
    era52modis
        (H*W,) index of every pixel's cell (row-major y, x).
    latitude, longitude
        (P,) cell centres.
    """

    values: np.ndarray
    era52modis: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray


def load_era5_data(
    timestamp: str,
    modis_lat: np.ndarray,
    modis_lon: np.ndarray,
    variables: list[str],
    levels: list[int],
    surface_variables: list[str] | None = None,
    zarr_url: str = ARCO_ERA5_URL,
    zarr_storage_options: dict | None = None,
) -> ERA5Columns:
    """Fetch ERA5 from a zarr store (ARCO-ERA5 layout) on the cells under the
    MODIS pixels."""
    if zarr_storage_options is None:
        zarr_storage_options = {"token": "anon"} if zarr_url.startswith("gs://") else {}
    surface_variables = list(surface_variables or [])

    era5 = xr.open_zarr(zarr_url, chunks=None, storage_options=zarr_storage_options)
    era5 = era5[list(variables) + surface_variables]
    unique_i, unique_j, era52modis = colocate(
        era5.latitude.values, era5.longitude.values, modis_lat, modis_lon
    )

    closest_time = _closest_era5_time(timestamp, era5["time"].values)
    subset = era5.sel(time=closest_time).isel(
        latitude=xr.DataArray(unique_i), longitude=xr.DataArray(unique_j)
    )
    parts = []
    if variables:
        levelled = subset[list(variables)].sel(level=list(levels))
        parts.append(xr.concat([levelled[v] for v in variables], dim="level").compute().values)
    for var in surface_variables:
        parts.append(subset[var].compute().values[None])
    return ERA5Columns(
        values=np.concatenate(parts, axis=0).astype(np.float32),
        era52modis=era52modis,
        latitude=era5.latitude.values[unique_i],
        longitude=era5.longitude.values[unique_j],
    )
