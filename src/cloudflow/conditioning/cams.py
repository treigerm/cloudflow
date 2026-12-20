"""CAMS EAC4 aerosol optical depth on the ERA5 cells of a MODIS crop.

Reproduces the preprocessing of the training tiles: the AOD of every ERA5
cell is the value of the native 0.75 deg EAC4 cell that contains it (the
0.25 deg ERA5 grid nests exactly 3x3 in the EAC4 grid; no spatial
interpolation), linearly interpolated in time between the two 3-hourly
analyses that bracket the observation time. Observations after the last
analysis in the file use that analysis (constant extrapolation, with a
warning).

The EAC4 data is supplied by the user, as downloaded from the Atmosphere Data
Store (netCDF, e.g. with :func:`download_cams_eac4`) or as a Zarr store. It
must contain the analyses at both bracketing times.
"""

import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger(__name__)

DATASET = "cams-global-reanalysis-eac4"
AOD_VARIABLE = "total_aerosol_optical_depth_550nm"
ADS_URL = "https://ads.atmosphere.copernicus.eu/api"
STEP = pd.Timedelta("3h")
TIMES = [f"{h:02d}:00" for h in range(0, 24, 3)]
# ERA5 cells lie at most 0.25 deg from their CAMS cell centre (exact nesting);
# the tolerance only absorbs float32 rounding of the coordinates.
MAX_OFFSET_DEG = 0.25 + 1e-4


def open_cams(path: str | Path, variable: str = AOD_VARIABLE) -> xr.DataArray:
    """Open an EAC4 netCDF file (or a list of them) or Zarr store as a
    (time, latitude descending, longitude in [0, 360)) DataArray."""
    if isinstance(path, (list, tuple)):
        ds = xr.open_mfdataset([str(p) for p in path], combine="by_coords")
    elif Path(path).is_dir() or str(path).endswith(".zarr"):
        ds = xr.open_zarr(str(path), chunks=None)
    else:
        ds = xr.open_dataset(str(path))
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    if variable not in ds:
        # ADS netCDF files name the variable by its short name (e.g. aod550).
        if len(ds.data_vars) != 1:
            raise ValueError(f"No variable {variable!r} in {path}: {list(ds.data_vars)}")
        variable = next(iter(ds.data_vars))
    da = ds[variable]
    for dim in set(da.dims) - {"time", "latitude", "longitude"}:
        if da.sizes[dim] != 1:
            raise ValueError(f"Unexpected non-singleton dimension {dim!r} in {path}")
        da = da.isel({dim: 0})
    if "time" not in da.dims:
        da = da.expand_dims("time")
    da = da.drop_vars([c for c in da.coords if c not in ("time", "latitude", "longitude")])
    da = da.assign_coords(longitude=np.mod(da.longitude.values, 360.0))
    da = da.sortby("time").sortby("longitude").sortby("latitude", ascending=False)
    return da.transpose("time", "latitude", "longitude")


def cams_cells(lat: np.ndarray, lon: np.ndarray, grid_lat: np.ndarray, grid_lon: np.ndarray):
    """Index (k, l) of the CAMS cell containing each point.

    grid_lat: regular, descending; grid_lon: regular, ascending in [0, 360).
    """
    dlat = grid_lat[0] - grid_lat[1]
    dlon = grid_lon[1] - grid_lon[0]
    lat = lat.astype(np.float64)
    lon = np.mod(lon.astype(np.float64), 360.0)
    k = np.rint((grid_lat[0] - lat) / dlat).astype(np.int64)
    l = np.mod(np.rint((lon - grid_lon[0]) / dlon).astype(np.int64), len(grid_lon))  # noqa: E741
    if k.min() < 0 or k.max() >= len(grid_lat):
        raise ValueError("Latitude outside the CAMS grid")
    dlat_off = np.abs(grid_lat[k] - lat)
    dlon_off = np.abs((grid_lon[l] - lon + 180.0) % 360.0 - 180.0)
    if dlat_off.max() > MAX_OFFSET_DEG or dlon_off.max() > MAX_OFFSET_DEG:
        raise ValueError(
            f"ERA5 point not nested in a CAMS cell (max offset lat "
            f"{dlat_off.max():.4f}, lon {dlon_off.max():.4f} deg); the CAMS file must be "
            f"on the native 0.75 deg EAC4 grid"
        )
    return k, l


def cams_on_era5_cells(
    cams: xr.DataArray, timestamp: str, era5_lat: np.ndarray, era5_lon: np.ndarray
) -> np.ndarray:
    """(P,) float32 CAMS values on ERA5 cells with centres ``era5_lat``/``era5_lon``
    at ``timestamp``, as stored in the training tiles' ``_cams.nc`` files."""
    ts = pd.Timestamp(timestamp)
    times = pd.DatetimeIndex(cams.time.values)
    t0 = ts.floor("3h")
    t1 = t0 + STEP
    if t0 not in times:
        raise ValueError(
            f"The CAMS data has no analysis at {t0} (needed for an observation at {ts}); "
            f"it covers {times[0]} .. {times[-1]}"
        )
    field0 = cams.isel(time=times.get_loc(t0)).values.astype(np.float64)
    if t1 in times:
        field1 = cams.isel(time=times.get_loc(t1)).values.astype(np.float64)
        weight = (ts - t0) / STEP
    elif t1 > times[-1]:
        logger.warning(f"No CAMS analysis at {t1}: using the one at {t0} (extrapolation)")
        field1, weight = field0, 0.0
    else:
        raise ValueError(f"The CAMS data has no analysis at {t1} (needed for {ts})")

    grid_lat = cams.latitude.values.astype(np.float64)
    grid_lon = cams.longitude.values.astype(np.float64)
    k, l = cams_cells(era5_lat, era5_lon, grid_lat, grid_lon)  # noqa: E741
    flat = k * len(grid_lon) + l
    unique_flat, era5_to_cams = np.unique(flat, return_inverse=True)
    uk, ul = unique_flat // len(grid_lon), unique_flat % len(grid_lon)
    values = (1.0 - weight) * field0[uk, ul] + weight * field1[uk, ul]
    if not np.isfinite(values).all() or values.min() <= 0:
        raise ValueError("CAMS values must be finite and > 0")
    return values.astype(np.float32)[era5_to_cams]


def _ads_client():
    try:
        import cdsapi
    except ImportError as e:
        raise ImportError("Downloading CAMS needs cdsapi: pip install 'cloudflow[cams]'") from e
    rc = Path.home() / ".adsapirc"
    if rc.exists():
        config = dict(
            line.strip().split(":", 1) for line in rc.read_text().splitlines() if ":" in line
        )
        return cdsapi.Client(url=config["url"].strip(), key=config["key"].strip())
    client = cdsapi.Client()
    if "ads.atmosphere" not in client.url:
        logger.warning(
            f"cdsapi is configured for {client.url}, not the ADS ({ADS_URL}); create "
            f"~/.adsapirc with the ADS url and key"
        )
    return client


def cams_request(timestamp: str) -> dict:
    """ADS request for the EAC4 AOD analyses bracketing ``timestamp``."""
    t0 = pd.Timestamp(timestamp).floor("3h")
    t1 = t0 + STEP
    return {
        "date": [f"{t0:%Y-%m-%d}/{t1:%Y-%m-%d}"],
        "time": TIMES,
        "variable": [AOD_VARIABLE],
        "data_format": "netcdf",
    }


def download_cams_eac4(timestamp: str, target: str | Path) -> Path:
    """Download the global EAC4 AOD at 550 nm of the day(s) bracketing
    ``timestamp`` from the Atmosphere Data Store to the netCDF file ``target``.

    Needs ``cdsapi`` and ADS credentials (``~/.adsapirc`` with ``url:`` and
    ``key:`` lines, or a cdsapi configuration pointing at the ADS); the EAC4
    licence has to be accepted once on the ADS website.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    os.close(fd)
    try:
        _ads_client().retrieve(DATASET, cams_request(timestamp)).download(tmp)
        if zipfile.is_zipfile(tmp):
            # The ADS may deliver the netCDF inside a zip archive.
            with zipfile.ZipFile(tmp) as zf:
                names = [n for n in zf.namelist() if n.endswith(".nc")]
                if len(names) != 1:
                    raise ValueError(f"Expected one .nc file in the download, got {names}")
                with zf.open(names[0]) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        else:
            os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return target
