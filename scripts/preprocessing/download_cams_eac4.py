"""Download CAMS EAC4 total aerosol optical depth at 550 nm from the ADS.

CAMS global reanalysis EAC4 (ADS dataset `cams-global-reanalysis-eac4`) is
0.75 deg (241 x 480), 3-hourly (00, 03, ..., 21 UTC) and covers 2003 onwards.
There is no copy in the CEDA archive, so the data is fetched from the
Atmosphere Data Store with cdsapi (>= 0.7.7, new ADS engine).

Two modes:

- default (download): one ADS request per month for the native global field
  (ADS deprioritises large requests), written to
  `<output-dir>/aod550_YYYYMM.nc` via a `.tmp` file + rename so killed runs
  leave no stubs. For the last year of every contiguous block of `--years`,
  the 00 UTC step of 1 January of the following year is fetched too
  (`aod550_YYYY0101T00.nc`), so tile timestamps after 21 UTC on 31 December
  can be interpolated in time. If that step is not (yet) on the ADS a warning
  is logged; cams_for_modis_tiles.py then extrapolates those tiles.
- `--consolidate ZARR`: combine the downloaded files into one Zarr store
  (float32, chunks of 8 time steps x full grid, zarr's default zstd
  compression) with a `time` dimension, latitude descending from 90 and
  longitude in [0, 360), and verify that every 3-h step of the requested years
  is present and that AOD is strictly positive. All appends start on a chunk
  boundary, and the finished store is read back in full before it is moved
  into place.

ADS credentials: `~/.adsapirc` (same format as `~/.cdsapirc`: `url:` and
`key:` lines) if present, otherwise cdsapi's default configuration
(`~/.cdsapirc` or the CDSAPI_URL/CDSAPI_KEY environment variables), which must
then point at the ADS. The EAC4 licence has to be accepted once on the ADS
website.
"""

import argparse
import calendar
import concurrent.futures
import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

DATASET = "cams-global-reanalysis-eac4"
VARIABLE = "total_aerosol_optical_depth_550nm"
ADS_URL = "https://ads.atmosphere.copernicus.eu/api"
TIMES = [f"{h:02d}:00" for h in range(0, 24, 3)]
DEFAULT_YEARS = list(range(2003, 2011)) + list(range(2015, 2026))
GRID_STEP = 0.75
TIME_CHUNK = 8

VARIABLE_ATTRS = {
    "long_name": "Total aerosol optical depth at 550 nm",
    "units": "1",
    "source": f"CAMS global reanalysis EAC4 (ADS {DATASET})",
}


def _client():
    import cdsapi

    rc = Path.home() / ".adsapirc"
    if rc.exists():
        config = dict(
            line.strip().split(":", 1) for line in rc.read_text().splitlines() if ":" in line
        )
        return cdsapi.Client(url=config["url"].strip(), key=config["key"].strip())
    client = cdsapi.Client()
    if "ads.atmosphere" not in client.url:
        logging.warning(
            f"cdsapi is configured for {client.url}, not the ADS ({ADS_URL}); "
            f"create ~/.adsapirc with the ADS url/key"
        )
    return client


def _unzip_if_needed(path: Path) -> None:
    """The ADS may deliver netCDF wrapped in a zip; replace it by the single .nc."""
    if not zipfile.is_zipfile(path):
        return
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".nc")]
        if len(names) != 1:
            raise ValueError(f"Expected one .nc in {path}, got {zf.namelist()}")
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp_dir:
            extracted = zf.extract(names[0], tmp_dir)
            shutil.move(extracted, path)


def _retrieve(target: Path, date: str, times: list[str]) -> str:
    request = {
        "date": [date],
        "time": times,
        "variable": [VARIABLE],
        "data_format": "netcdf",
    }
    tmp = target.with_suffix(target.suffix + ".tmp")
    _client().retrieve(DATASET, request).download(str(tmp))
    _unzip_if_needed(tmp)
    os.replace(tmp, target)
    return str(target)


def download(years: list[int], output_dir: Path, max_concurrent: int, skip_existing: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for year in years:
        for month in range(1, 13):
            last_day = calendar.monthrange(year, month)[1]
            target = output_dir / f"aod550_{year}{month:02d}.nc"
            date = f"{year}-{month:02d}-01/{year}-{month:02d}-{last_day:02d}"
            jobs.append((target, date, TIMES, False))
    # Boundary steps for interpolating after 21 UTC on 31 December.
    for year in sorted(set(years)):
        if year + 1 not in years:
            target = output_dir / f"aod550_{year + 1}0101T00.nc"
            jobs.append((target, f"{year + 1}-01-01/{year + 1}-01-01", ["00:00"], True))

    if skip_existing:
        n_before = len(jobs)
        jobs = [job for job in jobs if not job[0].exists()]
        logging.info(f"Skipping {n_before - len(jobs)} existing files")
    logging.info(f"Submitting {len(jobs)} ADS requests ({max_concurrent} concurrent)")

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent) as executor:
        futures = {
            executor.submit(_retrieve, target, date, times): (target, optional)
            for target, date, times, optional in jobs
        }
        for future in concurrent.futures.as_completed(futures):
            target, optional = futures[future]
            try:
                logging.info(f"Downloaded {future.result()}")
            except Exception as e:
                if optional:
                    logging.warning(
                        f"Boundary step {target.name} not available ({e!r}); tiles "
                        f"after 21 UTC on the preceding 31 December will be "
                        f"extrapolated"
                    )
                else:
                    failures.append((target, repr(e)))
    if failures:
        logging.error(f"{len(failures)} requests failed:")
        for target, error in failures:
            logging.error(f"  {target.name}: {error}")
        raise SystemExit(1)
    logging.info("All requests completed")


def _normalize(ds: xr.Dataset) -> xr.DataArray:
    """Bring one downloaded file to (time, latitude desc, longitude [0, 360))."""
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    data_vars = list(ds.data_vars)
    if len(data_vars) != 1:
        raise ValueError(f"Expected one data variable, got {data_vars}")
    da = ds[data_vars[0]]
    # Drop scalar/singleton auxiliary dims (e.g. number, expver).
    for dim in set(da.dims) - {"time", "latitude", "longitude"}:
        if da.sizes[dim] != 1:
            raise ValueError(f"Unexpected non-singleton dimension {dim}")
        da = da.isel({dim: 0})
    da = da.drop_vars([c for c in da.coords if c not in ("time", "latitude", "longitude")])
    da = da.assign_coords(longitude=np.mod(da.longitude.values, 360.0))
    da = da.sortby("longitude").sortby("latitude", ascending=False)
    return da.transpose("time", "latitude", "longitude").astype(np.float32)


def _check_grid(da: xr.DataArray) -> None:
    lat, lon = da.latitude.values, da.longitude.values
    expected_lat = 90.0 - GRID_STEP * np.arange(int(180 / GRID_STEP) + 1)
    expected_lon = GRID_STEP * np.arange(int(360 / GRID_STEP))
    if lat.shape != expected_lat.shape or not np.allclose(lat, expected_lat, atol=1e-4):
        raise ValueError(f"Unexpected latitude grid: {lat[:3]} ... {lat[-3:]}")
    if lon.shape != expected_lon.shape or not np.allclose(lon, expected_lon, atol=1e-4):
        raise ValueError(f"Unexpected longitude grid: {lon[:3]} ... {lon[-3:]}")


def _append(store: Path, da: xr.DataArray, n_written: int) -> int:
    """Write `da` to the store; `n_written` steps are already there."""
    if n_written % TIME_CHUNK:
        raise AssertionError("append would not start on a chunk boundary")
    da = da.copy()
    da.name = VARIABLE
    da.attrs = dict(VARIABLE_ATTRS)
    out = da.to_dataset().chunk({"time": TIME_CHUNK, "latitude": -1, "longitude": -1})
    if n_written == 0:
        out.to_zarr(store, mode="w")
    else:
        out.to_zarr(store, append_dim="time")
    return n_written + da.sizes["time"]


def _verify_store(store: Path, times: pd.DatetimeIndex) -> None:
    """Read every chunk back: decodable, finite, > 0, and the expected times."""
    with xr.open_zarr(store, chunks=None) as ds:
        if not pd.DatetimeIndex(ds.time.values).equals(times):
            raise ValueError(f"{store}: time coordinate differs from the input files")
        aod = ds[VARIABLE]
        for start in range(0, aod.sizes["time"], TIME_CHUNK):
            block = aod.isel(time=slice(start, start + TIME_CHUNK)).values
            if not np.isfinite(block).all() or block.min() <= 0:
                raise ValueError(
                    f"{store}: invalid AOD at {times[start]} .. "
                    f"{times[min(start + TIME_CHUNK, len(times)) - 1]}"
                )
    logging.info(f"Verified all {len(times)} steps of {store}")


def consolidate(years: list[int], output_dir: Path, zarr_path: Path) -> None:
    # File names sort chronologically (aod550_YYYYMM.nc, aod550_YYYY0101T00.nc).
    files = sorted(output_dir.glob("aod550_*.nc"))
    if not files:
        raise FileNotFoundError(f"No aod550_*.nc files in {output_dir}")
    logging.info(f"Combining {len(files)} files into {zarr_path}")
    tmp = zarr_path.with_name(zarr_path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)

    # Appended file by file: the full record (~25 GB as float32) does not fit
    # comfortably in memory. Every write must start on a chunk boundary: a
    # write that only partly covers a Zarr chunk is a read-modify-write of that
    # chunk, and dask writes neighbouring tasks concurrently, so two tasks
    # touching the same chunk lose each other's update or corrupt the chunk.
    # A one-step boundary file would misalign all later appends, so steps
    # beyond the last full chunk are carried over into the next write.
    all_times = []
    vmin, vmax = np.inf, -np.inf
    pending = None
    n_written = 0
    for path in files:
        with xr.open_dataset(path) as ds:
            da = _normalize(ds).load()
        _check_grid(da)
        times = pd.DatetimeIndex(da.time.values)
        if all_times and times[0] <= all_times[-1][-1]:
            raise ValueError(f"{path.name} overlaps or precedes the previous file")
        off_grid = times[(times.hour % 3 != 0) | (times.minute != 0)]
        if len(off_grid):
            raise ValueError(f"Unexpected time steps in {path.name}: {list(off_grid[:5])}")
        if not np.isfinite(da.values).all() or float(da.min()) <= 0:
            raise ValueError(f"AOD in {path.name} must be finite and > 0")
        vmin, vmax = min(vmin, float(da.min())), max(vmax, float(da.max()))
        all_times.append(times)

        if pending is not None:
            da = xr.concat([pending, da], dim="time")
        n_full = (da.sizes["time"] // TIME_CHUNK) * TIME_CHUNK
        pending = da.isel(time=slice(n_full, None)) if n_full < da.sizes["time"] else None
        if n_full:
            n_written = _append(tmp, da.isel(time=slice(0, n_full)), n_written)
        logging.info(f"Read {path.name} ({len(times)} steps)")
    if pending is not None:
        # Only the very last write may end with a partial chunk.
        n_written = _append(tmp, pending, n_written)

    # Every 3-h step of every requested year must be present.
    times = all_times[0].append(all_times[1:])
    expected = pd.DatetimeIndex(
        np.concatenate([pd.date_range(f"{y}-01-01", f"{y}-12-31 21:00", freq="3h") for y in years])
    )
    missing = expected.difference(times)
    if len(missing):
        raise ValueError(
            f"{len(missing)} missing 3-h steps, e.g. {list(missing[:5])}; "
            f"incomplete store left at {tmp}"
        )

    _verify_store(tmp, times)

    if zarr_path.exists():
        shutil.rmtree(zarr_path)
    os.replace(tmp, zarr_path)
    logging.info(
        f"Wrote {zarr_path}: {len(times)} steps ({times[0]} .. {times[-1]}), "
        f"AOD range {vmin:.4g} .. {vmax:.4g}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=DEFAULT_YEARS,
        help="Years to download (default: 2003-2010 and 2015-2025)",
    )
    parser.add_argument(
        "--months",
        type=int,
        nargs="+",
        help="Restrict the download to these months (for testing); boundary "
        "steps are only fetched without this option",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for the monthly netCDF files",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=4,
        help="Number of ADS requests in flight at once (default: 4)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not re-request files that already exist",
    )
    parser.add_argument(
        "--consolidate",
        type=Path,
        metavar="ZARR",
        help="Instead of downloading, combine --output-dir into this Zarr store "
        "and verify completeness for --years",
    )
    args = parser.parse_args()
    if args.consolidate is not None:
        consolidate(args.years, args.output_dir, args.consolidate)
    elif args.months is not None:
        # Test mode: only the requested months, no boundary steps.
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for year in args.years:
            for month in args.months:
                last_day = calendar.monthrange(year, month)[1]
                target = args.output_dir / f"aod550_{year}{month:02d}.nc"
                if args.skip_existing and target.exists():
                    continue
                date = f"{year}-{month:02d}-01/{year}-{month:02d}-{last_day:02d}"
                logging.info(f"Downloaded {_retrieve(target, date, TIMES)}")
    else:
        download(args.years, args.output_dir, args.max_concurrent, args.skip_existing)
