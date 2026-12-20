"""Extract per-tile CAMS EAC4 aerosol optical depth at 550 nm.

For every `{idx}_era5.nc` in a tile directory, writes `{idx}_cams.nc` with the
CAMS total AOD at 550 nm on the *native* 0.75 deg EAC4 cells overlapping the
tile, linearly interpolated in time to the exact tile timestamp between the two
bracketing 3-hourly analyses. No spatial interpolation is done.

The overlapping cells are the cells containing the tile's ERA5 points (the
`latitude`/`longitude` coordinates of `{idx}_era5.nc`). ERA5 (0.25 deg) and
EAC4 (0.75 deg) are both cell-centred regular grids aligned at 90N/0E, so the
0.25 deg cells nest exactly 3x3 inside the 0.75 deg cells and every ERA5 point
lies within 0.25 deg (in lat and lon) of exactly one CAMS cell centre. The
file stores that mapping as `era5_to_cams` (one index into `cams_points` per
ERA5 point, `dim_0` of `{idx}_era5.nc`), which the loader uses to append AOD as
an extra channel on the ERA5 compact points.

Output variables:
- `total_aerosol_optical_depth_550nm` (cams_points): raw AOD (unitless)
- coords `cams_latitude`, `cams_longitude` (cams_points)
- `era5_to_cams` (dim_0): int16 index into cams_points

Tile timestamps come from the required `--tile-csv` split CSV (row index =
tile index); a sample is cross-checked against the hour stored in the tiles'
`_era5.nc` files so a CSV that does not match the directory aborts. Tiles are
grouped by their bracketing 3-h interval so each pair of global fields is read
once. Tiles after the last time step in the store (e.g. after 21 UTC on
2025-12-31 if 2026-01-01 00 UTC is not yet available) use the last step
(constant extrapolation) and get `extrapolated=1`.

The CAMS store is the Zarr written by `download_cams_eac4.py --consolidate`.
"""

import argparse
import concurrent.futures
import logging
import os
from collections import defaultdict
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import tqdm
import xarray as xr

from cloudflow.conditioning.cams import cams_cells
from cloudflow.data import tile_layout

VARIABLE = "total_aerosol_optical_depth_550nm"
STEP = pd.Timedelta("3h")

# Worker-process globals, set up once per worker by _init_worker.
_G = {}


def _init_worker(cams_store):
    ds = xr.open_zarr(cams_store, chunks=None)
    _G["aod"] = ds[VARIABLE]
    _G["times"] = pd.DatetimeIndex(ds.time.values)
    _G["lat"] = ds.latitude.values.astype(np.float64)
    _G["lon"] = ds.longitude.values.astype(np.float64)


def process_interval(task):
    """Process all tiles of one 3-h interval. Returns [(era5_path, error)]."""
    t0, tiles = task
    t1 = t0 + STEP
    times = _G["times"]
    try:
        field0 = _G["aod"].isel(time=times.get_loc(t0)).values.astype(np.float64)
        extrapolated = t1 not in times
        if extrapolated:
            if t1 <= times[-1]:
                raise KeyError(f"CAMS step {t1} missing from store")
            field1 = field0
        else:
            field1 = _G["aod"].isel(time=times.get_loc(t1)).values.astype(np.float64)
        for field in (field0, field1):
            if not np.isfinite(field).all() or field.min() <= 0:
                raise ValueError("CAMS field not finite and > 0; corrupt store?")
    except Exception as e:
        return [(p, f"loading interval {t0}: {e!r}") for p, _ in tiles]

    failures = []
    for era5_path, timestamp in tiles:
        try:
            weight = 0.0 if extrapolated else (timestamp - t0) / STEP
            with xr.open_dataset(era5_path) as era5:
                lat = era5.latitude.values
                lon = era5.longitude.values
            k, j = cams_cells(lat, lon, _G["lat"], _G["lon"])
            flat = k * len(_G["lon"]) + j
            unique_flat, era5_to_cams = np.unique(flat, return_inverse=True)
            uk, ul = unique_flat // len(_G["lon"]), unique_flat % len(_G["lon"])
            aod = (1.0 - weight) * field0[uk, ul] + weight * field1[uk, ul]

            out = xr.Dataset(
                {
                    VARIABLE: ("cams_points", aod.astype(np.float32)),
                    "era5_to_cams": ("dim_0", era5_to_cams.astype(np.int16)),
                },
                coords={
                    "cams_latitude": ("cams_points", _G["lat"][uk].astype(np.float32)),
                    "cams_longitude": ("cams_points", _G["lon"][ul].astype(np.float32)),
                },
            )
            out[VARIABLE].attrs.update(
                {"long_name": "Total aerosol optical depth at 550 nm", "units": "1"}
            )
            out.attrs.update(
                {
                    "source": "CAMS EAC4 (ADS cams-global-reanalysis-eac4)",
                    "tile_timestamp": str(timestamp),
                    "cams_t0": str(t0),
                    "cams_t1": str(t1),
                    "time_weight": float(weight),
                    "extrapolated": int(extrapolated),
                    "era5_file": era5_path.name,
                    "era5_n_points": int(len(lat)),
                }
            )
            output_path = era5_path.with_name(era5_path.name.replace("_era5.nc", "_cams.nc"))
            tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
            out.to_netcdf(tmp_path)
            os.replace(tmp_path, output_path)
        except Exception as e:
            failures.append((era5_path, repr(e)))
    return failures


def _era5_hour(era5_path: Path) -> pd.Timestamp:
    with netCDF4.Dataset(era5_path) as ds:
        time_var = ds.variables["time"]
        value = netCDF4.num2date(
            time_var[:],
            time_var.units,
            getattr(time_var, "calendar", "standard"),
            only_use_cftime_datetimes=False,
            only_use_python_datetimes=True,
        )
    return pd.Timestamp(np.ravel(value)[0])


def main(
    tile_dir: str,
    tile_csv: str,
    cams_store: str,
    num_workers: int = 8,
    skip_existing: bool = False,
):
    tile_dir = Path(tile_dir)
    # Single directory scan for both inputs and existing outputs.
    era5_paths, cams_names = [], set()
    for p in tile_layout.iter_tile_files(tile_dir, "*.nc"):
        if p.name.endswith("_era5.nc"):
            era5_paths.append(p)
        elif p.name.endswith("_cams.nc"):
            cams_names.add(p.name)
    era5_paths.sort(key=lambda p: int(p.stem.removesuffix("_era5")))
    if skip_existing:
        n_before = len(era5_paths)
        era5_paths = [
            p for p in era5_paths if p.name.replace("_era5.nc", "_cams.nc") not in cams_names
        ]
        logging.info(f"Skipping {n_before - len(era5_paths)} tiles with existing output")
    if not era5_paths:
        logging.info("Nothing to do")
        return

    logging.info(f"Reading tile timestamps from {tile_csv}")
    timestamps = pd.to_datetime(pd.read_csv(tile_csv)["timestamp"])
    ixs = [int(p.stem.removesuffix("_era5")) for p in era5_paths]
    if max(ixs) >= len(timestamps):
        raise ValueError(
            f"Tile index {max(ixs)} exceeds the {len(timestamps)} rows of "
            f"{tile_csv}; wrong --tile-csv?"
        )
    for p, ix in list(zip(era5_paths, ixs, strict=False))[:: max(1, len(ixs) // 20)]:
        if _era5_hour(p) != timestamps.iloc[ix].floor("h"):
            raise ValueError(
                f"Timestamp mismatch for tile {ix}: {p.name} says {_era5_hour(p)}, "
                f"{tile_csv} row {ix} says {timestamps.iloc[ix]}. The CSV does "
                f"not correspond to this tile directory."
            )

    by_interval = defaultdict(list)
    for p, ix in zip(era5_paths, ixs, strict=False):
        ts = timestamps.iloc[ix]
        by_interval[ts.floor("3h")].append((p, ts))
    tasks = sorted(by_interval.items())

    with xr.open_zarr(cams_store, chunks=None) as store:
        store_times = pd.DatetimeIndex(store.time.values)
    missing = [t0 for t0, _ in tasks if t0 not in store_times]
    if missing:
        raise ValueError(
            f"{len(missing)} tile intervals start at steps missing from "
            f"{cams_store}, e.g. {missing[:5]}"
        )
    n_extrap = sum(len(tiles) for t0, tiles in tasks if t0 + STEP not in store_times)
    if n_extrap:
        logging.warning(f"{n_extrap} tiles lie after the last CAMS step and are extrapolated")
    logging.info(f"{len(era5_paths)} tiles in {len(tasks)} distinct 3-h intervals")

    all_failures = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers, initializer=_init_worker, initargs=(cams_store,)
    ) as executor:
        with tqdm.tqdm(total=len(era5_paths)) as pbar:
            for task, failures in zip(tasks, executor.map(process_interval, tasks), strict=False):
                all_failures.extend(failures)
                pbar.update(len(task[1]))

    if all_failures:
        logging.error(f"{len(all_failures)} tiles failed:")
        for path, error in all_failures:
            logging.error(f"  {path}: {error}")
        raise SystemExit(1)
    logging.info("All tiles processed successfully")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--tile-dir",
        required=True,
        help="Dataset directory containing the {idx}_era5.nc files",
    )
    parser.add_argument(
        "--tile-csv",
        required=True,
        help="Split CSV whose row index is the tile index (exact tile timestamps)",
    )
    parser.add_argument(
        "--cams-store",
        required=True,
        help="Zarr store written by download_cams_eac4.py --consolidate",
    )
    parser.add_argument("--num-workers", type=int, default=8, help="Number of worker processes")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip tiles whose _cams.nc output already exists",
    )
    main(**vars(parser.parse_args()))
