import argparse
import concurrent.futures
import json

import numpy as np
import tqdm
import xarray as xr

from cloudflow.conditioning.modis import MODIS_WAVELENGTHS
from cloudflow.data.tile_layout import iter_tile_files


def compute_file_stats(filepath):
    """Compute per-band min/max for a single NetCDF tile."""
    tile_ix = int(filepath.stem)
    ds = xr.open_dataset(filepath)
    num_pixels = ds.Rad.shape[1] * ds.Rad.shape[2]
    band_min = np.nanmin(ds.Rad.values, axis=(1, 2))
    band_max = np.nanmax(ds.Rad.values, axis=(1, 2))
    is_nan = np.isnan(ds.Rad.values)
    has_nan = is_nan.any(axis=(1, 2))
    nan_per = np.sum(is_nan, axis=(1, 2)) / num_pixels
    land_per = np.sum(ds.land_mask.values) / num_pixels

    bands = ds.band.values.tolist()  # (n_bands,)
    ds.close()

    stats = {}
    for i, band in enumerate(bands):
        stats[band] = (float(band_min[i]), float(band_max[i]), has_nan[i], nan_per[i])
    stats["land_percent"] = land_per
    return tile_ix, stats


def main(tile_dir, output, num_workers=8):
    # Sort by numeric tile ID (assuming filename is like "123.nc")
    tile_files = sorted(
        [f for f in iter_tile_files(tile_dir, "*.nc") if f.stem.isdigit()],
        key=lambda x: int(x.stem),
    )
    if not tile_files:
        raise FileNotFoundError(f"No .nc files found in {tile_dir}")

    # Get band order from first file
    with xr.open_dataset(tile_files[0]) as ds:
        bands = ds.band.values.tolist()

    global_min = {b: np.inf for b in bands}
    global_max = {b: -np.inf for b in bands}
    global_nan_count = {b: 0 for b in bands}
    global_nan_percent = {b: np.zeros(len(tile_files)) for b in bands}
    global_land_percent = np.zeros(len(tile_files))

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(compute_file_stats, f): f for f in tile_files}
        for future in tqdm.tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="Computing stats",
        ):
            try:
                tile_ix, file_stats = future.result()
            except Exception as e:
                # Cancel queued work so the exception propagates immediately
                # instead of waiting for all remaining tiles on executor exit.
                executor.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError(f"Failed to compute stats for tile {futures[future]}") from e

            for band in file_stats.keys():
                if band == "land_percent":
                    continue
                bmin, bmax, has_nan, nan_per = file_stats[band]
                global_min[band] = min(global_min[band], bmin)
                global_max[band] = max(global_max[band], bmax)
                global_nan_count[band] += int(has_nan)
                global_nan_percent[band][tile_ix] = nan_per
            global_land_percent[tile_ix] = file_stats["land_percent"]

    result = {
        "bands": bands,
        "band_wavelengths": [MODIS_WAVELENGTHS[b] for b in bands],
        "min": [global_min[b] for b in bands],
        "max": [global_max[b] for b in bands],
        "nan_count": [global_nan_count[b] for b in bands],
        "nan_percent": [global_nan_percent[b].tolist() for b in bands],
        "land_percent": global_land_percent.tolist(),
    }

    with open(output, "w") as f:
        json.dump(result, f, indent=4)

    print(f"Stats written to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute per-band min/max statistics from MODIS NetCDF tiles."
    )
    parser.add_argument(
        "--tile-dir",
        required=True,
        help="Directory containing .nc tile files",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path for the output JSON file",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8)",
    )
    args = parser.parse_args()
    main(args.tile_dir, args.output, args.num_workers)
