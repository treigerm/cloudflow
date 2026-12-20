"""Compute dataset-wide statistics of the MODIS L2 cloud channels.

Reads every `{idx}_clouds.nc` of a dataset directory (flat or sharded, written
by create_modis_l2_clouds.py) and pools, for each L2 channel in
`cloudflow.normalization.MODIS_L2_BOUNDS`, the mean (over all valid,
i.e. non-NaN, pixels of all tiles), min and max in physical units.

These are the dataset statistics that `dataset.l2_nan_fill` can select as NaN
fill values (mean/min/max, normalized by the loader with the run's L2 bounds,
see resolve_l2_bounds), and the fallback of the per-tile statistics
tile_mean/tile_min/tile_max for tiles without a valid pixel in the channel.
They are in physical units, so they do not depend on the normalization bounds.

Output JSON (`modis_l2_stats.json`, passed as `dataset.l2_stats_path`):
    {"cloud_top_temperature": {"mean": .., "min": .., "max": .., "count": ..},
     ..., "n_tiles": ..}
"""

import argparse
import concurrent.futures
import json

import numpy as np
import tqdm
import xarray as xr

from cloudflow.data.tile_layout import iter_tile_files
from cloudflow.normalization import MODIS_L2_BOUNDS


def _empty_totals(channels):
    return {c: {"sum": 0.0, "count": 0, "min": np.inf, "max": -np.inf} for c in channels}


def _batch_stats(args):
    paths, channels = args
    totals = _empty_totals(channels)
    for path in paths:
        with xr.open_dataset(path) as ds:
            for c in channels:
                arr = ds[c].values.astype(np.float64)
                valid = arr[~np.isnan(arr)]
                if valid.size == 0:
                    continue
                totals[c]["sum"] += float(valid.sum())
                totals[c]["count"] += int(valid.size)
                totals[c]["min"] = min(totals[c]["min"], float(valid.min()))
                totals[c]["max"] = max(totals[c]["max"], float(valid.max()))
    return totals


def main(
    tile_dir: str,
    output: str,
    channels: list[str] = None,
    num_workers: int = 16,
    files_per_batch: int = 200,
):
    channels = channels or list(MODIS_L2_BOUNDS)
    files = sorted(
        iter_tile_files(tile_dir, "*_clouds.nc"),
        key=lambda p: int(p.stem.removesuffix("_clouds")),
    )
    if not files:
        raise FileNotFoundError(f"No *_clouds.nc files found in {tile_dir}")
    print(f"Found {len(files)} L2 cloud tile files; computing stats for {channels}")

    batches = [files[i : i + files_per_batch] for i in range(0, len(files), files_per_batch)]
    totals = _empty_totals(channels)
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(_batch_stats, (b, channels)) for b in batches]
        for future in tqdm.tqdm(
            concurrent.futures.as_completed(futures), total=len(futures), unit="batch"
        ):
            for c, t in future.result().items():
                totals[c]["sum"] += t["sum"]
                totals[c]["count"] += t["count"]
                totals[c]["min"] = min(totals[c]["min"], t["min"])
                totals[c]["max"] = max(totals[c]["max"], t["max"])

    stats = {}
    for c in channels:
        t = totals[c]
        if t["count"] == 0:
            raise ValueError(f"No valid pixels of {c} in {tile_dir}")
        stats[c] = {
            "mean": t["sum"] / t["count"],
            "min": t["min"],
            "max": t["max"],
            "count": t["count"],
        }
    stats["n_tiles"] = len(files)
    with open(output, "w") as f:
        json.dump(stats, f, indent=4)
    print(f"Stats written to {output}:")
    for c in channels:
        s = stats[c]
        print(
            f"  {c}: mean={s['mean']:.6g}, min={s['min']:.6g}, max={s['max']:.6g} "
            f"({s['count']} valid pixels)"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--tile-dir", required=True, help="Dataset directory with *_clouds.nc files"
    )
    parser.add_argument("--output", required=True, help="Output modis_l2_stats.json")
    parser.add_argument(
        "--channels",
        nargs="+",
        help="L2 channels to compute stats for (default: all in MODIS_L2_BOUNDS)",
    )
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--files-per-batch", type=int, default=200)
    main(**vars(parser.parse_args()))
