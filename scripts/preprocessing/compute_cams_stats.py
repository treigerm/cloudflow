"""Compute normalization statistics for the per-tile CAMS variables.

Reads every `{idx}_cams.nc` of a dataset directory (written by
cams_for_modis_tiles.py), expands each variable onto the tile's ERA5 compact
points via `era5_to_cams` (the values the model actually sees, consistent with
how compute_era5_stats.py pools over `dim_0` columns), applies the variable's
transform from `datasets.modis_preprocessed.CAMS_TRANSFORMS` (log for AOD) and
pools mean/std over all points and tiles.

Output JSON (`cams_stats.json`):
    {"total_aerosol_optical_depth_550nm": {"transform": "log", "mean": .., "std": ..}}
The transform is recorded so the loader can check it matches its own.
"""

import argparse
import concurrent.futures
import json

import numpy as np
import tqdm
import xarray as xr
from compute_era5_stats import _finalize_stats

from cloudflow.data.tile_layout import iter_tile_files
from cloudflow.normalization import CAMS_TRANSFORMS, apply_cams_transform


def _batch_stats(args):
    paths, variables = args
    totals = {v: {"sum": 0.0, "sumsq": 0.0, "count": 0} for v in variables}
    for path in paths:
        with xr.open_dataset(path) as ds:
            era5_to_cams = ds["era5_to_cams"].values.astype(np.int64)
            for var in variables:
                arr = apply_cams_transform(var, ds[var].values.astype(np.float64))
                arr = arr[era5_to_cams]
                if not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite transformed {var} in {path}")
                totals[var]["sum"] += float(arr.sum())
                totals[var]["sumsq"] += float((arr * arr).sum())
                totals[var]["count"] += int(arr.size)
    return totals


def main(
    tile_dir: str,
    output: str,
    variables: list[str] = None,
    num_workers: int = 16,
    files_per_batch: int = 200,
):
    variables = variables or sorted(CAMS_TRANSFORMS)
    files = sorted(
        iter_tile_files(tile_dir, "*_cams.nc"),
        key=lambda p: int(p.stem.removesuffix("_cams")),
    )
    if not files:
        raise FileNotFoundError(f"No *_cams.nc files found in {tile_dir}")
    print(f"Found {len(files)} CAMS tile files; computing stats for {variables}")

    batches = [files[i : i + files_per_batch] for i in range(0, len(files), files_per_batch)]
    totals = {v: {"sum": 0.0, "sumsq": 0.0, "count": 0} for v in variables}
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(_batch_stats, (b, variables)) for b in batches]
        for future in tqdm.tqdm(
            concurrent.futures.as_completed(futures), total=len(futures), unit="batch"
        ):
            for var, t in future.result().items():
                for key in t:
                    totals[var][key] += t[key]

    stats = {
        var: {"transform": CAMS_TRANSFORMS[var], **s} for var, s in _finalize_stats(totals).items()
    }
    with open(output, "w") as f:
        json.dump(stats, f, indent=4)
    print(f"Stats written to {output}:")
    for var, s in stats.items():
        print(f"  {var} ({s['transform']}): mean={s['mean']:.6g}, std={s['std']:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tile-dir", required=True, help="Dataset directory with *_cams.nc files")
    parser.add_argument("--output", required=True, help="Output cams_stats.json")
    parser.add_argument(
        "--variables",
        nargs="+",
        help="Variables to compute stats for (default: all in CAMS_TRANSFORMS)",
    )
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--files-per-batch", type=int, default=200)
    main(**vars(parser.parse_args()))
