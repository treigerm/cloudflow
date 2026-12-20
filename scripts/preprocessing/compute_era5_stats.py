"""Compute per-variable mean/std statistics over the `{idx}_era5.nc` tiles.

Aggregates NaN-aware (sum, sum-of-squares, count) partials in float64 across
every ERA5 tile file in a dataset directory and finalizes them into the
`era5_stats.json` format used by the loaders: one scalar mean/std per variable,
pooled over all levels, columns and tiles. NaNs are excluded from the moments
(sea_surface_temperature is NaN over land), so land-only tiles simply
contribute nothing to that variable.

Files are processed in batches per worker process so the scheduling/IPC
overhead stays negligible at ~1M tiles. With `--stats-path` the results are
merged into an existing stats JSON (entries for variables not recomputed, e.g.
the derived ones, are preserved); otherwise a fresh JSON is written to
`--output`.
"""

import argparse
import concurrent.futures
import json
from pathlib import Path

import numpy as np
import tqdm
import xarray as xr

from cloudflow.data.tile_layout import iter_tile_files

# Coordinates/bookkeeping variables that are never statistics targets.
NON_STAT_VARS = {"new_indices"}


def _batch_stats(args):
    """Aggregate (sum, sumsq, count) over one batch of tile files.

    Returns the per-variable totals plus, per variable, the number of files in
    the batch that do not contain it (so the caller can warn about a
    heterogeneous directory instead of silently skipping).
    """
    paths, variables = args
    totals = {v: {"sum": 0.0, "sumsq": 0.0, "count": 0, "missing_files": 0} for v in variables}
    for path in paths:
        with xr.open_dataset(path) as ds:
            for var in variables:
                if var not in ds.data_vars:
                    totals[var]["missing_files"] += 1
                    continue
                arr = ds[var].values.astype(np.float64).ravel()
                arr = arr[np.isfinite(arr)]
                totals[var]["sum"] += float(arr.sum())
                totals[var]["sumsq"] += float((arr * arr).sum())
                totals[var]["count"] += int(arr.size)
    return totals


def _finalize_stats(totals):
    """Turn aggregated (sum, sumsq, count) partials into mean/std per variable."""
    finalized = {}
    for var, t in totals.items():
        if t["count"] == 0:
            continue
        mean = t["sum"] / t["count"]
        var_ = max(t["sumsq"] / t["count"] - mean * mean, 0.0)
        finalized[var] = {"mean": mean, "std": float(np.sqrt(var_))}
    return finalized


def main(
    tile_dir: str,
    stats_path: str = None,
    output: str = None,
    variables: list[str] = None,
    num_workers: int = 16,
    files_per_batch: int = 200,
    limit: int = None,
):
    if (stats_path is None) == (output is None):
        raise ValueError("Pass exactly one of --stats-path (merge) or --output (fresh)")

    print(f"Discovering *_era5.nc files in {tile_dir}...")
    files = sorted(
        iter_tile_files(tile_dir, "*_era5.nc"),
        key=lambda p: int(p.stem.removesuffix("_era5")),
    )
    if not files:
        raise FileNotFoundError(f"No *_era5.nc files found in {tile_dir}")
    if limit is not None:
        files = files[:limit]
    print(f"Found {len(files)} ERA5 tile files")

    if variables is None:
        with xr.open_dataset(files[0]) as ds:
            variables = sorted(set(ds.data_vars) - NON_STAT_VARS)
    print(f"Computing stats for: {variables}")

    batches = [files[i : i + files_per_batch] for i in range(0, len(files), files_per_batch)]
    totals = {v: {"sum": 0.0, "sumsq": 0.0, "count": 0, "missing_files": 0} for v in variables}

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_batch_stats, (batch, variables)): batch for batch in batches}
        for future in tqdm.tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="Computing stats",
            unit="batch",
        ):
            try:
                batch_totals = future.result()
            except Exception as e:
                # Cancel queued work so the exception propagates immediately
                # instead of waiting for all remaining batches on executor exit.
                executor.shutdown(wait=False, cancel_futures=True)
                first = futures[future][0]
                raise RuntimeError(f"Failed to compute stats for batch starting at {first}") from e
            for var, t in batch_totals.items():
                totals[var]["sum"] += t["sum"]
                totals[var]["sumsq"] += t["sumsq"]
                totals[var]["count"] += t["count"]
                totals[var]["missing_files"] += t["missing_files"]

    for var in variables:
        if totals[var]["missing_files"]:
            print(
                f"WARNING: {var} missing from {totals[var]['missing_files']} of "
                f"{len(files)} files; stats computed from the remainder"
            )

    stats = _finalize_stats(totals)

    out_file = Path(stats_path or output)
    existing = {}
    if stats_path is not None and out_file.exists():
        with open(out_file) as f:
            existing = json.load(f)
    merged = {**existing, **stats}
    with open(out_file, "w") as f:
        json.dump(merged, f, indent=4)

    print(f"Stats written to {out_file}:")
    for var in variables:
        if var in stats:
            s = stats[var]
            old = existing.get(var)
            old_str = f"  (was mean={old['mean']:.6g}, std={old['std']:.6g})" if old else ""
            print(f"  {var}: mean={s['mean']:.6g}, std={s['std']:.6g}{old_str}")
        else:
            print(f"  {var}: no finite values found, entry not written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-variable mean/std over the {idx}_era5.nc tiles of a "
            "dataset directory (era5_stats.json format)."
        )
    )
    parser.add_argument(
        "--tile-dir",
        required=True,
        help="Dataset directory containing the *_era5.nc tile files",
    )
    parser.add_argument(
        "--stats-path",
        help=(
            "era5_stats.json to merge results into (entries for variables not "
            "recomputed are preserved). Mutually exclusive with --output."
        ),
    )
    parser.add_argument(
        "--output",
        help="Path for a fresh output JSON file. Mutually exclusive with --stats-path.",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        help=(
            "Variables to compute stats for (default: all data variables in the "
            "first tile file, minus bookkeeping variables like new_indices)"
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=16,
        help="Number of parallel worker processes (default: 16)",
    )
    parser.add_argument(
        "--files-per-batch",
        type=int,
        default=200,
        help="Tile files aggregated per worker task (default: 200)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Only process the first N files (for testing)",
    )
    args = parser.parse_args()
    main(
        args.tile_dir,
        stats_path=args.stats_path,
        output=args.output,
        variables=args.variables,
        num_workers=args.num_workers,
        files_per_batch=args.files_per_batch,
        limit=args.limit,
    )
