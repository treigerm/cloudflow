"""Compute per-tile/scene cloud filters for the Wu et al. (2025) classifier.

For every tile with a `{idx}_clouds.nc` file, computes on each 128x128 scene
(center crop or 2x2 quadrants) the diagnostics the authors used to decide
whether a scene is a classifiable marine low-cloud scene:

- cloud_fraction: cloudy pixels (non-NaN cloud_top_temperature) / all pixels
- ice_fraction: pixels with CTT <= 273.15 K / cloudy pixels
- high_fraction: pixels with cloud_top_height > 6000 m / cloudy pixels
- high_fraction_ctp: pixels with cloud_top_pressure < 440 hPa / cloudy pixels
  (ISCCP high-cloud edge, cf. isccp_classify in evaluate_flow.py; diagnostic
  only, not used for the flag)
- cot_valid_fraction: non-NaN cloud_optical_thickness / all pixels
- land_fraction: from the tile land_mask (0 by construction for our tiles)

classifiable = cloud_fraction >= cf-min (default 0.01)
             & ice_fraction <= high-max & high_fraction <= high-max (default 0.10)
             & land_fraction == 0

Raw diagnostics are stored so thresholds can be retuned without recomputation.
Writes cloud_morphology_flags.nc into the tiles directory.
"""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tqdm
import xarray as xr
from wu2025_model import extract_scenes

from cloudflow.data.tile_layout import iter_tile_files, read_layout, tile_path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DIAGNOSTICS = [
    "cloud_fraction",
    "ice_fraction",
    "high_fraction",
    "high_fraction_ctp",
    "cot_valid_fraction",
    "land_fraction",
]


def scene_diagnostics(ctt, cth, ctp, cot, land):
    n_pix = ctt.size
    cloudy = ~np.isnan(ctt)
    n_cloudy = cloudy.sum()
    if n_cloudy == 0:
        ice = high = high_ctp = 0.0
    else:
        ice = np.nansum(ctt <= 273.15) / n_cloudy
        high = np.nansum(cth > 6000) / n_cloudy
        high_ctp = np.nansum(ctp < 440) / n_cloudy
    return (
        n_cloudy / n_pix,
        ice,
        high,
        high_ctp,
        (~np.isnan(cot)).sum() / n_pix,
        float(np.mean(land)),
    )


def process_tile(task):
    tile_ix, tiles_dir, scene_mode, shard_size = task
    tiles_dir = Path(tiles_dir)
    try:
        with xr.open_dataset(tile_path(tiles_dir, tile_ix, "_clouds", shard_size)) as clouds:
            ctt = clouds.cloud_top_temperature.values
            cth = clouds.cloud_top_height.values
            ctp = clouds.cloud_top_pressure.values
            cot = clouds.cloud_optical_thickness.values
        with xr.open_dataset(tile_path(tiles_dir, tile_ix, "", shard_size)) as tile:
            land = tile.land_mask.values

        stacked = np.stack([ctt, cth, ctp, cot, land], axis=0)
        scenes = extract_scenes(stacked, mode=scene_mode)
        return tile_ix, np.array([scene_diagnostics(*s) for s in scenes])
    except Exception as e:
        logger.warning(f"Tile {tile_ix} failed: {e}")
        return tile_ix, None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tiles-dir", required=True)
    parser.add_argument("--scene-mode", choices=["center", "quadrants"], default="center")
    parser.add_argument("--cf-min", type=float, default=0.01, help="Minimum cloud fraction")
    parser.add_argument(
        "--high-max", type=float, default=0.10, help="Maximum ice fraction and high-cloud fraction"
    )
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--start-ix", type=int, default=None)
    parser.add_argument("--end-ix", type=int, default=None)
    parser.add_argument(
        "--output",
        default="cloud_morphology_flags.nc",
        help="Output filename (written into the tiles dir)",
    )
    args = parser.parse_args()

    tiles_dir = Path(args.tiles_dir)
    shard_size = read_layout(tiles_dir)
    tile_indices = sorted(
        int(p.stem.removesuffix("_clouds")) for p in iter_tile_files(tiles_dir, "*_clouds.nc")
    )
    if args.start_ix is not None or args.end_ix is not None:
        tile_indices = [
            i
            for i in tile_indices
            if (args.start_ix is None or i >= args.start_ix)
            and (args.end_ix is None or i < args.end_ix)
        ]
    logger.info(f"Found {len(tile_indices)} tiles with cloud files in {tiles_dir}")

    tasks = [(i, str(tiles_dir), args.scene_mode, shard_size) for i in tile_indices]
    results = {}
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        for tile_ix, diags in tqdm.tqdm(
            pool.map(process_tile, tasks, chunksize=64),
            total=len(tasks),
            desc="Computing flags",
        ):
            if diags is not None:
                results[tile_ix] = diags

    indices = sorted(results)
    diags = np.stack([results[i] for i in indices])  # (tile, scene, diag)

    data_vars = {
        name: (["tile", "scene"], diags[:, :, k].astype(np.float32))
        for k, name in enumerate(DIAGNOSTICS)
    }
    classifiable = (
        (diags[:, :, 0] >= args.cf_min)
        & (diags[:, :, 1] <= args.high_max)
        & (diags[:, :, 2] <= args.high_max)
        & (diags[:, :, 5] == 0.0)
    )
    data_vars["classifiable"] = (["tile", "scene"], classifiable)

    out = xr.Dataset(
        data_vars,
        coords={"tile_index": ("tile", np.array(indices, dtype=np.int64))},
        attrs={
            "scene_mode": args.scene_mode,
            "cf_min": args.cf_min,
            "high_max": args.high_max,
            "description": (
                "Per-scene classifiability for the Wu et al. (2025) marine "
                "low-cloud morphology classifier (doi:10.5194/essd-17-3243-2025)."
            ),
        },
    )
    output_path = tiles_dir / args.output
    out.to_netcdf(output_path)

    n_scenes = classifiable.size
    logger.info(
        f"Saved {output_path}: {len(indices)} tiles, "
        f"{classifiable.sum()}/{n_scenes} scenes classifiable "
        f"({100 * classifiable.mean():.1f}%)"
    )
    for k, name in enumerate(DIAGNOSTICS):
        logger.info(f"  {name}: median={np.median(diags[:, :, k]):.3f}")


if __name__ == "__main__":
    main()
