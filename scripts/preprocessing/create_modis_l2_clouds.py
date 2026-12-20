import argparse
import concurrent.futures
import logging
import os
import shutil
from pathlib import Path

import pandas as pd
import tqdm
from create_modis_tile import drop_invalid_attrs
from modis_l2_utils import (
    CLOUD_MASK_CATEGORIES,
    get_or_download_l2,
    read_cloud_mask_category,
)
from satpy import Scene

from cloudflow.conditioning.modis import orient_tile
from cloudflow.data.tile_layout import iter_tile_files, read_layout, tile_path

CLOUD_VARIABLES = [
    "cloud_top_temperature",
    "cloud_top_pressure",
    "cloud_top_height",
    "cloud_optical_thickness",
    "cloud_water_path",
]


def load_l2_scene(l2_path):
    """Load MODIS L2 cloud variables using satpy."""
    scn = Scene(reader="modis_l2", filenames=[l2_path])
    scn.load(CLOUD_VARIABLES, resolution=1000)
    ds = scn.to_xarray_dataset()
    ds = ds[CLOUD_VARIABLES]
    ds = ds.compute()
    ds = drop_invalid_attrs(ds)
    ds = ds.drop_vars("crs", errors="ignore")
    return ds


def process_single_l1b(args):
    """Process all tiles from a single L1B granule."""
    tiles, l1b_file, output_dir, token, shard_size, overwrite = args

    granule_tiles = tiles[tiles["filepath"] == l1b_file]
    if not overwrite:
        granule_tiles = granule_tiles[
            [
                not tile_path(output_dir, tile_idx, "_clouds", shard_size).exists()
                for tile_idx in granule_tiles.index
            ]
        ]
        if granule_tiles.empty:
            return 0

    try:
        l2_path, tmp_dir = get_or_download_l2(l1b_file, token)
    except Exception as e:
        print(f"WARNING: Skipping {l1b_file}: {e}")
        return 0

    try:
        try:
            ds = load_l2_scene(l2_path)
            cloud_mask = read_cloud_mask_category(l2_path)
        except Exception as e:
            print(f"WARNING: Failed to load L2 data for {l2_path}: {e}")
            return 0

        # Attach the categorical 1km cloud mask before slicing so the
        # per-tile isel and orient_tile apply to it uniformly.
        assert cloud_mask.shape == (ds.sizes["y"], ds.sizes["x"]), (
            f"Cloud_Mask_1km shape {cloud_mask.shape} does not match "
            f"L2 grid {(ds.sizes['y'], ds.sizes['x'])} for {l2_path}"
        )
        ds["cloud_mask"] = (
            ("y", "x"),
            cloud_mask,
            {
                "long_name": "MODIS 1km cloud mask cloudiness category",
                "flag_values": sorted(CLOUD_MASK_CATEGORIES),
                "flag_meanings": " ".join(
                    CLOUD_MASK_CATEGORIES[k] for k in sorted(CLOUD_MASK_CATEGORIES)
                ),
            },
        )

        for tile_idx, tile_row in granule_tiles.iterrows():
            x_min = tile_row["x_min"]
            x_max = tile_row["x_max"]
            y_min = tile_row["y_min"]
            y_max = tile_row["y_max"]

            tile_ds = ds.isel(
                x=slice(x_min, x_max),
                y=slice(y_min, y_max),
            )
            tile_ds = orient_tile(tile_ds)
            tile_output_path = tile_path(output_dir, tile_idx, "_clouds", shard_size)
            tile_output_path.parent.mkdir(exist_ok=True)

            compression = {"zlib": True, "complevel": 1, "shuffle": True}
            encoding = {var: {"chunksizes": (256, 256), **compression} for var in CLOUD_VARIABLES}
            encoding["cloud_mask"] = {
                "chunksizes": (256, 256),
                "dtype": "int8",
                **compression,
            }
            tile_ds.to_netcdf(tile_output_path, encoding=encoding, mode="w")
            tile_ds.close()
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return 0


def main(
    tile_csv,
    output_dir,
    num_workers=8,
    overwrite=False,
    granule=None,
    granule_list=None,
    start_line=None,
    end_line=None,
    list_missing_granules=None,
):
    tiles = pd.read_csv(tile_csv)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    shard_size = read_layout(output_dir)

    if not overwrite:
        n_total = len(tiles)
        existing = {p.name for p in iter_tile_files(output_dir, "*_clouds.nc")}
        missing = [idx for idx in tiles.index if f"{idx}_clouds.nc" not in existing]
        tiles = tiles.loc[missing]
        print(
            f"{len(missing)} of {n_total} tiles missing; "
            "skipping the rest (pass --overwrite to recompute)."
        )

    l1b_files = tiles["filepath"].unique().tolist()

    if list_missing_granules is not None:
        with open(list_missing_granules, "w") as f:
            f.writelines(f"{file}\n" for file in l1b_files)
        print(f"Wrote {len(l1b_files)} granules to {list_missing_granules}")
        return

    token = os.environ.get("LAADS_TOKEN")
    if not token:
        logging.info(
            "LAADS_TOKEN is not set; missing L2 files cannot be downloaded and will be skipped."
        )

    if granule is not None or granule_list is not None:
        if granule is not None:
            selected = [granule]
        else:
            with open(granule_list) as f:
                lines = [line.strip() for line in f if line.strip()]
            start = start_line if start_line is not None else 1
            end = end_line if end_line is not None else len(lines)
            selected = lines[start - 1 : end]
            if not selected:
                print(
                    f"No granules in lines {start}-{end} of {granule_list} "
                    f"({len(lines)} lines total); nothing to do."
                )
                return

        all_files = set(pd.read_csv(tile_csv)["filepath"].unique())
        for g in selected:
            if g not in all_files:
                raise ValueError(f"Granule not found in {tile_csv}: {g}")

        todo = [g for g in selected if g in set(l1b_files)]
        if len(todo) < len(selected):
            print(
                f"{len(selected) - len(todo)} of {len(selected)} granules "
                "already complete; skipping them."
            )
        for g in tqdm.tqdm(todo, desc="Processing granules"):
            process_single_l1b((tiles, g, output_dir, token, shard_size, overwrite))
        return

    args_list = [(tiles, f, output_dir, token, shard_size, overwrite) for f in l1b_files]

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        for _ in tqdm.tqdm(
            executor.map(process_single_l1b, args_list),
            total=len(args_list),
            desc="Processing L2 cloud files",
        ):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract MODIS L2 cloud variables for existing L1B tiles."
    )
    parser.add_argument(
        "--tile-csv",
        required=True,
        help="CSV file used to produce the original L1B tiles",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for cloud NetCDF files (typically same as tile directory)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing cloud NetCDF files (default: skip existing tiles)",
    )
    parser.add_argument(
        "--granule",
        default=None,
        help="Only process tiles from this single L1B granule filepath",
    )
    parser.add_argument(
        "--granule-list",
        default=None,
        help="Process the granules in this work-list file (one filepath per "
        "line, as written by --list-missing-granules), sequentially; "
        "restrict to a chunk with --start-line/--end-line",
    )
    parser.add_argument(
        "--start-line",
        type=int,
        default=None,
        help="First line (1-based, inclusive) of --granule-list to process",
    )
    parser.add_argument(
        "--end-line",
        type=int,
        default=None,
        help="Last line (1-based, inclusive) of --granule-list to process",
    )
    parser.add_argument(
        "--list-missing-granules",
        default=None,
        metavar="OUTPUT_FILE",
        help="Do not process anything; write the L1B granules that still have "
        "missing cloud outputs to this work-list file and exit",
    )
    args = parser.parse_args()

    if args.granule is not None and args.granule_list is not None:
        parser.error("--granule and --granule-list are mutually exclusive")

    main(
        args.tile_csv,
        args.output_dir,
        num_workers=args.num_workers,
        overwrite=args.overwrite,
        granule=args.granule,
        granule_list=args.granule_list,
        start_line=args.start_line,
        end_line=args.end_line,
        list_missing_granules=args.list_missing_granules,
    )
