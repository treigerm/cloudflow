"""Write the MODIS tiles ``{idx}.nc`` of a split CSV (row index = tile index).

Each tile holds the radiances of the model's bands, latitude/longitude, the
sensor and solar zenith angles and a land mask, rotated by 180 degrees so
that north-west is at [0, 0]. By default the thermal bands are destriped
first (as for the released model's tiles; needs the GPL-licensed
``modis-destripe`` package): a temporary copy of each granule is destriped
in ``--tmp-dir`` (~170 MB per concurrent worker). If destriping a granule
fails, a warning is printed and its raw radiances are used.
"""

import argparse
import concurrent.futures
import contextlib
from numbers import Number
from pathlib import Path

import numpy as np
import pandas as pd
import tqdm

from cloudflow.conditioning.destripe import destriped_copy
from cloudflow.conditioning.modis import (
    create_land_mask_cartopy,
    orient_tile,
    preprocess_fn_radiances,
)
from cloudflow.data.tile_layout import iter_tile_files, read_layout, tile_path, write_marker

NETCDF_VALID_TYPES = [
    str,
    bytes,
    Number,
    np.number,
    tuple,
    list,
    np.ndarray,
]


def drop_invalid_attrs(ds):
    """Drop attributes that are not valid NetCDF types."""
    for var in ds.variables:
        attrs = ds[var].attrs
        for k, v in list(attrs.items()):
            if not any(isinstance(v, t) for t in NETCDF_VALID_TYPES):
                del ds[var].attrs[k]

    attrs = ds.attrs
    for k, v in list(attrs.items()):
        if not any(isinstance(v, t) for t in NETCDF_VALID_TYPES):
            del ds.attrs[k]
    return ds


def process_single_file(args):
    """Process a single HDF file and return the dataset."""
    tiles, file, bands, output_dir, do_destripe, coeff_dir, tmp_dir, overwrite, shard_size = args

    file_tiles = tiles[tiles["filepath"] == file]
    if not overwrite:
        file_tiles = file_tiles[
            [
                not tile_path(output_dir, tile_idx, "", shard_size).exists()
                for tile_idx in file_tiles.index
            ]
        ]
        if file_tiles.empty:
            return 0

    # Optionally destripe (a temporary copy) before reading with satpy.
    with contextlib.ExitStack() as stack:
        read_file = file
        if do_destripe:
            read_file, _ = stack.enter_context(
                destriped_copy(file, tmp_dir=tmp_dir, coeff_dir=coeff_dir, strict=False)
            )
        ds = preprocess_fn_radiances([read_file])

        land_mask = create_land_mask_cartopy(ds, resolution="110m")
        ds["land_mask"] = (("y", "x"), land_mask)
        ds = ds.sel(band=bands)
        ds = ds.reset_coords(["latitude", "longitude"])
        ds = ds.compute()

        ds.Rad.attrs["start_time"] = str(ds.Rad.attrs["start_time"])
        ds.Rad.attrs["end_time"] = str(ds.Rad.attrs["end_time"])
        ds.Rad.attrs.pop("coordinates", None)

        ds.satellite_zenith_angle.attrs["start_time"] = str(
            ds.satellite_zenith_angle.attrs["start_time"]
        )
        ds.satellite_zenith_angle.attrs["end_time"] = str(
            ds.satellite_zenith_angle.attrs["end_time"]
        )
        ds = drop_invalid_attrs(ds)
        ds = ds.drop_vars("crs", errors="ignore")

        for tile_idx, tile_row in file_tiles.iterrows():
            x_min = tile_row["x_min"]
            x_max = tile_row["x_max"]
            y_min = tile_row["y_min"]
            y_max = tile_row["y_max"]

            tile_ds = ds.isel(
                x=slice(x_min, x_max),
                y=slice(y_min, y_max),
            )
            tile_ds = orient_tile(tile_ds)
            tile_output_path = tile_path(output_dir, tile_idx, "", shard_size)
            tile_output_path.parent.mkdir(exist_ok=True)

            compression = {"zlib": True, "complevel": 1, "shuffle": True}
            tile_ds.to_netcdf(
                tile_output_path,
                encoding={
                    "land_mask": {"chunksizes": (256, 256), **compression},
                    "Rad": {"chunksizes": (len(bands), 256, 256), **compression},
                    "latitude": {"chunksizes": (256, 256), **compression},
                    "longitude": {"chunksizes": (256, 256), **compression},
                    "satellite_zenith_angle": {"chunksizes": (256, 256), **compression},
                    "solar_zenith_angle": {"chunksizes": (256, 256), **compression},
                },
                mode="w",
            )
            tile_ds.close()

    return 0


def main(
    tile_csv,
    bands,
    output_dir,
    num_workers=8,
    destripe=True,
    coeff_dir=None,
    tmp_dir=None,
    overwrite=False,
    granule=None,
    granule_list=None,
    start_line=None,
    end_line=None,
    list_missing_granules=None,
    sharded=False,
):
    tiles = pd.read_csv(tile_csv)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if sharded:
        write_marker(output_dir)
    shard_size = read_layout(output_dir)

    if not overwrite:
        n_total = len(tiles)
        existing = {p.name for p in iter_tile_files(output_dir, "*.nc")}

        missing = [idx for idx in tiles.index if f"{idx}.nc" not in existing]
        tiles = tiles.loc[missing]
        print(
            f"{len(missing)} of {n_total} tiles missing; "
            "skipping the rest (pass --overwrite to recompute)."
        )

    # Find all HDF files
    hdf_files = tiles["filepath"].unique().tolist()

    if list_missing_granules is not None:
        with open(list_missing_granules, "w") as f:
            f.writelines(f"{file}\n" for file in hdf_files)
        print(f"Wrote {len(hdf_files)} granules to {list_missing_granules}")
        return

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

        todo = [g for g in selected if g in set(hdf_files)]
        if len(todo) < len(selected):
            print(
                f"{len(selected) - len(todo)} of {len(selected)} granules "
                "already complete; skipping them."
            )
        for g in tqdm.tqdm(todo, desc="Processing granules"):
            process_single_file(
                (tiles, g, bands, output_dir, destripe, coeff_dir, tmp_dir, overwrite, shard_size)
            )
        return

    args_list = [
        (tiles, file, bands, output_dir, destripe, coeff_dir, tmp_dir, overwrite, shard_size)
        for file in hdf_files
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        for _ in tqdm.tqdm(
            executor.map(process_single_file, args_list),
            total=len(args_list),
            desc="Processing HDF files",
        ):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tile-csv",
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output tile directory",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8)",
    )
    parser.add_argument(
        "--destripe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply MODIS EDF destriping to the L1B files before tiling (default: on, "
        "as for the released model; needs the modis-destripe package)",
    )
    parser.add_argument(
        "--coeff-dir",
        type=str,
        default=None,
        help="Destriping coefficient directory (default: the one of modis-destripe)",
    )
    parser.add_argument(
        "--tmp-dir",
        type=str,
        default=None,
        help="Directory for the temporary destriped granule copies (default: the "
        "system temporary directory)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute tiles whose output .nc file already exists (default: skip them)",
    )
    parser.add_argument(
        "--granule",
        type=str,
        default=None,
        help="Process only the tiles of this HDF granule (filepath as it appears in the tile CSV)",
    )
    parser.add_argument(
        "--granule-list",
        type=str,
        default=None,
        help="Process the granules listed in this file (one filepath per "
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
        type=str,
        default=None,
        metavar="OUT_TXT",
        help="Do not process anything; write the granule filepaths that still "
        "have missing tile outputs to this file (one per line) and exit",
    )
    parser.add_argument(
        "--sharded",
        action="store_true",
        help="Use the sharded tile layout for the output directory (writes a "
        ".tile_layout.json marker; subsequent scripts and the loader "
        "auto-detect it). Only valid for fresh/empty output directories.",
    )
    args = parser.parse_args()
    if args.granule is not None and args.granule_list is not None:
        parser.error("--granule and --granule-list are mutually exclusive")

    BANDS = ["1", "3", "4", "29", "31", "32"]
    main(
        args.tile_csv,
        BANDS,
        args.output_dir,
        args.num_workers,
        destripe=args.destripe,
        coeff_dir=args.coeff_dir,
        tmp_dir=args.tmp_dir,
        overwrite=args.overwrite,
        granule=args.granule,
        granule_list=args.granule_list,
        start_line=args.start_line,
        end_line=args.end_line,
        list_missing_granules=args.list_missing_granules,
        sharded=args.sharded,
    )
