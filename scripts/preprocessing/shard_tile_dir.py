"""Migrate a flat tile directory to the sharded layout in place.

Moves every top-level per-tile file ({idx}.nc, {idx}_era5.nc, {idx}_clouds.nc,
...) into its shard subdirectory ({idx // shard_size:05d}/) via os.rename
(metadata-only on one filesystem) and writes the .tile_layout.json marker
*last*, so point lookups never see a marker on a half-migrated directory.
Idempotent: already-moved files are skipped, so interrupted runs can simply
be rerun. Aggregate files (stats JSONs, flags .nc without an index prefix)
are left at the top level.
"""

import argparse
import re
from pathlib import Path

import tqdm

from cloudflow.data.tile_layout import (
    DEFAULT_SHARD_SIZE,
    read_layout,
    shard_dir,
    write_marker,
)

TILE_FILE_RE = re.compile(r"^(\d+)(_[a-z0-9]+)?\.nc$")


def main(tile_dir: Path, shard_size: int, dry_run: bool):
    existing = read_layout(tile_dir)
    if existing is not None and existing != shard_size:
        raise SystemExit(
            f"{tile_dir} already declares shard_size={existing}; rerun with --shard-size {existing}"
        )

    moved = skipped = 0
    for path in tqdm.tqdm(sorted(tile_dir.iterdir())):
        m = TILE_FILE_RE.match(path.name)
        if path.is_dir() or m is None:
            skipped += 1
            continue
        dest_dir = shard_dir(tile_dir, int(m.group(1)), shard_size)
        if dry_run:
            print(f"{path.name} -> {dest_dir.name}/")
        else:
            dest_dir.mkdir(exist_ok=True)
            path.rename(dest_dir / path.name)
        moved += 1

    print(
        f"{'Would move' if dry_run else 'Moved'} {moved} files "
        f"({skipped} non-tile entries left at top level)"
    )
    if not dry_run:
        write_marker(tile_dir, shard_size)
        print(f"Wrote layout marker to {tile_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shard a flat MODIS tile directory in place.")
    parser.add_argument("--tile-dir", required=True, help="Flat tile directory")
    parser.add_argument(
        "--shard-size",
        type=int,
        default=DEFAULT_SHARD_SIZE,
        help=f"Tiles per shard subdirectory (default: {DEFAULT_SHARD_SIZE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned moves without changing anything",
    )
    args = parser.parse_args()
    main(Path(args.tile_dir), args.shard_size, args.dry_run)
