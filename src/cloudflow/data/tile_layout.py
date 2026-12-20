"""Flat vs. sharded per-tile file layout of tile directories.

All per-tile files (``{idx}.nc``, ``{idx}_era5.nc``, ``{idx}_clouds.nc``,
``{idx}_cams.nc``, ...) either live in one flat directory, or — for large
datasets — in subdirectories of ``shard_size`` consecutive tile indices::

    data_dir/00012/123456_era5.nc   # shard = idx // shard_size, zero-padded

Filenames are unchanged, only the parent directory differs. The sharded
layout is declared by a marker file ``.tile_layout.json`` in ``data_dir``::

    {"version": 1, "layout": "sharded", "shard_size": 10000}

No marker (or ``"layout": "flat"``) means the flat layout.

Point lookups (:func:`tile_path`) strictly follow the declared layout.
Discovery (:func:`iter_tile_files`) scans both the top level and shard
subdirectories, so it tolerates a mixed state during migration.
"""

import json
from collections.abc import Iterator
from pathlib import Path

MARKER_NAME = ".tile_layout.json"
DEFAULT_SHARD_SIZE = 10_000

# Sentinel: distinguishes "not passed" from an explicit None (= flat).
_UNSET = object()


def read_layout(data_dir: str | Path) -> int | None:
    """Return the shard size if ``data_dir`` uses the sharded layout, else None.

    Call once per process/dataset and pass the result to :func:`tile_path`.
    """
    marker = Path(data_dir) / MARKER_NAME
    if not marker.exists():
        return None
    with open(marker) as f:
        layout = json.load(f)
    if layout.get("layout", "flat") != "sharded":
        return None
    return int(layout["shard_size"])


def write_marker(data_dir: str | Path, shard_size: int = DEFAULT_SHARD_SIZE) -> None:
    """Declare ``data_dir`` as sharded. Idempotent; errors on a conflicting marker."""
    existing = read_layout(data_dir)
    if existing is not None:
        if existing != shard_size:
            raise ValueError(
                f"{data_dir} already declares shard_size={existing}, "
                f"refusing to overwrite with shard_size={shard_size}"
            )
        return
    marker = Path(data_dir) / MARKER_NAME
    if marker.exists():
        raise ValueError(f"{marker} exists but does not declare a sharded layout")
    with open(marker, "w") as f:
        json.dump({"version": 1, "layout": "sharded", "shard_size": shard_size}, f)


def shard_dir(data_dir: str | Path, tile_ix: int, shard_size: int) -> Path:
    return Path(data_dir) / f"{tile_ix // shard_size:05d}"


def tile_path(data_dir: str | Path, tile_ix: int, suffix: str = "", shard_size=_UNSET) -> Path:
    """Path of ``f"{tile_ix}{suffix}.nc"`` under ``data_dir`` in the declared layout.

    ``suffix`` is e.g. ``""``, ``"_era5"``, ``"_clouds"``, ``"_cams"`` or
    ``"_destriped"``. ``shard_size`` is the cached result of
    :func:`read_layout` (None = flat); if not passed, the marker is read.
    """
    if shard_size is _UNSET:
        shard_size = read_layout(data_dir)
    fname = f"{tile_ix}{suffix}.nc"
    if shard_size is None:
        return Path(data_dir) / fname
    return shard_dir(data_dir, tile_ix, shard_size) / fname


def iter_tile_files(data_dir: str | Path, pattern: str) -> Iterator[Path]:
    """Yield files matching ``pattern`` from ``data_dir`` and its shard subdirs.

    Layout-agnostic: works on flat, sharded and mixed directories. Shard
    subdirectories are recognized as all-digit directory names.
    """
    data_dir = Path(data_dir)
    for p in data_dir.glob(pattern):
        if p.name != MARKER_NAME:
            yield p
    for sub in sorted(data_dir.iterdir()):
        if sub.is_dir() and sub.name.isdigit():
            yield from sub.glob(pattern)


def tile_indices(data_dir: str | Path, suffix: str) -> set[int]:
    """Indices of all tiles with a ``{idx}{suffix}.nc`` file in ``data_dir``."""
    return {
        int(p.name[: -len(f"{suffix}.nc")])
        for p in iter_tile_files(data_dir, f"*{suffix}.nc")
        if p.name[: -len(f"{suffix}.nc")].isdigit()
    }
