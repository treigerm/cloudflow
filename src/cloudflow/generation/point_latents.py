"""Per-ERA5-point z_atmos latents of a set of tiles, stored in one NetCDF file.

Used by generation (``generation.z_atmos_override_path`` /
``generation.tile_ixs_path``) to replace the z_atmos encoder of the model by
precomputed latents, e.g. latents reconstructed from cloud-controlling
factors, or to restrict generation to a list of tiles.

File layout (ragged over tiles):
- ``tile_ix`` (tile): tile index of the dataset directory ({ix}_era5.nc).
- ``point_start`` (tile), ``n_points`` (tile): the rows of ``z`` of the tile.
- ``z`` (point, channel): latent of every unique ERA5 point of the tile, in
  the point order of its ``{ix}_era5.nc`` (dim_0), i.e. the order indexed by
  ``new_indices`` (the dataset's ERA5 -> MODIS pixel mapping).
- Global attributes: provenance (``source``, ``data_dir``, checkpoint, ...).
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import torch
import xarray as xr


def write_point_latents(
    path,
    tile_ixs: Sequence[int],
    latents: Sequence[np.ndarray],
    attrs: dict[str, object],
) -> None:
    """Write the latents (one (n_points, C) array per tile) atomically."""
    if len(tile_ixs) != len(latents):
        raise ValueError("tile_ixs and latents must have the same length")
    if len(set(int(i) for i in tile_ixs)) != len(tile_ixs):
        raise ValueError("tile_ixs must be unique")
    n_channels = {z.shape[1] for z in latents}
    if len(n_channels) != 1:
        raise ValueError(f"Latents have different channel counts {n_channels}")
    n_points = np.array([z.shape[0] for z in latents], dtype=np.int64)
    point_start = np.concatenate([[0], np.cumsum(n_points)[:-1]]).astype(np.int64)
    z = np.concatenate(latents, axis=0).astype(np.float32)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite latents")
    ds = xr.Dataset(
        {
            "tile_ix": ("tile", np.asarray(tile_ixs, dtype=np.int64)),
            "point_start": ("tile", point_start),
            "n_points": ("tile", n_points),
            "z": (("point", "channel"), z),
        },
        attrs={k: _attr_value(v) for k, v in attrs.items()},
    )
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    ds.to_netcdf(tmp)
    tmp.replace(path)


def _attr_value(v):
    if v is None:
        return ""
    if isinstance(v, bool | np.bool_):
        return int(v)
    if isinstance(v, list | tuple):
        return [str(x) for x in v]
    if isinstance(v, int | float | str | np.integer | np.floating):
        return v
    return str(v)


class PointLatents:
    """In-memory reader of a point-latents file."""

    def __init__(self, path):
        self.path = Path(path)
        with xr.open_dataset(self.path) as ds:
            self.tile_ixs = ds["tile_ix"].values.astype(np.int64)
            self._start = ds["point_start"].values.astype(np.int64)
            self._n = ds["n_points"].values.astype(np.int64)
            self._z = ds["z"].values.astype(np.float32)
            self.attrs = dict(ds.attrs)
        self.n_channels = self._z.shape[1]
        self._row = {int(ix): i for i, ix in enumerate(self.tile_ixs)}
        if len(self._row) != len(self.tile_ixs):
            raise ValueError(f"{self.path}: duplicate tile_ix entries")

    def __contains__(self, tile_ix) -> bool:
        return int(tile_ix) in self._row

    def get(self, tile_ix) -> np.ndarray:
        """(n_points, C) latents of one tile."""
        i = self._row[int(tile_ix)]
        return self._z[self._start[i] : self._start[i] + self._n[i]]


def read_tile_ixs(path) -> np.ndarray:
    """Tile indices of a point-latents file (without loading the latents)."""
    with xr.open_dataset(path) as ds:
        return ds["tile_ix"].values.astype(np.int64)


def select_eval_tiles(
    valid_ixs: Iterable[int],
    n_tiles: int | None,
    seed: int,
    exclude: Iterable[int] = (),
) -> list[int]:
    """Fixed random subset of the dataset tiles not in ``exclude``.

    Deterministic for a given (valid_ixs, exclude, n_tiles, seed), so the
    latent files of different constructions (encoder, core CCFs, S*) built
    with the same arguments cover the same tiles. Returned sorted by tile
    index; n_tiles=None keeps all remaining tiles.
    """
    excluded = {int(i) for i in exclude}
    candidates = np.array(
        sorted(int(i) for i in valid_ixs if int(i) not in excluded), dtype=np.int64
    )
    if n_tiles is None or n_tiles >= len(candidates):
        return candidates.tolist()
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(candidates, size=n_tiles, replace=False).tolist())


def point_latents_to_pixels(
    tile_latents: Sequence[np.ndarray],
    era52modis: torch.Tensor,
    h: int,
    w: int,
) -> torch.Tensor:
    """Expand per-point latents to the pixels of a (cropped) batch.

    Args:
        tile_latents: one (n_points_b, C) array per batch element.
        era52modis: (B, h*w) long tensor, the ERA5 point index of every pixel
            (the dataset's new_indices, cropped like the target).
        h, w: spatial shape of the crop.

    Returns:
        (B, C, h, w) float32 tensor on the device of era52modis.
    """
    B = era52modis.shape[0]
    if len(tile_latents) != B:
        raise ValueError(f"{len(tile_latents)} tile latents for a batch of {B}")
    C = tile_latents[0].shape[1]
    max_points = max(z.shape[0] for z in tile_latents)
    padded = torch.zeros(B, C, max_points, dtype=torch.float32)
    for b, z in enumerate(tile_latents):
        padded[b, :, : z.shape[0]] = torch.from_numpy(np.ascontiguousarray(z.T))
    padded = padded.to(era52modis.device)
    idx = era52modis.long().unsqueeze(1).expand(B, C, h * w)
    return torch.gather(padded, 2, idx).reshape(B, C, h, w)
