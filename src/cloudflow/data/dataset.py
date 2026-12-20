"""PyTorch dataset of preprocessed MODIS/ERA5/CAMS tiles.

A tile directory holds, per tile index ``idx`` (flat or sharded, see
:mod:`cloudflow.data.tile_layout`):

* ``{idx}.nc`` (or ``{idx}_destriped.nc``): MODIS L1B radiances ``Rad``
  (band, y, x) with ``band`` labels, plus ``solar_zenith_angle`` and
  ``land_mask`` (y, x);
* ``{idx}_era5.nc``: ERA5 profiles on the tile's unique ERA5 cells — pressure
  level variables (level, dim_0), surface variables (dim_0) — and
  ``new_indices`` (modis_pixels,), the ERA5 cell of every MODIS pixel
  (row-major);
* ``{idx}_clouds.nc``: MODIS L2 cloud retrievals (y, x), NaN where missing;
* ``{idx}_cams.nc``: CAMS variables on CAMS cells (cams_points) and
  ``era5_to_cams`` (dim_0), the CAMS cell of every ERA5 cell.

Only tiles that have every required file are used.
"""

from pathlib import Path

import numpy as np
import torch
import xarray as xr

from ..checkpoint import DataInfo
from ..flow.discrete import COT_SATURATED_VALUE, SATURATED_STATE
from ..normalization import (
    apply_cams_transform,
    load_cams_stats,
    load_era5_stats,
    load_l2_stats,
    load_modis_stats,
    normalize_era5,
    normalize_modis,
    resolve_l2_bounds,
)
from .tile_layout import read_layout, tile_indices, tile_path

# Dataset-wide statistics usable as L2 NaN fill values (from the L2 stats).
L2_NAN_FILL_STATS = ("mean", "min", "max")
# Per-tile statistics usable as L2 NaN fill values: the statistic of the
# channel over its valid pixels in the tile; tiles without a valid pixel fall
# back to the dataset-wide statistic of the same name.
L2_NAN_FILL_TILE_STATS = {"tile_mean": "mean", "tile_min": "min", "tile_max": "max"}
_L2_TILE_STAT_FUNCS = {"tile_mean": np.mean, "tile_min": np.min, "tile_max": np.max}
# Default normalized NaN fill values when DataInfo.l2_nan_fill is None.
MODIS_L2_NAN_FILL = {
    "cloud_top_temperature": 1.0,
    "cloud_top_pressure": 1.0,
    "cloud_top_height": 0.0,
    "cloud_water_path": 0.0,
    "cloud_optical_thickness": 0.0,
}


def resolve_l2_nan_fill(
    channels: list[str],
    l2_nan_fill: dict | None,
    l2_stats: dict,
    l2_bounds: dict,
) -> tuple[np.ndarray, list[str | None]]:
    """Normalized NaN fill value and per-tile statistic of every L2 channel.

    Parameters
    ----------
    channels
        The L2 channels.
    l2_nan_fill
        Per channel: a number in the normalized [0, 1] space, one of
        :data:`L2_NAN_FILL_STATS` (the dataset statistic from ``l2_stats``) or
        one of :data:`L2_NAN_FILL_TILE_STATS` (per-tile statistic, with the
        dataset statistic of the same name as fallback). ``None`` uses
        :data:`MODIS_L2_NAN_FILL`.
    l2_stats
        Dataset-wide L2 statistics in physical units
        (:func:`cloudflow.normalization.load_l2_stats`).
    l2_bounds
        Resolved L2 bounds (:func:`cloudflow.normalization.resolve_l2_bounds`).

    Returns
    -------
    fill
        (n_channels,) fixed fill values; for tile-statistic channels the
        fallback for tiles without a valid pixel.
    tile_stats
        Per channel the tile statistic name or None.
    """
    if l2_nan_fill is None:
        return np.array([MODIS_L2_NAN_FILL[c] for c in channels]), [None] * len(channels)

    missing = [c for c in channels if c not in l2_nan_fill]
    extra = [c for c in l2_nan_fill if c not in channels]
    if missing or extra:
        raise ValueError(
            f"l2_nan_fill must have exactly one entry per L2 channel {list(channels)}; "
            f"missing {missing}, unexpected {extra}"
        )
    fill, tile_stats = [], []
    for c in channels:
        value = l2_nan_fill[c]
        tile_stat = None
        if isinstance(value, str):
            if value in L2_NAN_FILL_TILE_STATS:
                tile_stat, stat = value, L2_NAN_FILL_TILE_STATS[value]
            elif value in L2_NAN_FILL_STATS:
                stat = value
            else:
                raise ValueError(
                    f"l2_nan_fill[{c!r}] must be a number or one of "
                    f"{L2_NAN_FILL_STATS + tuple(L2_NAN_FILL_TILE_STATS)}, got {value!r}"
                )
            bounds = l2_bounds[c]
            value = (l2_stats[c][stat] - bounds.min) / (bounds.max - bounds.min)
        elif not isinstance(value, int | float) or isinstance(value, bool):
            raise ValueError(f"l2_nan_fill[{c!r}] must be a number or a statistic, got {value!r}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Normalized NaN fill value of {c} is {value}, outside [0, 1]")
        fill.append(float(value))
        tile_stats.append(tile_stat)
    return np.array(fill), tile_stats


def _tile_time(ds: xr.Dataset) -> str:
    """ISO observation time of a MODIS tile file (its ``time`` coordinate)."""
    if "time" not in ds.coords or ds["time"].size == 0:
        return ""
    return np.datetime_as_string(np.datetime64(str(ds["time"].values.ravel()[0])), unit="s")


class TileDataset(torch.utils.data.Dataset):
    """Preprocessed tiles as normalized training/evaluation samples.

    Every item is a dict with

    * ``target`` (C_out + n_l2, H, W) float32: normalized L1 bands, normalized
      L2 channels with NaNs filled, then the L2 NaN states (0 valid, 1 NaN,
      2 saturated COT);
    * ``era5`` (C_era5, max_unique_era5) float32: normalized ERA5 (+ CAMS)
      values on the tile's unique ERA5 cells, zero-padded;
    * ``era52modis`` (H*W,) int64: ERA5 cell of every pixel;
    * ``metadata`` (n_meta, H, W) float32, only with
      ``data_info.load_modis_metadata``;
    * ``tile_ix``: the tile index;
    * ``time``: the observation time of the tile as an ISO string (seconds
      precision), empty if the tile file has none.

    Normalization statistics default to the ones bundled with cloudflow; pass
    the ``*_stats_path`` arguments to use others.

    Parameters
    ----------
    data_dir
        Tile directory (flat or sharded).
    data_info
        Channel and normalization configuration.
    max_unique_era5
        Padded size of the compact ERA5 dimension.
    check_finite_era5
        Raise on NaN ERA5 inputs (e.g. SST over land) instead of passing them
        to the model.
    """

    def __init__(
        self,
        data_dir: str | Path,
        data_info: DataInfo,
        max_unique_era5: int = 2048,
        modis_stats_path: str | None = None,
        era5_stats_path: str | None = None,
        cams_stats_path: str | None = None,
        l2_stats_path: str | None = None,
        check_finite_era5: bool = True,
    ):
        if data_info.l2_nan_mode != "discrete_flow":
            raise ValueError(
                f"Only l2_nan_mode='discrete_flow' is supported, got {data_info.l2_nan_mode!r}"
            )
        self.data_dir = Path(data_dir)
        self.info = data_info
        self.max_unique_era5 = max_unique_era5
        self.check_finite_era5 = check_finite_era5

        self.modis_stats = load_modis_stats(data_info.output_bands, stats_path=modis_stats_path)
        self.era5_stats = load_era5_stats(
            data_info.era5_variables,
            data_info.era5_levels,
            data_info.era5_surface_variables,
            stats_path=era5_stats_path,
        )
        self.cams_stats = (
            load_cams_stats(data_info.cams_variables, stats_path=cams_stats_path)
            if data_info.cams_variables
            else None
        )
        self.l2_bounds = resolve_l2_bounds(data_info.l2_bounds)
        self.l2_nan_fill_values, self.l2_nan_fill_tile_stats = resolve_l2_nan_fill(
            data_info.modis_l2_channels,
            data_info.l2_nan_fill,
            load_l2_stats(l2_stats_path),
            self.l2_bounds,
        )

        self._shard_size = read_layout(self.data_dir)
        valid = tile_indices(self.data_dir, "_era5")
        if not valid:
            raise FileNotFoundError(f"No *_era5.nc tile files found in {self.data_dir}")
        valid &= tile_indices(self.data_dir, "_clouds")
        if data_info.cams_variables:
            valid &= tile_indices(self.data_dir, "_cams")
        self.valid_ixs = sorted(valid)
        if not self.valid_ixs:
            raise FileNotFoundError(f"No tiles with all required files in {self.data_dir}")
        self._image_shape = None

    def __len__(self) -> int:
        return len(self.valid_ixs)

    def image_shape(self) -> tuple[int, int]:
        """(H, W) of the tiles (read from the first tile)."""
        if self._image_shape is None:
            with xr.open_dataset(self._modis_path(self.valid_ixs[0])) as ds:
                self._image_shape = (ds.sizes["y"], ds.sizes["x"])
        return self._image_shape

    def _modis_path(self, tile_ix: int) -> Path:
        suffix = "_destriped" if self.info.destriped else ""
        return tile_path(self.data_dir, tile_ix, suffix, self._shard_size)

    def __getitem__(self, index: int) -> dict:
        tile_ix = self.valid_ixs[index]
        with xr.open_dataset(self._modis_path(tile_ix)) as ds:
            modis = ds.sel(band=self.info.output_bands)
            rad = modis.Rad.values
            time = _tile_time(ds)
            if self.info.load_modis_metadata:
                sza = modis.solar_zenith_angle.values
                land_mask = modis.land_mask.values
        era5, era52modis = self._load_era5(
            tile_path(self.data_dir, tile_ix, "_era5", self._shard_size)
        )

        era5_norm = normalize_era5(era5, self.era5_stats)
        if self.info.cams_variables:
            cams = self._load_cams(
                tile_path(self.data_dir, tile_ix, "_cams", self._shard_size), era5.shape[1]
            )
            cams_norm = (cams - self.cams_stats["mean"][:, None]) / self.cams_stats["std"][:, None]
            era5_norm = np.concatenate([era5_norm, cams_norm], axis=0)

        n_channels, n_unique = era5_norm.shape
        if n_unique > self.max_unique_era5:
            raise ValueError(
                f"Tile {tile_ix} has {n_unique} unique ERA5 cells, exceeding "
                f"max_unique_era5={self.max_unique_era5}."
            )
        padded_era5 = np.zeros((n_channels, self.max_unique_era5))
        padded_era5[:, :n_unique] = era5_norm

        modis_l2 = self._load_l2(tile_path(self.data_dir, tile_ix, "_clouds", self._shard_size))
        target = np.concatenate(
            [normalize_modis(rad, self.modis_stats), self._normalize_l2(modis_l2)], axis=0
        )
        target = np.concatenate([target, self._nan_states(modis_l2, target.dtype)], axis=0)

        item = {
            "target": torch.from_numpy(target.astype(np.float32)),
            "era5": torch.from_numpy(padded_era5.astype(np.float32)),
            "era52modis": torch.from_numpy(era52modis),
            "tile_ix": tile_ix,
            "time": time,
        }
        if self.info.load_modis_metadata:
            channels = [] if self.info.omit_solar_zenith_angle else [np.cos(sza)]
            metadata = np.stack(channels + [land_mask], axis=0)
            item["metadata"] = torch.from_numpy(metadata.astype(np.float32))
        return item

    # ------------------------------------------------------------------
    # Loading helpers
    # ------------------------------------------------------------------

    def _load_era5(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        """(V*L + S, P) ERA5 values (variable-major, then surface) and the
        (H*W,) int64 pixel -> ERA5 cell mapping."""
        with xr.open_dataset(path) as ds:
            era5 = xr.concat(
                [ds[var].sel(level=self.info.era5_levels) for var in self.info.era5_variables],
                dim="level",
            ).values
            if self.info.era5_surface_variables:
                surface = np.stack(
                    [ds[var].values for var in self.info.era5_surface_variables], axis=0
                )
                era5 = np.concatenate([era5, surface], axis=0)
            # Files may store the mapping as int16; torch.gather needs int64.
            era52modis = ds.new_indices.values.astype(np.int64)
        if self.check_finite_era5:
            self._check_era5_nan(era5, path)
        return era5, era52modis

    def _check_era5_nan(self, era5: np.ndarray, path: Path) -> None:
        nan_channels = np.flatnonzero(np.isnan(era5).any(axis=1))
        if len(nan_channels) == 0:
            return
        n_levels = len(self.info.era5_levels)
        n_atmos = len(self.info.era5_variables) * n_levels
        nan_vars = sorted(
            {
                self.info.era5_variables[c // n_levels]
                if c < n_atmos
                else self.info.era5_surface_variables[c - n_atmos]
                for c in nan_channels
            }
        )
        raise ValueError(
            f"NaN in ERA5 input data of {path} (variables: {nan_vars}). Tiles with NaN "
            f"ERA5 inputs (e.g. sea_surface_temperature over land) must be excluded."
        )

    def _load_cams(self, path: Path, n_era5_cells: int) -> np.ndarray:
        """Transformed CAMS variables on the ERA5 cells: (V, n_era5_cells)."""
        with xr.open_dataset(path) as ds:
            era5_to_cams = ds["era5_to_cams"].values.astype(np.int64)
            if len(era5_to_cams) != n_era5_cells:
                raise ValueError(
                    f"{path} maps {len(era5_to_cams)} ERA5 cells, but the _era5.nc file "
                    f"has {n_era5_cells}"
                )
            cams = np.stack(
                [
                    apply_cams_transform(var, ds[var].values)[era5_to_cams]
                    for var in self.info.cams_variables
                ],
                axis=0,
            )
        if not np.isfinite(cams).all():
            raise ValueError(f"Non-finite transformed CAMS input in {path}")
        return cams

    def _load_l2(self, path: Path) -> np.ndarray:
        with xr.open_dataset(path) as ds:
            return np.stack([ds[var] for var in self.info.modis_l2_channels], axis=0)

    def _normalize_l2(self, x: np.ndarray) -> np.ndarray:
        """Map the L2 channels to [0, 1] with their bounds and fill NaNs.

        Tile-statistic fills are the statistic of the normalized channel over
        its valid pixels in this tile, else the dataset-wide fallback.
        """
        channels = self.info.modis_l2_channels
        mins = np.array([self.l2_bounds[c].min for c in channels])
        maxs = np.array([self.l2_bounds[c].max for c in channels])
        normalized = (x - mins[:, None, None]) / (maxs - mins)[:, None, None]
        fill = self.l2_nan_fill_values.copy()
        for i, tile_stat in enumerate(self.l2_nan_fill_tile_stats):
            if tile_stat is None:
                continue
            valid = normalized[i][~np.isnan(normalized[i])]
            if valid.size > 0:
                fill[i] = _L2_TILE_STAT_FUNCS[tile_stat](valid)
        return np.where(np.isnan(normalized), fill[:, None, None], normalized)

    def _nan_states(self, modis_l2: np.ndarray, dtype) -> np.ndarray:
        """(n_l2, H, W) NaN states of the raw L2 data: 1 = NaN, 2 = saturated COT."""
        states = np.isnan(modis_l2).astype(dtype)
        if self.info.cot_saturated_state:
            i = self.info.modis_l2_channels.index("cloud_optical_thickness")
            states[i][modis_l2[i] == COT_SATURATED_VALUE] = SATURATED_STATE
        return states
