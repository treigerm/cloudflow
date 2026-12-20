"""Normalization of MODIS, ERA5 and CAMS data.

* MODIS L1 radiances are mapped to ``[0, 1]`` with per-band min/max bounds.
* MODIS L2 cloud retrievals are mapped to ``[0, 1]`` with fixed physical
  bounds (:data:`MODIS_L2_BOUNDS`, overridable per channel with ``l2_bounds``).
* ERA5 variables are z-scored with one mean/std per variable, shared by all
  pressure levels; surface variables (e.g. ``sea_surface_temperature``) get
  one channel each after the pressure-level block.
* CAMS variables are transformed (log for AOD) and then z-scored.

The statistics of the released model's training set are bundled with the
package (``cloudflow/stats/*.json``) and used by default; every loader accepts
a ``stats_path`` to override them.
"""

import json
from collections import namedtuple
from importlib import resources

import numpy as np

Bound = namedtuple("Bound", "min max")

# Default physical bounds normalizing the L2 channels to [0, 1]; from
# https://atmosphere-imager.gsfc.nasa.gov/products/cloud/format-content.
# Runs override individual channels with ``l2_bounds`` (the released model
# uses COT in [0, 150], the documented range).
MODIS_L2_BOUNDS = {
    "cloud_top_temperature": Bound(150, 350),
    "cloud_top_pressure": Bound(1, 1110),
    "cloud_top_height": Bound(1, 18_000),
    "cloud_water_path": Bound(0, 9_000),
    "cloud_optical_thickness": Bound(0, 100),
}

# Transform applied to each CAMS variable before z-scoring; the bundled
# cams_stats.json is computed on the transformed values. AOD is ~log-normal.
CAMS_TRANSFORMS = {"total_aerosol_optical_depth_550nm": "log"}


def _load_json(name: str, stats_path: str | None) -> dict:
    if stats_path is not None:
        with open(stats_path) as f:
            return json.load(f)
    with resources.files("cloudflow.stats").joinpath(name).open("r") as f:
        return json.load(f)


def _expand(v: np.ndarray, ndim: int) -> np.ndarray:
    """Reshape a per-channel vector (C,) to broadcast against (C, *dims)."""
    return v.reshape((len(v),) + (1,) * (ndim - 1))


# ----------------------------------------------------------------------------
# MODIS
# ----------------------------------------------------------------------------


def resolve_l2_bounds(l2_bounds: dict | None = None) -> dict[str, Bound]:
    """Physical normalization bounds of every L2 channel.

    ``l2_bounds`` maps L2 channels to ``[min, max]``, overriding the
    :data:`MODIS_L2_BOUNDS` defaults; unlisted channels keep their default.
    """
    bounds = dict(MODIS_L2_BOUNDS)
    for c, value in (l2_bounds or {}).items():
        if c not in MODIS_L2_BOUNDS:
            raise ValueError(
                f"l2_bounds: unknown L2 channel {c!r}, expected one of {list(MODIS_L2_BOUNDS)}"
            )
        if (
            not isinstance(value, list | tuple)
            or len(value) != 2
            or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
            or not value[0] < value[1]
        ):
            raise ValueError(f"l2_bounds[{c!r}] must be [min, max] with min < max, got {value!r}")
        bounds[c] = Bound(*value)
    return bounds


def load_modis_stats(
    output_bands: list[str],
    modis_l2_channels: list[str] | None = None,
    l2_bounds: dict | None = None,
    stats_path: str | None = None,
) -> dict:
    """Per-channel min/max of the MODIS outputs.

    L1 bands come from ``modis_band_stats.json`` (bundled by default); the L2
    channels, if any, are appended using :func:`resolve_l2_bounds`.

    Returns ``{"min": (C,), "max": (C,)}`` arrays.
    """
    stats = _load_json("modis_band_stats.json", stats_path)
    missing = [b for b in output_bands if b not in stats["bands"]]
    if missing:
        raise ValueError(f"No MODIS stats for bands {missing}; available bands: {stats['bands']}")
    band_ixs = [stats["bands"].index(b) for b in output_bands]
    mins = [stats["min"][i] for i in band_ixs]
    maxs = [stats["max"][i] for i in band_ixs]

    if modis_l2_channels:
        bounds = resolve_l2_bounds(l2_bounds)
        for ch in modis_l2_channels:
            mins.append(bounds[ch].min)
            maxs.append(bounds[ch].max)

    return {"min": np.array(mins, dtype=np.float64), "max": np.array(maxs, dtype=np.float64)}


def normalize_modis(x: np.ndarray, stats: dict) -> np.ndarray:
    mins = _expand(stats["min"], x.ndim)
    maxs = _expand(stats["max"], x.ndim)
    return (x - mins) / (maxs - mins)


def denormalize_modis(x: np.ndarray, stats: dict) -> np.ndarray:
    mins = _expand(stats["min"], x.ndim)
    maxs = _expand(stats["max"], x.ndim)
    return x * (maxs - mins) + mins


# ----------------------------------------------------------------------------
# ERA5
# ----------------------------------------------------------------------------


def load_era5_stats(
    variables: list[str],
    levels: list[int],
    surface_variables: list[str] | None = None,
    stats_path: str | None = None,
) -> dict:
    """Per-channel ERA5 mean/std.

    The pressure-level variables are variable-major (one entry per
    ``(variable, level)``, levels innermost), followed by one entry per
    surface variable — the channel order of the conditioning tensor.
    """
    stats = _load_json("era5_stats.json", stats_path)
    surface_variables = list(surface_variables or [])
    missing = [v for v in list(variables) + surface_variables if v not in stats]
    if missing:
        raise ValueError(f"No ERA5 stats for variables {missing}")
    means = [np.full(len(levels), stats[v]["mean"]) for v in variables]
    stds = [np.full(len(levels), stats[v]["std"]) for v in variables]
    means += [np.array([stats[v]["mean"]]) for v in surface_variables]
    stds += [np.array([stats[v]["std"]]) for v in surface_variables]
    return {"mean": np.concatenate(means), "std": np.concatenate(stds)}


def normalize_era5(x: np.ndarray, stats: dict) -> np.ndarray:
    return (x - _expand(stats["mean"], x.ndim)) / _expand(stats["std"], x.ndim)


def denormalize_era5(x: np.ndarray, stats: dict) -> np.ndarray:
    return x * _expand(stats["std"], x.ndim) + _expand(stats["mean"], x.ndim)


# ----------------------------------------------------------------------------
# CAMS
# ----------------------------------------------------------------------------


def apply_cams_transform(var: str, x: np.ndarray) -> np.ndarray:
    """Apply the pre-normalization transform of a CAMS variable."""
    if var not in CAMS_TRANSFORMS:
        raise ValueError(f"No transform defined for CAMS variable {var!r}")
    transform = CAMS_TRANSFORMS[var]
    if transform == "log":
        return np.log(x)
    raise ValueError(f"Unknown CAMS transform {transform!r} for {var}")


def invert_cams_transform(var: str, x: np.ndarray) -> np.ndarray:
    """Inverse of :func:`apply_cams_transform`."""
    if CAMS_TRANSFORMS.get(var) == "log":
        return np.exp(x)
    raise ValueError(f"No invertible transform defined for CAMS variable {var!r}")


def load_cams_stats(variables: list[str], stats_path: str | None = None) -> dict:
    """Mean/std of the *transformed* CAMS variables.

    Checks that the stats file was computed with the transform in
    :data:`CAMS_TRANSFORMS`.
    """
    stats = _load_json("cams_stats.json", stats_path)
    for var in variables:
        if var not in CAMS_TRANSFORMS:
            raise ValueError(f"No transform defined for CAMS variable {var!r}")
        if var not in stats:
            raise ValueError(f"No CAMS stats for variable {var!r}")
        if stats[var]["transform"] != CAMS_TRANSFORMS[var]:
            raise ValueError(
                f"CAMS stats for {var} were computed with transform "
                f"{stats[var]['transform']!r}, expected {CAMS_TRANSFORMS[var]!r}"
            )
    return {
        "mean": np.array([stats[v]["mean"] for v in variables], dtype=np.float64),
        "std": np.array([stats[v]["std"] for v in variables], dtype=np.float64),
    }


def normalize_cams(x: np.ndarray, variables: list[str], stats: dict) -> np.ndarray:
    """Transform and z-score raw CAMS values ``x`` of shape (V, *dims)."""
    transformed = np.stack([apply_cams_transform(v, x[i]) for i, v in enumerate(variables)])
    return (transformed - _expand(stats["mean"], x.ndim)) / _expand(stats["std"], x.ndim)


def denormalize_cams(x: np.ndarray, variables: list[str], stats: dict) -> np.ndarray:
    """Inverse of :func:`normalize_cams` (back to raw physical values)."""
    transformed = x * _expand(stats["std"], x.ndim) + _expand(stats["mean"], x.ndim)
    return np.stack([invert_cams_transform(v, transformed[i]) for i, v in enumerate(variables)])


# ----------------------------------------------------------------------------
# MODIS L2 dataset statistics
# ----------------------------------------------------------------------------


def load_l2_stats(stats_path: str | None = None) -> dict:
    """Dataset-wide L2 statistics (mean/min/max in physical units per channel),
    used to resolve statistic-based L2 NaN fill values."""
    return _load_json("modis_l2_stats.json", stats_path)


# ----------------------------------------------------------------------------
# Output files
# ----------------------------------------------------------------------------


def normalization_constants(info, modis_stats, l2_bounds, era5_stats, cams_stats=None):
    """Arguments of :meth:`cloudflow.generation.SamplesNetCDFWriter.write_normalization`.

    ``info`` is the checkpoint's DataInfo, ``modis_stats`` the L1 band stats
    (:func:`load_modis_stats` of ``info.output_bands``), ``l2_bounds`` the resolved L2 bounds, ``era5_stats``
    and ``cams_stats`` the stats of the compact input channels.
    """
    l2 = info.modis_l2_channels
    out_min = list(modis_stats["min"][: len(info.output_bands)]) + [l2_bounds[c].min for c in l2]
    out_max = list(modis_stats["max"][: len(info.output_bands)]) + [l2_bounds[c].max for c in l2]
    in_mean = list(era5_stats["mean"])
    in_std = list(era5_stats["std"])
    transform = ["none"] * len(in_mean)
    if info.cams_variables:
        in_mean += list(cams_stats["mean"])
        in_std += list(cams_stats["std"])
        transform += [CAMS_TRANSFORMS[v] for v in info.cams_variables]
    return out_min, out_max, in_mean, in_std, transform
