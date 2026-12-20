"""Output file of :func:`cloudflow.sample`.

Writes one conditioning and its ensemble in the layout of the generation
command (see :mod:`cloudflow.generation.writer`): normalized values with the
normalization constants needed by :func:`cloudflow.generation.denormalize`.
The file has one sample with ``tile_ix``/``crop_i``/``crop_j`` = -1 (not a
tile) and additionally ``latitude``/``longitude`` (sample, y, x).
"""

from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch
import yaml

from .compact import compute_compact_indices
from .conditioning import Conditioning
from .generation.writer import SamplesNetCDFWriter


def _iso_time(timestamp: str | None) -> str:
    if not timestamp:
        return ""
    return np.datetime_as_string(np.datetime64(str(timestamp).replace(" ", "T")), unit="s")


def save_samples(
    path: str | Path,
    conditioning: Conditioning,
    samples: torch.Tensor,
    attrs: dict | None = None,
    complevel: int = 1,
) -> None:
    """Write ``samples`` (E, C_out, H, W) generated from ``conditioning`` to
    ``path``, overwriting it.

    The truth holds the MODIS L1 radiances of the conditioning, if any; the L2
    truth is NaN (not available). ``attrs`` are written as global attributes.
    """
    info = conditioning.data_info
    if info is None or conditioning.normalization is None:
        raise ValueError(
            "The conditioning has no data_info/normalization: build it with "
            "Conditioning.from_modis_hdf or Conditioning.from_columns"
        )
    samples = samples.detach().cpu().numpy()
    H, W = conditioning.image_shape
    n_out = len(info.output_channels())
    if samples.shape[1:] != (n_out, H, W):
        raise ValueError(f"samples have shape {samples.shape}, expected (E, {n_out}, {H}, {W})")

    truth = np.full((n_out, H, W), np.nan, dtype=np.float32)
    if conditioning.truth is not None:
        l1 = conditioning.truth[0].cpu().numpy()
        truth[: len(l1)] = l1
    inputs = conditioning.y_lr[0].cpu().numpy()
    rep, inv = compute_compact_indices(conditioning.era52modis.cpu().reshape(1, -1))
    n_unique = int(inv.max()) + 1
    n_compact = info.n_input_channels - len(info.metadata_channels)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(path, "w") as f:
        writer = SamplesNetCDFWriter(
            f,
            (H, W),
            [c["name"] for c in info.input_channels()],
            info.output_channels(),
            n_compact,
            n_unique,
            complevel=complevel,
        )
        writer.write_normalization(*conditioning.normalization)
        writer.write_sample(
            0,
            _iso_time(conditioning.timestamp),
            -1,
            (-1, -1),
            truth,
            samples,
            inputs,
            compact_representative=rep[0, :n_unique].numpy(),
            compact_inverse=inv[0].numpy(),
        )
        for name in ("latitude", "longitude"):
            values = getattr(conditioning, name)
            if values is not None:
                f.createVariable(name, "f4", ("sample", "y", "x"))[0] = values
        f.data_info = yaml.safe_dump(info.to_dict(), sort_keys=False)
        for key, value in (attrs or {}).items():
            if value is not None:
                setattr(f, key, value)
