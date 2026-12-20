"""NetCDF output of generation runs (corrdiff's ``flow_samples`` layout).

All values are stored **normalized**, exactly as the model sees them:

* ``truth/<channel>`` (sample, y, x) and ``prediction/<channel>``
  (ensemble, sample, y, x) for every output channel: L1 bands
  ``MODIS_Band_<b>`` (min-max normalized), then the L2 channels (normalized
  with their bounds; NaN where the pixel has no retrieval, 1.0 for saturated
  COT with the bounds [0, 150]).
* ``input``: the conditioning. The channels that are constant within ERA5
  cells (ERA5 profiles, surface and CAMS variables; z-scored) are stored on the
  unique ERA5 cells of each sample (compact layout):

  - ``input/era5`` (sample, era5_channel, compact_spatial): values,
    zero-padded beyond the sample's number of cells,
  - ``input/compact_inverse`` (sample, spatial): compact index of every pixel
    (row-major y, x),
  - ``input/channel_name`` (era5_channel): channel names (``{var}_{level}``
    for pressure-level variables),

  with group attributes ``compact=1``, ``ny``, ``nx``. Per-pixel metadata
  channels (if any) are stored as ``input/<name>`` (sample, y, x).
* ``time`` (sample): observation time of the tile; ``tile_ix``, ``crop_i``,
  ``crop_j`` (sample): tile index and crop offset of every sample.
* Optional ``z_atmos`` / ``attn_proj`` groups with the captured atmospheric
  embeddings and attention weights (see :func:`write_z_atmos`).

Normalization constants are stored alongside, so that
:func:`cloudflow.generation.denormalize` can convert to physical units:
``norm_min``/``norm_max`` attributes on every truth/prediction variable,
``norm_mean``/``norm_std``/``norm_transform`` variables in ``input``.

Differences from corrdiff's files: input channel names are ``{var}_{level}``
(corrdiff appended the level twice) and ``time`` holds the tile's observation
time (corrdiff wrote a constant dummy time).
"""

import numpy as np

UNITS = "normalized"

# Inverses of the transforms applied before the z-score of an input channel.
_INVERSE_TRANSFORMS = {"log": np.exp}


class SamplesNetCDFWriter:
    """Writer of the generation output file ``f`` (an open ``netCDF4.Dataset``).

    Parameters
    ----------
    f
        File opened for writing.
    image_shape
        (ny, nx) of the samples.
    input_channels
        Names of all conditioning channels, in order.
    output_channels
        Names of the output channels, in order.
    n_compact_input
        Number of leading input channels stored in the compact layout.
    max_compact_spatial
        Size of the compact dimension (the dataset's ``max_unique_era5``).
    complevel
        zlib level (lossless, with shuffle) of the per-sample variables; 0
        disables compression.
    """

    def __init__(
        self,
        f,
        image_shape,
        input_channels,
        output_channels,
        n_compact_input,
        max_compact_spatial,
        complevel=1,
    ):
        self._f = f
        self.n_compact_input = n_compact_input
        self.output_channels = list(output_channels)
        self.input_channels = list(input_channels)
        if not 0 <= n_compact_input <= len(self.input_channels):
            raise ValueError(
                f"n_compact_input={n_compact_input} for {len(self.input_channels)} inputs"
            )
        ny, nx = image_shape
        comp = {"compression": "zlib", "complevel": complevel, "shuffle": True} if complevel else {}

        f.units = UNITS
        f.createDimension("sample")
        f.createDimension("ensemble")
        f.createDimension("x", nx)
        f.createDimension("y", ny)
        f.createVariable("time", "str", ("sample",))
        for name, dtype in (("tile_ix", "i8"), ("crop_i", "i4"), ("crop_j", "i4")):
            f.createVariable(name, dtype, ("sample",), fill_value=-1)

        self.truth_group = f.createGroup("truth")
        self.prediction_group = f.createGroup("prediction")
        self.input_group = f.createGroup("input")
        for name in self.output_channels:
            self.truth_group.createVariable(
                name, "f", ("sample", "y", "x"), chunksizes=(1, ny, nx), **comp
            )
            self.prediction_group.createVariable(
                name, "f", ("ensemble", "sample", "y", "x"), chunksizes=(1, 1, ny, nx), **comp
            )

        grp = self.input_group
        if n_compact_input:
            grp.compact = 1
            grp.ny = ny
            grp.nx = nx
            grp.createDimension("era5_channel", n_compact_input)
            grp.createDimension("compact_spatial", max_compact_spatial)
            grp.createDimension("spatial", ny * nx)
            names = grp.createVariable("channel_name", "str", ("era5_channel",))
            for i, name in enumerate(self.input_channels[:n_compact_input]):
                names[i] = name
            grp.createVariable(
                "era5",
                "f",
                ("sample", "era5_channel", "compact_spatial"),
                chunksizes=(1, n_compact_input, max_compact_spatial),
                **comp,
            )
            grp.createVariable(
                "compact_inverse", "i4", ("sample", "spatial"), chunksizes=(1, ny * nx), **comp
            )
        for name in self.input_channels[n_compact_input:]:
            grp.createVariable(name, "f", ("sample", "y", "x"), chunksizes=(1, ny, nx), **comp)

    @classmethod
    def attach(cls, f):
        """Writer around the groups of an existing file (for resuming)."""
        writer = cls.__new__(cls)
        writer._f = f
        writer.truth_group = f.groups["truth"]
        writer.prediction_group = f.groups["prediction"]
        writer.input_group = f.groups["input"]
        writer.output_channels = list(writer.truth_group.variables)
        if getattr(writer.input_group, "compact", 0):
            writer.n_compact_input = len(writer.input_group.dimensions["era5_channel"])
            compact_names = list(writer.input_group["channel_name"][:])
        else:
            writer.n_compact_input = 0
            compact_names = []
        per_pixel = [
            v
            for v, var in writer.input_group.variables.items()
            if var.dimensions == ("sample", "y", "x")
        ]
        writer.input_channels = compact_names + per_pixel
        return writer

    def write_normalization(self, output_min, output_max, input_mean, input_std, input_transform):
        """Store the normalization constants (see the module docstring).

        ``output_min``/``output_max``: per output channel; ``input_mean``,
        ``input_std``, ``input_transform``: per compact input channel (the
        transform applied before the z-score, ``"none"`` or e.g. ``"log"``).
        """
        for i, name in enumerate(self.output_channels):
            for grp in (self.truth_group, self.prediction_group):
                grp[name].norm_min = float(output_min[i])
                grp[name].norm_max = float(output_max[i])
        if self.n_compact_input:
            grp = self.input_group
            for name, values, dtype in (
                ("norm_mean", input_mean, "f8"),
                ("norm_std", input_std, "f8"),
            ):
                grp.createVariable(name, dtype, ("era5_channel",))[:] = np.asarray(values)
            transform = grp.createVariable("norm_transform", "str", ("era5_channel",))
            for i, t in enumerate(input_transform):
                transform[i] = t

    def write_sample(
        self,
        sample_index,
        time,
        tile_ix,
        crop_offset,
        truth,
        prediction,
        inputs,
        compact_representative=None,
        compact_inverse=None,
    ):
        """Write one sample.

        Parameters
        ----------
        truth
            (C_out, ny, nx) normalized target (NaN where the L2 truth is NaN).
        prediction
            (E, C_out, ny, nx) normalized ensemble.
        inputs
            (C_in, ny, nx) normalized conditioning at pixel resolution.
        compact_representative, compact_inverse
            (n_unique,) representative pixel of every compact cell and (ny*nx,)
            compact cell of every pixel; required with compact inputs. The
            compact channels must be constant within the cells (checked).
        """
        f = self._f
        f["time"][sample_index] = time
        f["tile_ix"][sample_index] = tile_ix
        f["crop_i"][sample_index] = crop_offset[0]
        f["crop_j"][sample_index] = crop_offset[1]
        for c, name in enumerate(self.output_channels):
            self.truth_group[name][sample_index] = truth[c]
            for e in range(prediction.shape[0]):
                self.prediction_group[name][e, sample_index] = prediction[e, c]

        n_compact = self.n_compact_input
        if n_compact:
            full = inputs[:n_compact].reshape(n_compact, -1)
            values = full[:, compact_representative]
            if not np.array_equal(values[:, compact_inverse], full):
                raise ValueError(
                    f"Sample {sample_index}: the first {n_compact} input channels are not "
                    f"constant within the compact cells"
                )
            grp = self.input_group
            max_compact = len(grp.dimensions["compact_spatial"])
            if values.shape[1] > max_compact:
                raise ValueError(
                    f"{values.shape[1]} compact cells exceed compact_spatial={max_compact}"
                )
            padded = np.zeros((n_compact, max_compact), dtype=np.float32)
            padded[:, : values.shape[1]] = values
            grp["era5"][sample_index] = padded
            grp["compact_inverse"][sample_index] = compact_inverse
        for c in range(n_compact, len(self.input_channels)):
            self.input_group[self.input_channels[c]][sample_index] = inputs[c]


def write_z_atmos(
    nc_file,
    sample_idx,
    z_compact,
    compact_inverse,
    max_compact_spatial,
    attn_weights=None,
    pressure_levels=None,
    num_heads=None,
    latent_dim=None,
    complevel=0,
):
    """Write one sample's compact z_atmos embedding (and attention weights)
    to the ``z_atmos`` group, creating it on first use.

    ``z_compact``: (C, n_unique) embedding of the sample's ERA5 cells,
    zero-padded to ``max_compact_spatial``; ``compact_inverse``: (ny*nx,);
    ``attn_weights``: (num_heads, num_queries, num_levels, n_unique).
    ``pressure_levels``, ``num_heads`` and ``latent_dim`` are written once.
    """
    if "z_atmos" not in nc_file.groups:
        grp = nc_file.createGroup("z_atmos")
        grp.createDimension("sample", None)
        comp = {"compression": "zlib", "complevel": complevel, "shuffle": True} if complevel else {}

        def create_per_sample(name, dtype, dims, shape):
            grp.createVariable(name, dtype, ("sample", *dims), chunksizes=(1, *shape), **comp)

        grp.compact = 1
        C = z_compact.shape[0]
        grp.createDimension("channel", C)
        grp.createDimension("compact_spatial", max_compact_spatial)
        grp.createDimension("spatial", compact_inverse.shape[0])
        create_per_sample(
            "z_compact", "f4", ("channel", "compact_spatial"), (C, max_compact_spatial)
        )
        create_per_sample("compact_inverse", "i4", ("spatial",), (compact_inverse.shape[0],))
        if attn_weights is not None:
            n_heads, n_queries, n_levels, _ = attn_weights.shape
            grp.createDimension("num_heads", n_heads)
            grp.createDimension("num_queries", n_queries)
            grp.createDimension("num_levels", n_levels)
            create_per_sample(
                "attn_weights",
                "f4",
                ("num_heads", "num_queries", "num_levels", "compact_spatial"),
                (n_heads, n_queries, n_levels, max_compact_spatial),
            )
        if pressure_levels is not None:
            if "num_levels" not in grp.dimensions:
                grp.createDimension("num_levels", len(pressure_levels))
            grp.createVariable("pressure_levels", "f4", ("num_levels",))[:] = pressure_levels
        if num_heads is not None:
            grp.num_heads = num_heads
        if latent_dim is not None:
            grp.latent_dim = latent_dim
    else:
        grp = nc_file.groups["z_atmos"]

    C, M = z_compact.shape
    padded = np.zeros((C, max_compact_spatial), dtype=np.float32)
    padded[:, :M] = z_compact
    grp.variables["z_compact"][sample_idx] = padded
    grp.variables["compact_inverse"][sample_idx] = compact_inverse
    if attn_weights is not None:
        n_heads, n_queries, n_levels, M_w = attn_weights.shape
        padded_w = np.zeros((n_heads, n_queries, n_levels, max_compact_spatial), dtype=np.float32)
        padded_w[..., :M_w] = attn_weights
        grp.variables["attn_weights"][sample_idx] = padded_w


def write_projection(nc_file, proj_layer) -> None:
    """Store the weights of the z_atmos projection (``attn_proj`` group), once."""
    if "attn_proj" in nc_file.groups:
        return
    grp = nc_file.createGroup("attn_proj")
    weight = proj_layer.weight.detach().cpu().numpy()
    grp.createDimension("out_channels", weight.shape[0])
    grp.createDimension("in_channels", weight.shape[1])
    grp.createVariable("weight", "f4", ("out_channels", "in_channels"))[:] = weight.squeeze(
        -1
    ).squeeze(-1)
    if proj_layer.bias is not None:
        grp.createVariable("bias", "f4", ("out_channels",))[:] = (
            proj_layer.bias.detach().cpu().numpy()
        )


def denormalize(values, var) -> np.ndarray:
    """Physical values of a normalized truth/prediction variable ``var``
    (a ``netCDF4.Variable`` with ``norm_min``/``norm_max`` attributes)."""
    return np.asarray(values) * (var.norm_max - var.norm_min) + var.norm_min


def denormalize_compact_inputs(input_group, values) -> np.ndarray:
    """Physical values of compact inputs ``values`` (..., era5_channel, n) read
    from ``input/era5``: undo the z-score, then the channel's transform (e.g.
    ``exp`` for log-transformed CAMS AOD)."""
    mean = np.asarray(input_group["norm_mean"][:])[:, None]
    std = np.asarray(input_group["norm_std"][:])[:, None]
    out = np.asarray(values, dtype=np.float64) * std + mean
    for c, transform in enumerate(input_group["norm_transform"][:]):
        if transform != "none":
            out[..., c, :] = _INVERSE_TRANSFORMS[transform](out[..., c, :])
    return out
