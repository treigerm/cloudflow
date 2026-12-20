"""Top-level sampling entry points."""

import torch

from .checkpoint import DataInfo
from .compact import compute_compact_indices
from .conditioning import Conditioning
from .flow import (
    COT_SATURATED_VALUE,
    apply_nan_states,
    apply_saturated_states,
    joint_euler_sampler,
    nan_flow_in_channels,
    nan_flow_out_channels,
    nan_flow_state_counts,
)
from .normalization import resolve_l2_bounds


def check_nan_flow_compatible(model: torch.nn.Module, data_info: DataInfo) -> list[int]:
    """Validate that ``model`` carries the discrete NaN flow described by
    ``data_info`` and return the state counts ``K_c`` of its L2 channels."""
    if data_info.l2_nan_mode != "discrete_flow":
        raise ValueError(
            f"Only models with l2_nan_mode='discrete_flow' are supported, got "
            f"{data_info.l2_nan_mode!r}."
        )
    state_counts = nan_flow_state_counts(data_info.modis_l2_channels, data_info.cot_saturated_state)
    expected = (nan_flow_in_channels(state_counts), nan_flow_out_channels(state_counts))
    actual = (
        getattr(model, "nan_flow_in_channels", 0),
        getattr(model, "nan_flow_out_channels", 0),
    )
    if actual != expected:
        raise ValueError(
            f"data_info describes a NaN flow with (in, out) channels {expected} "
            f"(L2 channels {data_info.modis_l2_channels}, cot_saturated_state="
            f"{data_info.cot_saturated_state}), the model has {actual}."
        )
    expected_out = len(data_info.output_bands) + len(data_info.modis_l2_channels)
    if model.img_out_channels != expected_out:
        raise ValueError(
            f"data_info describes {expected_out} output channels, the model has "
            f"{model.img_out_channels}."
        )
    return state_counts


def generate_samples(
    model: torch.nn.Module,
    y_lr: torch.Tensor,
    data_info: DataInfo,
    num_steps: int,
    **net_kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the joint Euler sampler and apply the sampled NaN states.

    Parameters
    ----------
    model
        Flow network with a discrete NaN flow.
    y_lr
        (B, C_in, H, W) normalized conditioning; one sample is drawn per row.
    data_info
        Metadata of the checkpoint.
    num_steps
        Number of Euler steps.
    **net_kwargs
        Forwarded to the network (compact attention indices, z_atmos override),
        already repeated to the batch size of ``y_lr``.

    Returns
    -------
    samples
        (B, C_out, H, W) normalized samples: L2 pixels whose sampled state is
        NaN are set to NaN, and with ``cot_saturated_state`` cloud optical
        thickness is set to the normalized value of COT = 150 where its state
        is saturated.
    states
        (B, n_l2, H, W) sampled NaN states (0 valid, 1 NaN, 2 saturated).
    """
    state_counts = check_nan_flow_compatible(model, data_info)
    H, W = y_lr.shape[-2:]
    shape = (y_lr.shape[0], int(model.img_out_channels), H, W)
    image, states = joint_euler_sampler(
        model, y_lr, shape, state_counts, num_steps, y_lr.device, **net_kwargs
    )
    image = apply_nan_states(image, states)
    if data_info.cot_saturated_state:
        bound = resolve_l2_bounds(data_info.l2_bounds)["cloud_optical_thickness"]
        saturated = (COT_SATURATED_VALUE - bound.min) / (bound.max - bound.min)
        cot_index = data_info.modis_l2_channels.index("cloud_optical_thickness")
        image = apply_saturated_states(image, states, cot_index, saturated)
    return image, states


def sample(
    model: torch.nn.Module,
    conditioning: Conditioning,
    num_ensembles: int = 1,
    num_steps: int = 30,
    device: torch.device | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """Generate ensemble samples from a trained flow-matching model.

    Integrates the continuous channels with the Euler method jointly with the
    discrete flow over the L2 NaN states.

    Parameters
    ----------
    model
        Module returned by :func:`cloudflow.load_model`.
    conditioning
        A :class:`Conditioning` (e.g. from :meth:`Conditioning.from_modis_hdf`)
        carrying the checkpoint's :class:`DataInfo`.
    num_ensembles
        Number of independent samples to generate.
    num_steps
        Number of integration steps.
    device
        Target device. If ``None``, the model's device is used.
    seed
        Optional RNG seed for the initial noise and the discrete jumps.

    Returns
    -------
    torch.Tensor
        Normalized samples of shape ``(num_ensembles, C_out, H, W)`` on
        ``device``: MODIS L1 bands followed by the L2 channels, with NaN where
        the sampled L2 retrieval is missing and saturated cloud optical
        thickness set to its cap.
    """
    if conditioning.data_info is None:
        raise ValueError("conditioning.data_info is required for sampling.")
    if device is None:
        device = next(model.parameters()).device
    conditioning = conditioning.to(device)
    conditioning.check_compatible(model)
    if conditioning.era52modis is None:
        raise ValueError("conditioning.era52modis is required for compact ERA5 attention.")

    if seed is not None:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

    y_lr = conditioning.y_lr.repeat_interleave(num_ensembles, dim=0)
    era52modis = conditioning.era52modis.reshape(1, -1).repeat(num_ensembles, 1)
    compact_rep, compact_inv = compute_compact_indices(era52modis)

    with torch.no_grad():
        samples, _ = generate_samples(
            model,
            y_lr,
            conditioning.data_info,
            num_steps,
            compact_representative=compact_rep,
            compact_inverse=compact_inv,
        )
    return samples
