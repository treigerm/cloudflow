"""Joint Euler sampler of the continuous channels and the discrete NaN flow."""

import torch

from .discrete import joint_euler_step, one_hot_states, posterior_probs, sample_uniform_source


def joint_euler_sampler(
    net: torch.nn.Module,
    y_lr: torch.Tensor,
    shape: tuple[int, int, int, int],
    state_counts: list[int],
    num_steps: int,
    device: torch.device,
    **net_kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample the continuous channels jointly with the L2 NaN states.

    Both processes share the time grid t_i = i / num_steps from t = 0 (noise)
    to t = 1 (data). At each step the x-prediction network receives the noisy
    continuous state with the one-hot NaN states appended; the continuous
    state takes an Euler step of dy/dt = (y_pred - y_t) / (1 - t), and every
    NaN token jumps with probability dt / (1 - t) to a draw from its
    posterior.

    Parameters
    ----------
    net
        The x-prediction flow network.
    y_lr
        (B, C_in, H, W) normalized conditioning.
    shape
        Shape (B, C_out, H, W) of the continuous sample.
    state_counts
        ``K_c`` per L2 channel.
    num_steps
        Number of Euler steps.
    device
        Device to sample on.
    **net_kwargs
        Forwarded to the network (compact attention indices, z_atmos override).

    Returns
    -------
    tuple of torch.Tensor
        Continuous samples (B, C_out, H, W) and NaN states (B, n_l2, H, W)
        (long; 0 valid, 1 NaN, 2 saturated COT).
    """
    dt = 1.0 / num_steps
    n_cont = shape[1]
    y_t = torch.randn(shape, device=device)
    x_t = sample_uniform_source((shape[0], len(state_counts), *shape[2:]), device, state_counts)
    for i in range(num_steps):
        t = torch.full((shape[0], 1, 1, 1), i * dt, device=device)
        net_out = net(
            torch.cat((y_t, one_hot_states(x_t, state_counts)), dim=1),
            y_lr,
            t,
            **net_kwargs,
        )
        y_pred = net_out[:, :n_cont]
        probs = posterior_probs(net_out[:, n_cont:], state_counts)
        y_t, x_t = joint_euler_step(y_t, x_t, y_pred, probs, t, dt, state_counts)
    return y_t, x_t
