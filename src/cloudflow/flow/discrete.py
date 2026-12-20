"""Discrete flow matching over the NaN state of the MODIS L2 channels.

Implements the factorized mixture-path discrete flow matching of Lipman et al.
(2024), "Flow Matching Guide and Code", Section 7. Every (L2 channel, pixel)
is a token with ``K_c`` states:

* ``K_c = 2`` for most channels: {0 = valid, 1 = NaN};
* ``K_c = 3`` for cloud optical thickness with ``cot_saturated_state``:
  {0 = valid, 1 = NaN, 2 = saturated (COT == 150, the retrieval cap)}.

The process is:

* source: uniform, X_0^i ~ U{0, ..., K_c - 1}, independent of X_1;
* path: p_t(x^i | x_0, x_1) = kappa_t delta(x^i, x_1^i)
  + (1 - kappa_t) delta(x^i, x_0^i), with the linear scheduler kappa_t = t;
* model: the posterior p_{1|t}(. | X_t) per token — one sigmoid logit
  (P(NaN)) per binary channel, ``K_c`` softmax logits per multi-state channel;
* sampling: Euler steps of the factorized CTMC with the mixture-path velocity
  u_t^i(y, x) = kappa_dot_t / (1 - kappa_t) [p_{1|t}(y | x)^i - delta(y, x^i)].

``state_counts`` lists ``K_c`` per L2 channel. The one-hot network input has
``sum(K_c)`` channels ordered (channel, state); the logit output has one
channel per binary L2 channel and ``K_c`` channels per multi-state one.
"""

from collections.abc import Sequence

import torch
import torch.nn.functional as F

# States of a binary token (0 = valid, 1 = NaN) and of a saturated-COT token
# (0 = valid, 1 = NaN, 2 = saturated).
NUM_STATES = 2
NUM_STATES_SATURATED = 3
NAN_STATE = 1
SATURATED_STATE = 2
# Saturated cloud optical thickness: the documented COT maximum, stored
# exactly as 150.0 in the L2 files for retrievals at the cap.
COT_SATURATED_VALUE = 150.0


def nan_flow_state_counts(
    l2_channels: Sequence[str], cot_saturated_state: bool = False
) -> list[int]:
    """Number of states ``K_c`` of every L2 channel's tokens."""
    if cot_saturated_state and "cloud_optical_thickness" not in l2_channels:
        raise ValueError(
            "cot_saturated_state requires cloud_optical_thickness in "
            f"modis_l2_channels, got {list(l2_channels)}"
        )
    return [
        NUM_STATES_SATURATED
        if cot_saturated_state and c == "cloud_optical_thickness"
        else NUM_STATES
        for c in l2_channels
    ]


def nan_flow_in_channels(state_counts: Sequence[int]) -> int:
    """Number of one-hot input channels: ``sum(K_c)``."""
    return sum(state_counts)


def nan_flow_out_channels(state_counts: Sequence[int]) -> int:
    """Number of logit output channels: 1 per binary channel, ``K_c`` otherwise."""
    return sum(1 if k == NUM_STATES else k for k in state_counts)


def _all_binary(state_counts: Sequence[int]) -> bool:
    return all(k == NUM_STATES for k in state_counts)


def _split_logits(logits: torch.Tensor, state_counts: Sequence[int]):
    """(B, nan_flow_out_channels, H, W) -> per channel (B, 1 or K_c, H, W)."""
    sizes = [1 if k == NUM_STATES else k for k in state_counts]
    if logits.shape[1] != sum(sizes):
        raise ValueError(
            f"Expected {sum(sizes)} NaN logit channels for state counts "
            f"{list(state_counts)}, got {logits.shape[1]}."
        )
    return torch.split(logits, sizes, dim=1)


def sample_uniform_source(shape, device, state_counts=None) -> torch.Tensor:
    """X_0 ~ iid uniform over the states of every token: long tensor of ``shape``.

    ``state_counts``: ``K_c`` per channel (dim 1 of ``shape``); ``None`` means
    all binary.
    """
    if state_counts is None or _all_binary(state_counts):
        return torch.randint(0, NUM_STATES, shape, device=device)
    return torch.cat(
        [torch.randint(0, k, (shape[0], 1, *shape[2:]), device=device) for k in state_counts],
        dim=1,
    )


def sample_mixture_path(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """X_t^i = X_1^i with probability kappa_t = t, otherwise X_0^i.

    ``x0``, ``x1``: (B, n, H, W) long states; ``t``: (B, 1, 1, 1) in [0, 1].
    """
    from_x1 = torch.rand(x1.shape, device=x1.device) < t
    return torch.where(from_x1, x1, x0)


def one_hot_states(x: torch.Tensor, state_counts=None) -> torch.Tensor:
    """(B, n, H, W) long states -> (B, sum(K_c), H, W) float one-hot, ordered
    (channel, state). ``state_counts``: ``K_c`` per channel; ``None`` means all
    binary."""
    B, n, H, W = x.shape
    if state_counts is None or _all_binary(state_counts):
        return (
            F.one_hot(x, NUM_STATES)  # (B, n, H, W, 2)
            .permute(0, 1, 4, 2, 3)
            .reshape(B, n * NUM_STATES, H, W)
            .float()
        )
    return torch.cat(
        [F.one_hot(x[:, c], k).permute(0, 3, 1, 2).float() for c, k in enumerate(state_counts)],
        dim=1,
    )


def nan_flow_cross_entropy(
    logits: torch.Tensor, x1: torch.Tensor, state_counts=None
) -> torch.Tensor:
    """Per-token cross-entropy of the posterior logits against X_1, in fp32:
    (B, n, H, W). Binary channels: BCE of the sigmoid logit; multi-state
    channels: softmax cross-entropy over their ``K_c`` logits."""
    if state_counts is None or _all_binary(state_counts):
        return F.binary_cross_entropy_with_logits(logits.float(), x1.float(), reduction="none")
    ce = []
    for c, (k, logits_c) in enumerate(
        zip(state_counts, _split_logits(logits, state_counts), strict=True)
    ):
        if k == NUM_STATES:
            ce.append(
                F.binary_cross_entropy_with_logits(
                    logits_c.float(), x1[:, c : c + 1].float(), reduction="none"
                )
            )
        else:
            ce.append(F.cross_entropy(logits_c.float(), x1[:, c], reduction="none").unsqueeze(1))
    return torch.cat(ce, dim=1)


def posterior_probs(logits: torch.Tensor, state_counts=None) -> torch.Tensor:
    """Posterior logits -> probabilities in fp32 with the same channel layout
    (B, nan_flow_out_channels, H, W): P(NaN) = sigmoid(logit) per binary
    channel, the softmax over its ``K_c`` logits per multi-state channel.

    Probabilities (unlike logits) can be averaged linearly, e.g. over
    overlapping patches.
    """
    if state_counts is None or _all_binary(state_counts):
        return torch.sigmoid(logits.float())
    return torch.cat(
        [
            torch.sigmoid(logits_c.float())
            if k == NUM_STATES
            else torch.softmax(logits_c.float(), dim=1)
            for k, logits_c in zip(state_counts, _split_logits(logits, state_counts), strict=True)
        ],
        dim=1,
    )


def _sample_posterior(probs: torch.Tensor, state_counts) -> torch.Tensor:
    """X_hat_1 ~ p_{1|t}(. | X_t) per token from :func:`posterior_probs`:
    (B, n, H, W) long."""
    samples = []
    for k, probs_c in zip(state_counts, _split_logits(probs, state_counts), strict=True):
        if k == NUM_STATES:
            samples.append((torch.rand(probs_c.shape, device=probs_c.device) < probs_c).long())
        else:
            # (B, K, H, W) -> (B * H * W, K) for the categorical draw.
            B, K, H, W = probs_c.shape
            draw = torch.multinomial(probs_c.permute(0, 2, 3, 1).reshape(-1, K), 1)
            samples.append(draw.view(B, 1, H, W))
    return torch.cat(samples, dim=1)


def mixture_euler_step_probs(
    x: torch.Tensor, probs: torch.Tensor, t: torch.Tensor, h: float, state_counts=None
) -> torch.Tensor:
    """One Euler step X_t -> X_{t+h} of the mixture-path CTMC.

    P(X_{t+h}^i = y) = delta(y, X_t^i) + h u_t^i(y, X_t), i.e. every token
    independently jumps with probability rho = h kappa_dot_t / (1 - kappa_t)
    = h / (1 - t) to a sample X_hat_1^i ~ p_{1|t}(. | X_t)^i. At the last step
    (t + h = 1) rho = 1, so the result is a draw from the posterior.

    Parameters
    ----------
    x
        (B, n, H, W) long current states.
    probs
        (B, nan_flow_out_channels, H, W) posterior probabilities
        (:func:`posterior_probs`).
    t
        (B, 1, 1, 1) current times.
    h
        Step size.
    state_counts
        ``K_c`` per channel; ``None`` means all binary.
    """
    if state_counts is None or _all_binary(state_counts):
        x1_hat = (torch.rand(x.shape, device=x.device) < probs).long()
    else:
        x1_hat = _sample_posterior(probs, state_counts)
    # Guard against round-off in 1 - t at the last step.
    rho = torch.where(t + h >= 1 - 1e-6, torch.ones_like(t), (h / (1 - t)).clamp(max=1))
    jump = torch.rand(x.shape, device=x.device) < rho
    return torch.where(jump, x1_hat, x)


def joint_euler_step(
    y_t: torch.Tensor,
    x_t: torch.Tensor,
    y_pred: torch.Tensor,
    probs: torch.Tensor,
    t: torch.Tensor,
    h: float,
    state_counts=None,
):
    """One joint Euler step of the continuous channels and the discrete NaN
    flow on a shared time grid.

    The continuous state takes an Euler step of the x-prediction velocity
    dy/dt = (y_pred - y_t) / (1 - t); the NaN tokens take
    :func:`mixture_euler_step_probs`.

    Returns ``(y_{t+h}, x_{t+h})``.
    """
    y_next = y_t + h * (y_pred - y_t) / (1 - t)
    x_next = mixture_euler_step_probs(x_t, probs, t, h, state_counts)
    return y_next, x_next


def apply_nan_states(image: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    """Set the L2 channels of ``image`` to NaN where ``states`` is NaN.

    Parameters
    ----------
    image
        (B, n_l1 + n_l2, H, W) normalized samples; the trailing ``n_l2``
        channels are the L2 channels.
    states
        (B, n_l2, H, W) NaN-flow states (or a binary NaN mask); state 1 is
        NaN, the saturated state 2 is left unchanged here.
    """
    n_l1 = image.shape[1] - states.shape[1]
    out = image.clone()
    out[:, n_l1:] = torch.where(
        states.round() == NAN_STATE,
        torch.tensor(float("nan"), dtype=image.dtype, device=image.device),
        image[:, n_l1:],
    )
    return out


def apply_saturated_states(
    image: torch.Tensor, states: torch.Tensor, l2_index: int, value: float
) -> torch.Tensor:
    """Set L2 channel ``l2_index`` to the normalized saturation ``value``
    where its NaN-flow state is :data:`SATURATED_STATE`.

    ``image``: (B, n_l1 + n_l2, H, W) normalized samples; ``states``:
    (B, n_l2, H, W) NaN-flow states.
    """
    n_l1 = image.shape[1] - states.shape[1]
    out = image.clone()
    out[:, n_l1 + l2_index] = torch.where(
        states[:, l2_index] == SATURATED_STATE,
        torch.tensor(value, dtype=image.dtype, device=image.device),
        image[:, n_l1 + l2_index],
    )
    return out
