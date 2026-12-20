"""Training loss: continuous flow matching jointly with the discrete NaN flow."""

import torch
from torch import Tensor

from .discrete import (
    nan_flow_cross_entropy,
    nan_flow_out_channels,
    one_hot_states,
    sample_mixture_path,
    sample_uniform_source,
)


class FlowLossXPredVLossNaNFlow:
    """x-prediction flow-matching loss in velocity space, jointly with
    discrete flow matching of the L2 NaN mask.

    Continuous part: linear path y_t = (1 - t) y_0 + t y with y_0 ~ N(0, I) and
    t ~ U[0, 1]. The network predicts the clean image y_pred; the loss is the
    squared error between the target velocity (y - y_t) / (1 - t) and the
    implied velocity (y_pred - y_t) / (1 - t), with 1 - t clipped below at
    0.05. L2 NaN pixels hold the dataset's NaN fill values.

    Discrete part: the NaN state of every L2 token follows the uniform-source,
    linear mixture path of :mod:`cloudflow.flow.discrete` with the same t. Its
    one-hot encoding is appended to the noisy input; the network returns the
    posterior logits after the continuous outputs, trained with the
    cross-entropy against X_1.

    Returns a per-pixel loss of shape (B, C_out + n_l2, H, W): the continuous
    loss channels followed by ``loss_weight`` * cross-entropy per L2 channel.

    Parameters
    ----------
    state_counts
        ``K_c`` per L2 channel (see
        :func:`cloudflow.flow.discrete.nan_flow_state_counts`).
    loss_weight
        Weight of the NaN cross-entropy relative to the continuous loss.
    """

    def __init__(self, state_counts: list[int], loss_weight: float = 1.0):
        if loss_weight <= 0:
            raise ValueError(f"loss_weight must be positive, got {loss_weight}")
        self.state_counts = list(state_counts)
        self.n_l2 = len(self.state_counts)
        self.loss_weight = loss_weight
        self.n_logits = nan_flow_out_channels(self.state_counts)

    def __call__(
        self,
        net: torch.nn.Module,
        img_clean: Tensor,
        img_lr: Tensor,
        nan_mask: Tensor,
        **net_kwargs,
    ) -> Tensor:
        """Compute the per-pixel loss.

        Parameters
        ----------
        net
            The flow network.
        img_clean
            (B, C_out, H, W) normalized target (L1 bands + filled L2 channels).
        img_lr
            (B, C_in, H, W) normalized conditioning.
        nan_mask
            (B, n_l2, H, W) NaN states of the target (0 valid, 1 NaN,
            2 saturated COT).
        **net_kwargs
            Forwarded to the network (compact attention indices).
        """
        if img_clean.shape[0] != img_lr.shape[0] or img_clean.shape[2:] != img_lr.shape[2:]:
            raise ValueError(
                f"Shape mismatch between img_clean {img_clean.shape} and "
                f"img_lr {img_lr.shape}. Batch size, height and width must match."
            )
        if nan_mask is None or nan_mask.shape[1] != self.n_l2:
            raise ValueError(
                f"Expected a NaN mask with {self.n_l2} channels, got "
                f"{None if nan_mask is None else tuple(nan_mask.shape)}."
            )

        y = img_clean
        batch_size = y.shape[0]

        # Shared t for both processes.
        t = torch.rand((batch_size, 1, 1, 1), device=y.device)
        y_0 = torch.randn_like(y)
        y_t = (1 - t) * y_0 + t * y

        denominator = torch.clip(1 - t, min=0.05)
        v = (y - y_t) / denominator

        # Discrete mixture path; round() maps a float mask exactly.
        x_1 = nan_mask.round().long()
        x_0 = sample_uniform_source(x_1.shape, y.device, self.state_counts)
        x_t = sample_mixture_path(x_0, x_1, t)

        net_out = net(
            torch.cat((y_t, one_hot_states(x_t, self.state_counts).to(y_t.dtype)), dim=1),
            img_lr,
            t,
            **net_kwargs,
        )
        n_cont = y.shape[1]
        y_pred = net_out[:, :n_cont]
        logits = net_out[:, n_cont:]
        if logits.shape[1] != self.n_logits:
            raise ValueError(
                f"Network returned {logits.shape[1]} NaN logit channels, expected {self.n_logits}."
            )

        v_pred = (y_pred - y_t) / denominator
        loss = (v - v_pred) ** 2

        nan_ce = nan_flow_cross_entropy(logits, x_1, self.state_counts)
        return torch.cat((loss, self.loss_weight * nan_ce), dim=1)
