import math

import pytest
import torch
from _tiny import BANDS, L2_CHANNELS, N_OUT, H, W, era5_mapping, make_data_info, make_model

from cloudflow.api import check_nan_flow_compatible, generate_samples, sample
from cloudflow.compact import compute_compact_indices
from cloudflow.conditioning import Conditioning
from cloudflow.flow import FlowLossXPredVLossNaNFlow, joint_euler_sampler
from cloudflow.flow.discrete import (
    COT_SATURATED_VALUE,
    apply_nan_states,
    apply_saturated_states,
    mixture_euler_step_probs,
    nan_flow_cross_entropy,
    nan_flow_in_channels,
    nan_flow_out_channels,
    nan_flow_state_counts,
    one_hot_states,
    posterior_probs,
    sample_mixture_path,
    sample_uniform_source,
)

RELEASED_L2 = [
    "cloud_top_temperature",
    "cloud_top_pressure",
    "cloud_water_path",
    "cloud_optical_thickness",
]


# ----------------------------------------------------------------------------
# Channel bookkeeping
# ----------------------------------------------------------------------------


def test_released_model_channel_counts():
    counts = nan_flow_state_counts(RELEASED_L2, cot_saturated_state=True)
    assert counts == [2, 2, 2, 3]
    assert nan_flow_in_channels(counts) == 9
    assert nan_flow_out_channels(counts) == 6
    binary = nan_flow_state_counts(RELEASED_L2)
    assert (nan_flow_in_channels(binary), nan_flow_out_channels(binary)) == (8, 4)


def test_saturated_state_requires_cot():
    with pytest.raises(ValueError, match="cloud_optical_thickness"):
        nan_flow_state_counts(["cloud_water_path"], cot_saturated_state=True)


def test_one_hot_layout_is_channel_major():
    x = torch.tensor([[1, 2]]).reshape(1, 2, 1, 1)  # binary NaN, saturated COT
    oh = one_hot_states(x, [2, 3]).flatten().tolist()
    assert oh == [0, 1, 0, 0, 1]


def test_one_hot_binary_fast_path_matches_general_layout():
    x = torch.randint(0, 2, (2, 3, 4, 4))
    general = torch.cat([torch.nn.functional.one_hot(x[:, c], 2) for c in range(3)], dim=-1)
    assert torch.equal(one_hot_states(x), general.permute(0, 3, 1, 2).float())


def test_posterior_probs_sigmoid_and_softmax():
    logits = torch.randn(2, 4, 3, 3)  # 1 binary logit + 3 COT logits
    probs = posterior_probs(logits, [2, 3])
    torch.testing.assert_close(probs[:, :1], torch.sigmoid(logits[:, :1]))
    torch.testing.assert_close(probs[:, 1:].sum(1), torch.ones(2, 3, 3))


def test_source_and_mixture_path():
    torch.manual_seed(0)
    x0 = sample_uniform_source((64, 2, 8, 8), "cpu", [2, 3])
    assert x0[:, 0].max() == 1 and x0[:, 1].max() == 2 and x0.min() == 0
    x1 = torch.ones_like(x0)
    assert torch.equal(sample_mixture_path(x0, x1, torch.ones(64, 1, 1, 1)), x1)
    assert torch.equal(sample_mixture_path(x0, x1, torch.zeros(64, 1, 1, 1)), x0)


def test_cross_entropy_matches_manual():
    logits = torch.randn(1, 4, 2, 2)
    x1 = torch.tensor([[[[0, 1], [1, 0]], [[2, 0], [1, 2]]]])
    ce = nan_flow_cross_entropy(logits, x1, [2, 3])
    p_nan = torch.sigmoid(logits[0, 0, 0, 1])
    assert math.isclose(ce[0, 0, 0, 1].item(), -math.log(p_nan.item()), rel_tol=1e-5)
    log_p = torch.log_softmax(logits[0, 1:, 0, 0], dim=0)
    assert math.isclose(ce[0, 1, 0, 0].item(), -log_p[2].item(), rel_tol=1e-5)


def test_last_euler_step_draws_from_posterior():
    x = torch.zeros(1, 2, 4, 4, dtype=torch.long)
    # Deterministic posterior: NaN for the binary token, saturated for COT.
    probs = torch.cat([torch.ones(1, 1, 4, 4), torch.zeros(1, 2, 4, 4), torch.ones(1, 1, 4, 4)], 1)
    t = torch.full((1, 1, 1, 1), 0.9)
    out = mixture_euler_step_probs(x, probs, t, 0.1, [2, 3])
    assert (out[:, 0] == 1).all() and (out[:, 1] == 2).all()


def test_apply_nan_and_saturated_states():
    image = torch.zeros(1, 4, 2, 2)
    states = torch.tensor([[[[0, 1], [0, 0]], [[2, 1], [0, 0]]]])
    out = apply_saturated_states(apply_nan_states(image, states), states, 1, 1.0)
    assert out[:, :2].isfinite().all()  # L1 bands untouched
    assert torch.isnan(out[0, 2, 0, 1]) and torch.isnan(out[0, 3, 0, 1])
    assert out[0, 3, 0, 0] == 1.0 and out[0, 2, 0, 0] == 0.0


# ----------------------------------------------------------------------------
# Loss and sampler with the tiny model
# ----------------------------------------------------------------------------


def _conditioning(B=1):
    torch.manual_seed(2)
    rep, inv = compute_compact_indices(era5_mapping(B))
    info = make_data_info()
    C = info.n_input_channels
    cells = torch.randn(B, C, rep.shape[1])
    y_lr = torch.gather(cells, 2, inv.unsqueeze(1).expand(B, C, H * W)).reshape(B, C, H, W)
    return Conditioning(y_lr=y_lr, era52modis=era5_mapping(B)[0], data_info=info)


def test_loss_shape_and_backward():
    net = make_model().train()
    cond = _conditioning(B=2)
    rep, inv = compute_compact_indices(era5_mapping(2))
    img_clean = torch.rand(2, N_OUT, H, W)
    nan_mask = torch.stack(
        [torch.randint(0, 2, (2, H, W)), torch.randint(0, 3, (2, H, W))], dim=1
    ).float()
    loss_fn = FlowLossXPredVLossNaNFlow([2, 3], loss_weight=0.5)
    loss = loss_fn(
        net,
        img_clean,
        cond.y_lr,
        nan_mask,
        compact_representative=rep,
        compact_inverse=inv,
    )
    assert loss.shape == (2, N_OUT + 2, H, W)
    assert torch.isfinite(loss).all() and (loss >= 0).all()
    loss.mean().backward()
    assert net.multi_head_attention.q.grad is not None
    assert net.encoder.layers[0].self_attn.in_proj_weight.grad is not None


def test_loss_rejects_wrong_mask():
    loss_fn = FlowLossXPredVLossNaNFlow([2, 3])
    with pytest.raises(ValueError, match="NaN mask"):
        loss_fn(None, torch.zeros(1, 4, 2, 2), torch.zeros(1, 3, 2, 2), torch.zeros(1, 1, 2, 2))


class _ConstantNet(torch.nn.Module):
    """Predicts a fixed clean image and certain NaN states."""

    def __init__(self, y, logits):
        super().__init__()
        self.y, self.logits = y, logits

    def forward(self, x, y_lr, t, **kwargs):
        B = x.shape[0]
        return torch.cat([self.y.expand(B, -1, -1, -1), self.logits.expand(B, -1, -1, -1)], 1)


def test_joint_sampler_converges_to_prediction():
    y = torch.rand(1, 4, 3, 3)
    # Binary channel: certainly NaN; COT: certainly saturated.
    logits = torch.cat(
        [
            torch.full((1, 1, 3, 3), 50.0),
            torch.tensor([-50.0, -50.0, 50.0]).view(1, 3, 1, 1).expand(1, 3, 3, 3),
        ],
        1,
    )
    torch.manual_seed(0)
    out, states = joint_euler_sampler(
        _ConstantNet(y, logits), torch.zeros(2, 1, 3, 3), (2, 4, 3, 3), [2, 3], 5, "cpu"
    )
    torch.testing.assert_close(out, y.expand(2, -1, -1, -1))
    assert (states[:, 0] == 1).all() and (states[:, 1] == 2).all()


def test_generate_samples_applies_states():
    net = make_model()
    info = make_data_info()
    rep, inv = compute_compact_indices(era5_mapping(2))
    cond = _conditioning(B=2)
    torch.manual_seed(0)
    with torch.no_grad():
        image, states = generate_samples(
            net, cond.y_lr, info, 3, compact_representative=rep, compact_inverse=inv
        )
    n_l1 = len(BANDS)
    assert image.shape == (2, N_OUT, H, W) and states.shape == (2, len(L2_CHANNELS), H, W)
    assert image[:, :n_l1].isfinite().all()
    l2 = image[:, n_l1:]
    assert torch.equal(torch.isnan(l2), states == 1)
    # Saturated COT is set to COT = 150, i.e. 1.0 with bounds [0, 150].
    cot_sat = states[:, 1] == 2
    assert (l2[:, 1][cot_sat] == COT_SATURATED_VALUE / 150).all()


def test_sample_is_seeded_and_matches_generate_samples():
    net = make_model()
    cond = _conditioning()
    a = sample(net, cond, num_ensembles=3, num_steps=3, seed=7)
    b = sample(net, cond, num_ensembles=3, num_steps=3, seed=7)
    assert a.shape == (3, N_OUT, H, W)
    assert torch.equal(a.nan_to_num(-9), b.nan_to_num(-9))

    rep, inv = compute_compact_indices(cond.era52modis.reshape(1, -1).repeat(3, 1))
    torch.manual_seed(7)
    with torch.no_grad():
        ref, _ = generate_samples(
            net,
            cond.y_lr.repeat_interleave(3, 0),
            cond.data_info,
            3,
            compact_representative=rep,
            compact_inverse=inv,
        )
    assert torch.equal(a.nan_to_num(-9), ref.nan_to_num(-9))


def test_sample_requires_data_info():
    cond = _conditioning()
    cond.data_info = None
    with pytest.raises(ValueError, match="data_info"):
        sample(make_model(), cond)


def test_incompatible_data_info():
    net = make_model()
    with pytest.raises(ValueError, match="NaN flow"):
        check_nan_flow_compatible(net, make_data_info(cot_saturated_state=False))
    with pytest.raises(ValueError, match="discrete_flow"):
        check_nan_flow_compatible(net, make_data_info(l2_nan_mode="sentinel"))
