import pytest
import torch

from cloudflow.compact import compute_compact_indices
from cloudflow.model import FlowTransformerCompressUNet

ATMOS_VARS = ["temperature", "specific_humidity"]
LEVELS = [500, 850, 1000]
SURFACE_VARS = ["sea_surface_temperature", "total_aerosol_optical_depth_550nm"]
H = W = 16
N_OUT = 4  # 2 L1 bands + 2 L2 channels


def _input_channels():
    chans = [
        {"name": f"{v}_{lvl}", "level": str(lvl), "auxiliary": False}
        for v in ATMOS_VARS
        for lvl in LEVELS
    ]
    return chans + [{"name": v, "level": "", "auxiliary": False} for v in SURFACE_VARS]


def _make_model(**overrides):
    kwargs = dict(
        img_resolution=[H, W],
        img_in_channels=len(_input_channels()),
        model_channels=16,
        img_out_channels=N_OUT,
        input_channels=_input_channels(),
        compressed_input_channels=4,
        att_latent_dim=8,
        att_heads=2,
        att_queries=2,
        num_encoder_layers=1,
        encoder_dropout=0.0,
        nan_flow_in_channels=5,  # binary + 3-state (saturated COT) tokens
        nan_flow_out_channels=4,
        output_transforms=["none", "none", "sigmoid", "sigmoid"],
        channel_mult=[1, 2],
        attn_resolutions=[],
    )
    kwargs.update(overrides)
    torch.manual_seed(0)
    return FlowTransformerCompressUNet(**kwargs).eval()


def _inputs(B=2):
    torch.manual_seed(1)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    gather = torch.stack([((yy + b) // 4) * 10 + (xx // 4) for b in range(B)]).reshape(B, -1)
    rep, inv = compute_compact_indices(gather)
    C = len(_input_channels())
    # Conditioning constant within ERA5 cells, as in real data.
    cell_values = torch.randn(B, C, rep.shape[1])
    img_lr = torch.gather(cell_values, 2, inv.unsqueeze(1).expand(B, C, H * W)).reshape(B, C, H, W)
    x = torch.randn(B, N_OUT + 5, H, W)
    t = torch.rand(B, 1, 1, 1)
    return x, img_lr, t, rep, inv


def test_forward_shape_and_sigmoid_outputs():
    net = _make_model()
    x, img_lr, t, rep, inv = _inputs()
    with torch.no_grad():
        out = net(x, img_lr, t, compact_representative=rep, compact_inverse=inv)
    assert out.shape == (2, N_OUT + 4, H, W)
    assert out.dtype == torch.float32
    # Sigmoid channels are bounded, the others and the logits are not forced.
    assert ((out[:, 2:4] > 0) & (out[:, 2:4] < 1)).all()
    assert net.num_atmos_vars == 2 and net.num_surf_vars == 2 and net.total_num_levels == 3


def test_z_atmos_is_constant_within_cells_and_override_reproduces_output():
    net = _make_model()
    x, img_lr, t, rep, inv = _inputs()
    with torch.no_grad():
        net.capture_z_atmos = True
        out = net(x, img_lr, t, compact_representative=rep, compact_inverse=inv)
        z = net._z_atmos_cache.clone()
        z_compact = net._z_compact_cache
        attn = net._attn_weights_cache
        net.capture_z_atmos = False
        out_override = net(x, img_lr, t, z_atmos_override=z)

    B, C_z = z.shape[:2]
    expanded = torch.gather(z_compact, 2, inv.unsqueeze(1).expand(B, C_z, H * W))
    assert torch.equal(expanded.reshape(z.shape), z)
    # (B, heads, queries, levels, cells), normalized over levels.
    assert attn.shape == (B, 2, 2, len(LEVELS), rep.shape[1])
    torch.testing.assert_close(attn.sum(dim=3), torch.ones_like(attn.sum(dim=3)))
    torch.testing.assert_close(out_override, out)


def test_requires_compact_indices():
    net = _make_model()
    x, img_lr, t, _, _ = _inputs()
    with pytest.raises(ValueError, match="compact_representative"):
        net(x, img_lr, t)


def test_override_shape_is_checked():
    net = _make_model()
    x, img_lr, t, _, _ = _inputs()
    with pytest.raises(ValueError, match="z_atmos_override"):
        net(x, img_lr, t, z_atmos_override=torch.zeros(2, 3, H, W))


@pytest.mark.parametrize("kwargs", [{"att_version": 1}, {"version2": False}])
def test_legacy_layouts_are_rejected(kwargs):
    with pytest.raises(ValueError, match="att_version=2"):
        _make_model(**kwargs)


def test_output_transforms_validated():
    with pytest.raises(ValueError, match="one per output channel"):
        _make_model(output_transforms=["none"])
    with pytest.raises(ValueError, match="must be one of"):
        _make_model(output_transforms=["none", "none", "relu", "none"])


def test_checkpoint_roundtrip(tmp_path):
    net = _make_model()
    path = tmp_path / "UNet.0.10.mdlus"
    net.save(str(path))

    from cloudflow.checkpoint import load_checkpoint

    loaded = load_checkpoint(tmp_path)
    x, img_lr, t, rep, inv = _inputs()
    with torch.no_grad():
        a = net(x, img_lr, t, compact_representative=rep, compact_inverse=inv)
        b = loaded(x, img_lr, t, compact_representative=rep, compact_inverse=inv)
    assert torch.equal(a, b)
    assert not loaded.training
    assert loaded.has_output_sigmoid
