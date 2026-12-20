import pytest
import torch
from _tiny import N_OUT, H, W, make_inputs, make_model

from cloudflow.model import FlowTransformerCompressUNet  # noqa: F401  (registers the class)


def test_forward_shape_and_sigmoid_outputs():
    net = make_model()
    x, img_lr, t, rep, inv = make_inputs()
    with torch.no_grad():
        out = net(x, img_lr, t, compact_representative=rep, compact_inverse=inv)
    assert out.shape == (2, N_OUT + 4, H, W)  # + 4 NaN-flow logits
    assert out.dtype == torch.float32
    # Sigmoid channels are bounded, the others and the logits are not forced.
    assert ((out[:, 2:4] > 0) & (out[:, 2:4] < 1)).all()
    assert net.num_atmos_vars == 2 and net.num_surf_vars == 2 and net.total_num_levels == 3


def test_z_atmos_is_constant_within_cells_and_override_reproduces_output():
    net = make_model()
    x, img_lr, t, rep, inv = make_inputs()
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
    assert attn.shape == (B, 2, 2, 3, rep.shape[1])
    torch.testing.assert_close(attn.sum(dim=3), torch.ones_like(attn.sum(dim=3)))
    torch.testing.assert_close(out_override, out)


def test_requires_compact_indices():
    net = make_model()
    x, img_lr, t, _, _ = make_inputs()
    with pytest.raises(ValueError, match="compact_representative"):
        net(x, img_lr, t)


def test_override_shape_is_checked():
    net = make_model()
    x, img_lr, t, _, _ = make_inputs()
    with pytest.raises(ValueError, match="z_atmos_override"):
        net(x, img_lr, t, z_atmos_override=torch.zeros(2, 3, H, W))


@pytest.mark.parametrize("kwargs", [{"att_version": 1}, {"version2": False}])
def test_legacy_layouts_are_rejected(kwargs):
    with pytest.raises(ValueError, match="att_version=2"):
        make_model(**kwargs)


def test_output_transforms_validated():
    with pytest.raises(ValueError, match="one per output channel"):
        make_model(output_transforms=["none"])
    with pytest.raises(ValueError, match="must be one of"):
        make_model(output_transforms=["none", "none", "relu", "none"])


def test_checkpoint_roundtrip(tmp_path):
    net = make_model()
    path = tmp_path / "UNet.0.10.mdlus"
    net.save(str(path))

    from cloudflow.checkpoint import load_checkpoint

    loaded = load_checkpoint(tmp_path)
    x, img_lr, t, rep, inv = make_inputs()
    with torch.no_grad():
        a = net(x, img_lr, t, compact_representative=rep, compact_inverse=inv)
        b = loaded(x, img_lr, t, compact_representative=rep, compact_inverse=inv)
    assert torch.equal(a, b)
    assert not loaded.training
    assert loaded.has_output_sigmoid
