"""A tiny randomly initialised model with matching DataInfo and inputs.

Mirrors the released model's structure at toy size: ERA5 pressure-level
variables + SST + AOD as inputs, 2 L1 bands + 2 L2 channels as outputs, and a
discrete NaN flow with a saturated-COT state (K = [2, 3]: 5 one-hot input
channels, 1 + 3 = 4 logit output channels).
"""

import torch

from cloudflow.checkpoint import DataInfo
from cloudflow.compact import compute_compact_indices
from cloudflow.model import FlowTransformerCompressUNet

ATMOS_VARS = ["temperature", "specific_humidity"]
LEVELS = [500, 850, 1000]
SURFACE_VARS = ["sea_surface_temperature"]
CAMS_VARS = ["total_aerosol_optical_depth_550nm"]
BANDS = ["1", "3"]
L2_CHANNELS = ["cloud_water_path", "cloud_optical_thickness"]
H = W = 16
N_OUT = len(BANDS) + len(L2_CHANNELS)
NAN_IN, NAN_OUT = 5, 4


def input_channels():
    chans = [
        {"name": f"{v}_{lvl}", "level": str(lvl), "auxiliary": False}
        for v in ATMOS_VARS
        for lvl in LEVELS
    ]
    return chans + [{"name": v, "level": "", "auxiliary": False} for v in SURFACE_VARS + CAMS_VARS]


def make_model(**overrides):
    kwargs = dict(
        img_resolution=[H, W],
        img_in_channels=len(input_channels()),
        model_channels=16,
        img_out_channels=N_OUT,
        input_channels=input_channels(),
        compressed_input_channels=4,
        att_latent_dim=8,
        att_heads=2,
        att_queries=2,
        num_encoder_layers=1,
        encoder_dropout=0.0,
        nan_flow_in_channels=NAN_IN,
        nan_flow_out_channels=NAN_OUT,
        output_transforms=["none", "none", "sigmoid", "sigmoid"],
        channel_mult=[1, 2],
        attn_resolutions=[],
    )
    kwargs.update(overrides)
    torch.manual_seed(0)
    return FlowTransformerCompressUNet(**kwargs).eval()


def make_data_info(**overrides):
    kwargs = dict(
        era5_variables=ATMOS_VARS,
        era5_levels=LEVELS,
        output_bands=BANDS,
        crop_size=H,
        era5_surface_variables=SURFACE_VARS,
        cams_variables=CAMS_VARS,
        modis_l2_channels=L2_CHANNELS,
        l2_bounds={"cloud_optical_thickness": [0, 150]},
        l2_nan_mode="discrete_flow",
        cot_saturated_state=True,
    )
    kwargs.update(overrides)
    return DataInfo(**kwargs)


def era5_mapping(B=2):
    """(B, H*W) pixel -> ERA5 cell indices of ~4x4 cells, shifted per sample."""
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    return torch.stack([((yy + b) // 4) * 10 + (xx // 4) for b in range(B)]).reshape(B, -1)


def make_inputs(B=2):
    torch.manual_seed(1)
    rep, inv = compute_compact_indices(era5_mapping(B))
    C = len(input_channels())
    # Conditioning constant within ERA5 cells, as in real data.
    cell_values = torch.randn(B, C, rep.shape[1])
    img_lr = torch.gather(cell_values, 2, inv.unsqueeze(1).expand(B, C, H * W)).reshape(B, C, H, W)
    x = torch.randn(B, N_OUT + NAN_IN, H, W)
    t = torch.rand(B, 1, 1, 1)
    return x, img_lr, t, rep, inv
