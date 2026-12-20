"""WSD schedule, checkpoint pruning, model construction and a CPU training smoke test."""

from importlib.resources import files

import pytest
import torch
from _tiles import make_tile_dir, write_labels
from _tiny import ATMOS_VARS, BANDS, CAMS_VARS, L2_CHANNELS, LEVELS, SURFACE_VARS, H
from omegaconf import OmegaConf

from cloudflow.checkpoint import load_data_info, load_model
from cloudflow.training import build_model, find_generation_checkpoint, train
from cloudflow.training.checkpoints import protect_checkpoint, prune_checkpoints
from cloudflow.training.loop import output_transforms
from cloudflow.training.schedule import (
    cooldown_start_nimg,
    read_cooldown_marker,
    wsd_checkpoint_kind,
    wsd_lr_factor,
)


def base_config():
    cfg = OmegaConf.load(files("cloudflow") / "conf" / "train.yaml")
    del cfg["hydra"]  # Hydra-only interpolations; set by @hydra.main
    return cfg


# ----------------------------------------------------------------------------
# Schedule
# ----------------------------------------------------------------------------


def test_cooldown_start_and_lr_factor():
    # Released run: 40M samples, 5% cooldown, batch 32, 64k warmup.
    start = cooldown_start_nimg(40_000_000, 0.05, 32, 64_000)
    assert start == 38_000_000
    assert wsd_lr_factor(0, 64_000, start, 40_000_000) == 0
    assert wsd_lr_factor(32_000, 64_000, start, 40_000_000) == 0.5
    assert wsd_lr_factor(1_000_000, 64_000, start, 40_000_000) == 1
    assert wsd_lr_factor(start, 64_000, start, 40_000_000) == 1
    assert wsd_lr_factor(38_500_000, 64_000, start, 40_000_000) == pytest.approx(0.5)
    assert wsd_lr_factor(40_000_000, 64_000, start, 40_000_000) == 0
    # Rounded up to a multiple of the batch size.
    assert cooldown_start_nimg(100, 0.25, 8, 0) == 80
    with pytest.raises(ValueError, match="shorter than one batch"):
        cooldown_start_nimg(100, 0.01, 8, 0)
    with pytest.raises(ValueError, match="lr_rampup"):
        cooldown_start_nimg(100, 0.25, 8, 90)


def test_checkpoint_kind():
    assert wsd_checkpoint_kind(16, 16, done=False, periodic_save=False) == "trunk"
    assert wsd_checkpoint_kind(8, 16, done=False, periodic_save=True) == "trunk"
    assert wsd_checkpoint_kind(8, 16, done=False, periodic_save=False) is None
    assert wsd_checkpoint_kind(24, 16, done=False, periodic_save=True) is None
    assert wsd_checkpoint_kind(32, 16, done=True, periodic_save=True) == "cooldown"


def test_prune_respects_protection(tmp_path):
    for it in (8, 16, 24, 32):
        (tmp_path / f"UNet.0.{it}.mdlus").touch()
        (tmp_path / f"checkpoint.0.{it}.pt").touch()
    assert protect_checkpoint(tmp_path / "UNet.0.8.mdlus")
    assert not protect_checkpoint(tmp_path / "UNet.0.8.mdlus")
    prune_checkpoints(str(tmp_path), 1)
    left = sorted(p.name for p in tmp_path.iterdir() if p.suffix != ".txt")
    assert left == ["UNet.0.32.mdlus", "UNet.0.8.mdlus", "checkpoint.0.32.pt", "checkpoint.0.8.pt"]


# ----------------------------------------------------------------------------
# Model construction
# ----------------------------------------------------------------------------

# Constructor arguments stored in the released checkpoint (UNet.0.40000000.mdlus).
RELEASED_ARGS = {
    "img_resolution": [128, 128],
    "img_in_channels": 187,
    "model_channels": 128,
    "img_out_channels": 10,
    "att_latent_dim": 32,
    "att_heads": 8,
    "num_encoder_layers": 6,
    "encoder_dropout": 0.1,
    "use_fp16": False,
    "checkpoint_level": 0,
    "compressed_input_channels": 8,
    "att_queries": 4,
    "att_version": 2,
    "version2": True,
    "channel_mult": [1, 2, 2, 2, 2],
    "attn_resolutions": [4],
    "use_apex_gn": False,
    "profile_mode": False,
    "amp_mode": True,
    "nan_flow_in_channels": 9,
    "nan_flow_out_channels": 6,
    "output_transforms": ["none"] * 7 + ["sigmoid"] * 3,
}


def test_default_config_builds_released_model():
    from cloudflow.checkpoint import data_info_from_training_config

    cfg = base_config()
    info = data_info_from_training_config(OmegaConf.to_container(cfg))
    model = build_model(cfg, info)
    args = dict(model._args["__args__"])
    input_channels = args.pop("input_channels")
    assert args == RELEASED_ARGS
    assert len(input_channels) == 187
    assert input_channels[0] == {"name": "vertical_velocity_1", "level": "1", "auxiliary": False}
    assert input_channels[-2:] == [
        {"name": "sea_surface_temperature", "level": "", "auxiliary": False},
        {"name": "total_aerosol_optical_depth_550nm", "level": "", "auxiliary": False},
    ]


def test_output_transforms_validation():
    from _tiny import make_data_info

    info = make_data_info()
    assert output_transforms(
        info, {"cloud_water_path": "Sigmoid", "cloud_optical_thickness": "none"}
    ) == [
        "none",
        "none",
        "sigmoid",
        "none",
    ]
    with pytest.raises(ValueError, match="missing"):
        output_transforms(info, {"cloud_water_path": "sigmoid"})
    with pytest.raises(ValueError, match="'none' or 'sigmoid'"):
        output_transforms(info, {"cloud_water_path": "exp", "cloud_optical_thickness": "none"})


# ----------------------------------------------------------------------------
# Smoke test: tiny model on synthetic tiles
# ----------------------------------------------------------------------------


def tiny_config(tmp_path, data_dir, ckpt_dir, duration=24):
    cfg = base_config()
    cfg.dataset.update(
        data_dir=str(data_dir),
        max_unique_era5=32,
        output_bands=BANDS,
        era5_variables=ATMOS_VARS,
        era5_levels=LEVELS,
        era5_surface_variables=SURFACE_VARS,
        cams_variables=CAMS_VARS,
        modis_l2_channels=L2_CHANNELS,
        l2_nan_fill={"cloud_water_path": "min", "cloud_optical_thickness": "tile_min"},
    )
    cfg.validation.data_dir = str(data_dir)
    cfg.model = OmegaConf.create(
        dict(
            model_channels=16,
            channel_mult=[1, 2],
            attn_resolutions=[],
            compressed_input_channels=4,
            att_latent_dim=8,
            att_heads=2,
            att_queries=2,
            num_encoder_layers=1,
            encoder_dropout=0.1,
            l2_output_transform={
                "cloud_water_path": "sigmoid",
                "cloud_optical_thickness": "sigmoid",
            },
        )
    )
    cfg.training.hp.update(
        training_duration=duration,
        total_batch_size=8,
        batch_size_per_gpu=4,
        lr_rampup=8,
        lr_cooldown_fraction=0.25 if duration > 24 else 0.34,  # cooldown starts at 24 / 16
        crop_size=H // 2,
    )
    cfg.training.perf.update(
        fp_optimizations="fp32",
        torch_compile=False,
        dataloader_workers=0,
        dataloader_recycle_nimg=8,
    )
    cfg.training.io.update(
        checkpoint_dir=str(ckpt_dir),
        print_progress_freq=8,
        save_checkpoint_freq=8,
        save_n_recent_checkpoints=1,
        validation_freq=8,
        validation_steps=1,
    )
    return cfg


@pytest.fixture(scope="module")
def tiles(tmp_path_factory):
    data_dir = make_tile_dir(tmp_path_factory.mktemp("tiles"), range(14), shard_size=5)
    labels = [0, 1, 2, 3, 4, 5, -1] * 2
    write_labels(data_dir / "cloud_morphology_labels.nc", range(14), labels)
    return data_dir


def _weights(path):
    return {k: v.clone() for k, v in load_model(path)[0].state_dict().items()}


def test_train_smoke(tmp_path, tiles):
    ckpt = tmp_path / "run"
    train(tiny_config(tmp_path, tiles, ckpt))

    # Trunk checkpoint at the cooldown start (16), pruned to 1; final in cooldown_24.
    assert sorted(p.name for p in ckpt.glob("UNet.*")) == ["UNet.0.16.mdlus"]
    cd = ckpt / "cooldown_24"
    marker = read_cooldown_marker(str(cd))
    assert marker["final_nimg"] == 24 and marker["cooldown_start_nimg"] == 16
    assert find_generation_checkpoint(str(ckpt)) == str(cd / "UNet.0.24.mdlus")
    info = load_data_info(cd / "data_info.yaml")
    assert info.crop_size == H // 2 and info.cams_variables == CAMS_VARS
    model, loaded_info = load_model(cd)
    assert loaded_info == info
    assert model.img_in_channels == info.n_input_channels
    for p in model.parameters():
        assert torch.isfinite(p).all()

    # Deterministic: a second run gives identical weights.
    ckpt2 = tmp_path / "run2"
    train(tiny_config(tmp_path, tiles, ckpt2))
    w1, w2 = _weights(cd), _weights(ckpt2 / "cooldown_24")
    assert all(torch.equal(w1[k], w2[k]) for k in w1)

    # Finished cooldowns are not redone; a longer duration resumes from the
    # last trunk checkpoint (16) and cools down again.
    train(tiny_config(tmp_path, tiles, ckpt))
    train(tiny_config(tmp_path, tiles, ckpt, duration=32))
    marker = read_cooldown_marker(str(ckpt / "cooldown_32"))
    assert marker["resumed_from_nimg"] == 16 and marker["cooldown_start_nimg"] == 24
    assert (ckpt / "config_16.yaml").exists()  # config changed on resume


def test_train_rejects_bad_config(tmp_path, tiles):
    cfg = tiny_config(tmp_path, tiles, tmp_path / "run")
    cfg.training.perf.fp_optimizations = "fp16"
    with pytest.raises(ValueError, match="fp_optimizations"):
        train(cfg)
    cfg = tiny_config(tmp_path, tiles, tmp_path / "run")
    cfg.dataset.l2_nan_mode = "sentinel"
    cfg.dataset.cot_saturated_state = False
    with pytest.raises(ValueError, match="discrete_flow"):
        train(cfg)
