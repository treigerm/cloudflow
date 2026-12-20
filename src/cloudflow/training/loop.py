"""Training loop of the flow model (port of corrdiff's ``train.py``).

One optimizer step processes ``total_batch_size`` samples over all ranks and
gradient accumulation rounds; progress, checkpoints and validation are
counted in samples (``cur_nimg``). Resuming continues from the latest
constant-LR checkpoint in ``training.io.checkpoint_dir`` with the same sample
stream. The learning rate follows the WSD schedule of
:mod:`cloudflow.training.schedule`.
"""

import logging
import os
import time

import numpy as np
import psutil
import torch
from omegaconf import DictConfig, OmegaConf
from physicsnemo.distributed import DistributedManager
from physicsnemo.launch.utils import load_checkpoint, save_checkpoint
from torch.nn.parallel import DistributedDataParallel

from ..checkpoint import DataInfo, data_info_from_training_config
from ..data import (
    TileDataset,
    make_data_iterator,
    prepare_batch,
    shutdown_data_iterator,
)
from ..flow import (
    FlowLossXPredVLossNaNFlow,
    nan_flow_in_channels,
    nan_flow_out_channels,
    nan_flow_state_counts,
)
from ..model import OUTPUT_TRANSFORMS, FlowTransformerCompressUNet
from .checkpoints import prune_checkpoints
from .schedule import (
    cooldown_dir,
    cooldown_start_nimg,
    read_cooldown_marker,
    write_cooldown_marker,
    wsd_checkpoint_kind,
    wsd_lr_factor,
)

try:
    import wandb
except ImportError:  # optional dependency
    wandb = None

logger = logging.getLogger("cloudflow.train")

FP_OPTIMIZATIONS = ("fp32", "amp-fp16", "amp-bf16")
MODEL_NAME = "UNet"  # physicsnemo meta name: checkpoints are UNet.0.<nimg>.mdlus


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def set_seed(rank: int) -> None:
    """Seed NumPy and torch from ``rank`` (as corrdiff: ``rank + cur_nimg``)."""
    np.random.seed(rank % (1 << 31))
    torch.manual_seed(np.random.randint(1 << 31))


def configure_cuda_for_consistent_precision() -> None:
    """Disable TF32 and reduced-precision reductions."""
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def compute_num_accumulation_rounds(
    total_batch_size: int, batch_size_per_gpu: int, world_size: int
) -> int:
    batch_gpu_total = total_batch_size // world_size
    if batch_size_per_gpu is None or batch_size_per_gpu > batch_gpu_total:
        batch_size_per_gpu = batch_gpu_total
    num_accumulation_rounds = batch_gpu_total // batch_size_per_gpu
    if total_batch_size != batch_size_per_gpu * num_accumulation_rounds * world_size:
        raise ValueError(
            "total_batch_size must equal batch_size_per_gpu * num_accumulation_rounds * world_size"
        )
    return num_accumulation_rounds


def handle_and_clip_gradients(model: torch.nn.Module, grad_clip_threshold=None) -> None:
    """Replace NaN/inf gradients and optionally clip the gradient norm."""
    for param in model.parameters():
        if param.grad is not None:
            torch.nan_to_num(param.grad, nan=0.0, posinf=1e5, neginf=-1e5, out=param.grad)
    if grad_clip_threshold is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_threshold)


def is_time_for_periodic_task(cur_nimg, freq, done, batch_size, rank, rank_0_only=False) -> bool:
    """Whether a task done every ``freq`` samples is due (always at the end)."""
    if rank_0_only and rank != 0:
        return False
    if done:
        return True
    return cur_nimg % freq < batch_size


def output_transforms(info: DataInfo, l2_output_transform: dict | None) -> list[str] | None:
    """Per-output-channel transforms from the per-L2-channel config."""
    if l2_output_transform is None:
        return None
    l2 = list(info.modis_l2_channels)
    missing = [c for c in l2 if c not in l2_output_transform]
    extra = [c for c in l2_output_transform if c not in l2]
    if missing or extra:
        raise ValueError(
            f"model.l2_output_transform must have exactly one entry per L2 channel {l2}; "
            f"missing {missing}, unexpected {extra}"
        )
    transforms = {c: str(t).lower() for c, t in l2_output_transform.items()}
    invalid = {c: t for c, t in transforms.items() if t not in OUTPUT_TRANSFORMS}
    if invalid:
        raise ValueError(
            f"model.l2_output_transform values must be 'none' or 'sigmoid', got {invalid}"
        )
    return ["none"] * len(info.output_bands) + [transforms[c] for c in l2]


def build_model(cfg: DictConfig, info: DataInfo) -> FlowTransformerCompressUNet:
    """The flow model of the training config (arguments as in corrdiff)."""
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    l2_output_transform = model_cfg.pop("l2_output_transform", None)
    state_counts = nan_flow_state_counts(info.modis_l2_channels, info.cot_saturated_state)
    model_args = {
        "img_out_channels": len(info.output_channels()),
        "img_resolution": [info.crop_size, info.crop_size],
        "use_fp16": False,
        "checkpoint_level": cfg.training.perf.songunet_checkpoint_level,
        "att_version": 2,
        "version2": True,
        **model_cfg,
        "use_apex_gn": False,
        "profile_mode": False,
    }
    if cfg.training.perf.fp_optimizations.startswith("amp"):
        model_args["amp_mode"] = True
    transforms = output_transforms(info, l2_output_transform)
    if transforms is not None:
        model_args["output_transforms"] = transforms
    model_args["nan_flow_in_channels"] = nan_flow_in_channels(state_counts)
    model_args["nan_flow_out_channels"] = nan_flow_out_channels(state_counts)
    return FlowTransformerCompressUNet(
        img_in_channels=info.n_input_channels,
        input_channels=info.input_channels(),
        **model_args,
    )


def stratified_config(cfg: DictConfig) -> dict | None:
    """Sampler options of ``training.hp.stratified_sampling`` (None if disabled)."""
    sscfg = cfg.training.hp.get("stratified_sampling")
    if sscfg is None or not sscfg.get("enabled", False):
        return None
    labels_path = sscfg.get("labels_path") or os.path.join(
        cfg.dataset.data_dir, sscfg.get("labels_file", "cloud_morphology_labels.nc")
    )
    if not os.path.exists(labels_path):
        raise FileNotFoundError(
            f"stratified_sampling enabled but labels file not found: {labels_path}"
        )
    classes = sscfg.get("classes")
    return {
        "mode": sscfg.get("mode", "guarantee"),
        "labels_path": labels_path,
        "classes": list(classes) if classes else None,
        "global_batch_size": cfg.training.hp.total_batch_size,
        "samples_per_class": int(sscfg.get("samples_per_class", 1)),
    }


def make_tile_dataset(cfg: DictConfig, info: DataInfo, data_dir: str) -> TileDataset:
    ds = cfg.dataset
    return TileDataset(
        data_dir,
        info,
        max_unique_era5=ds.get("max_unique_era5", 2048),
        modis_stats_path=ds.get("modis_stats_path"),
        era5_stats_path=ds.get("era5_stats_path"),
        cams_stats_path=ds.get("cams_stats_path"),
        l2_stats_path=ds.get("l2_stats_path"),
    )


def save_run_files(cfg: DictConfig, info: DataInfo, directory: str, cfg_name: str) -> None:
    OmegaConf.save(cfg, os.path.join(directory, cfg_name))
    info.save(os.path.join(directory, "data_info.yaml"))


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------


def train(cfg: DictConfig) -> None:
    os.environ.setdefault("MASTER_PORT", "12486")
    DistributedManager.initialize()
    dist = DistributedManager()
    log0 = logger.info if dist.rank == 0 else (lambda *a, **k: None)

    OmegaConf.resolve(cfg)
    hp, perf, io = cfg.training.hp, cfg.training.perf, cfg.training.io
    info = data_info_from_training_config(OmegaConf.to_container(cfg))
    if info.l2_nan_mode != "discrete_flow":
        raise ValueError(
            f"Only dataset.l2_nan_mode='discrete_flow' can be trained, got {info.l2_nan_mode!r}"
        )
    if perf.fp_optimizations not in FP_OPTIMIZATIONS:
        raise ValueError(f"training.perf.fp_optimizations must be one of {FP_OPTIMIZATIONS}")
    enable_amp = perf.fp_optimizations.startswith("amp")
    amp_dtype = torch.float16 if perf.fp_optimizations == "amp-fp16" else torch.bfloat16
    if perf.torch_compile:
        torch._dynamo.reset()
        torch._dynamo.config.cache_size_limit = 264

    use_wandb = cfg.wandb.mode != "disabled" and dist.rank == 0
    if use_wandb:
        if wandb is None:
            raise ImportError("wandb.mode != 'disabled' requires the `wandb` package")
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.name,
            mode=cfg.wandb.mode,
            dir=cfg.wandb.results_dir,
            config=OmegaConf.to_container(cfg),
        )

    def log_metrics(metrics: dict, step: int) -> None:
        if use_wandb:
            wandb.log(metrics, step=step)

    checkpoint_dir = str(io.checkpoint_dir)
    if hp.batch_size_per_gpu == "auto":
        hp.batch_size_per_gpu = hp.total_batch_size // dist.world_size
    batch_size_per_gpu = hp.batch_size_per_gpu

    # Samples seen so far: index of the latest training-state checkpoint.
    try:
        cur_nimg = load_checkpoint(path=checkpoint_dir)
    except Exception:
        cur_nimg = 0

    cooldown_start = cooldown_start_nimg(
        hp.training_duration, hp.lr_cooldown_fraction, hp.total_batch_size, hp.lr_rampup
    )
    final_cooldown_dir = cooldown_dir(checkpoint_dir, hp.training_duration)
    if read_cooldown_marker(final_cooldown_dir) is not None:
        log0(
            f"Cooldown to {hp.training_duration} images is already finished ({final_cooldown_dir})."
        )
        return
    if cur_nimg > cooldown_start:
        raise ValueError(
            f"Latest constant-LR checkpoint is at {cur_nimg} images, past the cooldown start "
            f"{cooldown_start} of training_duration={hp.training_duration}."
        )
    if (cooldown_start - cur_nimg) % hp.total_batch_size != 0:
        raise ValueError(
            f"Cooldown start {cooldown_start} is not reached from the checkpoint at {cur_nimg} "
            f"images in steps of total_batch_size={hp.total_batch_size}."
        )
    log0(
        f"WSD schedule: constant LR until {cooldown_start} images, 1-sqrt cooldown to "
        f"{hp.training_duration} images"
    )
    if use_wandb:
        wandb.config.update(
            {"start_nimg": cur_nimg, "lr_cooldown_start_nimg": cooldown_start},
            allow_val_change=True,
        )

    if dist.rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        cfg_path = os.path.join(checkpoint_dir, "config.yaml")
        if not os.path.exists(cfg_path):
            save_run_files(cfg, info, checkpoint_dir, "config.yaml")
        elif OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True) != (
            OmegaConf.to_container(cfg, resolve=True)
        ):
            OmegaConf.save(cfg, os.path.join(checkpoint_dir, f"config_{cur_nimg}.yaml"))

    set_seed(dist.rank + cur_nimg)
    configure_cuda_for_consistent_precision()

    # Data
    loader_kwargs = {
        "pin_memory": True,
        "num_workers": perf.dataloader_workers,
        "prefetch_factor": perf.dataloader_prefetch_factor if perf.dataloader_workers > 0 else None,
    }
    stratified = stratified_config(cfg)
    dataset = make_tile_dataset(cfg, info, cfg.dataset.data_dir)
    iterator_kwargs = dict(
        batch_size=batch_size_per_gpu,
        rank=dist.rank,
        world_size=dist.world_size,
        seed=hp.seed,
        shuffle=perf.shuffle,
        **loader_kwargs,
    )
    dataset_iterator = make_data_iterator(
        dataset, start_idx=cur_nimg, stratified=stratified, **iterator_kwargs
    )
    valid_dir = cfg.get("validation", {}).get("data_dir")
    if valid_dir:
        valid_dataset = make_tile_dataset(cfg, info, valid_dir)
        valid_iterator = make_data_iterator(valid_dataset, start_idx=0, **iterator_kwargs)
    else:
        valid_iterator = None
    if stratified:
        log0(f"Stratified sampling: {stratified}")

    # Model
    model = build_model(cfg, info)
    model.train().requires_grad_(True).to(dist.device)
    n_out = len(info.output_channels())
    state_counts = nan_flow_state_counts(info.modis_l2_channels, info.cot_saturated_state)
    log0(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    log0(f"Training tiles: {len(dataset)}")
    log0(
        "L2 NaN fill values (normalized): "
        + ", ".join(
            f"{c}={v:.6g}" if s is None else f"{c}={s} (fallback {v:.6g})"
            for c, v, s in zip(
                info.modis_l2_channels,
                dataset.l2_nan_fill_values,
                dataset.l2_nan_fill_tile_stats,
                strict=True,
            )
        )
    )

    # Resume the weights of the training-state checkpoint (pinned to its
    # step: a truncated latest .mdlus must not silently restart training).
    if cur_nimg > 0:
        model_file = os.path.join(checkpoint_dir, f"{MODEL_NAME}.0.{cur_nimg}.mdlus")
        if not os.path.exists(model_file):
            raise FileNotFoundError(
                f"Training checkpoint is at step {cur_nimg} but {model_file} does not exist."
            )
        load_checkpoint(path=checkpoint_dir, models=model, epoch=cur_nimg)

    if dist.world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[dist.local_rank],
            broadcast_buffers=True,
            output_device=dist.device,
            find_unused_parameters=True,
            bucket_cap_mb=35,
            gradient_as_bucket_view=True,
            static_graph=True,
        )
    if perf.torch_compile:
        model = torch.compile(model)

    num_accumulation_rounds = compute_num_accumulation_rounds(
        hp.total_batch_size, batch_size_per_gpu, dist.world_size
    )
    log0(f"Using {num_accumulation_rounds} gradient accumulation rounds")

    loss_fn = FlowLossXPredVLossNaNFlow(state_counts, cfg.training.discrete_nan_flow.loss_weight)
    nan_flow_loss_weight = loss_fn.loss_weight
    loss_channel_names = info.output_channels() + [f"nan_ce/{c}" for c in info.modis_l2_channels]

    optimizer = torch.optim.Adam(
        params=[{"params": model.parameters(), "lr": hp.lr, "base_lr": hp.lr}],
        lr=hp.lr,
        betas=[0.9, 0.999],
        eps=1e-8,
        fused=True,
    )
    if dist.world_size > 1:
        torch.distributed.barrier()
    try:
        load_checkpoint(path=checkpoint_dir, optimizer=optimizer, device=dist.device)
    except Exception:
        pass
    optimizer.param_groups[0]["base_lr"] = hp.lr

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    log0(f"Training for {hp.training_duration} images...")
    done = False
    start_time = time.time()
    start_nimg = cur_nimg
    average_loss_running_mean = 0
    n_average_loss_running_mean = 1
    mark_dynamic_compact = perf.torch_compile
    recycle_nimg = perf.dataloader_recycle_nimg
    next_recycle_nimg = (cur_nimg // recycle_nimg + 1) * recycle_nimg if recycle_nimg > 0 else None

    def autocast():
        return torch.autocast(dist.device.type, dtype=amp_dtype, enabled=enable_amp)

    while not done:
        if next_recycle_nimg is not None and cur_nimg >= next_recycle_nimg:
            log0(f"Restarting training dataloader workers at {cur_nimg} images")
            shutdown_data_iterator(dataset_iterator)
            # start_idx=cur_nimg continues the sample stream as a resume would.
            dataset_iterator = make_data_iterator(
                dataset, start_idx=cur_nimg, stratified=stratified, **iterator_kwargs
            )
            next_recycle_nimg = (cur_nimg // recycle_nimg + 1) * recycle_nimg

        tick_start_nimg = cur_nimg
        tick_start_time = time.time()

        # Compute and accumulate gradients.
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0
        channel_loss_accum = torch.zeros(len(loss_channel_names), device=dist.device)
        nan_flow_loss_accum = torch.zeros(1, device=dist.device)
        for _ in range(num_accumulation_rounds):
            batch = prepare_batch(next(dataset_iterator), n_out, info.crop_size, dist.device)
            if mark_dynamic_compact:
                torch._dynamo.mark_dynamic(batch.compact_representative, 1)
                mark_dynamic_compact = False
            with autocast():
                loss = loss_fn(
                    model, batch.img_clean, batch.img_lr, batch.nan_states, **batch.net_kwargs
                )
            channel_loss_accum += loss.detach().nanmean(dim=[0, 2, 3]) / num_accumulation_rounds
            # Weighted NaN cross-entropy part of the loss (never NaN).
            nan_flow_loss_accum += (
                loss.detach()[:, n_out:].sum() / batch_size_per_gpu / num_accumulation_rounds
            )
            if hp.loss_filter_nans:
                loss = loss[~torch.isnan(loss)]
            # As in corrdiff, every round's loss is backpropagated unscaled.
            loss = loss.sum() / batch_size_per_gpu
            loss_accum += loss / num_accumulation_rounds
            loss.backward()

        loss_sum = torch.tensor([loss_accum], device=dist.device)
        if dist.world_size > 1:
            torch.distributed.barrier()
            torch.distributed.all_reduce(loss_sum, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(channel_loss_accum, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(nan_flow_loss_accum, op=torch.distributed.ReduceOp.SUM)
        average_loss = (loss_sum / dist.world_size).cpu().item()
        channel_loss_avg = (channel_loss_accum / dist.world_size).cpu()

        average_loss_running_mean += (
            average_loss - average_loss_running_mean
        ) / n_average_loss_running_mean
        n_average_loss_running_mean += 1

        if dist.rank == 0:
            nan_flow_loss = (nan_flow_loss_accum / dist.world_size).item()
            log_metrics(
                {
                    "training_loss": average_loss,
                    "training_loss_running_mean": average_loss_running_mean,
                    **{
                        f"channel_loss/{name}": channel_loss_avg[i].item()
                        for i, name in enumerate(loss_channel_names)
                    },
                    # training_loss = continuous_loss + nan_flow_loss,
                    # nan_flow_loss = loss_weight * nan_flow_ce
                    "nan_flow_loss": nan_flow_loss,
                    "nan_flow_ce": nan_flow_loss / nan_flow_loss_weight,
                    "continuous_loss": average_loss - nan_flow_loss,
                },
                cur_nimg,
            )

        if is_time_for_periodic_task(
            cur_nimg, io.print_progress_freq, done, hp.total_batch_size, dist.rank, rank_0_only=True
        ):
            average_loss_running_mean = 0
            n_average_loss_running_mean = 1

        # Update weights.
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * wsd_lr_factor(
                cur_nimg, hp.lr_rampup, cooldown_start, hp.training_duration
            )
        current_lr = optimizer.param_groups[0]["lr"]
        if dist.rank == 0:
            log_metrics({"learning_rate": current_lr}, cur_nimg)
        handle_and_clip_gradients(model, grad_clip_threshold=hp.grad_clip_threshold)
        optimizer.step()

        cur_nimg += hp.total_batch_size
        done = cur_nimg >= hp.training_duration

        # Validation loss. As in corrdiff, the model stays in train mode
        # (encoder dropout active) and the crops draw from the global RNG.
        if valid_iterator is not None and is_time_for_periodic_task(
            cur_nimg, io.validation_freq, done, hp.total_batch_size, dist.rank
        ):
            valid_loss_accum = 0
            valid_nan_flow_loss_accum = 0
            with torch.no_grad():
                for _ in range(io.validation_steps):
                    vb = prepare_batch(next(valid_iterator), n_out, info.crop_size, dist.device)
                    with autocast():
                        loss_valid = loss_fn(
                            model, vb.img_clean, vb.img_lr, vb.nan_states, **vb.net_kwargs
                        )
                    valid_nan_flow_loss_accum += (
                        loss_valid[:, n_out:].sum() / batch_size_per_gpu
                    ).cpu().item() / io.validation_steps
                    if hp.loss_filter_nans:
                        loss_valid = loss_valid[~torch.isnan(loss_valid)]
                    valid_loss_accum += (
                        loss_valid.sum() / batch_size_per_gpu
                    ).cpu().item() / io.validation_steps
                valid_sums = torch.tensor(
                    [valid_loss_accum, valid_nan_flow_loss_accum], device=dist.device
                )
                if dist.world_size > 1:
                    torch.distributed.barrier()
                    torch.distributed.all_reduce(valid_sums, op=torch.distributed.ReduceOp.SUM)
                average_valid_loss, valid_nan_flow_loss = (valid_sums / dist.world_size).tolist()
            if dist.rank == 0:
                log0(f"samples {cur_nimg} validation_loss {average_valid_loss:.4f}")
                log_metrics(
                    {
                        "validation_loss": average_valid_loss,
                        "validation_nan_flow_loss": valid_nan_flow_loss,
                        "validation_nan_flow_ce": valid_nan_flow_loss / nan_flow_loss_weight,
                        "validation_continuous_loss": average_valid_loss - valid_nan_flow_loss,
                    },
                    cur_nimg,
                )

        if is_time_for_periodic_task(
            cur_nimg, io.print_progress_freq, done, hp.total_batch_size, dist.rank, rank_0_only=True
        ):
            tick_end_time = time.time()
            fields = [
                f"samples {cur_nimg:<9.1f}",
                f"training_loss {average_loss:<7.2f}",
                f"training_loss_running_mean {average_loss_running_mean:<7.2f}",
                f"learning_rate {current_lr:<7.8f}",
                f"total_sec {(tick_end_time - start_time):<7.1f}",
                f"sec_per_tick {(tick_end_time - tick_start_time):<7.1f}",
                f"sec_per_sample {((tick_end_time - tick_start_time) / (cur_nimg - tick_start_nimg)):<7.2f}",
                f"cpu_mem_gb {(psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}",
            ]
            if torch.cuda.is_available():
                fields.append(
                    f"peak_gpu_mem_gb {(torch.cuda.max_memory_allocated(dist.device) / 2**30):<6.2f}"
                )
                torch.cuda.reset_peak_memory_stats()
            log0(" ".join(fields))

        # Checkpoints: constant-LR ones up to and always at the cooldown
        # start, none during the cooldown, and the final one in the
        # cooldown directory.
        if dist.world_size > 1:
            torch.distributed.barrier()
        periodic_save = is_time_for_periodic_task(
            cur_nimg,
            io.save_checkpoint_freq,
            done,
            hp.total_batch_size,
            dist.rank,
            rank_0_only=True,
        )
        kind = wsd_checkpoint_kind(cur_nimg, cooldown_start, done, periodic_save)
        if dist.rank == 0 and kind is not None:
            save_dir = final_cooldown_dir if kind == "cooldown" else checkpoint_dir
            if kind == "cooldown":
                os.makedirs(save_dir, exist_ok=True)
                save_run_files(cfg, info, save_dir, "config.yaml")
            save_checkpoint(path=save_dir, models=model, optimizer=optimizer, epoch=cur_nimg)
            if kind == "cooldown":
                write_cooldown_marker(
                    save_dir,
                    {
                        "lr_schedule": "wsd",
                        "cooldown_shape": "1-sqrt",
                        "lr_cooldown_fraction": hp.lr_cooldown_fraction,
                        "cooldown_start_nimg": cooldown_start,
                        "training_duration": hp.training_duration,
                        "final_nimg": cur_nimg,
                        "resumed_from_nimg": start_nimg,
                    },
                )
            elif io.save_n_recent_checkpoints > 0:
                # Keep only the recent n constant-LR checkpoints (protected
                # ones are always kept).
                prune_checkpoints(checkpoint_dir, io.save_n_recent_checkpoints)

    shutdown_data_iterator(dataset_iterator)
    if valid_iterator is not None:
        shutdown_data_iterator(valid_iterator)
    if use_wandb:
        wandb.finish()
    log0("Training completed.")
