"""Generation of ensembles on a tile dataset (port of corrdiff's ``generate_flow.py``).

For every tile (in dataset order, or the order of a tile list) one crop is
drawn per batch, ``num_ensembles`` samples are generated with the joint Euler
sampler, and truth, prediction and conditioning are written to a NetCDF file
(:mod:`cloudflow.generation.writer`). The crop offsets and sampler noise of
each batch are seeded from ``(crop_seed, batch_idx)`` and
``(noise_seed, batch_idx)``, so reruns and resumed runs reproduce the same
samples for the same ``batch_size``. An existing output file is resumed after
its last completed batch.
"""

import contextlib
import logging
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch
import yaml
from omegaconf import DictConfig, OmegaConf

from ..api import generate_samples
from ..checkpoint import HF_PREFIX, DataInfo, load_model
from ..data import TileDataset, prepare_batch
from ..flow import apply_nan_states
from ..normalization import CAMS_TRANSFORMS
from ..training.checkpoints import PROTECTED_FILENAME, protect_checkpoint
from ..training.schedule import (
    COOLDOWN_MARKER,
    find_generation_checkpoint,
    latest_trunk_checkpoint,
)
from .point_latents import PointLatents, point_latents_to_pixels, read_tile_ixs
from .writer import SamplesNetCDFWriter, write_projection, write_z_atmos

logger = logging.getLogger("cloudflow.generate")

# Settings that must not change when resuming an output file.
RESUME_ATTRS = ("z_atmos_override_path", "tile_ixs_path", "noise_seed", "crop_seed", "num_steps")


def resolve_checkpoint(ckpt: str, use_cooldown: bool = True) -> str:
    """The ``.mdlus`` file (or ``hf://`` repo) to generate with.

    ``ckpt`` may be a ``.mdlus`` file, a cooldown directory (its final
    checkpoint), a run's checkpoint directory (the final checkpoint of its
    latest finished cooldown with ``use_cooldown``, else its latest
    constant-LR checkpoint) or an ``hf://`` repo.
    """
    if ckpt.startswith(HF_PREFIX):
        return ckpt
    path = Path(ckpt)
    if path.is_file():
        return str(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint {ckpt} does not exist")
    if (path / COOLDOWN_MARKER).exists():
        return latest_trunk_checkpoint(str(path))
    return find_generation_checkpoint(str(path), use_cooldown)


def batch_noise_seed(noise_seed: int, batch_idx: int) -> int:
    """Torch seed of the sampler noise of one batch, independent of earlier
    batches so reruns and resumes draw the same noise for the same batch_size."""
    return int(np.random.SeedSequence([noise_seed, batch_idx]).generate_state(1)[0])


def crop_offset_for_batch(crop_seed: int, batch_idx: int, h: int, w: int, crop_size: int):
    """Seeded (row, column) crop offset shared by all tiles of a batch."""
    rng = np.random.default_rng([crop_seed, batch_idx])
    i = int(rng.integers(0, h - crop_size + 1))
    j = int(rng.integers(0, w - crop_size + 1))
    return i, j


def _normalization(dataset: TileDataset, info: DataInfo):
    """Per-channel normalization constants written to the output file."""
    l2 = info.modis_l2_channels
    out_min = list(dataset.modis_stats["min"]) + [dataset.l2_bounds[c].min for c in l2]
    out_max = list(dataset.modis_stats["max"]) + [dataset.l2_bounds[c].max for c in l2]
    in_mean = list(dataset.era5_stats["mean"])
    in_std = list(dataset.era5_stats["std"])
    transform = ["none"] * len(in_mean)
    if info.cams_variables:
        in_mean += list(dataset.cams_stats["mean"])
        in_std += list(dataset.cams_stats["std"])
        transform += [CAMS_TRANSFORMS[v] for v in info.cams_variables]
    return out_min, out_max, in_mean, in_std, transform


def _attr(f, name):
    value = getattr(f, name, None)
    return value.item() if isinstance(value, np.generic) else value


def generate(cfg: DictConfig) -> None:
    gen, io, perf = cfg.generation, cfg.generation.io, cfg.generation.perf
    device = torch.device(perf.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"Using device: {device}")

    ckpt_path = resolve_checkpoint(str(io.ckpt), io.get("use_cooldown_checkpoint", True))
    if not ckpt_path.startswith(HF_PREFIX):
        # Protect the checkpoint from training-time pruning.
        try:
            if protect_checkpoint(ckpt_path):
                logger.info(
                    f"Marked {ckpt_path} as protected in "
                    f"{Path(ckpt_path).parent / PROTECTED_FILENAME}"
                )
        except OSError as e:
            logger.warning(f"Could not mark {ckpt_path} as protected: {e}")
    logger.info(f"Loading flow model from {ckpt_path}")
    net, info = load_model(ckpt_path, device=device)

    ds_cfg = cfg.dataset
    dataset = TileDataset(
        ds_cfg.data_dir,
        info,
        max_unique_era5=ds_cfg.max_unique_era5,
        modis_stats_path=ds_cfg.modis_stats_path,
        era5_stats_path=ds_cfg.era5_stats_path,
        cams_stats_path=ds_cfg.cams_stats_path,
        l2_stats_path=ds_cfg.l2_stats_path,
    )

    # Precomputed per-point latents replacing the z_atmos encoder and/or a
    # list of tiles to generate on. Both restrict the dataset to the file's
    # tiles in the file's order, so sample s is tile tile_ixs[s].
    override_path = gen.get("z_atmos_override_path")
    tile_ixs_path = gen.get("tile_ixs_path")
    point_latents = subset = None
    if override_path is not None:
        point_latents = PointLatents(override_path)
        subset = point_latents.tile_ixs
        n_latent = net.multi_head_attention.proj.out_channels
        if point_latents.n_channels != n_latent:
            raise ValueError(
                f"{override_path} has {point_latents.n_channels} latent channels, "
                f"the model's z_atmos has {n_latent}"
            )
        logger.info(
            f"Replacing the z_atmos encoder by the latents of {override_path} ({len(subset)} tiles)"
        )
    if tile_ixs_path is not None:
        file_ixs = read_tile_ixs(tile_ixs_path)
        if subset is not None and not np.array_equal(file_ixs, subset):
            raise ValueError(
                f"tile_ixs_path ({tile_ixs_path}) and z_atmos_override_path "
                f"({override_path}) list different tiles"
            )
        subset = file_ixs
    if subset is not None:
        source_dir = (point_latents.attrs if point_latents else {}).get("data_dir")
        if source_dir and Path(source_dir).resolve() != Path(ds_cfg.data_dir).resolve():
            raise ValueError(
                f"Latents were computed for data_dir {source_dir}, but dataset.data_dir "
                f"is {ds_cfg.data_dir}"
            )
        missing = sorted(set(subset.tolist()) - set(dataset.valid_ixs))
        if missing:
            raise ValueError(
                f"{len(missing)} listed tiles are not valid tiles of {ds_cfg.data_dir}: "
                f"{missing[:10]}"
            )
        dataset.valid_ixs = [int(i) for i in subset]
        logger.info(f"Generating on the {len(dataset.valid_ixs)} listed tiles")

    capture = bool(gen.capture_z_atmos)
    if capture:
        net.capture_z_atmos = True
        press_levels = net.press_levels.cpu().numpy()
        num_heads = net.multi_head_attention.num_heads
        latent_dim = net.multi_head_attention.latent_dim
        proj_layer = net.multi_head_attention.proj
        logger.info("Capturing z_atmos embeddings and attention weights")
    if perf.torch_compile:
        net = torch.compile(net)

    crop_size = int(gen.crop_size or info.crop_size)
    crop_seed = gen.get("crop_seed")
    noise_seed = gen.get("noise_seed")
    crop_seed = None if crop_seed is None else int(crop_seed)
    noise_seed = None if noise_seed is None else int(noise_seed)
    batch_size = int(gen.batch_size)
    num_steps = int(gen.num_steps)
    num_ensembles = int(gen.num_ensembles)
    num_generations = int(gen.num_generations or len(dataset))
    num_generations = min(num_generations, len(dataset))
    n_out = len(info.output_channels())
    n_compact = info.n_input_channels - len(info.metadata_channels)
    input_names = [c["name"] for c in info.input_channels()]
    output_path = str(io.output_filename)
    logger.info(
        f"Generating {num_generations} samples with {num_ensembles} ensemble members, "
        f"{num_steps} Euler steps, crop {crop_size}, crop_seed={crop_seed}, "
        f"noise_seed={noise_seed}"
    )

    run_attrs = {
        "z_atmos_override_path": override_path,
        "tile_ixs_path": tile_ixs_path,
        "noise_seed": noise_seed,
        "crop_seed": crop_seed,
        "num_steps": num_steps,
    }
    resume_from = 0
    if Path(output_path).exists() and not io.overwrite:
        try:
            f = nc.Dataset(output_path, "a")
        except OSError as e:
            raise RuntimeError(
                f"Existing output file {output_path} could not be opened for resuming ({e}). "
                f"Set generation.io.overwrite=true to regenerate from scratch."
            ) from e
        writer = SamplesNetCDFWriter.attach(f)
        resume_from = int(getattr(f, "samples_completed", 0))
        problems = []
        if (len(f.dimensions["y"]), len(f.dimensions["x"])) != (crop_size, crop_size):
            problems.append("image shape")
        if len(f.dimensions["ensemble"]) not in (0, num_ensembles):
            problems.append("num_ensembles")
        if writer.n_compact_input != n_compact or writer.input_channels != input_names:
            problems.append("input channels")
        if writer.output_channels != info.output_channels():
            problems.append("output channels")
        if resume_from > 0:
            problems += [a for a in RESUME_ATTRS if _attr(f, a) != run_attrs[a]]
        if problems:
            f.close()
            raise RuntimeError(
                f"Cannot resume {output_path}: {', '.join(problems)} differ from the current "
                f"run. Set generation.io.overwrite=true or use another output_filename."
            )
        logger.info(f"Resuming {output_path}: {resume_from}/{num_generations} samples done")
    else:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        f = nc.Dataset(output_path, "w")
        writer = SamplesNetCDFWriter(
            f,
            image_shape=(crop_size, crop_size),
            input_channels=input_names,
            output_channels=info.output_channels(),
            n_compact_input=n_compact,
            max_compact_spatial=dataset.max_unique_era5,
            complevel=int(io.complevel),
        )
        writer.write_normalization(*_normalization(dataset, info))
    f.cfg = OmegaConf.to_yaml(cfg)
    f.data_info = yaml.safe_dump(info.to_dict(), sort_keys=False)
    f.checkpoint = ckpt_path
    for name, value in run_attrs.items():
        if value is not None:
            setattr(f, name, value)
        elif name in f.ncattrs():
            f.delncattr(name)
    if point_latents is not None:
        for key, value in point_latents.attrs.items():
            setattr(f, f"z_atmos_override_{key}", value)
    if capture:
        write_projection(f, proj_layer)

    data_loader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        pin_memory=True,
        shuffle=False,
        num_workers=perf.num_workers,
    )

    with contextlib.closing(f), torch.no_grad():
        for batch_idx, raw in enumerate(data_loader):
            sample_start = batch_idx * batch_size
            if sample_start >= num_generations:
                break
            if sample_start + batch_size <= resume_from:
                continue  # all samples of this batch are in the file

            H, W = raw["target"].shape[-2:]
            offset = (
                None
                if crop_seed is None
                else crop_offset_for_batch(crop_seed, batch_idx, H, W, crop_size)
            )
            b = prepare_batch(raw, n_out, crop_size, device, crop_offset=offset)
            truth = apply_nan_states(b.img_clean, b.nan_states)
            actual_batch = truth.shape[0]

            net_kwargs = {
                k: v.repeat_interleave(num_ensembles, dim=0) for k, v in b.net_kwargs.items()
            }
            y_lr = b.img_lr.repeat_interleave(num_ensembles, dim=0)
            if point_latents is not None:
                batch_tiles = dataset.valid_ixs[sample_start : sample_start + actual_batch]
                tile_latents = [point_latents.get(ix) for ix in batch_tiles]
                # The full-tile mapping references every ERA5 cell of the
                # tile, so its range must equal the stored point count.
                n_ref = (raw["era52modis"].amax(dim=1) + 1).tolist()
                for ix, z_tile, n in zip(batch_tiles, tile_latents, n_ref, strict=True):
                    if z_tile.shape[0] != n:
                        raise ValueError(
                            f"Tile {ix}: {override_path} has {z_tile.shape[0]} points, the "
                            f"tile's ERA5 mapping has {n}"
                        )
                z_override = point_latents_to_pixels(
                    tile_latents, b.era52modis, crop_size, crop_size
                )
                net_kwargs["z_atmos_override"] = z_override.repeat_interleave(num_ensembles, dim=0)
            if noise_seed is not None:
                torch.manual_seed(batch_noise_seed(noise_seed, batch_idx))

            logger.info(
                f"Generating batch {batch_idx + 1}, samples {sample_start + 1}-"
                f"{min(sample_start + actual_batch, num_generations)}/{num_generations}"
            )
            image_out, _ = generate_samples(net, y_lr, info, num_steps, **net_kwargs)

            image_out = image_out.cpu().numpy()
            truth = truth.cpu().numpy()
            inputs = b.img_lr.cpu().numpy()
            rep = b.compact_representative.cpu().numpy()
            inv = b.compact_inverse.cpu().numpy()
            for k in range(actual_batch):
                sample_idx = sample_start + k
                if sample_idx >= num_generations:
                    break
                n_unique = int(inv[k].max()) + 1
                writer.write_sample(
                    sample_idx,
                    time=raw["time"][k],
                    tile_ix=int(raw["tile_ix"][k]),
                    crop_offset=b.crop_offset,
                    truth=truth[k],
                    prediction=image_out[k * num_ensembles : (k + 1) * num_ensembles],
                    inputs=inputs[k],
                    compact_representative=rep[k, :n_unique],
                    compact_inverse=inv[k],
                )
                if capture:
                    # First ensemble member of the last sampler step.
                    member = k * num_ensembles
                    attn = net._attn_weights_cache
                    first = sample_idx == 0
                    write_z_atmos(
                        f,
                        sample_idx,
                        z_compact=net._z_compact_cache[member].cpu().numpy(),
                        compact_inverse=inv[k],
                        max_compact_spatial=dataset.max_unique_era5,
                        attn_weights=None if attn is None else attn[member].cpu().numpy(),
                        complevel=int(io.complevel),
                        pressure_levels=press_levels if first else None,
                        num_heads=num_heads if first else None,
                        latent_dim=latent_dim if first else None,
                    )

            # Commit the batch so an interrupted run leaves a valid file.
            f.samples_completed = min(sample_start + actual_batch, num_generations)
            f.sync()

    logger.info(f"Generation completed. Output saved to {output_path}")
