"""Classify MODIS tiles or flow samples with the Wu et al. (2025) classifier.

Two input modes:

--tiles-dir: classify preprocessed MODIS tiles ({idx}.nc radiance bands
    29/31/32 + {idx}_clouds.nc cloud_optical_thickness). Writes
    cloud_morphology_predictions.nc into the tiles directory. If a flags file
    from compute_classifiable_flags.py exists it is merged into the output;
    by default only tiles with at least one classifiable scene are run
    (--all-tiles classifies everything).

--samples-nc: classify a samples file of cloudflow-generate or cloudflow
    sample (groups /truth and /prediction). Requires the run to include output
    bands 29/31/32 and the cloud_optical_thickness L2 channel. Channels are
    denormalized with the norm_min/norm_max attributes stored in the file and
    classifiability diagnostics are computed from the truth/predicted L2
    channels themselves. Writes cloud_morphology_samples{suffix}.nc next to
    the input (flow_samples_20000000.nc -> _20000000; a file not named
    flow_samples* gets _<stem>).

Scenes are 128x128 center crops by default (--scene-mode quadrants for 2x2);
per-scene normalization happens after cropping, matching the upstream code.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import tqdm
import xarray as xr
from compute_classifiable_flags import DIAGNOSTICS, scene_diagnostics
from wu2025_model import (
    CLASS_NAMES,
    extract_scenes,
    load_model,
    make_channels,
    predict_batch,
)

from cloudflow.data.tile_layout import iter_tile_files, read_layout, tile_path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TileSceneDataset(torch.utils.data.Dataset):
    """Loads a tile and returns its stacked (scene, 4, 128, 128) inputs."""

    def __init__(self, tiles_dir: Path, tile_indices, scene_mode: str, shard_size):
        self.tiles_dir = Path(tiles_dir)
        self.tile_indices = list(tile_indices)
        self.scene_mode = scene_mode
        self.shard_size = shard_size

    def __len__(self):
        return len(self.tile_indices)

    def __getitem__(self, i):
        tile_ix = self.tile_indices[i]
        with xr.open_dataset(tile_path(self.tiles_dir, tile_ix, "", self.shard_size)) as ds:
            rad = ds.Rad.sel(band=["29", "31", "32"]).values
        with xr.open_dataset(tile_path(self.tiles_dir, tile_ix, "_clouds", self.shard_size)) as ds:
            cot = ds.cloud_optical_thickness.values

        rad_scenes = extract_scenes(rad, self.scene_mode)
        cot_scenes = extract_scenes(cot, self.scene_mode)
        scenes = np.stack(
            [
                make_channels(r[0], r[1], r[2], c)
                for r, c in zip(rad_scenes, cot_scenes, strict=False)
            ]
        )
        return tile_ix, torch.from_numpy(scenes.astype(np.float32))


def predict_tiles(args, model, device):
    tiles_dir = Path(args.tiles_dir)
    shard_size = read_layout(tiles_dir)
    tile_indices = sorted(
        int(p.stem.removesuffix("_clouds")) for p in iter_tile_files(tiles_dir, "*_clouds.nc")
    )
    if args.start_ix is not None or args.end_ix is not None:
        tile_indices = [
            i
            for i in tile_indices
            if (args.start_ix is None or i >= args.start_ix)
            and (args.end_ix is None or i < args.end_ix)
        ]
    logger.info(f"Found {len(tile_indices)} tiles with cloud files")

    flags = None
    flags_path = tiles_dir / args.flags
    if flags_path.exists():
        flags = xr.open_dataset(flags_path)
        if flags.attrs["scene_mode"] != args.scene_mode:
            raise ValueError(
                f"Flags file was computed with scene_mode="
                f"{flags.attrs['scene_mode']}, requested {args.scene_mode}."
            )
        if not args.all_tiles:
            classifiable_tiles = set(
                flags.tile_index.values[flags.classifiable.any("scene").values]
            )
            tile_indices = [i for i in tile_indices if i in classifiable_tiles]
            logger.info(
                f"{len(tile_indices)} tiles with >=1 classifiable scene "
                f"(use --all-tiles to classify everything)"
            )
    elif not args.all_tiles:
        raise FileNotFoundError(
            f"No flags file at {flags_path}; run compute_classifiable_flags.py "
            "first or pass --all-tiles."
        )

    dataset = TileSceneDataset(tiles_dir, tile_indices, args.scene_mode, shard_size)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=lambda items: (
            [ix for ix, _ in items],
            torch.stack([s for _, s in items]),
        ),
    )

    all_probs = []
    for _batch_ixs, scenes in tqdm.tqdm(loader, desc="Predicting"):
        b, s = scenes.shape[:2]
        probs, _, _ = predict_batch(model, scenes.reshape(b * s, *scenes.shape[2:]))
        all_probs.append(probs.reshape(b, s, -1))
    all_probs = np.concatenate(all_probs)

    out = xr.Dataset(
        {
            "probabilities": (["tile", "scene", "class"], all_probs),
            "predicted_class": (["tile", "scene"], all_probs.argmax(-1)),
            "confidence": (["tile", "scene"], all_probs.max(-1)),
        },
        coords={
            "tile_index": ("tile", np.array(tile_indices, dtype=np.int64)),
            "class": ("class", np.arange(len(CLASS_NAMES))),
        },
    )
    if flags is not None:
        # Same sorted tile ordering in both -> copy per-tile flag variables over
        subset = flags.sel(tile=flags.tile_index.isin(tile_indices).values)
        assert (subset.tile_index.values == out.tile_index.values).all()
        for var in subset.data_vars:
            out[var] = (["tile", "scene"], subset[var].values)
    out = _finalize(out, args)
    output_path = tiles_dir / args.output
    out.to_netcdf(output_path)
    logger.info(f"Saved predictions for {len(tile_indices)} tiles to {output_path}")
    _log_class_stats(out)

    if flags is not None and args.start_ix is None and args.end_ix is None:
        _write_labels(out, flags, tiles_dir, args)


def _write_labels(preds, flags, tiles_dir, args):
    """Write a compact per-tile label file covering ALL tiles in the flags
    file: the predicted class where the scene is classifiable, -1 otherwise
    (non-low-cloud scenes and tiles that were not classified).
    """
    n_tiles, n_scenes = flags.classifiable.shape
    labels = np.full((n_tiles, n_scenes), -1, dtype=np.int16)
    confidence = np.full((n_tiles, n_scenes), np.nan, dtype=np.float32)

    rows = {ix: k for k, ix in enumerate(flags.tile_index.values)}
    pred_rows = np.array([rows[ix] for ix in preds.tile_index.values])
    # NaN input pixels yield all-NaN softmax, which argmax would silently
    # turn into class 0 — treat those scenes as not classified.
    classified = preds.classifiable.values.astype(bool) & np.isfinite(preds.confidence.values)
    labels[pred_rows] = np.where(classified, preds.predicted_class.values, -1)
    confidence[pred_rows] = np.where(classified, preds.confidence.values, np.nan)

    dims = ["tile", "scene"]
    if n_scenes == 1:
        labels, confidence, dims = labels[:, 0], confidence[:, 0], ["tile"]
    label_ds = xr.Dataset(
        {"label": (dims, labels), "confidence": (dims, confidence)},
        coords={"tile_index": ("tile", flags.tile_index.values)},
    )
    label_ds = _finalize(label_ds, args)
    label_ds.attrs["label_meaning"] = (
        "-1 = not classified (fails the marine low-cloud filters); 0..5 index into class_name"
    )
    labels_path = tiles_dir / "cloud_morphology_labels.nc"
    label_ds.to_netcdf(labels_path)
    n_labeled = (labels >= 0).sum()
    logger.info(
        f"Saved per-tile labels to {labels_path} "
        f"({n_labeled}/{labels.size} scenes labeled, rest -1)"
    )


def _classify_stack(model, fields, scene_mode, batch_size):
    """Classify a (N, C, H, W) stack of [rad29, rad31, rad32, cot] fields.

    Returns (probs, diagnostics, n_invalid): probs and diagnostics with a
    leading (N, scene) shape, n_invalid the number of scenes that were
    >=50% NaN and marked unclassified (NaN probabilities).
    """
    n = fields.shape[0]
    all_probs, all_diags = [], []
    n_invalid = 0
    for start in range(0, n, batch_size):
        chunk = fields[start : start + batch_size]
        scenes, diags, invalid = [], [], []
        for sample in chunk:
            rad_scenes = extract_scenes(sample[:3], scene_mode)
            aux_scenes = extract_scenes(sample[3:], scene_mode)
            sample_channels = []
            for r, a in zip(rad_scenes, aux_scenes, strict=False):
                # Generated samples can be (mostly) NaN when the flow model
                # failed on a tile; mark such scenes unclassified instead of
                # letting the BT sanity check abort the whole run.
                if np.isnan(r[1]).mean() >= 0.5:
                    invalid.append((len(scenes), len(sample_channels)))
                    sample_channels.append(np.zeros((4,) + r.shape[-2:], dtype=r.dtype))
                else:
                    sample_channels.append(make_channels(r[0], r[1], r[2], a[0]))
            scenes.append(np.stack(sample_channels))
            diags.append(
                [
                    scene_diagnostics(
                        ctt=a[1],
                        cth=a[2],
                        ctp=a[3],
                        cot=a[0],
                        land=np.zeros_like(a[0]),
                    )
                    for a in aux_scenes
                ]
            )
        scenes = np.stack(scenes)  # (B, S, 4, 128, 128)
        b, s = scenes.shape[:2]
        probs, _, _ = predict_batch(
            model, torch.from_numpy(scenes.reshape(b * s, *scenes.shape[2:]))
        )
        probs = probs.reshape(b, s, -1)
        for i, j in invalid:
            probs[i, j] = np.nan
        n_invalid += len(invalid)
        all_probs.append(probs)
        all_diags.append(np.array(diags))
    return np.concatenate(all_probs), np.concatenate(all_diags), n_invalid


def predict_samples(args, model, device):
    input_path = Path(args.samples_nc)
    groups = xr.open_groups(input_path)
    truth_ds, pred_ds = groups["/truth"], groups["/prediction"]
    if groups["/"].attrs.get("units") != "normalized":
        raise ValueError(f"{input_path} is not a cloudflow samples file (units != normalized)")

    channels = list(truth_ds.data_vars)
    required = [f"MODIS_Band_{b}" for b in ("29", "31", "32")] + ["cloud_optical_thickness"]
    missing = [ch for ch in required if ch not in channels]
    if missing:
        raise ValueError(f"Run lacks required channels {missing} (channels: {channels}).")

    def channel_index(name):
        return channels.index(name)

    used = [f"MODIS_Band_{b}" for b in ("29", "31", "32")] + [
        "cloud_optical_thickness",
        "cloud_top_temperature",
        "cloud_top_height",
        "cloud_top_pressure",
    ]
    for ch in used[:4]:
        if ch not in channels:
            raise ValueError(f"Channel {ch} not found in {channels}")
    optional_present = [ch for ch in used[4:] if ch in channels]

    sel = [channel_index(ch) for ch in used[:4]]
    for ch in used[4:]:
        sel.append(channel_index(ch) if ch in channels else channel_index(used[3]))

    def prepare(ds, sample_slice):
        """Denormalized (N_flat, C_used, H, W) array in _classify_stack order
        for the samples in sample_slice; ensemble members (if any) are
        flattened sample-major (flat index = sample * E + member). NaN L2
        pixels (no retrieval) are NaN in the file already."""
        dims = ds[channels[0]].dims
        lead = [d for d in ("sample", "ensemble") if d in dims]
        lead_axes = [dims.index(d) for d in lead]
        if max(lead_axes) >= len(dims) - 2:
            raise ValueError(f"Unexpected dimension order {dims}")
        # Stacking at -3 inserts the channel axis before (H, W), so the
        # sample/ensemble axis positions of dims stay valid.
        full = np.stack(
            [
                ds[ch].isel(sample=sample_slice).values.astype(np.float64)
                * (ds[ch].attrs["norm_max"] - ds[ch].attrs["norm_min"])
                + ds[ch].attrs["norm_min"]
                for ch in channels
            ],
            axis=-3,
        )
        full = np.moveaxis(full, lead_axes, range(len(lead)))
        full = full.reshape(-1, *full.shape[len(lead) :])
        arr = full[:, sel].astype(np.float32)
        # Channels absent from the run get NaN so diagnostics read as missing
        for k, ch in enumerate(used[4:], start=4):
            if ch not in channels:
                arr[:, k] = np.nan
        return arr

    def classify(ds, name, n_per_sample):
        """Classify all samples of ds, sample_chunk_size samples at a time
        (all at once if unset)."""
        n_samples = ds.sizes["sample"]
        chunk = args.sample_chunk_size or n_samples
        if args.sample_chunk_size and (chunk * n_per_sample) % args.batch_size:
            logger.warning(
                f"{name}: sample_chunk_size * {n_per_sample} = "
                f"{chunk * n_per_sample} is not a multiple of batch_size "
                f"{args.batch_size}; GPU batches differ from an unchunked run "
                f"(may change probabilities at floating-point rounding level)"
            )
        starts = range(0, n_samples, chunk)
        probs, diags, n_invalid = [], [], 0
        for start in tqdm.tqdm(starts, desc=name, disable=len(starts) == 1):
            arr = prepare(ds, slice(start, start + chunk))
            p, d, n = _classify_stack(model, arr, args.scene_mode, args.batch_size)
            del arr
            probs.append(p)
            diags.append(d)
            n_invalid += n
        if n_invalid:
            logger.warning(f"{name}: {n_invalid} scenes were >=50% NaN and marked unclassified")
        return np.concatenate(probs), np.concatenate(diags)

    results = {}
    logger.info(f"Classifying truth ({truth_ds.sizes['sample']} samples)")
    results["truth"] = classify(truth_ds, "truth", 1)

    n_ens = pred_ds.sizes["ensemble"]
    n_samples = pred_ds.sizes["sample"]
    logger.info(f"Classifying predictions ({n_ens} ensemble members)")
    results["prediction"] = classify(pred_ds, "prediction", n_ens)

    data_vars = {}
    for source, (probs, diags) in results.items():
        if source == "prediction":
            probs = probs.reshape(n_samples, n_ens, *probs.shape[1:])
            diags = diags.reshape(n_samples, n_ens, *diags.shape[1:])
            lead = ["sample", "ensemble"]
        else:
            lead = ["sample"]
        data_vars[f"{source}_probabilities"] = (lead + ["scene", "class"], probs)
        data_vars[f"{source}_predicted_class"] = (lead + ["scene"], probs.argmax(-1))
        data_vars[f"{source}_confidence"] = (lead + ["scene"], probs.max(-1))
        for k, name in enumerate(DIAGNOSTICS[:-1]):  # skip land_fraction
            data_vars[f"{source}_{name}"] = (lead + ["scene"], diags[..., k])
        # Runs store either cloud_top_height or cloud_top_pressure; the
        # missing variant reads 0, so take the max of both high-cloud proxies.
        high_eff = np.fmax(diags[..., 2], diags[..., 3])
        data_vars[f"{source}_classifiable"] = (
            lead + ["scene"],
            (diags[..., 0] >= args.cf_min)
            & (diags[..., 1] <= args.high_max)
            & (high_eff <= args.high_max),
        )

    out = xr.Dataset(
        data_vars,
        coords={"class": ("class", np.arange(len(CLASS_NAMES)))},
        attrs={
            "source_file": str(input_path),
            "l2_channels_present": " ".join(optional_present),
        },
    )
    out = _finalize(out, args)
    output_path = input_path.parent / args.output
    out.to_netcdf(output_path)
    logger.info(f"Saved sample predictions to {output_path}")


def _finalize(out, args):
    out = out.assign_coords(class_name=("class", np.array(CLASS_NAMES, dtype=object)))
    out.attrs.update(
        checkpoint=str(args.checkpoint),
        scene_mode=args.scene_mode,
        cf_min=args.cf_min,
        high_max=args.high_max,
        reference=(
            "Wu et al. (2025), doi:10.5194/essd-17-3243-2025; weights "
            "CC-BY-4.0, Zenodo 10.5281/zenodo.15776240"
        ),
    )
    return out


def _log_class_stats(out):
    counts = np.bincount(out.predicted_class.values.ravel(), minlength=len(CLASS_NAMES))
    for name, n in zip(CLASS_NAMES, counts, strict=False):
        logger.info(f"  {name}: {n} ({100 * n / max(counts.sum(), 1):.1f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tiles-dir", help="Directory with MODIS tiles")
    source.add_argument("--samples-nc", help="Path to a flow_samples.nc")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to 64epochs_accuracy0.91456.pth (default: downloaded from Zenodo)",
    )
    parser.add_argument("--scene-mode", choices=["center", "quadrants"], default="center")
    parser.add_argument(
        "--flags", default="cloud_morphology_flags.nc", help="Flags filename inside the tiles dir"
    )
    parser.add_argument(
        "--all-tiles", action="store_true", help="Classify tiles regardless of classifiable flag"
    )
    parser.add_argument("--cf-min", type=float, default=0.01)
    parser.add_argument("--high-max", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--sample-chunk-size",
        type=int,
        default=None,
        help=(
            "--samples-nc only: read, denormalize and classify this many "
            "samples (with all their ensemble members) at a time instead of "
            "loading the whole truth/prediction groups into memory. Choose "
            "it so that chunk * n_ensemble is a multiple of --batch-size to "
            "keep the GPU batches identical to an unchunked run."
        ),
    )
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--start-ix", type=int, default=None)
    parser.add_argument("--end-ix", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.sample_chunk_size is not None and args.sample_chunk_size < 1:
        parser.error("--sample-chunk-size must be >= 1")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    model = load_model(args.checkpoint, device=device)

    if args.tiles_dir:
        args.output = args.output or "cloud_morphology_predictions.nc"
        predict_tiles(args, model, device)
    else:
        # flow_samples_20000000.nc -> cloud_morphology_samples_20000000.nc.
        stem = Path(args.samples_nc).stem
        suffix = (
            stem.removeprefix("flow_samples") if stem.startswith("flow_samples") else f"_{stem}"
        )
        args.output = args.output or f"cloud_morphology_samples{suffix}.nc"
        predict_samples(args, model, device)


if __name__ == "__main__":
    main()
