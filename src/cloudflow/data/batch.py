"""Turn collated :class:`~cloudflow.data.TileDataset` items into model inputs."""

from dataclasses import dataclass

import torch

from ..compact import compute_compact_indices


@dataclass
class Batch:
    """A batch ready for the loss or the sampler.

    Attributes
    ----------
    img_clean
        (B, C_out, H, W) normalized target (L1 bands + filled L2 channels).
    nan_states
        (B, n_l2, H, W) float L2 NaN states of the target.
    img_lr
        (B, C_in, H, W) normalized conditioning at pixel resolution.
    era52modis
        (B, H*W) ERA5 cell of every (cropped) pixel.
    compact_representative, compact_inverse
        Compact ERA5 attention indices (:func:`compute_compact_indices`).
    crop_offset
        (row, column) of the crop's top-left pixel in the tile.
    """

    img_clean: torch.Tensor
    nan_states: torch.Tensor
    img_lr: torch.Tensor
    era52modis: torch.Tensor
    compact_representative: torch.Tensor
    compact_inverse: torch.Tensor
    crop_offset: tuple[int, int]

    @property
    def net_kwargs(self) -> dict:
        return {
            "compact_representative": self.compact_representative,
            "compact_inverse": self.compact_inverse,
        }


def expand_era5(
    era5_compact: torch.Tensor, era52modis: torch.Tensor, h: int, w: int
) -> torch.Tensor:
    """(B, C, max_unique) compact values -> (B, C, h, w) at pixel resolution."""
    b, c, _ = era5_compact.shape
    idx = era52modis.unsqueeze(1).expand(b, c, -1)
    return torch.gather(era5_compact, dim=2, index=idx).reshape(b, c, h, w)


def random_crop_offset(h: int, w: int, crop_size: int) -> tuple[int, int]:
    """Random (row, column) offset of a ``crop_size`` crop of an (h, w) image.

    Draws from torch's global RNG exactly like
    ``torchvision.transforms.RandomCrop.get_params`` (no draw if the crop
    covers the whole image).
    """
    if h < crop_size or w < crop_size:
        raise ValueError(f"Crop size {crop_size} is larger than the image size {(h, w)}")
    if h == crop_size and w == crop_size:
        return 0, 0
    i = torch.randint(0, h - crop_size + 1, size=(1,)).item()
    j = torch.randint(0, w - crop_size + 1, size=(1,)).item()
    return i, j


def prepare_batch(
    batch: dict,
    n_out: int,
    crop_size: int,
    device: torch.device | str,
    crop_offset: tuple[int, int] | None = None,
) -> Batch:
    """Expand, crop and split a collated batch on ``device``.

    All samples of the batch share one crop. The compact ERA5 values are
    expanded to the pixel grid, the per-pixel metadata (if any) appended, the
    crop applied to target, conditioning and ERA5 mapping, and the NaN states
    split off the target.

    Parameters
    ----------
    batch
        Collated :class:`~cloudflow.data.TileDataset` items.
    n_out
        Number of continuous output channels (L1 bands + L2 channels).
    crop_size
        Side length of the square crop.
    device
        Device to place the tensors on.
    crop_offset
        Fixed (row, column) crop offset; ``None`` draws a random one with
        :func:`random_crop_offset`.
    """
    img_clean = batch["target"].to(device).to(torch.float32).contiguous()
    img_lr = batch["era5"].to(device).to(torch.float32).contiguous()
    era52modis = batch["era52modis"].to(device)

    H, W = img_clean.shape[-2:]
    img_lr = expand_era5(img_lr, era52modis, H, W)
    if "metadata" in batch:
        metadata = batch["metadata"].to(device).to(torch.float32).contiguous()
        img_lr = torch.cat([img_lr, metadata], dim=1)

    if crop_offset is None:
        crop_offset = random_crop_offset(H, W, crop_size)
    i, j = crop_offset
    if not (0 <= i <= H - crop_size and 0 <= j <= W - crop_size):
        raise ValueError(f"Crop offset {crop_offset} out of range for {(H, W)} / {crop_size}")
    img_clean = img_clean[:, :, i : i + crop_size, j : j + crop_size]
    img_lr = img_lr[:, :, i : i + crop_size, j : j + crop_size]
    B = era52modis.shape[0]
    era52modis = era52modis.reshape(B, H, W)[:, i : i + crop_size, j : j + crop_size].reshape(B, -1)

    if img_clean.shape[1] <= n_out:
        raise ValueError(
            f"Target has {img_clean.shape[1]} channels; expected {n_out} outputs "
            f"followed by the L2 NaN states."
        )
    compact_rep, compact_inv = compute_compact_indices(era52modis)
    return Batch(
        img_clean=img_clean[:, :n_out],
        nan_states=img_clean[:, n_out:],
        img_lr=img_lr,
        era52modis=era52modis,
        compact_representative=compact_rep,
        compact_inverse=compact_inv,
        crop_offset=(int(i), int(j)),
    )
