"""Wu et al. (2025) marine low-cloud morphology classifier.

Reimplementation of the model construction and input preprocessing of

    Wu, Y., et al. (2025): A global classification dataset of daytime and
    nighttime marine low-cloud mesoscale morphology based on deep-learning
    methods, Earth Syst. Sci. Data, 17, 3243-3258,
    https://doi.org/10.5194/essd-17-3243-2025

Reference code: https://github.com/YuanyuanWu-NJU/Cloud-morphology-dataset
(Model_judge/judge.py and Model_judge/mytorchutils.py). The pretrained
weights (64epochs_accuracy0.91456.pth, CC-BY-4.0 via Zenodo
10.5281/zenodo.15776240) are loaded as-is (downloaded from Zenodo on first use
by :func:`fetch_weights`); the preprocessing is reimplemented here because the
upstream repository carries no code license.

Input scenes are 128x128 pixels at ~1 km resolution with 4 channels built
from MODIS thermal-IR radiances and cloud optical thickness:

    0: BT(12.0um, band 32) - BT(10.8um, band 31)
    1: BT(10.8um, band 31) - BT(8.7um, band 29), gamma 2 (sqrt after norm)
    2: BT(10.8um, band 31)
    3: COT

Each channel is min-max normalized **per scene** (mytorchutils.file_reading).
Note: upstream builds the COT channel from the TIR-CNN retrieval of
Wang et al. (2022), not from MYD06. We feed MYD06 COT (NaN -> 0) instead;
the per-scene normalization limits the impact of the different calibration.
"""

import hashlib
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Zenodo archive of the upstream repository (CC-BY-4.0) holding the weights.
ZENODO_URL = (
    "https://zenodo.org/api/records/15776241/files/"
    "YuanyuanWu-NJU/Cloud-morphology-dataset-cloud.zip/content"
)
ZENODO_MD5 = "c7b7780cbf1ea3a0e335c84ad840b778"
WEIGHTS_NAME = "64epochs_accuracy0.91456.pth"
WEIGHTS_SHA256 = "f8c97e3a1a7929b7e734801b8aeaf68651f5e7e5f8ba69c7ccb00daeefa295a8"

# Class order fixed by Model_judge/judge.py (indices 0..5).
CLASS_NAMES = [
    "solid_stratus",
    "closed_mcc",
    "open_mcc",
    "disorganized_mcc",
    "clustered_cumulus",
    "suppressed_cumulus",
]

# Wavelengths (um) hardcoded in mytorchutils.file_reading for bands 29/31/32.
WAVELENGTHS_UM = {"29": 8.7, "31": 10.8, "32": 12.0}

SCENE_SIZE = 128


def build_model() -> nn.Module:
    """Recreate the modified resnet50d from Model_judge/judge.py."""
    import timm

    model = timm.create_model("resnet50d", pretrained=False)
    # Upstream replaces the whole 3-conv deep stem with a single 7x7 conv
    # taking 4 input channels; the checkpoint was trained in this shape.
    model.conv1 = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(2048, 6)
    return model


def _digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_weights(cache_dir: str | Path | None = None) -> Path:
    """Path of the pretrained weights, downloaded from Zenodo (~90 MB archive)
    into ``cache_dir`` (default ``~/.cache/cloudflow/wu2025``) on first use and
    verified by checksum."""
    cache_dir = Path(cache_dir or Path.home() / ".cache" / "cloudflow" / "wu2025")
    target = cache_dir / WEIGHTS_NAME
    if target.exists() and _digest(target, "sha256") == WEIGHTS_SHA256:
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
        archive = Path(tmp) / "archive.zip"
        print(f"Downloading the Wu et al. (2025) classifier weights from {ZENODO_URL}")
        urllib.request.urlretrieve(ZENODO_URL, archive)
        if _digest(archive, "md5") != ZENODO_MD5:
            raise RuntimeError(f"Checksum mismatch of the archive downloaded from {ZENODO_URL}")
        with zipfile.ZipFile(archive) as zf:
            members = [n for n in zf.namelist() if n.endswith(f"/Model_judge/{WEIGHTS_NAME}")]
            if len(members) != 1:
                raise RuntimeError(f"{WEIGHTS_NAME} not found in the Zenodo archive")
            extracted = Path(tmp) / WEIGHTS_NAME
            with zf.open(members[0]) as src, open(extracted, "wb") as dst:
                dst.write(src.read())
        if _digest(extracted, "sha256") != WEIGHTS_SHA256:
            raise RuntimeError(f"Checksum mismatch of {WEIGHTS_NAME}")
        os.replace(extracted, target)
    return target


def load_model(checkpoint_path: str | None = None, device: str = "cpu") -> nn.Module:
    """The classifier with the pretrained weights at ``checkpoint_path``
    (default: :func:`fetch_weights`)."""
    if checkpoint_path is None:
        checkpoint_path = fetch_weights()
    model = build_model()
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def radiance_to_bt(radiance: np.ndarray, wavelength_um: float) -> np.ndarray:
    """Planck inversion exactly as mytorchutils.func_CAL_BT.

    Expects spectral radiance in W m-2 um-1 sr-1 (MODIS L1B convention,
    matching the `Rad` variable of our tiles).
    """
    const1 = (1.19107 * 10**8) / (wavelength_um**5.0)
    const2 = (1.43883 * 10**4) / wavelength_um
    with np.errstate(divide="ignore", invalid="ignore"):
        return const2 / np.log(1 + const1 / radiance)


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = np.nanmin(x), np.nanmax(x)
    if lo == hi:
        return x.copy()
    return (x - lo) / (hi - lo)


def make_channels(
    rad29: np.ndarray,
    rad31: np.ndarray,
    rad32: np.ndarray,
    cot: np.ndarray,
    cot_nan_fill: float = 0.0,
) -> np.ndarray:
    """Build the (4, H, W) input exactly as mytorchutils.file_reading.

    `cot` may contain NaN for clear/ice pixels (MYD06); upstream's TIR-CNN
    COT is gap-free, so we fill NaN with `cot_nan_fill` (COT=0 for clear sky)
    before the per-scene min-max normalization.
    """
    bt29 = radiance_to_bt(rad29, WAVELENGTHS_UM["29"])
    bt31 = radiance_to_bt(rad31, WAVELENGTHS_UM["31"])
    bt32 = radiance_to_bt(rad32, WAVELENGTHS_UM["32"])

    median_bt31 = np.nanmedian(bt31)
    if not (150 < median_bt31 < 350):
        raise ValueError(
            f"Median BT(10.8um) = {median_bt31:.1f} K outside 150-350 K; "
            "radiance units are probably not W m-2 um-1 sr-1."
        )

    r = _minmax(bt32 - bt31)
    g = np.power(_minmax(bt31 - bt29), 1 / 2)  # gamma 2
    b = _minmax(bt31)
    cot = np.nan_to_num(cot, nan=cot_nan_fill)
    cot = _minmax(cot)

    return np.stack([r, g, b, cot], axis=0)


def extract_scenes(array: np.ndarray, mode: str = "center") -> np.ndarray:
    """Cut 128x128 scenes out of a (..., H, W) array without resampling.

    mode="center": single centered crop -> (1, ..., 128, 128)
    mode="quadrants": 2x2 non-overlapping crops -> (4, ..., 128, 128)
    """
    h, w = array.shape[-2:]
    if h < SCENE_SIZE or w < SCENE_SIZE:
        raise ValueError(f"Tile of shape {(h, w)} is smaller than {SCENE_SIZE}.")
    if mode == "center":
        y0, x0 = (h - SCENE_SIZE) // 2, (w - SCENE_SIZE) // 2
        offsets = [(y0, x0)]
    elif mode == "quadrants":
        if h < 2 * SCENE_SIZE or w < 2 * SCENE_SIZE:
            raise ValueError(f"Tile of shape {(h, w)} too small for quadrants.")
        offsets = [
            (0, 0),
            (0, w - SCENE_SIZE),
            (h - SCENE_SIZE, 0),
            (h - SCENE_SIZE, w - SCENE_SIZE),
        ]
    else:
        raise ValueError(f"Unknown scene mode: {mode}")
    return np.stack(
        [array[..., y0 : y0 + SCENE_SIZE, x0 : x0 + SCENE_SIZE] for y0, x0 in offsets],
        axis=0,
    )


def scene_offsets(shape, mode: str = "center"):
    """(y0, x0) offsets of the scenes returned by extract_scenes."""
    h, w = shape
    if mode == "center":
        return [((h - SCENE_SIZE) // 2, (w - SCENE_SIZE) // 2)]
    return [
        (0, 0),
        (0, w - SCENE_SIZE),
        (h - SCENE_SIZE, 0),
        (h - SCENE_SIZE, w - SCENE_SIZE),
    ]


@torch.no_grad()
def predict_batch(model: nn.Module, batch: torch.Tensor) -> tuple:
    """Softmax probabilities, predicted class and confidence for a batch."""
    device = next(model.parameters()).device
    logits = model(batch.to(torch.float32).to(device))
    probs = torch.softmax(logits, dim=1).cpu()
    conf, cat = torch.max(probs, dim=1)
    return probs.numpy(), cat.numpy(), conf.numpy()
