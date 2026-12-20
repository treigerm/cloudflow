"""Warmup-stable-decay (WSD) learning rate schedule and the cooldown checkpoint layout.

The learning rate ramps up linearly over ``lr_rampup`` samples, stays
constant, and cools down to 0 with a 1-sqrt shape over the last
``lr_cooldown_fraction`` of ``training_duration`` (as in arXiv:2603.25687,
following Hägele et al. 2024).

Constant-LR ("trunk") checkpoints are saved in the checkpoint directory,
including a forced save at the cooldown start; none are saved during the
cooldown, so the last trunk checkpoint is the pre-cooldown one. The final
checkpoint is saved in ``<checkpoint_dir>/cooldown_<training_duration>/``,
together with ``config.yaml``, ``data_info.yaml`` and a ``cooldown.json``
marker written last. Resuming always starts from the latest trunk checkpoint,
so a run is extended by increasing ``training_duration``: it continues at the
constant LR from the previous pre-cooldown checkpoint and cools down again at
the new end.
"""

import glob
import json
import logging
import math
import os
import re

COOLDOWN_DIR_PREFIX = "cooldown_"
COOLDOWN_MARKER = "cooldown.json"

logger = logging.getLogger(__name__)


def cooldown_start_nimg(
    training_duration: int, lr_cooldown_fraction: float, total_batch_size: int, lr_rampup: int
) -> int:
    """First sample count of the cooldown.

    ``training_duration * (1 - lr_cooldown_fraction)``, rounded up to a
    multiple of ``total_batch_size`` so that the pre-cooldown checkpoint is
    saved exactly at the cooldown start.
    """
    if lr_cooldown_fraction is None or not 0 < lr_cooldown_fraction < 1:
        raise ValueError(f"lr_cooldown_fraction must be in (0, 1), got {lr_cooldown_fraction!r}")
    start = (
        math.ceil(training_duration * (1 - lr_cooldown_fraction) / total_batch_size)
        * total_batch_size
    )
    if start >= training_duration:
        raise ValueError(
            f"Cooldown of lr_cooldown_fraction={lr_cooldown_fraction} of "
            f"training_duration={training_duration} is shorter than one batch "
            f"({total_batch_size} samples)"
        )
    if lr_rampup > start:
        raise ValueError(f"lr_rampup={lr_rampup} extends past the cooldown start {start}")
    return start


def wsd_lr_factor(
    cur_nimg: int, lr_rampup: int, cooldown_start: int, training_duration: int
) -> float:
    """Factor of the base LR at ``cur_nimg`` samples."""
    if cur_nimg < cooldown_start:
        if lr_rampup > 0:
            return min(cur_nimg / lr_rampup, 1)
        return 1.0
    progress = (cur_nimg - cooldown_start) / (training_duration - cooldown_start)
    return 1 - math.sqrt(min(progress, 1.0))


def wsd_checkpoint_kind(
    cur_nimg: int, cooldown_start: int, done: bool, periodic_save: bool
) -> str | None:
    """Which checkpoint to save after reaching ``cur_nimg``.

    ``"cooldown"`` for the final checkpoint, ``"trunk"`` for constant-LR
    checkpoints (periodic ones before and always one at the cooldown start,
    none during the cooldown), None for no checkpoint.
    """
    if done:
        return "cooldown"
    if cur_nimg == cooldown_start or (cur_nimg < cooldown_start and periodic_save):
        return "trunk"
    return None


def cooldown_dir(checkpoint_dir: str, training_duration: int) -> str:
    return os.path.join(checkpoint_dir, f"{COOLDOWN_DIR_PREFIX}{int(training_duration)}")


def read_cooldown_marker(cd_dir: str) -> dict | None:
    """The ``cooldown.json`` of a finished cooldown, None if unfinished."""
    path = os.path.join(cd_dir, COOLDOWN_MARKER)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def write_cooldown_marker(cd_dir: str, info: dict) -> None:
    """Mark the cooldown in ``cd_dir`` as finished (call after saving it)."""
    path = os.path.join(cd_dir, COOLDOWN_MARKER)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(info, f, indent=2)
    os.replace(tmp_path, path)


def latest_cooldown_checkpoint(checkpoint_dir: str, model_name: str = "UNet") -> str | None:
    """Final model checkpoint of the finished cooldown with the largest
    training_duration in ``checkpoint_dir``, None if there is none."""
    best = None
    for marker in glob.glob(
        os.path.join(checkpoint_dir, f"{COOLDOWN_DIR_PREFIX}*", COOLDOWN_MARKER)
    ):
        cd_dir = os.path.dirname(marker)
        match = re.fullmatch(rf"{COOLDOWN_DIR_PREFIX}(\d+)", os.path.basename(cd_dir))
        if match is None:
            continue
        duration = int(match.group(1))
        if best is None or duration > best[0]:
            best = (duration, cd_dir)
    if best is None:
        return None
    cd_dir = best[1]
    final_nimg = read_cooldown_marker(cd_dir)["final_nimg"]
    path = os.path.join(cd_dir, f"{model_name}.0.{final_nimg}.mdlus")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{cd_dir} is marked finished but {path} is missing")
    return path


def latest_trunk_checkpoint(checkpoint_dir: str, model_name: str = "UNet") -> str:
    """Model checkpoint with the largest index directly in ``checkpoint_dir``."""
    pattern = re.compile(rf"^{re.escape(model_name)}\.0\.(\d+)\.mdlus$")
    best_index, best_path = -1, None
    for path in glob.glob(os.path.join(checkpoint_dir, f"{model_name}.0.*.mdlus")):
        match = pattern.match(os.path.basename(path))
        if match and int(match.group(1)) > best_index:
            best_index, best_path = int(match.group(1)), path
    if best_path is None:
        raise FileNotFoundError(
            f"No checkpoint files matching '{model_name}.0.*.mdlus' in {checkpoint_dir}"
        )
    return best_path


def find_generation_checkpoint(
    checkpoint_dir: str, use_cooldown: bool = True, model_name: str = "UNet"
) -> str:
    """Checkpoint to sample from when none is given explicitly.

    With ``use_cooldown``, the final checkpoint of the latest finished
    cooldown, falling back (with a warning) to the latest trunk checkpoint.
    Without, always the latest trunk checkpoint.
    """
    if use_cooldown:
        path = latest_cooldown_checkpoint(checkpoint_dir, model_name)
        if path is not None:
            return path
    path = latest_trunk_checkpoint(checkpoint_dir, model_name)
    if use_cooldown:
        logger.warning(
            f"{checkpoint_dir} has no finished cooldown; using the constant-LR checkpoint {path}"
        )
    return path
