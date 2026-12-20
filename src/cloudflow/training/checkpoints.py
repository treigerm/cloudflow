"""Checkpoint pruning with protection of checkpoints used for generation.

Training keeps only the ``save_n_recent_checkpoints`` most recent checkpoints
of the checkpoint directory. Checkpoints used to generate samples are
recorded in a ``protected_checkpoints.txt`` file next to them, one filename
per line::

    UNet.0.40000000.mdlus

Protection is by iteration index: both ``UNet.0.<it>.mdlus`` and the
training state ``checkpoint.0.<it>.pt`` of a protected iteration are kept.
Protected checkpoints do not count towards ``save_n_recent_checkpoints``.
The file can be edited by hand, e.g. to protect checkpoints retroactively.
"""

import os
from collections.abc import Iterable

PROTECTED_FILENAME = "protected_checkpoints.txt"


def checkpoint_iteration(filename: str) -> int | None:
    """Iteration index of a ``<prefix>.<replica>.<iteration>.<ext>`` filename."""
    try:
        return int(filename.split(".")[-2])
    except (ValueError, IndexError):
        return None


def checkpoint_list(path: str, suffix: str = ".mdlus") -> list[str]:
    """Checkpoint filenames in ``path`` with ``suffix``, by ascending iteration."""
    checkpoints = []
    for file in os.listdir(path):
        if file.endswith(suffix):
            index = checkpoint_iteration(file)
            if index is not None:
                checkpoints.append((index, file))
    checkpoints.sort(key=lambda x: x[0])
    return [file for _, file in checkpoints]


def protect_checkpoint(ckpt_path: str) -> bool:
    """Record ``ckpt_path`` in the protection file of its directory.

    Returns True if newly added, False if it was already listed.
    """
    ckpt_dir, filename = os.path.split(os.path.abspath(ckpt_path))
    if filename in _read_protected_filenames(ckpt_dir):
        return False
    with open(os.path.join(ckpt_dir, PROTECTED_FILENAME), "a") as f:
        f.write(filename + "\n")
    return True


def protected_iterations(ckpt_dir: str) -> set[int]:
    """Iteration indices listed in the protection file of ``ckpt_dir``."""
    iterations = {checkpoint_iteration(name) for name in _read_protected_filenames(ckpt_dir)}
    iterations.discard(None)
    return iterations


def prune_checkpoints(
    ckpt_dir: str, n_keep: int, suffixes: Iterable[str] = (".mdlus", ".pt")
) -> None:
    """Delete all but the ``n_keep`` most recent unprotected checkpoints.

    The protection file is re-read on every call, so checkpoints protected
    while training is running are honored at the next pruning pass.
    """
    protected = protected_iterations(ckpt_dir)
    for suffix in suffixes:
        ckpts = [
            c for c in checkpoint_list(ckpt_dir, suffix) if checkpoint_iteration(c) not in protected
        ]
        while len(ckpts) > n_keep:
            os.remove(os.path.join(ckpt_dir, ckpts[0]))
            ckpts = ckpts[1:]


def _read_protected_filenames(ckpt_dir: str) -> set[str]:
    path = os.path.join(ckpt_dir, PROTECTED_FILENAME)
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {line.strip() for line in f if line.strip()}
