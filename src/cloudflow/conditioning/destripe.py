"""Destriping of MODIS L1B thermal infrared bands.

The training tiles of the released model were destriped with the IMAPP MODIS
infrared destriping algorithm (empirical distribution function matching of
the detectors; Weinreb et al. 1989, Gumley/SSEC), which mainly changes the
thermal bands (29, 31, 32 among the model's outputs). The algorithm is
GPL-licensed and therefore not part of cloudflow: install the separate
``modis-destripe`` package to use it. cloudflow destripes a temporary copy of
the granule; the original file is never modified.
"""

import contextlib
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

logger = logging.getLogger(__name__)

INSTALL_HINT = (
    "MODIS destriping needs the GPL-licensed modis-destripe package (pip install "
    "modis-destripe); pass destripe=False / --no-destripe to read the raw radiances."
)


def _destriper():
    try:
        from modis_destripe import destripe_file, infer_satellite
    except ImportError as e:
        raise ImportError(INSTALL_HINT) from e
    return destripe_file, infer_satellite


def destripe_available() -> bool:
    """Whether the ``modis-destripe`` package is installed."""
    try:
        _destriper()
    except ImportError:
        return False
    return True


@contextlib.contextmanager
def destriped_copy(
    hdf_path: str | Path,
    tmp_dir: str | Path | None = None,
    coeff_dir: str | Path | None = None,
    strict: bool = True,
) -> Iterator[tuple[str, bool]]:
    """Destripe a temporary copy of ``hdf_path``.

    Yields ``(path, destriped)``: the path of the destriped copy (which keeps
    the granule's file name, needed by satpy's reader detection) and True.
    With ``strict=False`` a failure to destripe is logged and the original
    path is yielded with False (the behaviour of the preprocessing that built
    the training tiles); otherwise it raises. The copy is removed on exit.
    """
    hdf_path = str(hdf_path)
    destripe_file, infer_satellite = _destriper()
    if tmp_dir is not None:
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    workdir = tempfile.mkdtemp(dir=tmp_dir)
    try:
        try:
            satellite = infer_satellite(hdf_path)
            copy = os.path.join(workdir, os.path.basename(hdf_path))
            shutil.copy2(hdf_path, copy)
            kwargs = {"verbose": False}
            if coeff_dir is not None:
                kwargs["coeff_dir"] = coeff_dir
            destripe_file(copy, satellite=satellite, original_filename=hdf_path, **kwargs)
        except Exception as e:
            if strict:
                raise RuntimeError(f"Destriping {hdf_path} failed: {e!r}") from e
            logger.warning(f"Destriping {hdf_path} failed: {e!r}. Using the original.")
            yield hdf_path, False
            return
        yield copy, True
    finally:
        # satpy may leave sidecar files next to the copy: remove the whole tree.
        shutil.rmtree(workdir, ignore_errors=True)
