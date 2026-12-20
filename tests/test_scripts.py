"""Helpers of the preprocessing scripts and of destriping."""

import hashlib
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS / "preprocessing"))
sys.path.insert(0, str(SCRIPTS / "cloud_morphology"))

pytest.importorskip("pyhdf")
import create_tile_csv  # noqa: E402
import wu2025_model  # noqa: E402

from cloudflow.conditioning import destripe  # noqa: E402


def test_tile_windows_order():
    windows = list(create_tile_csv.tile_windows(600, 530, 256))
    # floor((N - T) / T) + 1 tiles per axis, x fastest (xrpatcher order).
    assert windows == [
        (0, 256, 0, 256),
        (0, 256, 256, 512),
        (256, 512, 0, 256),
        (256, 512, 256, 512),
    ]
    assert list(create_tile_csv.tile_windows(100, 600, 256)) == []


def test_has_nan_sst():
    lat = np.arange(10.0, -10.25, -0.25)
    lon = np.arange(0.0, 360.0, 0.25)
    field = np.full((2, len(lat), len(lon)), 300.0)
    field[1, 40, 8] = np.nan  # 0N 2E at 01:00
    sst = xr.DataArray(
        field,
        dims=("time", "latitude", "longitude"),
        coords={
            "time": pd.date_range("2018-01-01", periods=2, freq="h"),
            "latitude": lat,
            "longitude": lon,
        },
    )
    create_tile_csv._SST.clear()
    near = (np.array([[0.05, 0.1]]), np.array([[2.05, 1.95]]))
    far = (np.array([[5.0]]), np.array([[5.0]]))
    assert not create_tile_csv.has_nan_sst(sst, "2018-01-01 00:40", *near)
    assert create_tile_csv.has_nan_sst(sst, "2018-01-01 01:20", *near)
    assert not create_tile_csv.has_nan_sst(sst, "2018-01-01 01:20", *far)


def fake_destriper(monkeypatch, fail=False):
    calls = []

    def destripe_file(path, satellite, original_filename, verbose):
        calls.append((path, satellite, original_filename))
        if fail:
            raise RuntimeError("bad granule")
        Path(path).write_text("destriped")

    module = types.SimpleNamespace(destripe_file=destripe_file, infer_satellite=lambda p: "aqua")
    monkeypatch.setitem(sys.modules, "modis_destripe", module)
    return calls


def test_destriped_copy(tmp_path, monkeypatch):
    calls = fake_destriper(monkeypatch)
    granule = tmp_path / "MYD021KM.A2018151.1720.061.2018152153249.hdf"
    granule.write_text("raw")
    with destripe.destriped_copy(granule, tmp_dir=tmp_path / "work") as (path, done):
        assert done and Path(path).name == granule.name and Path(path).read_text() == "destriped"
    assert granule.read_text() == "raw"  # original untouched
    assert not Path(path).exists()  # copy removed
    assert calls[0][1:] == ("aqua", str(granule))

    fake_destriper(monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="bad granule"):
        with destripe.destriped_copy(granule, tmp_dir=tmp_path / "work"):
            pass
    with destripe.destriped_copy(granule, tmp_dir=tmp_path / "work", strict=False) as (p, done):
        assert p == str(granule) and not done

    monkeypatch.setitem(sys.modules, "modis_destripe", None)
    assert not destripe.destripe_available()
    with pytest.raises(ImportError, match="modis-destripe"):
        with destripe.destriped_copy(granule):
            pass


def test_fetch_weights(tmp_path, monkeypatch):
    weights = b"weights"
    archive = tmp_path / "src.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(f"repo-abc/Model_judge/{wu2025_model.WEIGHTS_NAME}", weights)
    monkeypatch.setattr(wu2025_model, "ZENODO_MD5", hashlib.md5(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(wu2025_model, "WEIGHTS_SHA256", hashlib.sha256(weights).hexdigest())
    downloads = []

    def urlretrieve(url, target):
        downloads.append(url)
        Path(target).write_bytes(archive.read_bytes())

    monkeypatch.setattr(wu2025_model.urllib.request, "urlretrieve", urlretrieve)
    path = wu2025_model.fetch_weights(tmp_path / "cache")
    assert path.read_bytes() == weights
    assert wu2025_model.fetch_weights(tmp_path / "cache") == path
    assert len(downloads) == 1  # cached

    monkeypatch.setattr(wu2025_model, "WEIGHTS_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="Checksum"):
        wu2025_model.fetch_weights(tmp_path / "other")
