"""Shared helpers for working with MODIS L2 (MYD06_L2) granules.

Contains the L1B->L2 filename matching / LAADS download logic (moved from
create_modis_l2_clouds.py) plus direct pyhdf readers for the SDSs that
satpy's modis_l2 reader does not expose for MYD06 files:
Cloud_Mask_1km and the CoreMetadata day/night flag.

All array readers return raw swath layout (along, across) — the same layout
satpy produces before orient_tile — so the tile CSV's
[y_min:y_max, x_min:x_max] slicing convention applies unchanged.
"""

import csv
import fnmatch
import glob
import io
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import requests
from pyhdf.SD import SD, SDC

LAADS_BASE = "https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/61/MYD06_L2"

# Cloud_Mask_1km byte 0 (copy of MYD35 byte 0):
#   bit 0: cloud mask status (0 = not determined, 1 = determined)
#   bits 1-2: unobstructed-FOV cloudiness category (see CLOUD_MASK_CATEGORIES)
#   bit 3: day/night (1 = day)
CLOUD_MASK_CATEGORIES = {
    -1: "undetermined",
    0: "cloudy",
    1: "probably_cloudy",
    2: "probably_clear",
    3: "confident_clear",
}


def l1b_to_l2_path(l1b_path):
    """Look up the local L2 (MYD06_L2) filepath for a given MODIS L1B file.

    Returns the path string of the local match, else None. The last numeric
    segment of the filename differs between L1B and L2, so we glob for the
    match. The archive sometimes holds several processing versions of the
    same granule (e.g. the 2022 post-safe-mode reprocessing); in that case
    the one with the latest processing timestamp is used.
    """
    l1b_path = Path(l1b_path)
    # Replace MYD021KM with MYD06_L2 in the directory and filename
    l2_dir = Path(str(l1b_path.parent).replace("MYD021KM", "MYD06_L2"))

    # Build glob pattern: keep product, A-timestamp, time, collection; wildcard the rest
    parts = l1b_path.name.split(".")
    # parts: [MYD021KM, AYYYYDDD, HHMM, 061, processing_timestamp, hdf]
    l2_glob = f"MYD06_L2.{parts[1]}.{parts[2]}.{parts[3]}.*.hdf"
    matches = glob.glob(str(l2_dir / l2_glob))
    if not matches:
        return None
    # Sort by processing timestamp (second-to-last filename segment).
    return max(matches, key=lambda m: Path(m).name.split(".")[-2])


def download_l2_from_laads(l1b_path, dest_dir, token):
    """Download the matching MYD06_L2 HDF for an L1B file from LAADS DAAC.

    Returns the local path to the downloaded HDF file.
    Raises an exception on any failure (network, auth, no/multiple matches).
    """
    l1b_path = Path(l1b_path)
    parts = l1b_path.name.split(".")
    # parts[1] = AYYYYDDD
    a_token = parts[1]
    year = a_token[1:5]
    doy = a_token[5:8]

    headers = {"Authorization": f"Bearer {token}"}
    listing_url = f"{LAADS_BASE}/{year}/{doy}.csv"
    resp = requests.get(listing_url, headers=headers, timeout=60)
    resp.raise_for_status()

    name_pattern = f"MYD06_L2.{parts[1]}.{parts[2]}.{parts[3]}.*.hdf"
    matches = []
    reader = csv.DictReader(io.StringIO(resp.text))
    for row in reader:
        name = row.get("name") or row.get("Name")
        if name and fnmatch.fnmatch(name, name_pattern):
            matches.append(name)

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly 1 LAADS L2 file matching {name_pattern} in "
            f"{listing_url}, found {len(matches)}: {matches}"
        )

    filename = matches[0]
    file_url = f"{LAADS_BASE}/{year}/{doy}/{filename}"
    dest_path = Path(dest_dir) / filename
    with requests.get(file_url, headers=headers, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return str(dest_path)


def get_or_download_l2(l1b_path, token):
    """Return (l2_path, tmp_dir).

    tmp_dir is None if the L2 file was found locally; otherwise it is the
    temporary directory containing the downloaded HDF (caller must clean up).
    """
    local = l1b_to_l2_path(l1b_path)
    if local is not None:
        return local, None
    if not token:
        raise RuntimeError(
            f"No local L2 file for {l1b_path} and LAADS_TOKEN is unset; cannot download fallback."
        )
    tmp_dir = tempfile.mkdtemp(prefix="modis_l2_")
    try:
        path = download_l2_from_laads(l1b_path, tmp_dir, token)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return path, tmp_dir


def parse_daynight_flag(hdf_path):
    """Read the DAYNIGHTFLAG ("Day"/"Night"/"Both") from an HDF-EOS granule.

    Works for both MYD021KM and MYD06_L2 files. Returns None if the flag
    cannot be found.
    """
    sd = SD(str(hdf_path), SDC.READ)
    try:
        core = sd.attributes().get("CoreMetadata.0")
    finally:
        sd.end()
    if core is None:
        return None
    match = re.search(r"DAYNIGHTFLAG\s*\n?.*?VALUE\s*=\s*\"(\w+)\"", core, re.DOTALL)
    if match is None:
        return None
    return match.group(1)


def read_cloud_mask_category(l2_path):
    """Read the 1 km cloud-mask cloudiness category from a MYD06 granule.

    Returns an int8 array (along, across) with values
    0 = cloudy, 1 = probably cloudy, 2 = probably clear, 3 = confident clear,
    and -1 where the cloud mask was not determined (byte 0 bit 0 == 0).
    """
    sd = SD(str(l2_path), SDC.READ)
    try:
        byte0 = sd.select("Cloud_Mask_1km")[:, :, 0].astype(np.uint8)
    finally:
        sd.end()
    category = ((byte0 >> 1) & 0b11).astype(np.int8)
    determined = (byte0 & 1).astype(bool)
    category[~determined] = -1
    return category


def read_sds_scaled(l2_path, names):
    """Read an SDS as float32 with fill -> NaN and MODIS scaling applied.

    MODIS atmosphere products use physical = scale_factor * (stored - add_offset).
    `names` may be a single SDS name or a list of candidates (first match wins,
    e.g. ["cloud_top_pressure_1km", "Cloud_Top_Pressure"]).
    """
    if isinstance(names, str):
        names = [names]
    sd = SD(str(l2_path), SDC.READ)
    try:
        datasets = sd.datasets()
        name = next((n for n in names if n in datasets), None)
        if name is None:
            raise KeyError(f"None of {names} found in {l2_path}")
        sds = sd.select(name)
        data = sds[:].astype(np.float64)
        attrs = sds.attributes()
    finally:
        sd.end()
    fill = attrs.get("_FillValue")
    if fill is not None:
        data[data == fill] = np.nan
    scale = attrs.get("scale_factor", 1.0)
    offset = attrs.get("add_offset", 0.0)
    return (scale * (data - offset)).astype(np.float32)
