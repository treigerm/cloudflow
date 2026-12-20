"""Append per-tile MODIS L2 (MYD06) metadata columns to a tile CSV.

For every tile row in a (combined) tile CSV this reads the matching MYD06_L2
granule directly via pyhdf (no satpy) and computes:

- cloud-mask category counts from Cloud_Mask_1km byte 0
  (cm_count_cloudy / _prob_cloudy / _prob_clear / _clear / _undetermined)
- per-tile ISCCP class histogram and majority class from
  cloud_top_pressure_1km x Cloud_Optical_Thickness
  (isccp_hist_<class>, isccp_majority)
- l2_matched: False when no L2 granule could be found/read (metadata NaN)

The output CSV (default: <input>_l2meta.csv) preserves the input row order
exactly, so downstream tile indices are unaffected. The input is never
mutated. Filtering on these columns happens later in
scripts/training/train_test_csvs.py.
"""

import argparse
import concurrent.futures
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tqdm
from isccp import ISCCP_CLASSES, isccp_counts_per_image
from modis_l2_utils import (
    get_or_download_l2,
    read_cloud_mask_category,
    read_sds_scaled,
)

CM_COUNT_COLUMNS = [
    "cm_count_cloudy",
    "cm_count_prob_cloudy",
    "cm_count_prob_clear",
    "cm_count_clear",
    "cm_count_undetermined",
]
ISCCP_HIST_COLUMNS = [f"isccp_hist_{name}" for name in ISCCP_CLASSES]
META_COLUMNS = CM_COUNT_COLUMNS + ISCCP_HIST_COLUMNS + ["isccp_majority", "l2_matched"]


def tile_metadata(category, ctp, cot, y_min, y_max, x_min, x_max):
    """Compute the metadata dict for one tile window of a granule."""
    cat = category[y_min:y_max, x_min:x_max]
    record = {}
    # np.bincount over category + 1 (-1..3 -> 0..4)
    counts = np.bincount((cat + 1).ravel(), minlength=5)
    record["cm_count_undetermined"] = int(counts[0])
    record["cm_count_cloudy"] = int(counts[1])
    record["cm_count_prob_cloudy"] = int(counts[2])
    record["cm_count_prob_clear"] = int(counts[3])
    record["cm_count_clear"] = int(counts[4])

    isccp_counts = isccp_counts_per_image(
        ctp[y_min:y_max, x_min:x_max], cot[y_min:y_max, x_min:x_max]
    )
    for name, count in zip(ISCCP_HIST_COLUMNS, isccp_counts, strict=False):
        record[name] = int(count)
    # Majority among cloudy classes (1..9); "clear" when no pixel is classified.
    cloudy_counts = isccp_counts[1:]
    if cloudy_counts.sum() > 0:
        record["isccp_majority"] = ISCCP_CLASSES[1 + int(np.argmax(cloudy_counts))]
    else:
        record["isccp_majority"] = "clear"

    record["l2_matched"] = True
    return record


def process_single_l1b(args):
    """Compute metadata for all tiles of one L1B granule.

    Returns a list of (row_index, record) tuples; records with
    l2_matched=False when the L2 granule is missing or unreadable.
    """
    rows, l1b_file, token = args

    unmatched = [(ix, {"l2_matched": False}) for ix, _ in rows]
    try:
        l2_path, tmp_dir = get_or_download_l2(l1b_file, token)
    except Exception as e:
        print(f"WARNING: No L2 match for {l1b_file}: {e}")
        return unmatched

    try:
        category = read_cloud_mask_category(l2_path)
        ctp = read_sds_scaled(l2_path, ["cloud_top_pressure_1km", "Cloud_Top_Pressure"])
        cot = read_sds_scaled(l2_path, ["Cloud_Optical_Thickness"])
    except Exception as e:
        print(f"WARNING: Failed to read L2 data from {l2_path}: {e}")
        return unmatched
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    results = []
    for row_index, bounds in rows:
        x_min, x_max, y_min, y_max = bounds
        results.append((row_index, tile_metadata(category, ctp, cot, y_min, y_max, x_min, x_max)))
    return results


def granule_part_path(parts_dir, l1b_file):
    digest = hashlib.md5(str(l1b_file).encode()).hexdigest()[:16]
    return Path(parts_dir) / f"{digest}.csv"


def main(tile_csv, output_csv, num_workers, resume):
    tiles = pd.read_csv(tile_csv)
    if output_csv is None:
        output_csv = str(Path(tile_csv).with_suffix("")) + "_l2meta.csv"
    parts_dir = Path(output_csv).parent / (Path(output_csv).stem + "_parts")
    parts_dir.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("LAADS_TOKEN")
    if not token:
        print(
            "LAADS_TOKEN is not set; missing local L2 files cannot be "
            "downloaded and their tiles will get l2_matched=False."
        )

    l1b_files = tiles["filepath"].unique().tolist()
    pending = []
    for l1b_file, group in tiles.groupby("filepath", sort=False):
        if resume and granule_part_path(parts_dir, l1b_file).exists():
            continue
        granule_rows = list(
            zip(
                group.index,
                zip(group["x_min"], group["x_max"], group["y_min"], group["y_max"], strict=False),
                strict=False,
            )
        )
        pending.append((granule_rows, l1b_file, token))
    print(
        f"{len(l1b_files)} granules, {len(pending)} to process "
        f"({len(l1b_files) - len(pending)} already done)"
    )

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_single_l1b, task): task[1] for task in pending}
        for future in tqdm.tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="Enriching tile CSV with L2 metadata",
        ):
            l1b_file = futures[future]
            results = future.result()
            part = pd.DataFrame(
                [record for _, record in results],
                index=[row_index for row_index, _ in results],
            )
            part.to_csv(granule_part_path(parts_dir, l1b_file), index_label="row_index")

    # Merge all parts onto the original rows, preserving input row order.
    parts = [pd.read_csv(p, index_col="row_index") for p in sorted(parts_dir.glob("*.csv"))]
    meta = pd.concat(parts) if parts else pd.DataFrame(columns=META_COLUMNS)
    meta = meta.reindex(columns=META_COLUMNS)
    meta["l2_matched"] = meta["l2_matched"].fillna(False).astype(bool)
    enriched = tiles.join(meta, how="left")
    enriched["l2_matched"] = enriched["l2_matched"].fillna(False).astype(bool)
    enriched.to_csv(output_csv, index=False)

    n_matched = int(enriched["l2_matched"].sum())
    print(f"Wrote {output_csv}: {len(enriched)} rows, {n_matched} with L2 metadata")
    if n_matched == len(enriched):
        shutil.rmtree(parts_dir, ignore_errors=True)
    else:
        print(f"Keeping parts dir for --resume: {parts_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Append per-tile MYD06 L2 metadata columns to a tile CSV."
    )
    parser.add_argument(
        "--tile-csv",
        required=True,
        help="Input tile CSV (per-day or combined); not modified",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Output CSV path (default: <input>_l2meta.csv)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip granules whose per-granule part file already exists",
    )
    args = parser.parse_args()

    main(args.tile_csv, args.output_csv, args.num_workers, args.resume)
