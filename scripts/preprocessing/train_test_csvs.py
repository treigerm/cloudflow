"""Build train/test tile CSVs from (L2-enriched) combined tile CSVs.

Reads combined tile CSVs (optionally enriched with per-tile L2 metadata by
scripts/preprocessing/enrich_tile_csv_l2.py), applies metadata filters
(ISCCP class), then draws the stratified sample: within the
tropics/extratropics split, --percent-cloudy of each group (default 0.95)
is drawn from tiles whose cloud fraction is at least
--cloud-fraction-threshold (default 0.01) and the remainder from tiles
below it. A filter-funnel report shows how many rows survive each step.

An optional validation split (--n-val/--val-output) is sampled with the
same stratification: from --val-csvs if given, otherwise from the train
CSVs with the sampled training tiles excluded (disjoint splits).
"""

import argparse

import numpy as np
import pandas as pd

CM_COUNT_COLUMNS = [
    "cm_count_cloudy",
    "cm_count_prob_cloudy",
    "cm_count_prob_clear",
    "cm_count_clear",
    "cm_count_undetermined",
]


def cloud_fraction(tiles, definition):
    """Per-row cloud fraction from the cloud-mask category counts."""
    total = sum(tiles[c] for c in CM_COUNT_COLUMNS)
    cloudy = tiles["cm_count_cloudy"]
    if definition == "cloudy+prob":
        cloudy = cloudy + tiles["cm_count_prob_cloudy"]
    return cloudy / total


def apply_filters(tiles, args, label):
    """Apply metadata filters, printing a funnel report."""

    def report(step, df):
        print(f"  [{label}] {step}: {len(df)} rows")

    report("input", tiles)

    if args.day_night_include:
        if "day_night_flag" not in tiles.columns:
            raise ValueError(
                f"[{label}] --day-night-include requested but the input CSVs "
                "have no day_night_flag column."
            )
        tiles = tiles[tiles["day_night_flag"].isin(args.day_night_include)]
        report(f"day_night_flag in {args.day_night_include}", tiles)

    has_meta = "l2_matched" in tiles.columns
    needs_meta = args.isccp_include is not None or args.percent_cloudy is not None
    if not has_meta:
        if needs_meta or args.require_l2_matched:
            raise ValueError(
                f"[{label}] metadata filters requested but the input CSVs have "
                "no L2 metadata columns; run "
                "scripts/preprocessing/enrich_tile_csv_l2.py first."
            )
        return tiles

    if args.require_l2_matched:
        tiles = tiles[tiles["l2_matched"]]
        report("l2_matched", tiles)

    if args.isccp_include:
        tiles = tiles[tiles["isccp_majority"].isin(args.isccp_include)]
        report(f"isccp_majority in {args.isccp_include}", tiles)

    return tiles


def sample_tiles(
    tiles,
    n_samples,
    percent_in_tropics=0.66,
    random_state=None,
    stratify_isccp=False,
    percent_cloudy=None,
    cloud_fraction_threshold=0.01,
    cloud_fraction_def="cloudy+prob",
):
    in_tropics = (tiles["top_left_lat"] < 30) & (tiles["top_right_lat"] > -30)
    tiles_in_tropics = tiles[in_tropics]
    tiles_not_in_tropics = tiles[~in_tropics]
    n_in_tropics = int(n_samples * percent_in_tropics)
    n_not_in_tropics = n_samples - n_in_tropics
    sampled = [
        _sample_geo_group(
            name,
            group,
            n,
            random_state,
            stratify_isccp,
            percent_cloudy,
            cloud_fraction_threshold,
            cloud_fraction_def,
        )
        for name, group, n in [
            ("tropics", tiles_in_tropics, n_in_tropics),
            ("extratropics", tiles_not_in_tropics, n_not_in_tropics),
        ]
    ]
    # Keep the pool's original index so callers can drop sampled rows from
    # the pool (for disjoint validation sampling).
    return pd.concat(sampled)


def _sample_geo_group(
    name,
    tiles,
    n_samples,
    random_state,
    stratify_isccp,
    percent_cloudy,
    cloud_fraction_threshold,
    cloud_fraction_def,
):
    """Sample one tropics/extratropics group, stratified by cloud fraction.

    percent_cloudy of the samples are drawn from tiles with cloud fraction
    >= cloud_fraction_threshold, the remainder from tiles below it.
    percent_cloudy=None disables the cloud-fraction stratification.
    """
    if percent_cloudy is None:
        strata = [(name, tiles, n_samples)]
    else:
        cf = cloud_fraction(tiles, cloud_fraction_def)
        cloudy = tiles[cf >= cloud_fraction_threshold]
        clear = tiles[cf < cloud_fraction_threshold]
        n_cloudy = round(n_samples * percent_cloudy)
        strata = [
            (f"{name}/cloudy", cloudy, n_cloudy),
            (f"{name}/clear", clear, n_samples - n_cloudy),
        ]

    sampled = []
    for stratum_name, stratum, n in strata:
        if len(stratum) < n:
            raise ValueError(
                f"Only {len(stratum)} {stratum_name} rows available but "
                f"{n} requested; relax the filters or adjust "
                f"--percent-in-tropics/--percent-cloudy."
            )
        sampled.append(_sample_group(stratum, n, random_state, stratify_isccp))
    return pd.concat(sampled)


def _sample_group(tiles, n_samples, random_state, stratify_isccp):
    if n_samples == 0:
        return tiles.iloc[0:0]
    if not stratify_isccp:
        return tiles.sample(n=n_samples, random_state=random_state)

    # Sample as uniformly as possible across ISCCP majority classes; classes
    # with fewer tiles than their share contribute everything they have and
    # the shortfall is redistributed over the remaining classes.
    rng = np.random.default_rng(random_state)
    groups = {name: group for name, group in tiles.groupby("isccp_majority", sort=True)}
    remaining = dict(sorted(groups.items(), key=lambda kv: len(kv[1])))
    sampled = []
    n_left = n_samples
    for i, (_name, group) in enumerate(remaining.items()):
        share = n_left // (len(remaining) - i)
        take = min(share, len(group))
        sampled.append(group.sample(n=take, random_state=rng.integers(2**32)))
        n_left -= take
    if n_left > 0:
        leftover = tiles.drop(pd.concat(sampled).index)
        sampled.append(leftover.sample(n=n_left, random_state=rng.integers(2**32)))
    return pd.concat(sampled)


def load_pool(csv_list, args, label):
    tiles = pd.concat([pd.read_csv(f) for f in csv_list], ignore_index=True)
    return apply_filters(tiles, args, label)


def draw_split(pool, n_samples, args, label, random_state):
    if len(pool) < n_samples:
        raise ValueError(
            f"[{label}] only {len(pool)} rows remain after filtering, cannot sample {n_samples}."
        )
    subset = sample_tiles(
        pool,
        n_samples=n_samples,
        percent_in_tropics=args.percent_in_tropics,
        random_state=random_state,
        stratify_isccp=args.stratify_isccp,
        percent_cloudy=args.percent_cloudy,
        cloud_fraction_threshold=args.cloud_fraction_threshold,
        cloud_fraction_def=args.cloud_fraction_def,
    )
    if args.percent_cloudy is not None:
        cf = cloud_fraction(subset, args.cloud_fraction_def)
        n_cloudy = int((cf >= args.cloud_fraction_threshold).sum())
        print(
            f"  [{label}] sampled cloudy fraction: {n_cloudy}/{len(subset)} "
            f"({n_cloudy / len(subset):.3f}) at threshold "
            f"{args.cloud_fraction_threshold}"
        )
    if "isccp_majority" in subset.columns:
        print(f"  [{label}] sampled ISCCP majority distribution:")
        print(subset["isccp_majority"].value_counts().to_string())
    return subset


def write_split(subset, output_path, label):
    subset.reset_index(drop=True).to_csv(output_path, index=False)
    print(f"Wrote {output_path} ({len(subset)} rows)")


def main(args):
    if args.n_val > 0 and args.val_output is None:
        raise ValueError("--val-output is required when --n-val > 0")

    train_pool = load_pool(args.train_csvs, args, "train")
    train_subset = draw_split(train_pool, args.n_train, args, "train", args.random_state)
    write_split(train_subset, args.train_output, "train")

    if args.n_val > 0:
        if args.val_csvs is None:
            # Draw validation from the train pool minus the sampled train
            # rows, so the two splits are disjoint.
            val_pool = train_pool.drop(train_subset.index)
            print(f"  [val] pool: train pool minus train sample ({len(val_pool)} rows)")
        else:
            val_pool = load_pool(args.val_csvs, args, "val")
        val_subset = draw_split(val_pool, args.n_val, args, "val", args.random_state + 1)
        write_split(val_subset, args.val_output, "val")

    test_subset = draw_split(
        load_pool(args.test_csvs, args, "test"),
        args.n_test,
        args,
        "test",
        args.random_state,
    )
    write_split(test_subset, args.test_output, "test")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-csvs",
        nargs="+",
        required=True,
        help="Combined (L2-enriched) tile CSVs for the training split",
    )
    parser.add_argument(
        "--test-csvs",
        nargs="+",
        required=True,
        help="Combined (L2-enriched) tile CSVs for the test split",
    )
    parser.add_argument(
        "--val-csvs",
        nargs="+",
        default=None,
        help="Combined (L2-enriched) tile CSVs for the validation split. "
        "If omitted, the validation set is drawn from the train CSVs, "
        "disjoint from the sampled training tiles.",
    )
    parser.add_argument(
        "--train-output",
        required=True,
        help="Output path for training CSV",
    )
    parser.add_argument(
        "--test-output",
        required=True,
        help="Output path for testing CSV",
    )
    parser.add_argument(
        "--val-output",
        default=None,
        help="Output path for validation CSV (required when --n-val > 0)",
    )
    parser.add_argument("--n-train", type=int, default=40_000)
    parser.add_argument("--n-test", type=int, default=10_000)
    parser.add_argument(
        "--n-val",
        type=int,
        default=0,
        help="Validation sample size (0 disables the validation split)",
    )
    parser.add_argument("--percent-in-tropics", type=float, default=0.66)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--percent-cloudy",
        type=float,
        default=0.95,
        help="Fraction of the sample drawn from tiles with cloud fraction "
        ">= --cloud-fraction-threshold; the rest is drawn from tiles below "
        "it (default: 0.95). Applied within the tropics/extratropics split.",
    )
    parser.add_argument(
        "--no-stratify-cloud-fraction",
        dest="percent_cloudy",
        action="store_const",
        const=None,
        help="Disable the cloud-fraction stratified sampling",
    )
    parser.add_argument(
        "--cloud-fraction-threshold",
        type=float,
        default=0.01,
        help="Cloud fraction (from cloud-mask counts) at or above which a "
        "tile counts as cloudy for --percent-cloudy (default: 0.01)",
    )
    parser.add_argument(
        "--cloud-fraction-def",
        choices=["cloudy", "cloudy+prob"],
        default="cloudy+prob",
        help="Which cloud-mask categories count as cloudy",
    )
    parser.add_argument(
        "--day-night-include",
        nargs="+",
        default=None,
        help="Keep only tiles whose granule day_night_flag is in this list "
        "(e.g. 'Day' to drop tiles from mixed 'Both' granules)",
    )
    parser.add_argument(
        "--isccp-include",
        nargs="+",
        default=None,
        help="Keep only tiles whose isccp_majority is in this list",
    )
    parser.add_argument(
        "--stratify-isccp",
        action="store_true",
        help="Sample as uniformly as possible across ISCCP majority classes "
        "within the tropics/extratropics split",
    )
    parser.add_argument(
        "--no-require-l2-matched",
        dest="require_l2_matched",
        action="store_false",
        help="Do not drop rows without L2 metadata",
    )
    args = parser.parse_args()

    main(args)
