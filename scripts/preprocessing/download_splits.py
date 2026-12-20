"""Download the split CSVs of the released dataset from Hugging Face.

The splits (``train.csv``, ``val.csv``, ``test.csv``; one row per tile, row
index = tile index) are the ones the released model was trained, validated and
tested on, after the repair of tiles with high solar zenith angle, latitude
beyond +-60 deg or NaN ERA5 sea surface temperature. Building tiles from them
with ``create_modis_tile.py`` & co. reproduces ``train_modis_large``,
``val_modis_large`` and ``test_modis_large``.

Files are looked up as ``<path-in-repo>/<split>.csv`` (or ``.csv.gz``, which is
decompressed) and written to ``--output-dir/<split>.csv``.
"""

import argparse
import gzip
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files


def download_split(
    repo_id: str,
    split: str,
    output_dir: Path,
    repo_type: str = "model",
    path_in_repo: str = "splits",
    revision: str | None = None,
) -> Path:
    files = set(list_repo_files(repo_id, repo_type=repo_type, revision=revision))
    prefix = f"{path_in_repo.strip('/')}/" if path_in_repo else ""
    for name in (f"{prefix}{split}.csv", f"{prefix}{split}.csv.gz"):
        if name in files:
            break
    else:
        raise FileNotFoundError(f"No {prefix}{split}.csv(.gz) in {repo_type} repo {repo_id}")
    local = Path(hf_hub_download(repo_id, name, repo_type=repo_type, revision=revision))
    target = Path(output_dir) / f"{split}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if name.endswith(".gz") else open
    with opener(local, "rb") as src, open(target, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return target


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo-id", required=True, help="Hugging Face repository id")
    parser.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    parser.add_argument("--path-in-repo", default="splits")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for split in args.splits:
        path = download_split(
            args.repo_id,
            split,
            args.output_dir,
            repo_type=args.repo_type,
            path_in_repo=args.path_in_repo,
            revision=args.revision,
        )
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
