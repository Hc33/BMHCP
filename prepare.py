"""Build model inputs from locally licensed dataset files, without network access."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        choices=["qata", "mos", "rex", "lidc", "nlst", "lndb", "bcnb", "amos", "kits"],
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sheets",
        type=Path,
        help="Directory of ordered split spreadsheets for 2D chest data",
    )
    args = parser.parse_args()
    source, dest = args.root, args.output
    dest.mkdir(parents=True)
    if args.dataset in ("qata", "mos"):
        from datasets.radiographs import prepare

        prepare(source, args.sheets or source, dest, args.dataset)
    elif args.dataset == "bcnb":
        from datasets.pathology import prepare

        prepare(source, dest)
    elif args.dataset in ("amos", "kits"):
        from datasets.abdomen import prepare_amos, prepare_kits

        (prepare_amos if args.dataset == "amos" else prepare_kits)(source, dest)
    else:
        from datasets.chest import prepare

        prepare(source, dest, args.dataset)


if __name__ == "__main__":
    main()
