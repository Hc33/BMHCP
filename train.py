"""Train one stage of a fixed paper recipe."""

import argparse
import json
from pathlib import Path

from training import auxiliary, plane, receiver, volume
from training.schedule import setup


def main():
    configs = json.loads((Path(__file__).parent / "configs/training.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=list(configs))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New checkpoint file, or new directory for the auxiliary stage",
    )
    parser.add_argument("--seed", type=int, choices=[17, 43, 71], default=17)
    parser.add_argument(
        "--parent",
        type=Path,
        help="Parent checkpoint or optional ImageNet state dictionary",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Short diagnostic run with the original learning rate schedule",
    )
    args = parser.parse_args()
    cfg = dict(configs[args.stage], device=args.device, seed=args.seed)
    if args.max_steps is not None:
        cfg["diagnostic"] = True
    if (
        cfg["method"] in ("plane_g", "paired", "receiver", "auxiliary")
        and not args.parent
    ):
        parser.error("This stage requires --parent")
    if args.output.exists():
        parser.error("Choose a new output path")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("Expected a positive step limit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    setup(args.device, args.seed, cfg["threads"])
    trainer = (
        auxiliary
        if args.stage == "auxiliary"
        else receiver
        if args.stage == "flat"
        else plane
        if "tag" in cfg
        else volume
    )
    trainer.train(cfg, args.data, args.output, args.parent, args.max_steps)


if __name__ == "__main__":
    main()
