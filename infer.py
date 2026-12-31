"""Run simulated interactions and export paired score counts with optional predictions."""

import argparse
import json
import time
from pathlib import Path

import torch

from datasets.cohorts import planar_batches, volume_batches
from datasets.planes import get_inputs
from evaluation.metrics import counts
from inference import archive, dialogue, prompts, receiver
from inference.loading import load_model
from training.schedule import setup


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=[
            "qata",
            "mos",
            "confirm",
            "tune",
            "nlst",
            "lidc",
            "lndb_full",
            "amos_mri",
            "amos_ct_test",
            "amos_mri_all",
            "amos_mri_test",
            "kits_test",
            "bcnb",
        ],
    )
    parser.add_argument(
        "--auxiliary",
        type=Path,
        help="H-P6/B10 directory: o0.pt and unary.pt + distance.pt (2D) or shape.pt (3D)",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", choices=["med2d", "sam2"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Space-separated policies, e.g. ESC BR TTA RO QO U-U BMHCP. H-P6 and planar B10 require --auxiliary",
    )
    parser.add_argument(
        "--condition", choices=["clean", "one", "iid", "blob"], default="clean"
    )
    parser.add_argument(
        "--click", default="random0", choices=["random0", "central", "rim", "inner"]
    )
    parser.add_argument("--split", choices=["Val", "Test"], default="Test")
    parser.add_argument("--limit", type=int, help="Diagnostic subset only")
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Replay the first batch once before timing",
    )
    parser.add_argument(
        "--tau",
        type=float,
        choices=[0.0, 0.1, 0.25, 0.5, 1.0, 2.0],
        default=0.5,
        help="Development sweep, BMHCP only",
    )
    parser.add_argument(
        "--integration",
        action="store_true",
        help="S1 development audit instead of policy evaluation",
    )
    parser.add_argument(
        "--latency",
        action="store_true",
        help="Packed B10/BMHCP timing on 2 warm-up and 20 validation images",
    )
    parser.add_argument("--save-maps", action="store_true")
    parser.add_argument(
        "--receiver", type=Path, help="A-flat checkpoint bound to this parent"
    )
    return parser.parse_args()


def run_method(args, model, batch, policy, plane, paired):
    answer = dialogue.simulate(batch.masks, batch.keys, batch.spacing, args.condition)
    if args.adapter:
        seed = prompts.medial_click_2d(batch.masks[0, 0].cpu().numpy())
        return prompts.interact(model, batch.images[0], seed, answer, policy)
    if plane:
        x = get_inputs(batch.images)
        session = dialogue.planar(model, x)
        return play(session, answer, policy, args, image=x, model=model)
    context = model.encode(
        batch.images, batch.spacing, torch.as_tensor(batch.valid, device=args.device)
    )
    if paired:
        return dialogue.cross_reader(context, batch.spacing, answer, policy)
    if policy == "U-U" and args.dataset.startswith(("amos", "kits")):
        policy = "uniform10"
    return play(dialogue.volume(context), answer, policy, args, spacing=batch.spacing)


def play(session, answer, policy, args, **kwargs):
    if policy in ("H-P6", "B10"):
        from inference.auxiliary import run

        return run(session, answer, policy, args.aux_models, **kwargs)
    if policy.endswith("_flat"):
        if args.head is None:
            raise ValueError("Missing --receiver")
        tape = dialogue.interact(
            session, answer, policy.removesuffix("_flat"), **kwargs
        )
        return receiver.replay(args.head, session, tape)
    return dialogue.interact(session, answer, policy, tau=args.tau, **kwargs)


def calibration(batch, result):
    """Compute NLL and Brier on unqueried support sites after interaction has ended."""
    sites = result.support
    probability = result.final.gather(1, sites)
    target = batch.masks.flatten(1).gather(1, sites).float()
    remaining = ~(sites[:, :, None] == result.positions[:, None, :]).any(2)
    nll = torch.nn.functional.binary_cross_entropy(
        probability, target, reduction="none"
    )
    return (
        torch.stack(
            [
                (v * remaining).sum(1) / remaining.sum(1)
                for v in (nll, (probability - target).square())
            ],
            1,
        )
        .cpu()
        .tolist()
    )


def score(batch, result, plane, folder, signature, offset):
    predictions = (
        torch.stack([result.initial, result.after_four, result.final], 1).cpu().numpy()
    )
    positions = result.positions.cpu().numpy()
    answers = result.answers.cpu().numpy()
    errors = calibration(batch, result) if result.support is not None else None
    values = []
    for i, refs in enumerate(batch.references):
        raw = counts(predictions[i], refs, plane)
        item = {"counts": raw.tolist()}
        if errors is not None:
            item["nll"], item["brier"] = errors[i]
        if folder:
            origin = None if plane else batch.origins[i]
            item["archive_sha256"] = archive.save(
                folder,
                offset + i,
                predictions[i].reshape(3, *batch.masks.shape[-2 if plane else -3 :]),
                batch.keys[i],
                signature,
                origin,
                positions[i],
                answers[i],
            )
        values.append(item)
    return values


@torch.inference_mode()
def run(args):
    setup(args.device, 17, 2)
    torch.backends.cudnn.allow_tf32 = False
    model, cfg, signature = load_model(args.checkpoint, args.device, args.adapter)
    args.head = (
        receiver.load_receiver(args.receiver, signature, args.device)
        if args.receiver
        else None
    )
    paired = cfg["method"] == "paired"
    plane = cfg["method"] == "plane_g" or bool(args.adapter)
    tag = args.dataset
    if args.adapter and (
        tag not in ("mos", "bcnb", "amos_mri") or args.condition != "clean"
    ):
        raise ValueError("Unsupported prompt protocol")
    if paired and tag not in ("lidc", "lndb_full"):
        raise ValueError("PairedNet requires multiple readers")
    if cfg.get("policy") == "standard" and args.split != "Val":
        raise ValueError(
            "Use the strict training and test protocol for primary results"
        )
    if cfg.get("tag", tag) != tag:
        raise ValueError("Checkpoint and dataset mismatch")
    if plane != (tag in ("mos", "qata", "amos_mri", "bcnb")):
        raise ValueError("Incompatible dimension")
    methods = args.methods or (
        ["b4_raw", "b4_other", "BMHCP"] if paired else ["ESC", "BMHCP"]
    )
    if args.latency:
        if (
            args.split != "Val"
            or not plane
            or paired
            or args.adapter
            or args.methods
            or args.limit
            or args.save_maps
            or args.warmup
            or args.integration
            or args.receiver
            or cfg["seed"] != 17
        ):
            raise ValueError(
                "Use --split Val with the seed-17 strict parent and --auxiliary"
            )
        methods = ["B10", "BMHCP"]
    valid = set(dialogue.METHODS)
    if paired:
        valid = set(dialogue.PAIRED_METHODS)
    elif args.adapter:
        valid = {
            "ESC",
            "BMHCP",
            "TTA",
            "U-U",
            "RO",
            "QO",
            "Entropy",
            "Dispersed",
            *"ABCDEF",
        }
    else:
        if plane:
            valid -= {"uniform10", "all10", "reuse", "N", "S-W"}
        if args.receiver:
            valid |= {"ESC_flat", "BR_flat", "BMHCP_flat"}
        if set(methods) & {"H-P6", "B10"}:
            from inference.auxiliary import load_auxiliary

            if (
                not args.auxiliary
                or (not plane and args.click != "random0")
                or tag not in ("qata", "mos", "confirm", "nlst", "lidc", "lndb_full")
                or args.condition != "clean"
                or args.device != "cuda"
            ):
                raise ValueError("Use --auxiliary with a clean chest model on CUDA")
            if (
                plane
                and (cfg.get("arch") != "r50" or cfg.get("policy") != "strict")
                or not plane
                and not cfg.get("refit")
            ):
                raise ValueError(
                    "Requires the strict ResNet-50 or the ReX refit parent"
                )
            if "B10" in methods and plane:
                from inference.hazards import library

                library("hazard")
            valid.add("H-P6")
            if plane:
                valid.add("B10")
            args.aux_models, args.aux_digest, args.aux_partial = load_auxiliary(
                model, plane, args.auxiliary, signature, args.device
            )
    if len(set(methods)) != len(methods) or set(methods) - valid:
        raise ValueError(f"Choose unique policies from {sorted(valid)}")
    if args.adapter and args.split != "Test":
        raise ValueError("Fixed prompt evaluations require Test")
    if not plane and not paired and tag == "tune" and cfg.get("refit"):
        raise ValueError("The refit checkpoint has seen tune targets")
    if args.tau != 0.5 and (
        paired
        or args.adapter
        or tag not in ("tune", "mos", "qata")
        or (plane and args.split != "Val")
        or set(methods) - {"ESC", "BMHCP"}
    ):
        raise ValueError("Use --tau only on development data with ESC or BMHCP")
    if args.latency:
        from evaluation.latency import benchmark

        return benchmark(args, model)
    if args.limit is not None and args.limit < 1:
        raise ValueError("Expected a positive target count")
    batches = (
        planar_batches(
            args.data,
            tag,
            args.device,
            bool(args.adapter),
            args.limit,
            args.split,
            cfg.get("policy", "strict"),
        )
        if plane
        else volume_batches(
            args.data, tag, args.device, paired, model.shape, args.limit, args.click
        )
    )
    args.output.mkdir(parents=True)
    if args.integration:
        from evaluation.quadrature import summarize

        dev = (plane and cfg.get("policy") == "standard" and args.split == "Val") or (
            tag == "tune" and not cfg.get("refit")
        )
        if (
            not dev
            or cfg.get("seed") != 17
            or args.click != "random0"
            or args.methods
            or args.condition != "clean"
            or args.tau != 0.5
            or args.save_maps
        ):
            raise ValueError(
                "Use seed 17 and the standard development model on Val or tune"
            )
        report = summarize(model, plane, batches)
        (args.output / "integration.json").write_text(json.dumps(report))
        print(report)
        return
    if args.save_maps:
        for method in methods:
            (args.output / method).mkdir()
    rows = []
    elapsed = {m: 0.0 for m in methods}
    memory = {m: 0 for m in methods}
    for batch in batches:
        scores = {}
        for method in methods:
            if args.warmup and not rows:
                run_method(args, model, batch, method, plane, paired)
            if args.device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = run_method(args, model, batch, method, plane, paired)
            if args.device == "cuda":
                torch.cuda.synchronize()
                memory[method] = max(memory[method], torch.cuda.max_memory_allocated())
            elapsed[method] += time.perf_counter() - start
            scores[method] = score(
                batch,
                result,
                plane,
                args.output / method if args.save_maps else None,
                args.aux_digest if method in ("B10", "H-P6") else signature,
                len(rows),
            )
            del result
        for i, row in enumerate(batch.rows):
            meta = {
                k: row[k]
                for k in ("id", "patient", "lesion", "ct", "organ", "cluster", "source")
                if k in row
            }
            rows.append({"meta": meta, "methods": {m: scores[m][i] for m in methods}})
    if not rows:
        raise ValueError("No eligible targets")
    report = {
        "dataset": tag,
        "plane": plane,
        "model": cfg.get("arch", cfg["method"]),
        "stage": cfg.get(
            "mode", cfg.get("group", "refit" if cfg.get("refit") else "development")
        ),
        "seed": cfg.get("seed"),
        "condition": args.condition,
        "split": args.split if plane else args.click,
        "partial": bool(
            args.limit
            or cfg.get("diagnostic")
            or getattr(args, "aux_partial", False)
            or (plane and args.split != "Test")
            or (not plane and args.click != "random0")
        ),
        "tau": args.tau,
        "warmup": args.warmup,
        "auxiliary_sha256": getattr(args, "aux_digest", None),
        "signature": signature,
        "ms_per_target": {k: v * 1000 / len(rows) for k, v in elapsed.items()},
        "peak_bytes": memory,
        "rows": rows,
    }
    (args.output / "scores.json").write_text(json.dumps(report))
    print(
        len(rows),
        "targets",
        report["ms_per_target"],
        "ms/target",
        memory,
        "peak allocated bytes",
    )


if __name__ == "__main__":
    run(arguments())
