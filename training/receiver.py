"""Fit A-flat from the frozen parent's response to two BR batches. No teacher labels."""

import hashlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from datasets.cohorts import planar_batches, volume_batches
from datasets.planes import get_inputs
from datasets.volumes import records
from inference.dialogue import planar, volume
from inference.loading import load_model
from inference.receiver import observations
from models.receiver import FlatReceiver, features
from training.schedule import setup


def order(tag, seed, rows):
    stream = f"P5C|20261218_0118|train|{seed}|{tag}"
    rng = np.random.default_rng(
        int(hashlib.sha256(stream.encode()).hexdigest()[:16], 16)
    )
    if tag != "rex":
        return rng.integers(len(rows), size=(1800, 16), dtype=np.int32)
    patients = defaultdict(list)
    for i, row in enumerate(rows):
        patients[row["patient"]].append(i)
    people = sorted(patients)
    indices = rng.integers(len(people), size=(1200, 16), dtype=np.int32)
    return np.array(
        [rng.choice(patients[people[i]]) for i in indices.ravel()], np.int32
    ).reshape(indices.shape)


@torch.no_grad()
def cache_features(batches, model, plane, device, n, temp):
    sums = np.zeros(73)
    squares = np.zeros(73)
    count = 0
    cache = {}
    offset = 0
    for batch in batches:
        if plane:
            session = planar(model, get_inputs(batch.images))
        else:
            visible = torch.as_tensor(batch.valid, device=device)
            session = volume(model.encode(batch.images, batch.spacing, visible))
        target = batch.masks.flatten(1)
        item = observations(session, target=target)
        known = item["known0"]
        before = initial = item["raw"] / temp
        for step in range(2):
            known = known.scatter(
                1, item["loc"][:, 4 * step : 4 * step + 4].long(), True
            )
            after = item["end"][:, step]
            raw = features(item["base"], item["z"][:, step], initial, before, after)[
                ~known
            ].double()
            sums += raw.sum(0).cpu().numpy()
            squares += raw.square().sum(0).cpu().numpy()
            count += len(raw)
            before = after
        item["target"] = target.byte()
        item["volume"] = torch.tensor([refs[0][1] for refs in batch.references])
        for name, x in item.items():
            if name not in cache:
                cache[name] = torch.empty(n, *x.shape[1:], dtype=x.dtype)
            cache[name][offset : offset + len(x)].copy_(x.cpu())
        offset += len(target)
    assert offset == n
    mean = sums / count
    std = np.sqrt(np.maximum(0.0, squares / count - mean**2)).clip(1.0e-4)
    return cache, torch.tensor(np.stack([mean, std]), dtype=torch.float32)


def loss(receiver, cache, plane):
    target = cache.pop("target").float()
    total = cache.pop("volume").float()
    indices = cache["indices"].long()
    local = target.gather(1, indices)
    terms = []
    for prob, known in receiver(cache):
        full = cache["start"].scatter(1, indices, prob)
        hit = (full * target).sum(1)
        mass = full.sum(1) + total
        dice = (2 * hit + 1) / (mass + 1)
        iou = (hit + 1) / (mass - hit + 1)
        overlap = 1 - (dice + iou) * 0.5 if plane else 1 - dice
        mse = ((prob - local).square() * ~known).sum(1) / (16 + (local * ~known).sum(1))
        terms.append((overlap + 0.5 * mse).mean())
    return (terms[0] + 2 * terms[1]) / 3


def train(cfg: dict, data: Path, output: Path, parent: Path, max_steps: int | None):
    device = cfg["device"]
    model, base, signature = load_model(parent, device)
    assert cfg["seed"] == base["seed"]
    torch.backends.cudnn.allow_tf32 = False
    plane = base["method"] == "plane_g"
    temp = 1.35 if plane else 1.4
    tag = {"qata": "qatas", "mos": "moss"}[base["tag"]] if plane else "rex"
    if plane:
        assert base["arch"] == "r50"
        batches = planar_batches(data, base["tag"], device, False, None, "Train")
        rows = range(3362 if tag == "qatas" else 2004)
    else:
        assert base["method"] == "setgeo" and base["refit"]
        rows = records(data, "fit", "tune")
        batches = volume_batches(
            data,
            "fit",
            device,
            False,
            model.shape,
            None,
            "random0",
            groups=["fit", "tune"],
        )
    stream = order(tag, cfg["seed"], rows)
    cache, moments = cache_features(batches, model, plane, device, len(rows), temp)
    setup(device, cfg["seed"], 1)
    torch.backends.cudnn.allow_tf32 = False
    receiver = FlatReceiver(temp, moments).to(device).train()
    opt = torch.optim.AdamW(
        receiver.parameters(), lr=0.001, weight_decay=0.01, foreach=False, fused=False
    )
    n = len(stream)
    warm = n // 10
    for step, indices in enumerate(stream[:max_steps], 1):
        draw = {
            k: v.index_select(0, torch.as_tensor(indices, dtype=torch.long)).to(device)
            for k, v in cache.items()
        }
        opt.param_groups[0]["lr"] = 0.001 * (
            step / warm
            if step <= warm
            else 0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / (n - warm)))
        )
        opt.zero_grad(set_to_none=True)
        objective = loss(receiver, draw, plane)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(
            receiver.parameters(), 5, error_if_nonfinite=True
        )
        opt.step()
    print(step, objective.item())
    torch.save(
        {
            "weights": dict(receiver.named_parameters()),
            "stats": {"common": moments[:, :68], "flat": moments[:, 68:]},
            "temp": temp,
            "g": signature,
            "arm": "A-flat",
            "ds": tag,
            "seed": cfg["seed"],
        },
        output,
    )
