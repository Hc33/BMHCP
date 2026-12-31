"""Single-view development audit on a common two-round response-contrast trajectory."""

from collections import defaultdict

import numpy as np
import torch

from datasets.planes import get_inputs
from inference.dialogue import planar, volume
from inference.multiview import contrast
from inference.session import pivots


def rank_correlation(x, y, legal):
    """Batched Spearman with average ranks for exact ties."""

    def center(scores):
        delta = scores[:, :, None] - scores[:, None, :]
        ranks = (
            (delta.gt(0).float() + 0.5 * delta.eq(0).float()) * legal[:, None]
        ).sum(2)
        return (ranks - 0.5 * legal.sum(1, keepdim=True)) * legal

    a, b = center(x), center(y)
    denominator = (a.square().sum(1) * b.square().sum(1)).sqrt()
    return (a * b).sum(1) / denominator.clamp_min(1.0e-12), denominator > 0


def examine(state):
    """Compare full support with the 1,024-site estimate at fixed candidates and history."""
    questions = state.proposals()
    probability = state.cur.gather(1, questions)
    legal = ~state.known.gather(1, questions)
    basis, chunk = state.basis, state.chunk
    try:
        state.basis, state.chunk = state.limit, 4
        yes, no, _, weights = state.differences(questions)
        full, _ = contrast(probability, yes, no, weights)
    finally:
        state.basis, state.chunk = basis, chunk
    yes, no, _, weights = state.differences(questions)
    approx, vectors = contrast(probability, yes, no, weights)
    gram = vectors.transpose(1, 2).bmm(vectors)
    gram.diagonal(dim1=1, dim2=2).copy_(approx)
    chosen = pivots(gram, legal, 4, 0.05)
    best = full.masked_fill(~legal, -torch.inf).max(1).values
    selected = full.gather(1, chosen[:, :1])[:, 0]
    regret = (best - selected) / best.clamp_min(1.0e-30)
    rho, defined = rank_correlation(full, approx, legal)
    return questions.gather(1, chosen), torch.stack(
        [rho, defined, regret, best > 0], 1
    ).double().cpu().numpy()


@torch.inference_mode()
def summarize(model, plane: bool, batches):
    """Equal round and target weights within each independent image or patient."""
    values = defaultdict(list)
    for batch in batches:
        if plane:
            state = planar(model, get_inputs(batch.images))
        else:
            visible = torch.as_tensor(batch.valid, device=model.device)
            state = volume(model.encode(batch.images, batch.spacing, visible))
        for index in range(2):
            locations, metrics = examine(state)
            for row, observation in zip(batch.rows, metrics, strict=True):
                values[row["id" if plane else "patient"]].append(observation)
            if index == 0:
                for point in locations.split(1, 1):
                    state.pending = point
                    query = state.indices.gather(1, point)
                    state.answer(batch.masks.flatten(1).gather(1, query).float())
    if not values:
        raise ValueError("No development samples")
    rho, defined, regret, positive = np.mean(
        [np.mean(items, 0) for items in values.values()], 0
    )
    return {
        "units": len(values),
        "states": sum(map(len, values.values())),
        "spearman": rho / defined if defined else None,
        "regret_pct": 100 * regret / positive if positive else None,
    }
