"""A-flat is a common receiver for fixed histories. Its outputs never guide acquisition."""

import torch
from torch import nn


def features(base, messages, initial, before, after):
    delta = after - before
    common = torch.cat(
        (base, messages, torch.stack((initial, before, after, delta), -1)), -1
    )
    flat = torch.stack(
        (
            delta.relu(),
            (-delta).relu(),
            delta.abs(),
            delta.square() / (1 + delta.abs()),
            delta.tanh(),
        ),
        -1,
    )
    return torch.cat((common, flat), -1)


class FlatReceiver(nn.Module):
    """Predict a per-site residual from 73 standardized features, round and previous residual."""

    def __init__(self, temp: float, moments: torch.Tensor):
        super().__init__()
        self.temp = temp
        self.mlp = nn.Sequential(
            nn.Linear(75, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.register_buffer("mean", moments[0].contiguous())
        self.register_buffer("scale", moments[1].contiguous())

    def forward(self, observations):
        initial = observations["raw"] / self.temp
        before = initial
        known = observations["known0"]
        answer_map = torch.zeros_like(initial)
        previous = torch.zeros_like(initial)
        for step in range(2):
            span = slice(4 * step, 4 * step + 4)
            loc = observations["loc"][:, span].long()
            known = known.scatter(1, loc, True)
            answer_map = answer_map.scatter(
                1, loc, observations["ans"][:, span].float()
            )
            after = observations["end"][:, step]
            raw = features(
                observations["base"], observations["z"][:, step], initial, before, after
            )
            normalized = (raw - self.mean) / self.scale
            phase = torch.full_like(after[..., None], (step + 1) * 0.5)
            inputs = torch.cat(
                (
                    normalized[..., :68],
                    phase,
                    previous[..., None],
                    normalized[..., 68:],
                ),
                -1,
            )
            previous = self.mlp(inputs).squeeze(-1).masked_fill(known, 0.0)
            yield torch.where(known, answer_map, (after + previous).sigmoid()), known
            before = after
