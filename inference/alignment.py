"""B10 evaluates every binary prefix on 1,024 sites before requesting a batch of four."""

import torch

from inference.hazards import conditional, integral
from inference.session import reduce_session
from models.shocks import arrays


def edges_all(net, m):
    p = torch.arange(48, device=m.mem.device)[None].expand(len(m.mem), -1)
    return net.edges(m.st, p)


class TryAll:
    """Propagate both outcomes at each step, with the latest reply as most significant bit."""

    def __init__(self, m, ix):
        self.m = m = reduce_session(m, ix)
        self.pos, self.neg = edges_all(m.net, m)
        self.mem = m.mem
        assert self.mem.size(2) == 1 and self.mem.size(3) == 32 and (not m.noise)

    def split(self, j):
        p = self.pos.gather(2, j[:, None, :, None].expand(-1, self.pos.size(1), -1, 16))
        n = self.neg.gather(2, j[:, None, :, None].expand(-1, self.neg.size(1), -1, 16))
        return self.both(p, n)

    def both(self, p, n):
        w = torch.ones((len(p), p.size(2)), dtype=p.dtype, device=p.device)
        return (self.m.net.merge(p, n, w * 0.0), self.m.net.merge(p, n, w))

    def advance(self, j):
        a, c = self.split(j)
        self.mem = torch.cat(
            [self.m.net.append(self.mem, a), self.m.net.append(self.mem, c)], 2
        )

    def forecast(self, start, stop):
        b, n, r, h = self.mem.shape
        zero, one = self.both(self.pos[:, :, start:stop], self.neg[:, :, start:stop])
        msg = torch.stack((zero, one), 3)
        a = self.mem[:, :, None, None]
        v = msg.unsqueeze(-2)
        z = torch.cat(
            [a[..., :24] + v[..., :24], torch.maximum(a[..., 24:], v[..., 24:])], -1
        )
        p = self.m.estimate(z.reshape(b, n, -1, h))
        return p.view(b, n, stop - start, 2 * r)


def forecast(worlds, weights, q, memory=96):
    b, k = q.shape
    n = worlds[0].mem.size(1)
    L = 2 << k
    out = worlds[0].mem.new_zeros(b, n, 48, L)
    if len(worlds) == 1:
        weights = torch.ones_like(weights)
    jump = max(1, memory // L)
    for v, m in enumerate(worlds):
        for i in range(0, 48, jump):
            j = min(i + jump, 48)
            out[:, :, i:j].addcmul_(m.forecast(i, j), weights[:, v, None, i:j])
    ids = torch.arange(48, device=q.device)
    a = out.permute(0, 2, 1, 3)
    bits = arrays(k + 1, q.device)[0].T.float()
    a[:, ids, ids] = bits[-1][None, None]
    if k:
        a.scatter_(
            2,
            q[:, None, :, None].expand(-1, 48, -1, L),
            bits[None, None, :k].expand(b, 48, -1, -1),
        )
    return a


def select_aligned(receivers, sites, weights, mean, law):
    """Greedy alignment between posterior deviations and trial actions, all reductions FP64."""
    worlds = [TryAll(o.members[0], sites) for o in receivers]
    chosen = sites[:, :0]
    rows = torch.arange(len(sites), device=sites.device)
    for step in range(4):
        probability, joint = integral(law, chosen)
        posterior = conditional(law, chosen) / probability[:, None]
        actions = forecast(worlds, posterior.float(), chosen).double()
        independent = mean[:, None, :, None] * probability[:, :, None]
        scores = 2 * ((actions * (joint - independent)).sum(-1) * weights[:, None]).sum(
            -1
        )
        scores.scatter_(1, chosen, -torch.inf)
        column = scores.argmax(1)
        chosen = torch.cat([chosen, column[:, None]], 1)
        if step < 3:
            for world in worlds:
                world.advance(column[:, None])
    return chosen, posterior[rows, :, column]
