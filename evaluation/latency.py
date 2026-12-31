"""Single-image interleaved timing of the packed B10 and BMHCP implementations."""

import json
import time
from copy import copy
from types import SimpleNamespace as NS

import numpy as np
import torch

from datasets.planes import get_inputs, load
from inference import multiview as mv
from inference.alignment import TryAll
from inference.auxiliary import atlas, mix
from inference.dialogue import planar
from inference.hazards import conditional, integral, kernel
from models.shocks import arrays, design, laws, tags
from training.auxiliary import seed


def wrap(d, o, items):
    p = copy(d.members[0])
    net = p.net
    assert len(d.cur) == 1 and (not p.noise)
    p.st = {k: torch.cat([a.st[k] for a in items], 0) for k in p.st}
    bias0 = p.st["offset"]
    p.st["offset"] = o.out(p.st["base"]).float()
    p.net = o
    n = len(items)
    b = len(d.cur)
    assert n == 10 and b == 1
    p.cur = torch.cat([a.prior for a in items], 0)
    for k in ["known", "obs", "indices", "mem"]:
        t = getattr(p, k)
        setattr(p, k, t.expand(n, *t.shape[1:]))
    p.xyz = p.st["xyz"]
    images = torch.cat([a.features for a in items])
    base = p.st["raw"] / p.temp
    return NS(
        m=p,
        g=net,
        gs=dict(p.st, offset=bias0),
        current=p.cur,
        prior=p.cur,
        images=images,
        glog=base,
        olog=base,
        pi=torch.full((1, n), 1.0 / n, device=p.cur.device, dtype=torch.double),
        n=n,
        step=0,
        q=d.indices[:, :0],
        a=d.cur[:, :0],
    )


def shared(h, q, a):
    p = h.m
    net = p.net
    q0 = q.expand(h.n, -1)
    a0 = a.expand(h.n, -1)
    z = net.merge(*net.edges(p.st, q0), a0)
    for u in z.split(1, 2):
        p.mem = net.append(p.mem, u)
    p.known = p.known.scatter(1, q0, True)
    p.obs = p.obs.scatter(1, q0, a0)
    h.q = torch.cat([h.q, q], 1)
    h.a = torch.cat([h.a, a], 1)
    h.step += 4
    h.olog = net.logits(p.st, p.mem).squeeze(-1) / p.temp
    p.cur = torch.where(p.known, p.obs, h.olog.sigmoid())
    if h.step < 8:
        h.glog = h.g.logits(h.gs, p.mem).squeeze(-1) / p.temp
        h.current = torch.where(p.known, p.obs, h.glog.sigmoid())
    return p.cur[None]


def environment(h, d, nets):
    m = h.m
    k = h.n
    g = mv.fork(d)
    g.known = m.known[:1]
    g.cur = mix(h.current[None], h.pi.float())
    q = g.proposals()
    ix, w = mv.sparse_grid(g, q)
    f = h.images.index_select(2, ix[0])
    raw = f[:, 0] / m.temp
    ct = m.st["ct"].index_select(1, ix[0])
    mass = d.start.sum(1, keepdim=True) + (h.prior - d.start.gather(1, d.indices)).sum(
        1, keepdim=True
    )
    features = design(
        "plane",
        d.indices.gather(1, ix).expand(k, -1),
        ct,
        f[:, 1:].tanh().half().transpose(1, 2),
        raw,
        h.glog.index_select(1, ix[0]),
        h.olog.index_select(1, ix[0]),
        ct.new_ones(k, 3),
        mass,
        h.step,
    )
    prob = nets["unary"](features)
    private, common = laws(prob, *nets["distance"](features, prob))
    dist = NS(p=prob.double(), d=private, h=common)
    mu = (dist.p[None] * h.pi[:, :, None]).sum(1)
    wg = w.double()[None].masked_fill(g.known.gather(1, ix), 0.0)
    hh = kernel(dist.d[None], dist.h[None], h.pi)
    return NS(
        q=q, ix=ix, weight=wg, p=mu, law=hh, pi=h.pi, raw=dist, sampling=w, owner=h
    )


def packed_align(e):
    env = e.owner
    V = env.n
    world = TryAll(env.m, e.ix.expand(V, -1))
    q = e.q[:, :0]
    for k in range(4):
        p, g = integral(e.law, q)
        c = conditional(e.law, q)
        weight = (c / p[:, None]).float()
        n = e.p.size(1)
        L = 2 << k
        out = torch.zeros(1, n, 48, L, dtype=torch.float32, device=q.device)
        jump = max(1, 96 // L)
        for start in range(0, 48, jump):
            stop = min(start + jump, 48)
            u = world.forecast(start, stop)
            for v in range(V):
                out[:, :, start:stop].addcmul_(
                    u[v : v + 1], weight[:, v, None, start:stop]
                )
        a = out.permute(0, 2, 1, 3)
        ids = torch.arange(48, device=q.device)
        bits = arrays(k + 1, q.device)[0].T.float()
        a[:, ids, ids] = bits[-1][None, None]
        if k:
            a.scatter_(
                2,
                q[:, None, :, None].expand(-1, 48, -1, L),
                bits[None, None, :k].expand(1, 48, -1, -1),
            )
        z = a.double() * (g - e.p[:, None, :, None] * p[:, :, None, :])
        values = 2 * (z.sum(-1) * e.weight[:, None]).sum(-1)
        pick = values.scatter(1, q, -torch.inf).argmax(1)
        q = torch.cat([q, pick[:, None]], 1)
        if k < 3:
            world.advance(pick[:, None].expand(V, -1))
    return (q, (c / p[:, None])[0, :, pick.item()][None])


def fused(vs):
    assert all(w.temp == vs[0].temp and w.st.keys() == vs[0].st.keys() for w in vs)
    return (
        {k: torch.cat([w.st[k] for w in vs]) for k in vs[0].st},
        torch.cat([w.mem for w in vs]),
    )


def hquery(vs, net, w, known):
    k = len(vs)
    C = 48
    mixed = (torch.stack([u.cur for u in vs], 1) * w[:, :, None]).sum(1)
    bar = mixed.clamp(1e-06, 1.0 - 1e-06)
    q = mv.select_candidates(bar, known, "cover16", C)
    pts, weight = mv.strata(bar.shape[1], 1024, C, q.device)
    order = (
        (bar * (1.0 - bar))
        .masked_fill(known, -1.0)
        .scatter(1, q, -2.0)
        .argsort(1, descending=True)
    )
    ix = torch.cat([q, order.index_select(1, pts)], 1)
    m = mixed.gather(1, ix)
    states, mem = fused(vs)
    sub = {
        key: v.index_select(2 if key == "xyz" else 1, ix[0])
        for key, v in states.items()
    }
    old = mem.index_select(1, ix[0])
    slots = torch.arange(C, device=q.device)[None].expand(k, -1)
    edges = net.edges(sub, slots)

    def future(bit):
        updated = net.append(
            old, net.merge(*edges, torch.full_like(slots, bit, dtype=torch.float32))
        )
        prob = (
            (net.logits(sub, updated) / vs[0].temp)
            .sigmoid()
            .scatter(1, slots[:, None], bit)
        )
        total = torch.zeros_like(prob[:1])
        for j in range(k):
            total.add_(prob[j : j + 1] * w[:, j : j + 1, None])
        return total

    y, n = (future(1.0), future(0.0))
    p = m[:, :C]
    g = mv.response_gram(p, y, n, m, weight, "R")
    j = mv.pivots(g, ~known.gather(1, q), 4, 0.05)
    return q.gather(1, j)


def hupdate(vs, net, q, b):
    st, old = fused(vs)
    h = net.merge(*net.edges(st, q.expand(len(vs), -1)), b.expand(len(vs), -1))
    for z in h.split(1, 2):
        old = net.append(old, z)
    logit = net.logits(st, old).squeeze(2) / vs[0].temp
    prob = logit.sigmoid()
    for j, vw in enumerate(vs):
        vw.cur = prob[j : j + 1]
        vw.logit = logit[j : j + 1]
        vw.mem = old[j : j + 1]


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def measure(model, x, truth, nets, policy):
    """Include encoding and both rounds. Exclude simulator, I/O and peak allocator cache."""
    torch.cuda.reset_peak_memory_stats()
    idle = torch.cuda.memory_allocated()
    start = clock()
    session = planar(model, x)
    net = model.response
    if policy == "BMHCP":
        bank = mv.build_2d_views_g(session, model, x)
    else:
        items = atlas(session, model, x, profile=True)
        packed = wrap(session, nets["o0"], items)
    ready = clock()
    known = session.known
    locations = session.indices[:, :0]
    answers = locations.float()
    elapsed = 0.0
    for _ in range(2):
        begin = clock()
        if policy == "BMHCP":
            weights = mv.bayes_weights(bank, locations, answers, tau=0.5)
            chosen = hquery(bank, net, weights, known)
        else:
            env = environment(packed, session, nets)
            columns, posterior = packed_align(env)
            chosen = env.q.gather(1, columns)
            del env
        points = session.indices.gather(1, chosen)
        elapsed += clock() - begin
        bits = truth.gather(1, points).float()
        begin = clock()
        if policy == "BMHCP":
            known = known.scatter(1, chosen, True)
            locations = torch.cat((locations, chosen), 1)
            answers = torch.cat((answers, bits), 1)
            hupdate(bank, net, chosen, bits)
            weights = mv.bayes_weights(bank, locations, answers, tau=0.5)
            display = mv.mix_views_display(session, bank, weights, locations, answers)
        else:
            packed.pi = posterior.gather(
                2, tags(bits)[:, None, None].expand(-1, 10, 1)
            ).squeeze(2)
            packed.pi = packed.pi / packed.pi.sum(1, keepdim=True)
            pred = shared(packed, chosen, bits)
            locations, answers = packed.q, packed.a
            display = session.start.scatter(
                1,
                session.indices,
                mix(pred, packed.pi.float()).scatter(1, locations, answers),
            )
        elapsed += clock() - begin
    allocated = (torch.cuda.max_memory_allocated() - idle) / 2**20
    return (
        [(ready - start + elapsed) * 1000, elapsed * 1000, allocated],
        session.indices.gather(1, locations),
        display,
    )


@torch.inference_mode()
def benchmark(args, model):
    """Use only the two published packed arms, preserving their relative order."""
    torch.set_num_threads(1)
    samples = load(args.data, args.dataset, "Val", "cuda", limit=22)
    tag = {"qata": "qatas", "mos": "moss"}[args.dataset]
    rng = np.random.default_rng(seed("S2", tag))
    methods = {2: "BMHCP", 5: "B10"}
    records = {method: [] for method in methods.values()}
    for i in range(22):
        x = get_inputs(samples.x[i : i + 1])
        truth = samples.y[i : i + 1].flatten(1)
        for index in rng.permutation(10):
            if index in methods:
                policy = methods[index]
                values, _, _ = measure(model, x, truth, args.aux_models, policy)
                if i >= 2:
                    records[policy].append(values)
    report = {}
    for policy, rows in records.items():
        total, cached, peak = np.asarray(rows).T
        report[policy] = {
            "n": len(rows),
            "median_ms": np.median(total),
            "q25_ms": np.quantile(total, 0.25),
            "q75_ms": np.quantile(total, 0.75),
            "cached_ms": np.median(cached),
            "max_incremental_MiB": peak.max(),
        }
    args.output.mkdir(parents=True)
    (args.output / "latency.json").write_text(json.dumps(report, indent=2))
    print(report)
