"""Aligned transforms, hypothetical branch updates, history weighting and response-Gram selection."""

from __future__ import annotations

import copy
from types import SimpleNamespace as NS

import numpy as np
import torch

from inference.session import choose_candidates, pivots, reduce_session, strata
from models.geometry import (
    EPS,
    gather,
)


def contrast(v, yes, no, weight):
    """Return B x C diagonal utilities and B x R x C weighted response vectors."""
    var = v * (1.0 - v)
    shift = (yes - no) * var[:, None]
    den = var.clamp_min(EPS)
    vector = shift * torch.sqrt(weight[None, :, None] / den[:, None])
    score = (shift.square() * weight[None, :, None]).sum(1) / den
    return (score, vector)


def response_gram(
    p_q: torch.Tensor,
    Y_bar: torch.Tensor,
    N_bar: torch.Tensor,
    m_bar: torch.Tensor,
    site_weights: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Return a B x C x C Gram matrix over C candidate questions.

    Trial maps have shape B x R x C for R integration sites. In ESC mode
    preserve the branch-contrast correlations and replace the diagonal
    by expected squared change. Keep the original FP32 operation order.
    """
    S, V = contrast(p_q, Y_bar, N_bar, site_weights)
    G = V.transpose(1, 2).bmm(V)
    G.diagonal(dim1=1, dim2=2).copy_(S)
    if mode == "R":
        M = G
    else:
        E = (
            (
                p_q[:, None] * (Y_bar - m_bar[:, :, None]).square()
                + (1.0 - p_q[:, None]) * (N_bar - m_bar[:, :, None]).square()
            )
            * site_weights[None, :, None]
        ).sum(1)
        sd = S.sqrt()
        cos = (G / (sd[:, :, None] * sd[:, None]).clamp_min(1e-25)).clamp(-1.0, 1.0)
        M = cos * (E[:, None] * E[:, :, None]).sqrt()
        M.diagonal(dim1=1, dim2=2).copy_(E)
    return M


def fork(d):
    t = copy.copy(d)
    t.members = [copy.copy(u) for u in d.members]
    for b in [t] + t.members:
        for name in ("asked", "answered", "committed", "plan"):
            if hasattr(b, name):
                setattr(b, name, copy.copy(getattr(b, name)))
    return t


@torch.no_grad()
def force(d, loc: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Commit a batch of revealed binary answers into session d and return full-grid FP32 probabilities."""
    m = d.members[0]
    state = m.mem
    for a in range(loc.shape[1]):
        q = loc[:, a : a + 1]
        state = m.net.append(
            state, m.net.merge(*m.net.edges(m.st, q), bits[:, a : a + 1])
        )
    m.mem = state
    d.known = m.known = m.known.scatter(1, loc, True)
    m.obs = m.obs.scatter(1, loc, bits)
    dist = (
        (m.xyz[:, :, :, None] - gather(m.xyz, loc)[:, :, None]).square().sum(1).amin(2)
    )
    d.min_d = m.min_d = torch.minimum(m.min_d, dist)
    p = m.estimate(m.mem).squeeze(-1)
    d.cur = m.cur = torch.where(m.known, m.obs, p)
    pos = m.indices.gather(1, loc)
    m.asked.append(pos)
    m.answered.append(bits)
    d.asked.append(pos)
    d.answered.append(bits)
    return d.start.scatter(1, d.indices, d.cur)


def sparse_grid(d, q: torch.Tensor, r: int = 1024):
    pts, w = strata(d.limit, r, q.shape[1], q.device)
    rank = (
        (d.cur * (1.0 - d.cur))
        .masked_fill(d.known, -1.0)
        .scatter(1, q, -2.0)
        .argsort(1, descending=True)
    )
    return (torch.cat((q, rank.index_select(1, pts)), 1), w)


@torch.no_grad()
def _single_trials(d, mode: str):
    """Clamp each trial label before evaluating its effect on the integration sites."""
    assert mode in ("R", "E") and d.noise == 0 and (len(d.members) == 1)
    q = d.proposals()
    ix, w = sparse_grid(d, q, 1024)
    m = reduce_session(d.members[0], ix)
    C = q.shape[1]
    trial_indices = torch.arange(C, device=q.device)[None].expand(len(q), -1)
    pos, neg = m.net.edges(m.st, trial_indices)
    yes_bits = torch.ones_like(trial_indices, dtype=pos.dtype)
    no_bits = torch.zeros_like(trial_indices, dtype=pos.dtype)
    Y = m.estimate(m.net.append(m.mem, m.net.merge(pos, neg, yes_bits))).scatter(
        1, trial_indices[:, None], 1.0
    )
    N = m.estimate(m.net.append(m.mem, m.net.merge(pos, neg, no_bits))).scatter(
        1, trial_indices[:, None], 0.0
    )
    p = d.cur.gather(1, q)
    legal = ~d.known.gather(1, q)
    return q, legal, p, Y, N, m.cur, w


@torch.no_grad()
def proposal(d, mode: str):
    """Return four support indices using branch contrast (R) or expected change (E)."""
    q, legal, p, Y, N, current, w = _single_trials(d, mode)
    gram = response_gram(p, Y, N, current, w, mode)
    return q.gather(1, pivots(gram, legal, 4, 0.05))


@torch.no_grad()
def sequential_proposal(d, mode: str):
    """One point at a time. This baseline observes a reply before selecting the next site."""
    q, legal, p, Y, N, current, w = _single_trials(d, mode)
    if mode == "R":
        S, _ = contrast(p, Y, N, w)
        val = S
    else:
        val = (
            (
                p[:, None] * (Y - current[:, :, None]).square()
                + (1.0 - p[:, None]) * (N - current[:, :, None]).square()
            )
            * w[None, :, None]
        ).sum(1)
    val = val.masked_fill(~legal, -1e30)
    col = val.argmax(dim=1, keepdim=True)
    return q.gather(1, col)


def make_view_state_g(session, response, out_tensor: torch.Tensor, xyz: torch.Tensor):
    """Build exact single-view state under frozen G."""
    base_m = session.members[0]
    f = gather(out_tensor.flatten(2), session.indices)
    ct = session.contexts[0].x[:, 0].flatten(1).gather(1, session.indices)
    st = response.states(f, ct, xyz)
    prior_logit = st["raw"] / base_m.temp
    prior = prior_logit.sigmoid()
    mem = torch.zeros_like(base_m.mem)
    return NS(
        st=st,
        prior=prior,
        cur=prior.clone(),
        logit=prior_logit.clone(),
        mem=mem,
        temp=base_m.temp,
    )


def append_answers_g(views, response, loc: torch.Tensor, bits: torch.Tensor):
    for view in views:
        s = view.mem
        for a in range(loc.shape[1]):
            q = loc[:, a : a + 1]
            pos, neg = response.edges(view.st, q)
            s = response.append(s, response.merge(pos, neg, bits[:, a : a + 1]))
        view.mem = s
        z = response.logits(view.st, s).squeeze(2) / view.temp
        view.logit = z
        view.cur = z.sigmoid()


def bayes_weights(
    views, all_loc: torch.Tensor, all_bits: torch.Tensor, tau: float = 0.5
) -> torch.Tensor:
    """Score B x K view priors on the supplied history only, returning normalized weights."""
    priors = torch.stack([view.prior for view in views], dim=1)
    B, K, _ = priors.shape
    if all_loc.shape[1] == 0 or tau <= 0.0:
        return torch.full((B, K), 1.0 / K, device=priors.device, dtype=torch.float32)
    q_idx = all_loc[:, None, :].expand(-1, K, -1)
    v = priors.gather(2, q_idx)
    ll = (
        torch.where(all_bits[:, None, :].bool(), v, 1.0 - v)
        .clamp_min(1e-05)
        .log()
        .sum(dim=2)
    )
    return (tau * ll).softmax(dim=1)


def mix_views_display(
    session,
    views,
    weights: torch.Tensor,
    all_loc: torch.Tensor,
    all_bits: torch.Tensor,
    logit_space: bool = True,
) -> torch.Tensor:
    """Fuse on support, overwrite observed bits and restore the original off-support map."""
    if logit_space:
        logits = torch.stack([view.logit for view in views], dim=1)
        mixed_u = (logits * weights[:, :, None]).sum(dim=1).sigmoid()
    else:
        probs = torch.stack([view.cur for view in views], dim=1)
        mixed_u = (probs * weights[:, :, None]).sum(dim=1).clamp(0.0, 1.0)
    if all_loc.shape[1] > 0:
        mixed_u = mixed_u.scatter(1, all_loc, all_bits)
    return session.start.scatter(1, session.indices, mixed_u)


def select_candidates(
    p_map: torch.Tensor,
    known: torch.Tensor,
    scheme: str = "cover16",
    pool_size: int = 48,
):
    """Map the paper's top-k and cover16 protocols to the same support selector."""
    return choose_candidates(
        p_map, known, pool_size, "top" if scheme == "topk" else scheme
    )


def dispersion_baseline(p, probs, w, q, positions, arm, dim):
    """E ranks between-view variance and F ranks entropy. Both disperse four points."""
    v = (w[:, :, None] * (probs - p[:, None]) ** 2).sum(1)
    score = (v if arm == "E" else -(p * p.log() + (1 - p) * (1 - p).log())).gather(1, q)
    x = positions
    xyz = torch.stack(
        [x // 1024, x // 32 % 32, x % 32] if dim == 3 else [x // 224, x % 224], -1
    ).float()
    ans = []
    for _ in range(4):
        i = score.argmax(1, keepdim=True)
        ans.append(q.gather(1, i))
        ds = ((xyz - xyz.gather(1, i[:, :, None].expand(-1, -1, dim))) ** 2).sum(-1)
        score = (score * (1 - 0.93 * torch.exp(-ds / 6))).scatter(1, i, -1.0)
    return torch.cat(ans, 1)


def select_g(
    arm,
    d,
    dim,
    views,
    response,
    weights: torch.Tensor,
    known: torch.Tensor,
    mode: str,
    pool_scheme: str,
    tau_step: float = 0.0,
    pool_size: int = 48,
):
    """Select four support indices and return them with the candidate shortlist.

    A/B use the original view for shortlisting, A/C for trial maps.
    D uses the full view bank at both stages. E/F skip counterfactuals.
    Candidate probabilities precede any restriction of the trial views.
    """
    B, U = known.shape
    view_probs = torch.stack([view.cur for view in views], dim=1)
    mixture = (view_probs * weights[:, :, None]).sum(dim=1).clamp(1e-06, 1.0 - 1e-06)
    q = select_candidates(
        view_probs[:, 0] if arm in ("A", "B") else mixture,
        known,
        scheme=pool_scheme,
        pool_size=pool_size,
    )
    if arm in ("E", "F"):
        return (
            dispersion_baseline(
                mixture, view_probs, weights, q, d.indices.gather(1, q), arm, dim
            ),
            q,
        )
    C = q.shape[1]
    uncert = (mixture * (1.0 - mixture)).masked_fill(known, -1.0)
    pts, site_weights = strata(U, 1024, C, q.device)
    rank = uncert.scatter(1, q, -2.0).argsort(1, descending=True)
    ix = torch.cat((q, rank.index_select(1, pts)), dim=1)
    R = ix.shape[1]
    sub_views = []
    for view in views:
        st = view.st
        reduced_state = {
            "xyz": gather(st["xyz"], ix),
            "ct": st["ct"].gather(1, ix),
            "raw": st["raw"].gather(1, ix),
            "base": st["base"].gather(
                1, ix[:, :, None].expand(-1, -1, st["base"].shape[-1])
            ),
            "dr": st["dr"].gather(1, ix),
            "other": st["other"].gather(
                1, ix[:, :, None].expand(-1, -1, st["other"].shape[-1])
            ),
            "offset": st["offset"].gather(
                1, ix[:, :, None].expand(-1, -1, st["offset"].shape[-1])
            ),
        }
        sub_mem = view.mem.gather(
            1, ix[:, :, None, None].expand(-1, -1, view.mem.shape[2], view.mem.shape[3])
        )
        sub_views.append(
            NS(
                st=reduced_state,
                mem=sub_mem,
                cur=view.cur.gather(1, ix),
                temp=view.temp,
            )
        )
    current_probs = torch.stack([view.cur for view in sub_views], dim=1)
    m_bar = (current_probs * weights[:, :, None]).sum(dim=1)
    p_q = m_bar[:, :C]
    if arm in ("A", "C"):
        sub_views = sub_views[:1]
        weights = torch.ones_like(weights[:, :1])
        m_bar = current_probs[:, 0]
    candidate_probs = current_probs[:, :, :C].clamp(1e-05, 1.0 - 1e-05)
    if tau_step > 0.0 and len(sub_views) > 1:
        yes_weights = weights[:, :, None] * candidate_probs.pow(tau_step)
        yes_weights = yes_weights / yes_weights.sum(dim=1, keepdim=True).clamp_min(
            1e-12
        )
        no_weights = weights[:, :, None] * (1.0 - candidate_probs).pow(tau_step)
        no_weights = no_weights / no_weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    else:
        yes_weights = weights[:, :, None].expand(-1, -1, C)
        no_weights = weights[:, :, None].expand(-1, -1, C)
    Y_bar = torch.zeros((B, R, C), device=q.device, dtype=torch.float32)
    N_bar = torch.zeros((B, R, C), device=q.device, dtype=torch.float32)
    trial_indices = torch.arange(C, device=q.device)[None].expand(B, -1)
    yes_bits = torch.ones_like(trial_indices, dtype=torch.float32)
    no_bits = torch.zeros_like(trial_indices, dtype=torch.float32)
    for k, view in enumerate(sub_views):
        pos, neg = response.edges(view.st, trial_indices)
        py = (
            response.logits(
                view.st, response.append(view.mem, response.merge(pos, neg, yes_bits))
            )
            / view.temp
        ).sigmoid()
        pn = (
            response.logits(
                view.st, response.append(view.mem, response.merge(pos, neg, no_bits))
            )
            / view.temp
        ).sigmoid()
        py = py.scatter(1, trial_indices[:, None], 1.0)
        pn = pn.scatter(1, trial_indices[:, None], 0.0)
        Y_bar.add_(py * yes_weights[:, k : k + 1, :])
        N_bar.add_(pn * no_weights[:, k : k + 1, :])
    legal = ~known.gather(1, q)
    M = response_gram(p_q, Y_bar, N_bar, m_bar, site_weights, mode)
    col = pivots(M, legal, 4, 0.05)
    return (q.gather(1, col), q)


@torch.no_grad()
def build_2d_views_g(session, model, raw_x: torch.Tensor):
    """10 strictly in-window 2D views (identity + hflip + 4 +-8px shifts x {noflip, hflip}).
    Works identically for QaTa (3ch X-ray) and MosMed (1ch/3ch CT)."""
    response = session.members[0].net
    fallback = session.contexts[0].outputs
    views = [make_view_state_g(session, response, fallback, session.xyz)]
    H, W = (raw_x.shape[-2], raw_x.shape[-1])
    shifts = [(0, 0), (-8, 0), (8, 0), (0, -8), (0, 8)]
    for k in range(1, 10):
        dy, dx = shifts[k // 2]
        do_flip = bool(k % 2)

        def sl(v, L):
            return slice(max(v, 0), min(L + v, L))

        orig = (..., sl(-dy, H), sl(-dx, W))
        dest = (..., sl(dy, H), sl(dx, W))
        z = torch.zeros_like(raw_x)
        z[dest] = raw_x[orig]
        raw, _, feat = model(z.flip(-1) if do_flip else z)
        inp = torch.cat([raw, feat], dim=1)
        out = fallback.clone()
        out[orig] = (inp.flip(-1) if do_flip else inp)[dest]
        views.append(make_view_state_g(session, response, out, session.xyz))
    return views


@torch.no_grad()
def build_3d_adapt6_views_g(session, spacing: np.ndarray):
    """1 original anchor + 6 lesion-scale-adaptive seed-anchor offsets (zero GT, zero border clamping)."""
    c = session.contexts[0]
    net = c.engine.net
    response = session.members[0].net
    B = c.x.shape[0]
    D, H, W = (24, 32, 32)
    vol_vox = session.start.sum(dim=1).clamp_min(4.0)
    vox_mm3 = torch.as_tensor(
        np.prod(spacing, axis=1), device=c.x.device, dtype=torch.float32
    )
    r_eff = (3.0 * vol_vox * vox_mm3 / (4.0 * np.pi)).pow(1.0 / 3.0)
    rad = (0.45 * r_eff).clamp(1.5, 4.5)
    views = [make_view_state_g(session, response, c.outputs, session.xyz)]
    for dz, dy, dx in [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ]:
        u = torch.tensor([dz, dy, dx], device=c.x.device, dtype=c.xyz.dtype).view(
            1, 3, 1
        )
        delta = u * rad.view(B, 1, 1)
        sq = (c.xyz - delta).square().sum(1).view(B, D, H, W)
        x = c.x.clone()
        x[:, 2] = (-sq / 8.0).exp()
        x[:, 3] = (torch.log1p(sq) * 0.32 - 1.0).clamp(-1.0, 1.5)
        out = net(x.contiguous(memory_format=torch.channels_last_3d))
        views.append(make_view_state_g(session, response, out, session.xyz - delta))
    return views


@torch.no_grad()
def spawn_3d_r1_reanchored_g(
    session, loc1: torch.Tensor, bits1: torch.Tensor, p_r1_u: torch.Tensor
):
    """Add a soft center of mass and the farthest and mean positive click anchors."""
    c = session.contexts[0]
    net = c.engine.net
    response = session.members[0].net
    B = c.x.shape[0]
    D, H, W = (24, 32, 32)
    w_fg = p_r1_u.pow(2)
    w_sum = w_fg.sum(dim=1, keepdim=True)
    com_xyz = (session.xyz * w_fg[:, None, :]).sum(
        dim=2, keepdim=True
    ) / w_sum.clamp_min(0.0001)[:, None, :]
    com_xyz = torch.where(w_sum[:, None, :] > 1.0, com_xyz, torch.zeros_like(com_xyz))
    q_xyz = gather(session.xyz, loc1)
    q_r2 = q_xyz.square().sum(dim=1)
    pos_score = torch.where(bits1 > 0.5, q_r2 + 0.001, torch.full_like(q_r2, -1.0))
    best_j = pos_score.argmax(dim=1)
    has_pos = pos_score.amax(dim=1) > 0.0
    far_pos_xyz = q_xyz.gather(2, best_j[:, None, None].expand(-1, 3, 1))
    pos_cnt = bits1.sum(dim=1, keepdim=True)
    mean_pos_xyz = (q_xyz * bits1[:, None, :]).sum(
        dim=2, keepdim=True
    ) / pos_cnt.clamp_min(1.0)[:, None, :]
    far_pos_xyz = torch.where(has_pos[:, None, None], far_pos_xyz, com_xyz)
    mean_pos_xyz = torch.where(has_pos[:, None, None], mean_pos_xyz, com_xyz * 0.5)
    extra = []
    for center_v in (com_xyz, far_pos_xyz, mean_pos_xyz):
        sq = (c.xyz - center_v).square().sum(1).view(B, D, H, W)
        x = c.x.clone()
        x[:, 2] = (-sq / 8.0).exp()
        x[:, 3] = (torch.log1p(sq) * 0.32 - 1.0).clamp(-1.0, 1.5)
        out = net(x.contiguous(memory_format=torch.channels_last_3d))
        view = make_view_state_g(session, response, out, session.xyz - center_v)
        append_answers_g([view], response, loc1, bits1)
        extra.append(view)
    return extra


def clone_views_g(base_vs):
    return [
        NS(
            st=view.st,
            prior=view.prior,
            cur=view.prior.clone(),
            logit=view.logit.clone(),
            mem=torch.zeros_like(view.mem),
            temp=view.temp,
        )
        for view in base_vs
    ]
