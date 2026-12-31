"""Cross-reader queries. Answer probabilities come from the parent, even when scoring other-reader trials."""

from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import torch

from inference.multiview import response_gram, select_candidates, sparse_grid
from inference.session import choose_candidates, pivots, reduce_session, strata
from models.geometry import (
    EPS,
    gather,
)
from models.paired import Transfer

UPDATES = ("same", "other")


def common_prior(state, ctx):
    assert isinstance(state, Transfer) and state.update != "own"
    net = state.net
    features, logits = net.tokens(
        ctx.outputs.flatten(2), ctx.x[:, 0].flatten(1), ctx.xyz
    )
    prior = net.same.initial(features, logits)
    state.start = prior.sigmoid().masked_fill(~state.visible, 0.0)
    state.prior = prior.gather(1, state.ans.indices)
    state.cur = state.start.gather(1, state.ans.indices)
    return state


def reader_states(ctx):
    pair = {u: common_prior(ctx.dialogue(u, 1.4, 6144, 48, 0.0), ctx) for u in UPDATES}
    assert torch.equal(pair["same"].start, pair["other"].start)
    assert torch.equal(pair["same"].ans.indices, pair["other"].ans.indices)
    return pair


def reader_pick(pair, path: str) -> torch.Tensor:
    """B x 4 support indices. The parent supplies probabilities for both trial heads."""
    parent = pair["same"].ans
    candidates = choose_candidates(parent.cur, parent.known, 48)
    probability = parent.cur.gather(1, candidates)
    legal = ~parent.known.gather(1, candidates)
    if path == "ESC":
        # The ESC control uses the parent on quadrature sites, without historical clamps.
        sites, weights = sparse_grid(parent, candidates)
        reduced = reduce_session(parent, sites)
        indices = torch.arange(candidates.shape[1], device=candidates.device)[
            None
        ].expand_as(candidates)
        positive, negative = parent.net.edges(reduced.st, indices)

        def trial(bit):
            msg = parent.net.merge(
                positive, negative, torch.full_like(indices, bit, dtype=torch.float32)
            )
            memory = parent.net.append(reduced.mem, msg)
            p = (parent.net.logits(reduced.st, memory) / parent.temp).sigmoid()
            return p.scatter(1, indices[:, None], bit)

        gram = response_gram(
            probability, trial(1.0), trial(0.0), reduced.cur, weights, "E"
        )
    else:
        # The b4 references integrate over all sites. Preserve the original rsqrt order.
        if path == "raw":
            _, _, yes, no = parent.branches(candidates)
        elif path == "other":
            yes, no = pair["other"].branches(candidates)
        else:
            raise ValueError(path)
        variance = probability * (1 - probability)
        change = (yes - no) * variance[:, None]
        score = change.square().sum(1) / variance.clamp_min(EPS)
        cols = change * torch.rsqrt(variance.clamp_min(EPS))[:, None]
        gram = cols.transpose(1, 2).bmm(cols)
        gram.diagonal(dim1=1, dim2=2).copy_(score)
    return candidates.gather(1, pivots(gram, legal, 4, 0.05))


def make_paired_view_state(
    pair_ref, ctx, out_tensor: torch.Tensor, center_v: torch.Tensor
):
    """Build exact PairedNet view state (answering G state + same/other head tokens & common prior)."""
    net = pair_ref.net
    response = net.base
    a = pair_ref.ans
    indices = a.indices
    xyz_u = a.xyz - center_v
    f = gather(out_tensor.flatten(2), indices)
    ct_full = ctx.x[:, 0].flatten(1)
    ct_u = ct_full.gather(1, indices)
    st = response.states(f, ct_u, xyz_u)
    raw_l = st["raw"] / net.temp
    prior_g = raw_l.sigmoid()
    mem = torch.zeros_like(a.mem)
    tok_all, ini_all = net.tokens(out_tensor.flatten(2), ct_full, ctx.xyz - center_v)
    prior_same_all = net.same.initial(tok_all, ini_all)
    tok_u = gather(tok_all.transpose(1, 2), indices).transpose(1, 2)
    ini_u = ini_all.gather(1, indices)
    prior_same_u = prior_same_all.gather(1, indices)
    legal = pair_ref.legal
    cur_other = prior_same_u.sigmoid().masked_fill(~legal, 0.0)
    return NS(
        st=st,
        prior=prior_g,
        cur=prior_g.clone(),
        logit=raw_l.clone(),
        mem=mem,
        temp=net.temp,
        tok_u=tok_u,
        ini_u=ini_u,
        prior_same_u=prior_same_u,
        legal=legal,
        z_other=prior_same_u.clone(),
        cur_other=cur_other,
        z_same=prior_same_u.clone(),
    )


@torch.no_grad()
def append_answers_paired(views, net, loc: torch.Tensor, bits: torch.Tensor):
    response = net.base
    for view in views:
        s = view.mem
        for j in range(loc.shape[1]):
            q = loc[:, j : j + 1]
            pos, neg = response.edges(view.st, q)
            s = response.append(s, response.merge(pos, neg, bits[:, j : j + 1]))
        view.mem = s
        raw_logits = response.logits(view.st, s)
        z_g = raw_logits.squeeze(2) / view.temp
        view.logit = z_g
        view.cur = z_g.sigmoid()
        delta = (raw_logits - view.st["raw"][:, :, None]) / view.temp
        view.z_other = net.other.posterior(
            view.tok_u, view.ini_u, view.prior_same_u, s, delta
        ).squeeze(-1)
        view.cur_other = view.z_other.sigmoid().masked_fill(~view.legal, 0.0)
        view.z_same = net.same.posterior(
            view.tok_u, view.ini_u, view.prior_same_u, s, delta
        ).squeeze(-1)


@torch.no_grad()
def build_3d_adapt6_paired(pair_ref, ctx, spacing: np.ndarray):
    net = pair_ref.net
    response = net.base
    B = ctx.x.shape[0]
    D, H, W = (24, 32, 32)
    vol_vox = pair_ref.ans.start.sum(dim=1).clamp_min(4.0)
    vox_mm3 = torch.as_tensor(
        np.prod(spacing, axis=1), device=ctx.x.device, dtype=torch.float32
    )
    r_eff = (3.0 * vol_vox * vox_mm3 / (4.0 * np.pi)).pow(1.0 / 3.0)
    rad = (0.45 * r_eff).clamp(1.5, 4.5)
    zero_c = torch.zeros((B, 3, 1), device=ctx.x.device, dtype=ctx.xyz.dtype)
    views = [make_paired_view_state(pair_ref, ctx, ctx.outputs, zero_c)]
    for dz, dy, dx in [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ]:
        u = torch.tensor([dz, dy, dx], device=ctx.x.device, dtype=ctx.xyz.dtype).view(
            1, 3, 1
        )
        delta = u * rad.view(B, 1, 1)
        sq = (ctx.xyz - delta).square().sum(1).view(B, D, H, W)
        x = ctx.x.clone()
        x[:, 2] = (-sq / 8.0).exp()
        x[:, 3] = (torch.log1p(sq) * 0.32 - 1.0).clamp(-1.0, 1.5)
        out = response(x.contiguous(memory_format=torch.channels_last_3d))
        views.append(make_paired_view_state(pair_ref, ctx, out, delta))
    return views


@torch.no_grad()
def spawn_3d_r1_reanchored_paired(
    pair_ref,
    ctx,
    loc1: torch.Tensor,
    bits1: torch.Tensor,
    p_r1_u: torch.Tensor,
    only_com: bool = False,
):
    net = pair_ref.net
    response = net.base
    a = pair_ref.ans
    B = ctx.x.shape[0]
    D, H, W = (24, 32, 32)
    w_fg = p_r1_u.pow(2)
    w_sum = w_fg.sum(dim=1, keepdim=True)
    com_xyz = (a.xyz * w_fg[:, None, :]).sum(dim=2, keepdim=True) / w_sum.clamp_min(
        0.0001
    )[:, None, :]
    com_xyz = torch.where(w_sum[:, None, :] > 1.0, com_xyz, torch.zeros_like(com_xyz))
    centers = [com_xyz]
    if not only_com:
        q_xyz = gather(a.xyz, loc1)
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
        centers.extend([far_pos_xyz, mean_pos_xyz])
    extra = []
    for center_v in centers:
        sq = (ctx.xyz - center_v).square().sum(1).view(B, D, H, W)
        x = ctx.x.clone()
        x[:, 2] = (-sq / 8.0).exp()
        x[:, 3] = (torch.log1p(sq) * 0.32 - 1.0).clamp(-1.0, 1.5)
        out = response(x.contiguous(memory_format=torch.channels_last_3d))
        view = make_paired_view_state(pair_ref, ctx, out, center_v)
        append_answers_paired([view], net, loc1, bits1)
        extra.append(view)
    return extra


def mix_paired_display(
    pair_ref, views, weights: torch.Tensor, head_key: str
) -> torch.Tensor:
    """Logit-space Bayesian readout through 'other' or 'same' head (exact E0 non-clamped cross-annotator protocol)."""
    z_attr = "z_other" if head_key == "other" else "z_same"
    logits = torch.stack([getattr(view, z_attr) for view in views], dim=1)
    mixed_u = (
        (logits * weights[:, :, None])
        .sum(dim=1)
        .sigmoid()
        .masked_fill(~pair_ref.legal, 0.0)
    )
    return pair_ref.start.scatter(1, pair_ref.ans.indices, mixed_u)


@torch.no_grad()
def bmhcp_propose_paired(
    views,
    net,
    weights: torch.Tensor,
    known: torch.Tensor,
    branch_head: str = "raw",
    mode: str = "E",
):
    """Use parent answer probabilities with either parent or other-reader trial maps.

    Only the parent branches clamp the target of a hypothetical answer.
    The other-reader head models a different reader at the same location.
    """
    response = net.base
    B, U = known.shape
    p_ans_all = torch.stack([view.cur for view in views], dim=1)
    p_ans = (p_ans_all * weights[:, :, None]).sum(dim=1).clamp(1e-06, 1.0 - 1e-06)
    q = select_candidates(p_ans, known, scheme="topk", pool_size=48)
    C = q.shape[1]
    uncert = (p_ans * (1.0 - p_ans)).masked_fill(known, -1.0)
    pts, site_weights = strata(U, 1024, C, q.device)
    rank = uncert.scatter(1, q, -2.0).argsort(1, descending=True)
    ix = torch.cat((q, rank.index_select(1, pts)), dim=1)
    R = ix.shape[1]
    Y_bar = torch.zeros((B, R, C), device=q.device, dtype=torch.float32)
    N_bar = torch.zeros((B, R, C), device=q.device, dtype=torch.float32)
    m_list = []
    trial_indices = torch.arange(C, device=q.device)[None].expand(B, -1)
    yes_bits = torch.ones_like(trial_indices, dtype=torch.float32)
    no_bits = torch.zeros_like(trial_indices, dtype=torch.float32)
    for k, view in enumerate(views):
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
        pos, neg = response.edges(reduced_state, trial_indices)
        mem_y = response.append(sub_mem, response.merge(pos, neg, yes_bits))
        mem_n = response.append(sub_mem, response.merge(pos, neg, no_bits))
        if branch_head == "raw":
            py = (
                (response.logits(reduced_state, mem_y) / view.temp)
                .sigmoid()
                .scatter(1, trial_indices[:, None], 1.0)
            )
            pn = (
                (response.logits(reduced_state, mem_n) / view.temp)
                .sigmoid()
                .scatter(1, trial_indices[:, None], 0.0)
            )
            m_list.append(view.cur.gather(1, ix))
        else:
            tok_sub = view.tok_u.gather(
                1, ix[:, :, None].expand(-1, -1, view.tok_u.shape[-1])
            )
            ini_sub = view.ini_u.gather(1, ix)
            pr_sub = view.prior_same_u.gather(1, ix)
            leg_sub = view.legal.gather(1, ix)[:, :, None]
            dy = (
                response.logits(reduced_state, mem_y) - reduced_state["raw"][:, :, None]
            ) / view.temp
            dn = (
                response.logits(reduced_state, mem_n) - reduced_state["raw"][:, :, None]
            ) / view.temp
            py = (
                net.other.posterior(tok_sub, ini_sub, pr_sub, mem_y, dy)
                .sigmoid()
                .masked_fill(~leg_sub, 0.0)
            )
            pn = (
                net.other.posterior(tok_sub, ini_sub, pr_sub, mem_n, dn)
                .sigmoid()
                .masked_fill(~leg_sub, 0.0)
            )
            m_list.append(view.cur_other.gather(1, ix))
        wk = weights[:, k : k + 1, None]
        Y_bar.add_(py * wk)
        N_bar.add_(pn * wk)
    m_bar = (torch.stack(m_list, dim=1) * weights[:, :, None]).sum(dim=1)
    p_q = p_ans.gather(1, q)
    legal = ~known.gather(1, q)
    M = response_gram(p_q, Y_bar, N_bar, m_bar, site_weights, mode)
    col = pivots(M, legal, 4, 0.05)
    return q.gather(1, col)
