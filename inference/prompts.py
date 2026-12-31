"""Registered SAM views and batch counterfactual prompt evaluation."""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt as edt

import models.prompts as pm
from inference.dialogue import Responder, Result
from inference.multiview import dispersion_baseline, response_gram, select_candidates
from inference.session import pivots, strata

SIDE = 224


def sl(v: int, L: int = SIDE) -> slice:
    return slice(max(v, 0), min(L + v, L))


def warp_image_uint8(
    img: torch.Tensor, dy: int, dx: int, do_flip: bool
) -> torch.Tensor:
    """img: [C, H, W] uint8 -> warped [C, H, W] uint8 (exact 2D in-window transform)."""
    z = torch.zeros_like(img)
    z[:, sl(dy), sl(dx)] = img[:, sl(-dy), sl(-dx)]
    return z.flip(-1) if do_flip else z


def warp_pos(pos: torch.Tensor, dy: int, dx: int, do_flip: bool) -> torch.Tensor:
    """Map canonical flat pixel indices [..., N] to view-k flat pixel indices."""
    y = (pos // SIDE + dy).clamp(0, SIDE - 1)
    x = (pos % SIDE + dx).clamp(0, SIDE - 1)
    if do_flip:
        x = SIDE - 1 - x
    return y * SIDE + x


def unwarp_map(
    z_flat: torch.Tensor, fallback_flat: torch.Tensor, dy: int, dx: int, do_flip: bool
) -> torch.Tensor:
    """Map view-k [B, 50176] back to canonical [B, 50176], filling 8px rim with fallback_flat."""
    B = z_flat.shape[0]
    m = z_flat.view(B, SIDE, SIDE)
    if do_flip:
        m = m.flip(-1)
    if dy == 0 and dx == 0:
        return m.reshape(B, SIDE * SIDE)
    out = fallback_flat.view(B, SIDE, SIDE).clone()
    out[:, sl(-dy), sl(-dx)] = m[:, sl(dy), sl(dx)]
    return out.reshape(B, SIDE * SIDE)


def medial_click_2d(gt_hw: np.ndarray) -> int:
    """Deterministic deepest interior positive foreground pixel (exact 2D analogue of native.medial)."""
    fg = gt_hw > 0
    if not fg.any():
        return SIDE // 2 * SIDE + SIDE // 2
    d = edt(fg)
    best = np.argwhere(d >= d.max() - 1e-08)
    com = np.argwhere(fg).mean(0)
    k = int(np.square(best - com).sum(1).argmin())
    y, x = (int(best[k, 0]), int(best[k, 1]))
    return y * SIDE + x


def prob_to_logit(p: torch.Tensor) -> torch.Tensor:
    pc = p.clamp(1e-05, 1.0 - 1e-05)
    return torch.log(pc / (1.0 - pc))


def sam_bayes_weights(
    prior_probs: list[torch.Tensor],
    q_pos: torch.Tensor,
    q_bits: torch.Tensor,
    tau: float = 0.5,
    eps: float = 0.1,
) -> torch.Tensor:
    """Use the symmetric error channel before accumulating log likelihoods."""
    K = len(prior_probs)
    if q_pos.numel() == 0 or tau <= 0.0:
        return torch.full((K,), 1.0 / K, device=q_pos.device, dtype=torch.float32)
    priors = torch.stack(prior_probs, dim=0)
    v = priors[:, q_pos]
    p_obs = torch.where(q_bits[None, :] > 0.5, v, 1.0 - v)
    p_chan = ((1.0 - eps) * p_obs + eps * (1.0 - p_obs)).clamp_min(1e-05)
    ll = p_chan.log().sum(dim=1)
    return (tau * ll).softmax(dim=0)


@torch.no_grad()
def decode_view_state(
    net: pm.Prompter,
    encoded_view: pm.Image,
    dy: int,
    dx: int,
    do_flip: bool,
    pos_hist: torch.Tensor,
    bit_hist: torch.Tensor,
    mask_in: torch.Tensor | None,
    fallback_prob: torch.Tensor | None,
):
    """Run SAM decoder once for a single image on view k, returning canonical prob [50176], logit [50176], updated_mask."""
    pk = warp_pos(pos_hist, dy, dx, do_flip)[None]
    bk = bit_hist[None]
    raw_probs, m_upd = net.decode(encoded_view, pk, bk, mask_in)
    fb = raw_probs if fallback_prob is None else fallback_prob[None]
    aligned_probs = unwarp_map(raw_probs, fb, dy, dx, do_flip)[0]
    return (aligned_probs, prob_to_logit(aligned_probs), m_upd)


@torch.no_grad()
def sam_propose_batch(
    net: pm.Prompter,
    enc_views: list[pm.Image],
    specs: list[tuple],
    cur_probs: list[torch.Tensor],
    cur_masks: list[torch.Tensor],
    weights: torch.Tensor,
    obs_pos: torch.Tensor,
    obs_bits: torch.Tensor,
    known: torch.Tensor,
    arm: str = "D",
    pool_size: int = 24,
    mode: str = "E",
) -> torch.Tensor:
    """Decode positive and negative trial prompts together, then align to the original image."""
    U = SIDE * SIDE
    K = len(enc_views)
    probs_stack = torch.stack(cur_probs, dim=0)
    mixture = (probs_stack * weights[:, None]).sum(dim=0).clamp(1e-06, 1.0 - 1e-06)
    q = select_candidates(
        probs_stack[:1] if arm in ("A", "B") else mixture[None],
        known[None],
        scheme="cover16",
        pool_size=pool_size,
    )[0]
    if arm in ("E", "F"):
        return dispersion_baseline(
            mixture[None], probs_stack[None], weights[None], q[None], q[None], arm, 2
        )[0]
    C = q.shape[0]
    uncert = (mixture * (1.0 - mixture)).masked_fill(known, -1.0)
    pts, site_weights = strata(U, 1024, C, q.device)
    rank = uncert.scatter(0, q, -2.0).argsort(descending=True)
    ix = torch.cat((q, rank.index_select(0, pts)), dim=0)
    R = ix.shape[0]
    Y_bar = torch.zeros((1, R, C), device=q.device, dtype=torch.float32)
    N_bar = torch.zeros((1, R, C), device=q.device, dtype=torch.float32)
    m_bar = mixture[ix][None]
    T = obs_pos.shape[0]
    candidate_positions = torch.cat(
        [obs_pos[None, :].expand(2 * C, T), torch.cat([q, q], dim=0)[:, None]], dim=1
    )
    trial_labels = torch.cat(
        [
            obs_bits[None, :].expand(2 * C, T),
            torch.cat(
                [torch.ones(C, device=q.device), torch.zeros(C, device=q.device)], dim=0
            )[:, None],
        ],
        dim=1,
    )
    p_q = m_bar[:, :C]
    if arm in ("A", "C"):
        K = 1
        weights = torch.ones_like(weights[:1])
        m_bar = probs_stack[:1, ix]
    positive_border, negative_border = (None, None)
    for k in range(K):
        dy, dx, do_flip = specs[k]
        encoded_view = enc_views[k]
        features = pm.Image(
            encoded_view.latent.expand(2 * C, -1, -1, -1),
            [d.expand(2 * C, -1, -1, -1) for d in encoded_view.detail],
        )
        m_rep = cur_masks[k].expand(2 * C, -1, -1, -1)
        pos_k = warp_pos(candidate_positions, dy, dx, do_flip)
        raw_probs, _ = net.decode(features, pos_k, trial_labels, m_rep)
        if k == 0:
            aligned_probs = raw_probs
            positive_border = aligned_probs[:C]
            negative_border = aligned_probs[C:]
        else:
            yes_probs = unwarp_map(raw_probs[:C], positive_border, dy, dx, do_flip)
            no_probs = unwarp_map(raw_probs[C:], negative_border, dy, dx, do_flip)
            aligned_probs = torch.cat([yes_probs, no_probs], dim=0)
        py_sub = aligned_probs[:C][:, ix].T.unsqueeze(0)
        pn_sub = aligned_probs[C:][:, ix].T.unsqueeze(0)
        wk = weights[k]
        Y_bar.add_(py_sub * wk)
        N_bar.add_(pn_sub * wk)
    legal = ~known[q][None]
    M = response_gram(p_q, Y_bar, N_bar, m_bar, site_weights, mode)
    col = pivots(M, legal, 4, 0.05)
    return q[col[0]]


def dispersed_pick_4(p_flat: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """Spatially dispersed uncertainty, four points per round (1 - 0.93 * exp(-d^2 / 6))."""
    unc = (p_flat * (1.0 - p_flat)).masked_fill(known, -1.0).clone()
    ys = (
        torch.arange(SIDE, device=p_flat.device, dtype=torch.float32)[:, None]
        .expand(SIDE, SIDE)
        .reshape(-1)
    )
    xs = (
        torch.arange(SIDE, device=p_flat.device, dtype=torch.float32)[None, :]
        .expand(SIDE, SIDE)
        .reshape(-1)
    )
    chosen = []
    for _ in range(4):
        idx = int(unc.argmax().item())
        chosen.append(idx)
        unc[idx] = -1.0
        d2 = (ys - ys[idx]).square() + (xs - xs[idx]).square()
        unc = torch.where(unc >= 0, unc * (1.0 - 0.93 * torch.exp(-d2 / 6.0)), unc)
    return torch.tensor(chosen, device=p_flat.device, dtype=torch.long)


SPECS = [
    (0, 0, False),
    (0, 0, True),
    (-8, 0, False),
    (8, 0, False),
    (0, -8, False),
    (0, 8, False),
]


@torch.inference_mode()
def interact(
    net: pm.Prompter, image: torch.Tensor, seed: int, respond: Responder, policy: str
) -> Result:
    """One uint8 CHW image. The supplied foreground click precedes the eight answers."""
    if policy not in (
        "ESC",
        "TTA",
        "RO",
        "QO",
        "U-U",
        "BMHCP",
        "Entropy",
        "Dispersed",
        *"ABCDEF",
    ):
        raise ValueError(policy)
    device = next(net.model.parameters()).device
    warped = torch.stack([warp_image_uint8(image, *spec) for spec in SPECS])
    encoded = net.encode_batch(warped, part=2 if net.name == "sam2" else 10)
    features = [encoded.sub(slice(k, k + 1)) for k in range(len(SPECS))]
    positions = torch.tensor([seed], device=device)
    answers = torch.ones(1, device=device)
    known = torch.zeros(SIDE * SIDE, device=device, dtype=torch.bool)
    known[seed] = True
    priors = []
    masks = []
    for k, spec in enumerate(SPECS):
        prob, _, mask = decode_view_state(
            net, features[k], *spec, positions, answers, None, priors[0] if k else None
        )
        priors.append(prob)
        masks.append(mask)
    initial_masks = masks.copy()
    current = priors.copy()
    outputs = []
    multi = policy in ("BMHCP", "QO", "U-U", *"ABCDEF")
    for step in range(2):
        if policy == "Entropy":
            loc = (
                (current[0] * (1.0 - current[0]))
                .masked_fill(known, -1.0)
                .topk(4)
                .indices
            )
        elif policy == "Dispersed":
            loc = dispersed_pick_4(current[0], known)
        else:
            count = len(SPECS) if multi else 1
            weights = torch.full((count,), 1.0 / count, device=device)
            if multi and step and policy != "U-U":
                weights = sam_bayes_weights(priors, positions[1:], answers[1:])
            loc = sam_propose_batch(
                net,
                features[:count],
                SPECS[:count],
                current[:count],
                masks[:count],
                weights,
                positions,
                answers,
                known,
                arm=policy if policy in tuple("ABCDEF") else "D",
            )
        bits = respond(loc[None])[0].float()
        known[loc] = True
        positions = torch.cat([positions, loc])
        answers = torch.cat([answers, bits])
        logits = []
        for k, spec in enumerate(
            SPECS if multi or policy in ("RO", "TTA") else SPECS[:1]
        ):
            fallback = current[0] if k else None
            if step and k and policy in ("RO", "TTA"):
                # Fixed-query replay uses the final canonical prediction as border fallback at both updates.
                _, _, masks[k] = decode_view_state(
                    net,
                    features[k],
                    *spec,
                    positions[:5],
                    answers[:5],
                    initial_masks[k],
                    fallback,
                )
            current[k], logit, masks[k] = decode_view_state(
                net, features[k], *spec, positions, answers, masks[k], fallback
            )
            logits.append(logit)
        if policy in ("TTA", "U-U"):
            prediction = torch.stack(logits).mean(0).sigmoid()
        elif policy in ("BMHCP", "RO", *"ABCDEF"):
            posterior = sam_bayes_weights(priors, positions[1:], answers[1:])
            prediction = (torch.stack(logits) * posterior[:, None]).sum(0).sigmoid()
        else:
            prediction = current[0]
        outputs.append(prediction[None])
    return Result(priors[0][None], *outputs, positions[None, 1:], answers[None, 1:])
