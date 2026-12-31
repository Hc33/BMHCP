"""Two-round policies. Only the answer callback may access the reference mask."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from inference import multiview as mv
from inference import noise, paired
from inference.session import Impact, PlaneSession
from models.plane import inference_options, views

Responder = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class Result:
    """Flat B x sites probabilities and the ordered B x 8 full-grid indices and bits."""

    initial: torch.Tensor
    after_four: torch.Tensor
    final: torch.Tensor
    positions: torch.Tensor
    answers: torch.Tensor
    support: torch.Tensor | None = None


def simulate(
    mask: torch.Tensor, keys: list[str], spacing: np.ndarray, condition: str
) -> Responder:
    """One independent callback per policy. Never pass mask values to the acquisition rule."""
    tape = []
    xyz = noise.coordinates(mask.shape[1:], spacing, mask.device)
    coins = noise.plan(keys, 0, mask.device)

    def reveal(indices):
        tape.append(indices)
        answer = mask.flatten(1).gather(1, indices).float()
        flips = noise.switches(condition, torch.cat(tape, 1), xyz, coins)[
            :, -indices.shape[1] :
        ]
        return torch.where(flips, 1.0 - answer, answer)

    return reveal


def planar(model, x):
    return PlaneSession([views(model, x)], **inference_options(model.cfg["tag"]))


def volume(context):
    return Impact([context], temp=1.4, limit=6144, pool=48, basis=1024, chunk=48)


def _anchors(session, bank, loc, bits, policy, tau):
    """Reanchor after four answers. Chest U-U retains a history-weighted center."""
    model = session.members[0].net
    if policy == "S-W":
        empty = loc[:, :0]
        weights = mv.bayes_weights(bank, empty, empty.float(), 0.0)
        center_map = mv.mix_views_display(
            session, bank, weights, empty, empty.float()
        ).gather(1, session.indices)
        synthetic = (center_map.gather(1, loc) >= 0.5).float()
        fixed = mv.clone_views_g(
            mv.spawn_3d_r1_reanchored_g(session, loc, synthetic, center_map)
        )
    mv.append_answers_g(bank, model, loc, bits)
    if policy == "S-W":
        mv.append_answers_g(fixed, model, loc, bits)
        bank.extend(fixed)
    else:
        weights = mv.bayes_weights(
            bank, loc, bits, 0.0 if policy in ("A-U", "uniform10") else tau
        )
        center_map = mv.mix_views_display(session, bank, weights, loc, bits).gather(
            1, session.indices
        )
        bank.extend(mv.spawn_3d_r1_reanchored_g(session, loc, bits, center_map))


def _readout(session, bank, loc, bits, policy, is_plane, tau):
    """New 3D anchors use only second-round answers for terminal weighting."""
    if policy in ("TTA", "U-U", "H-U", "A-U", "uniform10"):
        tau = 0.0
    if policy == "TTA" and not is_plane:
        bank = bank[:7]
    dual = not is_plane and policy not in ("TTA", "uniform10", "all10")
    if dual:
        bank = [bank[0], bank[7]]
    start = 4 if dual and policy != "reuse" else 0
    weights = mv.bayes_weights(bank, loc[:, start:], bits[:, start:], tau)
    return mv.mix_views_display(
        session, bank, weights, loc, bits, logit_space=policy != "probability"
    )


SINGLE = ("ESC", "BR", "TR", "TE", "BR_correct", "ESC_correct", "BR_blend", "ESC_blend")
METHODS = (
    *SINGLE,
    "TTA",
    "RO",
    "QO",
    "U-U",
    "BMHCP",
    "H-U",
    "U-W",
    "A-U",
    "S-W",
    "uniform10",
    "all10",
    "reuse",
    "probability",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "N",
)


@torch.inference_mode()
def interact(
    session,
    respond: Responder,
    policy: str,
    *,
    image=None,
    model=None,
    spacing=None,
    tau: float = 0.5,
    shortlists: list[torch.Tensor] | None = None,
) -> Result:
    """Run the frozen 2D or 3D policy. A to F control shortlist and trial views."""
    is_plane = image is not None
    if policy not in METHODS or (
        is_plane and policy in ("uniform10", "all10", "reuse", "N", "S-W")
    ):
        raise ValueError(policy)
    single = mv.fork(session)
    network = session.members[0].net
    known = torch.zeros_like(session.known)
    locs = session.indices[:, :0]
    answers = locs.float()
    outputs = []
    if policy not in SINGLE:
        bank = (
            mv.build_2d_views_g(session, model, image)
            if is_plane
            else mv.build_3d_adapt6_views_g(session, spacing)
        )
    sequential = policy in ("TR", "TE")
    for step in range(8 if sequential else 2):
        if policy in SINGLE or policy in ("RO", "TTA"):
            query = mv.sequential_proposal if sequential else mv.proposal
            loc = query(
                single, "R" if policy.startswith("BR") or policy == "TR" else "E"
            )
        else:
            selection_tau = 0.0 if policy in ("U-U", "U-W", "A-U", "uniform10") else tau
            weights = mv.bayes_weights(bank, locs, answers, selection_tau)
            if policy == "N" and step:
                weights = torch.cat(
                    (
                        0.7 * mv.bayes_weights(bank[:7], locs, answers, tau),
                        weights.new_full((len(weights), 3), 0.1),
                    ),
                    1,
                )
            arm = policy if policy in tuple("ABCDEF") else "D"
            loc, shortlist = mv.select_g(
                arm,
                session,
                2 if is_plane else 3,
                bank,
                network,
                weights,
                known,
                "R" if is_plane else "E",
                "cover16" if is_plane else "topk",
                tau_step=0.0,
            )
            if shortlists is not None:
                shortlists.append(shortlist)
        bits = respond(session.indices.gather(1, loc)).float()
        locs = torch.cat((locs, loc), 1)
        answers = torch.cat((answers, bits), 1)
        known = known.scatter(1, loc, True)
        prediction = mv.force(single, loc, bits)
        # In 2D the first checkpoint is the raw parent. Correction is terminal only.
        if policy.endswith(("correct", "blend")) and (not is_plane or step == 1):
            fixed = noise.corrected(single, locs, answers)
            prediction = (
                fixed if policy.endswith("correct") else 0.5 * fixed + 0.5 * prediction
            )
        if policy not in SINGLE:
            if step == 0 and not is_plane and policy != "TTA":
                _anchors(session, bank, loc, bits, policy, tau)
            else:
                mv.append_answers_g(bank, network, loc, bits)
            if policy != "QO":
                prediction = _readout(
                    session, bank, locs, answers, policy, is_plane, tau
                )
        if locs.shape[1] in (4, 8):
            outputs.append(prediction)
    return Result(
        session.start,
        *outputs,
        session.indices.gather(1, locs),
        answers,
        session.indices,
    )


PAIRED_METHODS = (
    "b4_raw",
    "b4_other",
    "b4_raw_same",
    "ESC",
    "TTA",
    "RO",
    "b4_other_TTA",
    "b4_other_RO",
    "BMHCP",
    "BMHCP_raw",
    "BMHCP_same",
    "QO",
)


@torch.inference_mode()
def cross_reader(context, spacing, respond: Responder, policy: str) -> Result:
    """Predict an independent reader from a respondent's answers, without clamping the other reader."""
    pair = paired.reader_states(context)
    reference = pair["other"]
    parent = pair["same"].ans
    locs = parent.indices[:, :0]
    answers = locs.float()
    known = torch.zeros_like(parent.known)
    outputs = []
    if policy not in PAIRED_METHODS:
        raise ValueError(policy)
    multi = policy in ("BMHCP", "QO", "BMHCP_raw", "BMHCP_same")
    replay = policy in ("TTA", "RO", "b4_other_TTA", "b4_other_RO")
    if multi or replay:
        bank = paired.build_3d_adapt6_paired(reference, context, spacing)
    for step in range(2):
        if multi:
            weights = mv.bayes_weights(bank, locs, answers, 0.5)
            loc = paired.bmhcp_propose_paired(
                bank,
                reference.net,
                weights,
                known,
                branch_head="raw" if policy == "BMHCP_raw" else "other",
                mode="E" if policy == "BMHCP_raw" else "R",
            )
        else:
            path = (
                "raw"
                if policy in ("b4_raw", "b4_raw_same")
                else "other"
                if policy.startswith("b4_other")
                else "ESC"
            )
            loc = paired.reader_pick(pair, path)
        bits = respond(parent.indices.gather(1, loc)).float()
        known = known.scatter(1, loc, True)
        locs = torch.cat((locs, loc), 1)
        answers = torch.cat((answers, bits), 1)
        if not multi:
            for j in range(4):
                for state in pair.values():
                    state.pending = loc[:, j : j + 1]
                    state.answer(bits[:, j : j + 1])
        if multi or replay:
            paired.append_answers_paired(bank, reference.net, loc, bits)
            if not step:
                weights = mv.bayes_weights(bank, locs, answers, 0.5)
                center_map = (
                    (torch.stack([v.logit for v in bank], 1) * weights[:, :, None])
                    .sum(1)
                    .sigmoid()
                    .scatter(1, locs, answers)
                )
                bank.extend(
                    paired.spawn_3d_r1_reanchored_paired(
                        reference, context, loc, bits, center_map, only_com=replay
                    )
                )
            terminal = [bank[0], bank[7]]
            weights = mv.bayes_weights(terminal, locs[:, 4:], answers[:, 4:], 0.5)
            if policy.endswith("TTA"):
                terminal = bank[:7]
                weights = mv.bayes_weights(terminal, locs, answers, 0.0)
            head = "same" if policy == "BMHCP_same" else "other"
            prediction = paired.mix_paired_display(reference, terminal, weights, head)
            if policy == "QO":
                prediction = reference.start.scatter(
                    1, parent.indices, bank[0].cur_other
                )
        else:
            prediction = pair["same" if policy == "b4_raw_same" else "other"].prob()
        outputs.append(prediction)
    return Result(pair["same"].start, *outputs, parent.indices.gather(1, locs), answers)
