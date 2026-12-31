"""Replay a committed eight-answer tape with the same frozen A-flat receiver."""

import torch

from inference import multiview as mv
from inference.dialogue import Result
from models.receiver import FlatReceiver


def load_receiver(path, signature, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["g"] != signature or state["arm"] != "A-flat":
        raise ValueError("Receiver and parent mismatch")
    moments = torch.cat([state["stats"][key] for key in ("common", "flat")], 1)
    model = FlatReceiver(state["temp"], moments)
    model.mlp.load_state_dict(
        {k.removeprefix("mlp."): v for k, v in state["weights"].items()}
    )
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def observations(session, target=None, tape=None):
    """Build B x support features. Training queries use BR, evaluation can replay any fixed tape."""
    actor = mv.fork(session)
    member = actor.members[0]
    cache = {
        "indices": actor.indices.int(),
        "known0": actor.known,
        "start": actor.start,
        "raw": member.st["raw"],
        "base": member.st["base"],
    }
    locations = []
    answers = []
    messages = []
    logits = []
    for step in (0, 4):
        if tape is None:
            loc = mv.proposal(actor, "R")
            answer = target.gather(1, actor.indices.gather(1, loc)).float()
        else:
            position = tape.positions[:, step : step + 4]
            matches = actor.indices[:, None, :] == position[:, :, None]
            assert torch.all(matches.sum(2) == 1)
            loc = matches.int().argmax(2)
            answer = tape.answers[:, step : step + 4]
        mv.force(actor, loc, answer)
        memory = member.mem.squeeze(2)
        messages.append(torch.cat((memory[..., :24].log1p(), memory[..., 24:]), -1))
        logits.append(member.net.logits(member.st, member.mem).squeeze(-1) / actor.temp)
        locations.append(loc.int())
        answers.append(answer.byte())
    cache.update(
        loc=torch.cat(locations, 1),
        ans=torch.cat(answers, 1),
        z=torch.stack(messages, 1),
        end=torch.stack(logits, 1),
    )
    return cache


def replay(receiver, session, tape):
    cache = observations(session, tape=tape)
    predictions = [
        session.start.scatter(1, session.indices, p) for p, _ in receiver(cache)
    ]
    return Result(session.start, *predictions, tape.positions, tape.answers)
