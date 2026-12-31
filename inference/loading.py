"""Load a portable checkpoint without deserializing a Python model object."""

import hashlib
from pathlib import Path

import torch

from inference.session import Engine
from models import prompts
from models.geometry import Inputs, SetGeometry
from models.paired import PairedNet
from models.plane import PlaneG


def load_model(path: Path, device: str, adapter: str | None = None):
    with path.open("rb") as stream:
        signature = hashlib.file_digest(stream, "sha256").hexdigest()
    if adapter:
        expected = {
            "med2d": "921d8c130cc4bcc4b7220c064e60f207f15ad59f17ab36de340e41c67a490d18",
            "sam2": "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5",
        }
        if signature != expected[adapter]:
            raise ValueError("Checkpoint differs from the fixed paper checkpoint")
        return prompts.load(adapter, device, path), {"method": adapter}, signature
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["cfg"]
    method = cfg["method"]
    if method == "unet":
        raise ValueError("Train the response stage before interactive inference")
    if method == "plane_g":
        model = PlaneG(cfg)
        model.load_state_dict(state["state"])
        model.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
        return model, cfg, signature
    model = {"setgeo": SetGeometry, "paired": PairedNet}[method](cfg)
    model.load_state_dict(state["ema"])
    model.to(device, memory_format=torch.channels_last_3d).eval().requires_grad_(False)
    inputs = Inputs(tuple(cfg["shape"]), device, cfg["kind"])
    return Engine(model, cfg, signature, device, method, inputs, method), cfg, signature
