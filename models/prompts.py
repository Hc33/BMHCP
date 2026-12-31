"""Prompt encoders and decoders for the fixed public SAM checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

SIDE = 224


def size(name):
    return 1024 if name == "sam2" else 256


class DiscardOptimizer:
    """The official checkpoint also serializes Adam, unused at inference."""

    def __setstate__(self, state):
        pass


def load(name, device, p: Path):
    if name == "sam2":
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        model = build_sam2(
            "configs/sam2.1/sam2.1_hiera_b+.yaml",
            str(p),
            device=device,
            apply_postprocessing=True,
        )
        ref = SAM2ImagePredictor(model)
        assert model.image_size == 1024 and model.directly_add_no_mem_embed
    else:
        from segment_anything import sam_model_registry

        model = sam_model_registry["vit_b"](
            SimpleNamespace(image_size=256, encoder_adapter=True, sam_checkpoint=None)
        )
        from collections import defaultdict

        allow = [(DiscardOptimizer, "torch.optim.adam.Adam"), dict, defaultdict]
        with torch.serialization.safe_globals(allow):
            ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        state = ck.get("model", ck)
        model.load_state_dict(state, strict=True)
        model = model.to(device)
        ref = None
    model.eval().requires_grad_(False)
    return Prompter(name, model, ref)


def resize(x, n, aa=False):
    return F.interpolate(
        x, size=(n, n), mode="bilinear", align_corners=False, antialias=aa
    )


@dataclass
class Image:
    latent: torch.Tensor
    detail: list

    def sub(self, ids):
        return Image(self.latent[ids], [v[ids] for v in self.detail])


@dataclass
class Prompter:
    name: str
    model: object
    api: object

    def preprocess(self, x):
        assert x.dtype == torch.uint8 and x.shape[1] in (1, 3)
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        if self.name == "sam2":
            a = x.permute(0, 2, 3, 1).cpu().contiguous().numpy()
            return self.api._transforms.forward_batch(list(a)).to(
                next(self.model.parameters()).device
            )
        y = resize(x.to(next(self.model.parameters()).device).flip(1).float(), 256)
        return (y - self.model.pixel_mean) / self.model.pixel_std

    def encode(self, x):
        y = self.preprocess(x)
        if self.name == "med2d":
            return Image(self.model.image_encoder(y), [])
        v = self.model.forward_image(y)
        _, u, _, _ = self.model._prepare_backbone_features(v)
        u[-1] = u[-1] + self.model.no_mem_embed
        feat = [
            z.permute(1, 2, 0).reshape(len(x), -1, *hw)
            for z, hw in zip(u, self.api._bb_feat_sizes, strict=True)
        ]
        return Image(feat[-1], feat[:-1])

    def encode_batch(self, x, part=None):
        part = part or (2 if self.name == "sam2" else 8)
        v = [self.encode(u) for u in x.split(part)]
        return Image(
            torch.cat([a.latent for a in v]),
            [torch.cat(t) for t in zip(*(a.detail for a in v), strict=True)],
        )

    def prompt0(self, logit):
        y = logit if self.name == "sam2" else logit.sigmoid()
        return resize(y, size(self.name) // 4)

    def coords(self, positions):
        x = torch.stack(
            [positions % SIDE, torch.div(positions, SIDE, rounding_mode="floor")], -1
        ).float()
        return x / SIDE * size(self.name)

    def decode(self, images, pos, bit, mask=None):
        assert (
            bit.shape == pos.shape
            and pos.shape[0] == images.latent.shape[0]
            and (pos.ndim == 2)
        )
        if mask is not None:
            assert tuple(mask.shape) == (
                len(pos),
                1,
                size(self.name) // 4,
                size(self.name) // 4,
            )
        is2 = self.name == "sam2"
        pe = self.model.sam_prompt_encoder if is2 else self.model.prompt_encoder
        md = self.model.sam_mask_decoder if is2 else self.model.mask_decoder
        x = self.coords(pos)
        a, b = pe(points=(x, bit.to(torch.int32)), boxes=None, masks=mask)
        kw = {"repeat_image": False, "high_res_features": images.detail} if is2 else {}
        result = md(
            image_embeddings=images.latent,
            image_pe=pe.get_dense_pe(),
            sparse_prompt_embeddings=a,
            dense_prompt_embeddings=b,
            multimask_output=not is2,
            **kw,
        )
        low, iou = result[:2]
        if is2:
            assert low.size(1) == 1
            updated = low.clamp(-32.0, 32.0)
        else:
            assert low.size(1) == 3
            ix = torch.arange(len(pos), device=pos.device)
            low = low[ix, iou.argmax(1)][:, None]
            updated = low.sigmoid()
        prob = resize(low.float(), SIDE).sigmoid()
        return (prob.flatten(1), updated)
