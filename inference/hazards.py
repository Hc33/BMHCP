"""Finite marginalization over all possible answer prefixes. Only B10 needs NVCC."""

import ctypes as ct
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from models.shocks import arrays


@lru_cache(None)
def library(src):
    compiler = os.getenv("NVCC") or shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("Set NVCC to the CUDA toolkit compiler for B10")
    major, minor = torch.cuda.get_device_capability()
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "hazard.so"
        subprocess.run(
            [
                compiler,
                "-O3",
                "-std=c++17",
                "--shared",
                f"-arch=sm_{major}{minor}",
                "-Xcompiler=-fPIC",
                str(Path(__file__).with_name(src + ".cu")),
                "-o",
                str(path),
            ],
            check=True,
        )
        return ct.CDLL(str(path))


def invoke(src, symbol, tensors, nums):
    for v in tensors:
        assert v.is_contiguous() and v.is_cuda
    args = (
        [ct.c_void_p(v.data_ptr()) for v in tensors]
        + [ct.c_int(int(n)) for n in nums]
        + [ct.c_void_p(torch.cuda.current_stream().cuda_stream)]
    )
    rc = getattr(library(src), symbol)(*args)
    if rc:
        raise RuntimeError((symbol, rc))


def kernel(d, h, pi):
    b, v = pi.shape
    n, k = h.shape[-2:]
    assert h.shape == (b, v, 2, n, k) and d.shape == (b, v, 2, n) and (n >= 48)
    assert d.dtype == h.dtype == pi.dtype == torch.double
    return NS(
        h=h.permute(0, 2, 1, 4, 3).contiguous(),
        d=d.permute(0, 2, 1, 3).contiguous(),
        pi=pi,
    )


def prefix(x, q):
    b, m = q.shape
    k = x.h.size(3)
    v = x.pi.size(1)
    if m == 0:
        return (
            x.d.new_zeros(b, 2, 1, v, k),
            x.pi[:, None, None].expand(b, 2, 1, v).contiguous(),
        )
    bits, _ = arrays(m, q.device)
    c = x.h.gather(-1, q[:, None, None, None, :].expand(-1, 2, v, k, -1))
    cover = (c[:, :, None] * bits[None, None, :, None, None, :]).amax(-1)
    prior = x.d.gather(-1, q[:, None, None, :].expand(-1, 2, v, -1))
    rate = prior @ bits.double().T
    mass = torch.exp(-rate.transpose(-1, -2) - cover.sum(-1))
    return (cover.contiguous(), (mass * x.pi[:, None, None]).contiguous())


def extend(x, q):
    b, m = q.shape
    v = x.pi.size(1)
    k, n = x.h.shape[-2:]
    assert m <= 3
    H, w = prefix(x, q)
    z = x.d.new_empty(b, 2, 1 << m, 49, n)
    invoke("hazard", "extend", [z, x.h, x.d, H, w], [b, v, 1 << m, n, k])
    return z


def integral(x, q):
    """Joint answer and site probabilities for all 48 extensions of the current prefix."""
    z = extend(x, q)
    m = q.size(1)
    b = len(q)
    s = q.device
    bits, T = arrays(m + 1, s)
    _, prev = prefix(x, q)
    a = z[:, :, :, 48, :48].transpose(2, 3)
    c = prev.sum(3)[:, :, None].expand_as(a)
    pp = torch.cat([c, a], 3) @ T
    pr = (pp[:, 0] + pp[:, 1].flip(2)) * 0.5
    f = z.permute(0, 1, 3, 4, 2)
    r = torch.cat([f[:, :, 48:49].expand(-1, -1, 48, -1, -1), f[:, :, :48]], -1) @ T
    j = (pp[:, 0, :, None] - r[:, 0] + r[:, 1].flip(3)) * 0.5
    y = torch.arange(48, device=s)[None, :, None].expand(b, -1, -1)
    ids = torch.cat([q[:, None].expand(-1, 48, -1), y], 2)
    J = j.scatter(
        2,
        ids[:, :, :, None].expand(-1, -1, -1, len(bits)),
        pr[:, :, None] * bits.double().T[None, None],
    )
    return (pr, J)


def conditional(x, q):
    """Per-view extension masses including the prior. Last axis enumerates answer codes."""
    _b, q0 = q.shape
    H, M = prefix(x, q)
    h = x.h[..., :48]
    z = x.d[..., :48]
    u = (h[:, :, None] - H[..., None]).clamp_min_(0).sum(-2) + z[:, :, None]
    m = M[:, :, :, :, None].expand_as(u)
    T = arrays(q0 + 1, q.device)[1]
    pm = torch.cat((m, m * torch.exp(-u)), 2).permute(0, 1, 3, 4, 2) @ T
    return 0.5 * (pm[:, 0] + pm[:, 1].flip(-1))
