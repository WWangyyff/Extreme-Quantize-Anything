"""G64 grids and a local adaptation of Qronos Algorithm 1 (Zhang et al., ICLR 2026)."""

import torch as t
import torch.nn.functional as F

from .archive import GROUP


def integer_grid(w, maxq):
    # [outputs,groups,64], no bit cost for padding in the actual serialized codes.
    v = F.pad(w, (0, (-w.shape[1]) % GROUP)).reshape(len(w), -1, GROUP)
    lo = v.amin(-1).clamp(max=0)
    hi = v.amax(-1).clamp(min=0)
    best = t.full_like(lo, float("inf"))
    s = t.zeros_like(lo)
    z = t.zeros_like(lo)
    for i in range(21):
        step = (((hi - lo) / maxq) * (1 - i * 0.015)).clamp(min=1e-7).half().float()
        zp = (-lo * (1 - i * 0.015) / step).round().clamp(0, maxq)
        val = ((v / step[..., None]).round() + zp[..., None]).clamp(0, maxq)
        loss = (v - (val - zp[..., None]) * step[..., None]).square().sum(-1)
        s = t.where(loss < best, step, s)
        z = t.where(loss < best, zp, z)
        best = t.minimum(best, loss)
    return s.half(), z.byte()


def ternary_grid(w):
    # Exact symmetric least-squares ternary scale for each output and input group.
    # For k retained magnitudes the optimal scale is their mean. Score all supports
    # including the final short group, measuring at the actual stored fp16 scale.
    v = F.pad(w, (0, (-w.shape[1]) % GROUP)).reshape(len(w), -1, GROUP)
    prefix = v.abs().sort(-1, descending=True).values.cumsum(-1)
    n = t.arange(1, GROUP + 1, dtype=t.float32, device=w.device)
    scales = (prefix / n).clamp(1e-7, 65504).half()
    prize = scales.float() * (2 * prefix - n * scales.float())
    scale = scales.gather(-1, prize.argmax(-1, keepdim=True)).squeeze(-1)
    return scale, t.ones_like(scale, dtype=t.uint8)
