"""G16/G32/G64. Same Qronos implementation as the local G64 baseline, with group indexing generalized."""

import torch as t
import torch.nn.functional as F


def integer_grid(w, maxq, group=64):
    # [outputs,groups,group], no bit cost for padding in the actual serialized codes.
    v = F.pad(w, (0, (-w.shape[1]) % group)).reshape(len(w), -1, group)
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


def material(q, s, z):
    group = q.shape[-1] // s.shape[-1]
    i = t.arange(q.size(1), device=q.device) // group
    return ((q.float() - z[:, i].float()) * s[:, i].float()).contiguous()


def qronos(H, C, W, s, z, maxq, slow=False):
    # Each column of W is one output. Sort input dimensions by activation energy.
    group = len(W) // s.shape[-1]
    assert len(W) == group * s.shape[-1]
    p = H.diagonal().argsort(descending=True)
    h = H[p][:, p].contiguous()
    c = C[p]
    v = W[p].contiguous()
    scale = s.float().T[p // group]
    zero = z.float().T[p // group]
    codes = t.empty_like(v, dtype=t.uint8)

    def snap(i, u):
        a = (u / scale[i]).round().add_(zero[i]).clamp_(0, maxq)
        codes[i] = a
        return (a - zero[i]) * scale[i]

    v[0] = snap(0, (c[0] - h[0, 1:] @ v[1:]) / h[0, 0])
    if slow:
        for j in range(1, len(v)):
            v[j] = snap(j, t.linalg.solve(h[j:, j:], c[j:] - h[j:, :j] @ v[:j])[0])
    elif len(v) > 1:
        # Exact conditional optimum for all remaining coordinates after the first snap.
        chol = t.linalg.cholesky(h[1:, 1:])
        v[1:] = t.cholesky_solve(c[1:] - h[1:, :1] * v[:1], chol)
        L = t.linalg.cholesky(t.cholesky_inverse(chol))
        T = L / L.diagonal()[None, :]
        for a in range(1, len(v), 64):
            b = min(a + 64, len(v))
            diff = t.empty_like(v[a:b])
            for i in range(a, b):
                q = snap(i, v[i])
                err = q - v[i]
                diff[i - a] = err
                if i + 1 < b:
                    v[i + 1 : b].addcmul_(T[i : b - 1, i - 1, None], err)
            if b < len(v):
                v[b:].addmm_(T[b - 1 :, a - 1 : b - 1], diff)
    q = t.empty_like(codes)
    q[p] = codes
    return q.T.contiguous()
