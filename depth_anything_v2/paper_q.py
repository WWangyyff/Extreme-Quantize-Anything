"""Controlled transfer of Qronos Alg. 1 with paper damping and per-block activation resets.
We keep the experimental grouped data format. Dense SPD equations use an exact largest eigenvalue.
"""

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


def qronos(H, C, W, s, z, maxq, slow=False, damp=0.0):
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

    v[0] = snap(0, (c[0] - damp * v[0] - h[0, 1:] @ v[1:]) / (h[0, 0] - damp))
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


def prepare(x, xf, alpha=1.0e-6):
    # Estimate with the exact largest eigenvalue. Host-independent, fixed calibration tensors.
    x = x.double()
    H = (x.T @ x) / len(x)
    top = t.linalg.eigvalsh(H)[-1]
    damp = top * alpha
    assert damp > 0 and top.isfinite()
    H.diagonal().add_(damp)
    if xf is None:
        G = H
    else:
        G = (x.T @ xf.double()) / len(x)
        G.diagonal().add_(damp)
    return H, G, damp


def paper_solve(w, x, xf, bits, group=64, alpha=1.0e-6, sz=None, scaling="grid"):
    H, G, damp = prepare(x, xf, alpha)
    num = 2**bits - 1 if bits else 2
    if sz is None:
        if scaling == "grid":
            s, z = integer_grid(w, num, group)
        else:
            v = w.contiguous().view(len(w), -1, group)
            beta = 0.8 if bits <= 2 else 1.0
            lo = v.amin(-1).clamp_max(0) * beta
            hi = v.amax(-1).clamp_min(0) * beta
            s = ((hi - lo) / num).clamp_min(1e-7).half()
            z = (-lo / s.float()).round().clamp(0, num).byte()
    else:
        s, z = sz

    def solve(first, ws):
        x0 = ws.T.double()
        ix = slice(first, first + len(ws))
        q = qronos(H, G @ x0, x0, s[ix], z[ix], num, damp=damp)
        return q

    step = 16384
    q = t.cat([solve(i, w[i : i + step]) for i in range(0, len(w), step)])
    return q, s, z, float(damp / (H.diagonal().mean() - damp))


if __name__ == "__main__":
    for g in [16, 32, 64]:
        for k in [3, 4, 8, 16]:
            t.manual_seed(8 + g + k)
            x = t.randn(256, 64, device="cuda")
            xf = x + t.randn_like(x) * 0.1
            w = t.randn(31, 64, device="cuda")
            s, z = integer_grid(w, k - 1, g)
            h, G, d = prepare(x, xf)
            arg = (h, G @ w.T.double(), w.T.double(), s, z, k - 1)
            assert t.equal(qronos(*arg, damp=d), qronos(*arg, slow=True, damp=d))
    print("12 spectral solves agree with direct dense updates")
