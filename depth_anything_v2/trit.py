import torch as t
import torch.nn.functional as F
from flex import affine, material_g, rescale
from lowbit.geod import kernel, moments, width_terms


def ternary_grid_g(w, group):
    # Exact symmetric least-squares ternary scale for each output and input group.
    # For k retained magnitudes the optimal scale is their mean. Score all supports
    # including the final short group, measuring at the actual stored fp16 scale.
    v = F.pad(w, (0, (-w.shape[1]) % group)).reshape(len(w), -1, group)
    prefix = v.abs().sort(-1, descending=True).values.cumsum(-1)
    n = t.arange(1, group + 1, dtype=t.float32, device=w.device)
    scales = (prefix / n).clamp(1e-7, 65504).half()
    prize = scales.float() * (2 * prefix - n * scales.float())
    scale = scales.gather(-1, prize.argmax(-1, keepdim=True)).squeeze(-1)
    return scale, t.ones_like(scale, dtype=t.uint8)


def sweep(H, C, q, s, z, p, plane=False):
    # H and C are already in sorted order when initializing with the lower triangular T.
    if not plane:
        H = H[p][:, p].contiguous()
        C = C[p]
    S = s[p // (len(q) // len(s))].float().contiguous()
    Z = z[p // (len(q) // len(s))].contiguous()
    Q = q[p].contiguous()
    R = C.clone() if plane else C - H @ ((Q.float() - Z.float()) * S)
    D = t.empty_like(S)
    n, c = q.shape
    assert (
        H.is_cuda
        and H.dtype == R.dtype == S.dtype == t.float32
        and Q.dtype == Z.dtype == t.uint8
    )
    assert all(v.is_contiguous() for v in (R, Q, Z, S, D))
    for i in range(0, n, 32):
        j = min(i + 32, n)
        block = F.pad(H[i:j, i:j].T, (0, 32 - j + i, 0, 32 - j + i)).contiguous()
        kernel()(
            int(plane),
            *[v.data_ptr() for v in (block, R[i:j], S[i:j], Z[i:j], Q[i:j], D[i:j])],
            c,
            j - i,
            t.cuda.current_stream().cuda_stream,
        )
        if j < n:
            R[j:].addmm_(H[j:, i:j], D[i:j], alpha=1 if plane else -1)
    out = t.empty_like(Q)
    out[p] = Q
    return out


def initialize(H, C, q, s, z, grid):
    p = H.diagonal().argsort(descending=True)
    chol = t.linalg.cholesky(H[p][:, p])
    A = t.cholesky_solve(C[p], chol).contiguous()
    L = t.linalg.cholesky(t.cholesky_inverse(chol))
    T = (L / L.diagonal()[None, :]).contiguous()
    W = t.empty_like(A)
    W[p] = A
    step, z0 = grid(W.T.contiguous())

    def cost(q, s, z):
        a = affine(q, s, z)
        return (a * (H @ a - 2 * C)).sum(0)

    best = cost(q, s, z)
    for factor in (1.0, 0.72, 1.33, None, 0.48, 1.8):
        st, zt = (
            (s.clone(), z.clone())
            if factor is None
            else ((step.T.float() * factor).clamp_min(1e-7).half(), z0.T)
        )
        trial = sweep(T, A, q, st, zt, p, True)
        st, zt = rescale(H, C, trial, st, zt)
        e = cost(trial, st, zt)
        good = e < best
        q = t.where(good, trial, q)
        s = t.where(good, st, s)
        z = t.where(good, zt, z)
        best = t.minimum(best, e)
    return q, s, z


def solve_geod(w, X, Y, grid, reg_factor=0.01):
    assert not t.is_grad_enabled() and len(X) % 2 == 0
    W = w.T
    geo = 2.0
    s, z = grid(w)
    s = s.T.contiguous()
    z = z.T.contiguous()
    gi = t.arange(len(W), device=W.device) // (len(W) // len(s))
    q = ((W / s[gi].float()).round() + z[gi]).clamp(0, 2).byte()
    b = 0.0
    reg = (
        reg_factor
        * (X - X.mean(0, True)).square().mean()
        * (1 + geo * (2 + 2**0.5) ** 2 * 0.25)
    ).clamp_min(1e-10)

    def errors():
        return X @ affine(q, s, z) - Y + b

    e = errors()
    eps = e.square().mean() * 0.0004 + 1e-11

    def cost(e):
        a, d = e.chunk(2)
        edges = t.stack([u.square().mean(1) for u in (a, d, a - d)])
        return (
            e.square().mean()
            + geo * 0.25 * (edges + eps).sqrt().sum(0).square().mean()
            + reg * (W - affine(q, s, z)).square().sum(0).mean()
        )

    losses = [cost(e)]
    for rep in range(3):
        x, y, xm, ym = moments(X, Y, True, width_terms(e, eps, geo))
        H = x.T @ x / len(x)
        H.diagonal().add_(reg / 3)
        C = x.T @ y / len(x) + (reg / 3) * W
        del x, y, e
        if rep == 0:
            q, s, z = initialize(H, C, q, s, z, grid)
        for j in range(4):
            q = sweep(H, C, q, s, z, t.randperm(len(q), device=q.device))
            s, z = rescale(H, C, q, s, z)
        b = ym - xm @ affine(q, s, z)
        e = errors()
        losses.append(cost(e))
    path = t.stack(losses).tolist()
    print("geod", list(w.shape), "objective", path)
    assert all(v <= u * 1.0003 + 1e-9 for u, v in zip(path, path[1:]))
    codes = tuple(v.T.contiguous() for v in (q, s, z))
    return material_g(*codes), b.flatten(), codes
