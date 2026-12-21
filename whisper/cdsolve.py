from pathlib import Path

import torch as t
from gcode import integer_grid, material


def affine(q, s, z):
    g = len(q) // len(s)
    ind = t.arange(len(q), device=q.device) // g
    return (q.float() - z[ind].float()) * s[ind].float()


base = Path(__file__).parent


def statistics(x, y, w, lam):
    xm = x.mean(0, True)
    ym = y.mean(0, True)
    x = x - xm
    y = y - ym
    H = x.T @ x / len(x)
    rho = lam * H.diagonal().mean()
    H.diagonal().add_(rho)
    C = x.T @ y / len(x) + rho * w.T
    return H, C, xm, ym


def closed(x, y, w, lam):
    h, c, xm, ym = statistics(x, y, w, lam)
    a = t.linalg.solve(h, c)
    return a.T.contiguous(), (ym - xm @ a).flatten()


import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache


@lru_cache(maxsize=1)
def fastkernel():
    major, minor = t.cuda.get_device_capability()
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "step.so"
        subprocess.run(
            [
                "nvcc",
                "-O3",
                f"-arch=sm_{major}{minor}",
                "-std=c++17",
                "--shared",
                "-Xcompiler=-fPIC",
                str(base / "step.cu"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ct.CDLL(str(lib)).run
        fn.restype = None
        fn.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 6 + [ct.c_int, ct.c_void_p]
        return fn


def sweep(h, c, q, s, z, p, levels, init=False):
    if not init:
        h = h[p][:, p].contiguous()
        c = c[p]
    g = len(q) // len(s)
    s = s[p // g].float().contiguous()
    z = z[p // g].contiguous()
    q1 = q[p].contiguous()
    R = (
        c.clone().contiguous()
        if init
        else (c - h @ ((q1.float() - z.float()) * s)).contiguous()
    )
    D = t.empty_like(s)
    n, m = q.shape
    assert (
        n % 32 == 0
        and h.dtype == c.dtype == s.dtype == t.float32
        and q.dtype == z.dtype == t.uint8
    )
    for a in range(0, n, 32):
        b = a + 32
        u = h[a:b, a:b].T.contiguous()
        fastkernel()(
            levels,
            int(init),
            *[v.data_ptr() for v in (u, R[a:b], s[a:b], z[a:b], q1[a:b], D[a:b])],
            m,
            t.cuda.current_stream().cuda_stream,
        )
        if b < n:
            R[b:].addmm_(h[b:, a:b], D[a:b], alpha=1 if init else -1)
    r = t.empty_like(q1)
    r[p] = q1
    return r


def rescale(H, C, q, s, z):
    # Conditional least squares for one FP16 scale, true zero fixed, other groups unchanged.
    w = affine(q, s, z)
    s = s.clone()
    g = len(q) // len(s)
    for k, i in enumerate(range(0, len(q), g)):
        j = min(i + g, len(q))
        u = q[i:j].float() - z[k].float()
        A = H[i:j, i:j]
        B = C[i:j] - H[i:j] @ w + A @ w[i:j]
        den = (u * (A @ u)).sum(0)
        num = (u * B).sum(0)
        sc = (num / den.clamp_min(1e-16)).clamp(1e-7, 65504).half()
        prev = s[k].float()
        good = (den > 0) & (
            sc.float() * (sc.float() * den - 2 * num) < prev * (prev * den - 2 * num)
        )
        s[k] = t.where(good, sc, s[k])
        w[i:j] = u * s[k].float()
    return s, z


def direct(w, x, y, p, k):
    assert p.bits in [2, 3, 4, 5]
    levels = 2**p.bits if p.bits else 3
    if isinstance(x, tuple):
        h, c = x
        xm = w.new_zeros(1, w.shape[1])
        ym = w.new_zeros(1, len(w))
    else:
        h, c, xm, ym = statistics(x, y, w, p.reg)
    order = h.diagonal().argsort(descending=True)
    hs = h[order][:, order].contiguous()
    try:
        L = t.linalg.cholesky(hs)
        a = t.cholesky_solve(c[order], L).contiguous()
        B = t.linalg.cholesky(t.cholesky_inverse(L))
    except t.linalg.LinAlgError:
        print("double precision recovery", k, flush=True)
        if isinstance(x, tuple):
            raise
        hh, cc, _, _ = statistics(x.double(), y.double(), w.double(), p.reg)
        L = t.linalg.cholesky(hh[order][:, order])
        a = t.cholesky_solve(cc[order], L).float().contiguous()
        B = t.linalg.cholesky(t.cholesky_inverse(L)).float()
        h, c = hh.float(), cc.float()
    T = B / B.diagonal()[None, :]
    wc = t.empty_like(a)
    wc[order] = a

    def obj(q, s, z):
        v = affine(q, s, z)
        return (v * (h @ v - 2 * c)).sum(0)

    grid = lambda val: integer_grid(val, levels - 1, p.group)
    targets = [w]
    if p.grid in ("fit", "both"):
        targets.append(wc.T.contiguous())
    if p.grid == "fit":
        targets = targets[-1:]
    best = None
    scales = [1.0] if p.extra == "single" else [1.0, 0.87, 1.10]
    for target in targets:
        s, z = grid(target)
        z = z.T.contiguous()
        for fac in scales:
            S = (s.T.float() * fac).clamp_min(1e-7).half().contiguous()
            trial = sweep(
                T, a, t.zeros_like(c, dtype=t.uint8), S, z, order, levels, True
            )
            if p.solver not in ("round", "plain"):
                S, z = rescale(h, c, trial, S, z)
            val = obj(trial, S, z)
            if best is None:
                bq, bs, bz, best = trial, S, z, val
            else:
                good = val < best
                bq = t.where(good, trial, bq)
                bs = t.where(good, S, bs)
                bz = t.where(good, z, bz)
                best = t.minimum(best, val)
    q, s, z = bq, bs, bz
    rounds = {"round": 0, "gscale": 0, "plain": 1, "cd": 3, "cd6": 6, "cd1": 1}.get(
        p.solver, 3
    )
    for j in range(rounds):
        new_order = order.flip(0) if j == 0 else t.randperm(len(h), device=h.device)
        q = sweep(h, c, q, s, z, new_order, levels)
        if p.solver != "plain":
            s, z = rescale(h, c, q, s, z)
    codes = tuple(v.T.contiguous() for v in (q, s, z))
    m = material(*codes)
    b = (ym - xm @ m.T).flatten()
    return m, b, codes
