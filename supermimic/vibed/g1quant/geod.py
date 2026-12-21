"""GeoD ternary optimizer. The CUDA kernel is compiled on demand."""

from pathlib import Path
import ctypes as ct
import subprocess
from tempfile import TemporaryDirectory
from functools import lru_cache
import torch as t
import torch.nn.functional as F
from .archive import GROUP, material


@lru_cache(maxsize=1)
def kernel():
    major, minor = t.cuda.get_device_capability()
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "pairs.so"
        subprocess.run(
            [
                "nvcc",
                "-O3",
                f"-arch=sm_{major}{minor}",
                "-std=c++17",
                "-Xcompiler=-fPIC",
                "--shared",
                str(Path(__file__).with_name("pairs.cu")),
                "-o",
                str(dest),
            ],
            check=True,
        )
        fn = ct.CDLL(str(dest)).tile
        fn.restype = None
        fn.argtypes = [ct.c_int] + [ct.c_void_p] * 6 + [ct.c_int, ct.c_int, ct.c_void_p]
        return fn


def sweep(H, C, q, s, z, p, plane=False):
    # H and C are already in sorted order when initializing with the lower triangular T.
    if not plane:
        H = H[p][:, p].contiguous()
        C = C[p]
    S = s[p // GROUP].float().contiguous()
    Z = z[p // GROUP].contiguous()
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


def affine(q, s, z):
    i = t.arange(q.shape[0], device=q.device) // GROUP
    return (q.float() - z[i].float()) * s[i].float()


def rescale(H, C, q, s, z):
    # Conditional least squares for one FP16 scale, true zero fixed, other groups unchanged.
    w = affine(q, s, z)
    s = s.clone()
    for k, i in enumerate(range(0, len(q), GROUP)):
        j = min(i + GROUP, len(q))
        u = q[i:j].float() - 1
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


def width_terms(err, eps, geo):
    left, right = err.chunk(2, 0)
    lo = t.stack([v.square().mean(1, True) for v in (left, right, left - right)])
    h = (lo + eps).sqrt()
    w = 0.25 * h.sum(0) / h
    return 0.5 + geo * w[0], 0.5 + geo * w[1], geo * w[2]


def moments(X, Y, bias, weights=None):
    if weights is None:
        xm = X.mean(0, True) if bias else 0.0
        ym = Y.mean(0, True) if bias else 0.0
        return X - xm, Y - ym, xm, ym
    a, b, c = weights
    n = len(X) // 2

    def prepare(V):
        left, right = V[:n], V[n:]
        mu = ((left * a + right * b).sum(0, True) / (a + b).sum()) if bias else 0.0
        return t.cat(
            [(left - mu) * a.sqrt(), (right - mu) * b.sqrt(), (left - right) * c.sqrt()]
        ), mu

    x, xm = prepare(X)
    y, ym = prepare(Y)
    return x, y, xm, ym


def optimize(w, X, Y, grid, bias=True):
    assert not t.is_grad_enabled() and len(X) % 2 == 0
    W = w.T
    geo = 2.0
    s, z = grid(w)
    s = s.T.contiguous()
    z = z.T.contiguous()
    gi = t.arange(len(W), device=W.device) // GROUP
    q = ((W / s[gi].float()).round() + z[gi]).clamp(0, 2).byte()
    b = 0.0
    reg = (
        0.01
        * ((X - X.mean(0, True)) if bias else X).square().mean()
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
        x, y, xm, ym = moments(X, Y, bias, width_terms(e, eps, geo))
        H = x.T @ x / len(x)
        H.diagonal().add_(reg / 3)
        C = x.T @ y / len(x) + (reg / 3) * W
        del x, y, e
        if rep == 0:
            q, s, z = initialize(H, C, q, s, z, grid)
        for j in range(4):
            q = sweep(H, C, q, s, z, t.randperm(len(q), device=q.device))
            s, z = rescale(H, C, q, s, z)
        b = ym - xm @ affine(q, s, z) if bias else 0.0
        e = errors()
        losses.append(cost(e))
    path = t.stack(losses).tolist()
    print("geod", list(w.shape), "objective", path)
    assert all(v <= u * 1.0003 + 1e-9 for u, v in zip(path, path[1:]))
    codes = tuple(v.T.contiguous() for v in (q, s, z))
    return material(*codes), (b.flatten() if bias else None), codes


def check():
    t.manual_seed(23)
    t.set_grad_enabled(False)
    t.backends.cuda.matmul.allow_tf32 = False
    for n in (1, 31, 32, 37, 133, 259):
        c = 47
        v = t.randn(n + 30, n, device="cuda")
        H = v.T @ v / len(v) + 0.1 * t.eye(n, device="cuda")
        C = t.randn(n, c, device="cuda")
        p = t.randperm(n, device="cuda")
        s = (t.rand((n + GROUP - 1) // GROUP, c, device="cuda") + 0.1).half()
        z = t.ones(s.shape, dtype=t.uint8, device="cuda")
        q = t.randint(0, 3, C.shape, dtype=t.uint8, device="cuda")
        opt = sweep(H, C, q, s, z, p)
        # Directly measure all 9 changes against full residual for each ordered pair.
        ref = q.clone()
        for k in range(0, n, 2):
            i = p[k : k + 2]
            a = t.cartesian_prod(
                t.arange(3, device="cuda"), t.arange(3, device="cuda")
            )[:, : len(i)]
            dw = (a[:, :, None] - ref[i][None]).float() * s[i // GROUP][None]
            right = C[i] - H[i] @ affine(ref, s, z)
            scores = (dw * (H[i][:, i] @ dw - 2 * right)).sum(1)
            ref[i] = a[scores.argmin(0)].T.byte()
        assert t.equal(ref, opt), (n, "pair", int((ref != opt).sum()))
        T = t.linalg.cholesky(t.linalg.inv(H[p][:, p]))
        T = T / T.diagonal()[None, :]
        opt = sweep(T, C, q, s, z, p, True)
        a = C.clone()
        for k in range(n):
            i = p[k]
            g = i // GROUP
            ref[i] = ((a[k] / s[g].float()).round() + z[g]).clamp(0, 2).byte()
            delta = (ref[i].float() - z[g]) * s[g] - a[k]
            a[k + 1 :] += T[k + 1 :, k, None] * delta
        assert t.equal(ref, opt), (n, "plane", int((ref != opt).sum()))

        def obj(ss, zz):
            a = affine(q, ss, zz)
            return (a * (H @ a - 2 * C)).sum(0)

        sn, zn = rescale(H, C, q, s, z)
        assert (obj(sn, zn) <= obj(s, z) + 1e-4).all()
    print(
        "PASS: paired CUDA matches 9-way enumeration, causal rounding matches serial, group updates nonincreasing"
    )


if __name__ == "__main__":
    check()
