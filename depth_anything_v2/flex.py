import contextlib
import io

import numpy as np
import torch as t
from engine import archive_layer, match, statistics
from lowbit.qronos import integer_grid
from refine import fastkernel


def affine(q, s, z):
    g = q.shape[0] // s.shape[0]
    return (
        (
            (q.view(len(s), g, -1).float() - z.float()[:, None, :])
            * s.float()[:, None, :]
        )
        .reshape_as(q)
        .contiguous()
    )


def material_g(q, s, z):
    return (
        (
            (q.reshape(*s.shape, -1).float() - z.float()[:, :, None])
            * s.float()[:, :, None]
        )
        .reshape_as(q)
        .contiguous()
    )


def grid_g(w, mx, g):
    if g == 64:
        return integer_grid(w, mx)
    assert w.shape[1] % g == 0
    v = w.contiguous().view(len(w), -1, g)
    if g < 64 and 64 % g == 0:
        v = v.reshape(-1, g).repeat(1, 64 // g)
        s, z = integer_grid(v, mx)
        return s.view(len(w), -1), z.view(len(w), -1)
    raise ValueError(g)


def sweep(h, c, q, s, z, p, levels, init=False):
    if not init:
        h = h[p][:, p].contiguous()
        c = c[p]
    g = q.shape[0] // s.shape[0]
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


def direct(w, h, c, p, k, group):
    assert p.bits in (0, 2, 3)
    levels = 2**p.bits if p.bits else 3
    order = h.diagonal().argsort(descending=True)
    hs = h[order][:, order].contiguous()
    L = t.linalg.cholesky(hs)
    a = t.cholesky_solve(c[order], L).contiguous()
    B = t.linalg.cholesky(t.cholesky_inverse(L))
    T = B / B.diagonal()[None, :]
    wc = t.empty_like(a)
    wc[order] = a

    def obj(q, s, z):
        v = affine(q, s, z)
        return (v * (h @ v - 2 * c)).sum(0)

    import trit

    grid = (
        (lambda val: grid_g(val, levels - 1, group))
        if p.bits
        else (lambda val: trit.ternary_grid_g(val, group))
    )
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
    if p.extra.startswith("opt:"):
        rounds = int(p.extra.split(":")[2])
    for j in range(rounds):
        new_order = order.flip(0) if j == 0 else t.randperm(len(h), device=h.device)
        q = (
            sweep(h, c, q, s, z, new_order, levels)
            if p.bits
            else trit.sweep(h, c, q, s, z, new_order)
        )
        if p.solver != "plain":
            s, z = rescale(h, c, q, s, z)
    codes = tuple(v.T.contiguous() for v in (q, s, z))
    return codes


def optimize(w, x, y, p, key, archive, i, k):
    # Supports different low-bit groups and optional input-column balancing.
    parts = p.extra.split(":")
    g = int(parts[1])
    transform = parts[3] if len(parts) > 3 else ""
    where = p.where and not match(p.where, k)
    if where:
        g = 64
        transform = ""
    if p.solver == "geod":
        import trit

        assert p.bits == 0 and not transform
        with contextlib.redirect_stdout(io.StringIO()):
            m, b, codes = trit.solve_geod(
                w, x, y, lambda a: trit.ternary_grid_g(a, g), p.reg
            )
        archive_layer(archive, key, codes, p)
        if g != 64:
            archive[key + ".group"] = np.uint8(g)
        return m, b
    h, c, xm, ym = statistics(x, y, w, p.reg)
    aa = h.diagonal().sqrt()
    ww = w.square().mean(0).sqrt().clamp_min(1e-8)
    val = w
    if "eq" in transform:
        a, b = {
            "eqw": (1.0, 0.0),
            "eqa": (0.0, 1.0),
            "eqh": (0.5, 0.5),
            "eqs": (0.25, 0.25),
        }[transform.split("_")[0]]
        scale = (
            ((ww / ww.median()) ** a * (aa.median() / aa) ** b).clamp(1 / 16, 16).half()
        )
        m = scale.float()
        val = val / m
        h = h * m[None, :] * m[:, None]
        c = c * m[:, None]
        archive[key + ".gain"] = scale.cpu().numpy()
    if "sort" in transform:
        by = transform.split("sort")[-1]
        score = {"w": ww, "a": aa, "p": ww * aa, "max": val.abs().amax(0)}[by]
        order = score.argsort(descending=True)
        archive[key + ".perm"] = order.short().cpu().numpy()
        val = val[:, order].contiguous()
        h = h[order][:, order]
        c = c[order]
    if p.solver in ("qonly", "std"):
        assert not transform
        # The core repository assumes 64 columns per group. Expand to one index per
        # column and apply the identical Qronos ordering when groups are smaller.
        if p.solver == "qonly":
            b0 = _biases[key]
            y0 = y - b0
            h = x.T @ x / len(x)
            rho = p.reg * h.diagonal().mean()
            h.diagonal().add_(rho)
            c = x.T @ y0 / len(x) + rho * w.T
        import trit

        mx = 2**p.bits - 1 if p.bits else 2
        s, z = grid_g(w, mx, g) if p.bits else trit.ternary_grid_g(w, g)
        q = qround_g(h, c, w.T, s, z, mx, g)
        codes = q, s, z
    else:
        codes = direct(val, h, c, p, k, g)
    archive_layer(archive, key, codes, p)
    if g != 64:
        archive[key + ".group"] = np.uint8(g)
    res = material_g(*codes)
    if "sort" in transform:
        res = res[:, order.argsort()].contiguous()
    if "eq" in transform:
        res = res * m
    b = b0 if p.solver == "qonly" else (ym - xm @ res.T).flatten()
    return res, b


_biases = {}


def remember_bias(teacher):
    for name, module in teacher.named_modules():
        if name.startswith("pretrained.blocks.") and isinstance(module, t.nn.Linear):
            _biases[name + ".weight"] = module.bias


def qround_g(H, C, W, s, z, maxq, group, slow=False):
    # Each column of W is one output. Sort input dimensions by activation energy.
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
