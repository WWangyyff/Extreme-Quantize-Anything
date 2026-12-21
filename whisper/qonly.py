"""Qronos, Algorithm 1, in the project's grouped setting. Keep original biases or refit intercepts."""

import torch as t
from gcode import integer_grid, material, qronos


def standard(w, x, y, reg, sz, maxq, original=None, log=None):
    # 'original' None means fit the intercept. Otherwise lock the given teacher bias.
    def stats(x, y, w):
        if original is None:
            xm, ym = x.mean(0, True), y.mean(0, True)
            x = x - xm
            y = y - ym
        else:
            xm, ym = None, None
            y = y - original
        H = x.T @ x / len(x)
        rho = reg * H.diagonal().mean()
        H.diagonal().add_(rho)
        C = x.T @ y / len(x) + rho * w.T
        return H, C, xm, ym

    s, z = sz
    h, c, xm, ym = stats(x, y, w)
    try:
        q = qronos(h, c, w.T, s, z, maxq)
    except t.linalg.LinAlgError:
        # Extreme outlier channels can make the rounded covariance numerically indefinite.
        if log is not None:
            log.append({"factorization": "float64", "shape": list(w.shape)})
        h, c, xm, ym = stats(x.double(), y.double(), w.double())
        q = qronos(h, c, w.T.double(), s, z, maxq)
    a = material(q, s, z)
    bias = (ym.float() - xm.float() @ a.T).flatten() if original is None else original
    return a, bias, (q, s, z)


def table_std(w, x, bits, reg, group=64):
    H = x.T @ x / len(x)
    H.diagonal().add_(reg * H.diagonal().mean())

    def one(a):
        s, z = integer_grid(a, 2**bits - 1, group)
        q = qronos(H, H @ a.T, a.T, s, z, 2**bits - 1)
        return q, s, z

    return tuple(t.cat(v) for v in zip(*(one(a) for a in w.split(16384))))
