"""GeoD ternary optimizer. The CUDA kernel is compiled on demand."""

import ctypes as ct
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch as t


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
