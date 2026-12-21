"""Independent projection checks. Requires the C++ toolchain and NumPy only."""

from pathlib import Path
import ctypes as ct
import os
import subprocess
import tempfile
import numpy as np
from arm_actor import ENGINES, library, panel, shapes


def pack(a):
    return np.packbits(
        ((a.reshape(-1, 1) >> np.arange(3)) & 1).astype("B"), bitorder="little"
    )


def run():
    library()  # Check CPU support before any native kernels.
    rng = np.random.default_rng(80)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        src = root / "check.cpp"
        src.write_text("""#include "actor.cpp"
extern "C" void test(const Layer* l,const float* x,float* y,int m,int k,int n,int mode){
    if(m==1) linear<1>(*l,x,y,k,n,mode);
    else linear<5>(*l,x,y,k,n,mode);
}
""")
        so = root / "test.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-march=armv8.2-a+dotprod",
                "-shared",
                "-I",
                str(Path(__file__).resolve().parent),
                str(src),
                "-o",
                str(so),
            ],
            check=True,
        )
        f = ct.CDLL(str(so)).test
        f.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 4
        f.restype = None
        cases = 0
        for tf in (False, True):
            for _, _, k in shapes(tf)[:-1]:
                m = 5 if tf and k != 3840 else 1
                n = 32
                K = (k + 63) // 64 * 64
                s = rng.uniform(0.01, 0.2, (n, K // 64)).astype("f2")
                z = rng.integers(0, 8, s.shape, dtype=np.uint8)
                q = rng.integers(0, 8, (n, k), dtype=np.uint8)
                a = {
                    "x.shape": (n, k),
                    "x.scale": s,
                    "x.zero": pack(z),
                    "x.code": pack(q),
                }
                raw = (q.astype("f") - z.repeat(64, 1)[:, :k]) * s.astype("f").repeat(
                    64, 1
                )[:, :k]
                b = rng.standard_normal(n).astype("f")
                x = rng.standard_normal((m, k)).astype("f")
                if m > 1:
                    x[0] = 0
                for index, mode in enumerate(ENGINES):
                    w, sc = panel(a, "x", n, k, mode)
                    if sc is not None:
                        sc = np.ascontiguousarray(sc)
                    ptr = np.array(
                        [
                            w.ctypes.data,
                            0 if sc is None else sc.ctypes.data,
                            b.ctypes.data,
                        ],
                        np.uintp,
                    )
                    y = np.empty((m, n), "f")
                    f(ptr.ctypes.data, x.ctypes.data, y.ctypes.data, m, k, n, index)
                    wt = raw
                    if mode == "row":
                        factor = np.abs(raw).max(1, keepdims=True) / 127
                        wt = np.rint(raw / factor) * factor
                    inp = x
                    if mode != "dense":
                        lim = 16129 if mode == "residual" else 127
                        u = np.pad(x, ((0, 0), (0, K - k))).reshape(
                            m, -1, K if mode == "row" else 64
                        )
                        peak = np.maximum(1.0e-20, np.abs(u).max(2, keepdims=True))
                        inp = (
                            np.rint(u * (np.float32(lim) / peak))
                            * (peak / np.float32(lim))
                        ).reshape(m, K)[:, :k]
                    ref = np.einsum("ik,jk->ij", inp, wt, dtype=np.float64) + b
                    np.testing.assert_allclose(
                        y, ref, rtol=3e-5, atol=6e-5, err_msg=f"{k} {mode}"
                    )
                    cases += 1
        print(f"{cases} native projection checks passed")


if __name__ == "__main__":
    run()
