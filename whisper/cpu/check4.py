import ctypes as ct, numpy as np, time
from pathlib import Path

lib = ct.CDLL(str(Path(__file__).with_name("integer.dylib").resolve()))
lib.testmul.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 5
lib.testmul.restype = None


def panel(x):
    return x.reshape(len(x) // 16, 16, -1, 4).transpose(0, 2, 1, 3).copy()


def scale(s):
    return s.reshape(len(s) // 16, 16, -1).transpose(0, 2, 1).copy()


def parts(w):
    hi = w // 16
    lo = w - hi * 16
    assert hi.min() >= -128 and hi.max() <= 127
    return np.stack([panel(lo.astype("b")), panel(hi.astype("b"))], axis=1)


def check():
    rng = np.random.default_rng(5)
    for m, n, k in [(64, 1152, 384), (64, 384, 1536), (32, 64, 384)]:
        for arg in (64, 16, k, -1):
            g = k if arg < 0 else arg
            x = rng.normal(size=(m, k)).astype("f")
            x[0] = 0
            src = x.reshape(-1, 32, k).transpose(0, 2, 1).copy()
            w = (
                rng.integers(-7, 8, size=(n, k), dtype="b")
                if g != k
                else rng.integers(-127, 128, size=(n, k), dtype="b")
            )
            if arg < 0:
                w = rng.integers(-1785, 1786, size=(n, k), dtype=np.int16)
            s = rng.uniform(0.001, 0.1, (n, k // g)).astype("f")
            a = np.empty_like(x, dtype="b")
            sa = np.empty((m, k // g), "f")
            b = parts(w) if arg < 0 else panel(w)
            sb = scale(s)
            z = np.empty((m, n), "f")
            ptr = lambda t: t.ctypes.data
            aa = np.array([ptr(a), ptr(sa)], dtype=np.uintp)
            bb = np.array([ptr(b), ptr(sb)], dtype=np.uintp)

            def call(r):
                lib.testmul(*map(ptr, [src, aa, bb, z]), m, n, k, arg, r)

            call(1)
            xx = x.reshape(m, -1, g)
            xmax = np.maximum(1.0e-16, np.max(abs(xx), axis=-1, keepdims=True))
            ax = np.rint(xx * (np.float32(127) / xmax)).astype("b")
            np.testing.assert_array_equal(panel(ax), a.reshape(-1, k // 4, 16, 4))
            np.testing.assert_allclose(
                scale(xmax / 127), sa.reshape(m // 16, -1, 16), rtol=2.0e-7
            )
            ref = (ax * xmax / 127).reshape(m, k) @ (
                w.reshape(n, -1, g) * s[:, :, None]
            ).reshape(n, k).T
            err = np.linalg.norm(z - ref) / np.linalg.norm(ref)
            assert err < 1e-5, err
            t = time.perf_counter()
            call(50)
            dt = (time.perf_counter() - t) / 50
            print(
                m,
                n,
                k,
                arg,
                "err %.2g  %.1f us  %.1f GOPS"
                % (err, dt * 1e6, m * n * k * 2 / dt / 1e9),
            )


if __name__ == "__main__":
    check()
