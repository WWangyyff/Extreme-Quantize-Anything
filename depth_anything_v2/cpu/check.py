"""Check spatial boundaries, packed GEMM and all four ViT feature taps on CPU."""

import argparse
from pathlib import Path

from fast_depth import FastDepth, I, P, Spatial, lib, pack
from input_cpu import load_depth
from input_cpu import torch as t


@t.inference_mode()
def check(weights):
    t.manual_seed(105)
    t.set_num_threads(8)
    count = 0
    for k, n in (
        (32, 32),
        (64, 32),
        (64, 64),
        (48, 64),
        (96, 64),
        (192, 64),
        (384, 64),
    ):
        for width in [1, 15, 16, 17, 31, 32, 33, 64, 77]:
            x = t.randn(1, k, 7, width)
            op = t.nn.Conv2d(k, n, 3, padding=1, bias=k in (32, 64))
            last = t.nn.Conv2d(n, 1, 1) if k == 32 else None
            target = op(x)
            if last is not None:
                target = last(target.relu()).relu()
            t.testing.assert_close(
                Spatial(op, last)(x), target, atol=1.0e-5, rtol=2.0e-5
            )
            count += 1
    print(count, "convolution checks passed")
    lib.testmul.argtypes = [P] * 4 + [I] * 5
    lib.testmul.restype = None
    from numpy import array, uintp

    for k, n in [(384, 1152), (384, 384), (384, 1536), (1536, 384)]:
        x = t.randn(64, k)
        x[0] = 0
        w = t.randn(n, k)
        b, s = pack(w, True)
        a, _ = pack(x, False)
        q = t.empty_like(x, dtype=t.int8)
        sc = t.empty(64)
        ap = array([q.data_ptr(), sc.data_ptr()], dtype=uintp)
        bp = array([b.data_ptr(), s.data_ptr()], dtype=uintp)
        y = t.empty(64, n)
        lib.testmul(
            a.data_ptr(), ap.ctypes.data, bp.ctypes.data, y.data_ptr(), 64, n, k, k, 1
        )
        peak = x.abs().amax(1, keepdim=True).clamp_min(1e-16)
        u = (x * (t.full_like(peak, 127) / peak)).round()
        target = (u @ (w / s[:, None]).round().T) * (peak / 127) * s
        t.testing.assert_close(y, target, atol=5e-5, rtol=3e-6)
    print("4 INT8 projection checks passed")
    ref = load_depth(weights)
    fast = FastDepth(load_depth(weights), "float")
    low = FastDepth(load_depth(weights), "row")
    print("native parameter arrays", fast.param_bytes, low.param_bytes)
    for h, w in [(3, 5), (7, 9), (10, 13), (37, 37), (55, 37)]:
        x = t.randn(1, 3, 14 * h, 14 * w)
        expected = ref.pretrained.get_intermediate_layers(
            x, [2, 5, 8, 11], return_class_token=True
        )
        actual = fast._features(x)
        errs = [
            float((a[0] - b[0]).norm() / a[0].norm()) for a, b in zip(expected, actual)
        ]
        assert len(errs) == 4 and max(errs) < 1e-4, errs
        depth = ref(x)
        out = fast(x)
        err = float((depth - out).norm() / depth.norm().clamp_min(1e-12))
        assert err < 1e-4
        alt = low(x)
        assert alt.shape == out.shape == depth.shape and t.isfinite(alt).all()
        print(h, w, max(errs), err)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    check(p.parse_args().weights)
