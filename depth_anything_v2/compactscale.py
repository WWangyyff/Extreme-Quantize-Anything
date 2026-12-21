"""Storage-only re-encoding. 8-bit fractional group scales, one FP16 maximum per row."""

import sys
from pathlib import Path

import numpy as np


def squeeze(name):
    folder = Path("runs")
    path = folder / (name + ".npz")
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    count = 0
    for k in list(data):
        if not k.endswith(".scale"):
            continue
        x = data[k]
        assert x.dtype == np.float16 and x.ndim == 2
        amp = x.max(axis=1, keepdims=True)
        q = (
            np.rint(x.astype(np.float32) * (255.0 / amp.astype(np.float32)))
            .clip(1, 255)
            .astype("uint8")
        )
        data[k[:-6] + ".amp"] = amp
        data[k] = q
        count += 1
    assert count == 48
    target = folder / (name + "_s8.npz")
    np.savez(target, **data)
    print(name, path.stat().st_size, target.stat().st_size)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        squeeze(n)
