"""Optional storage-only packing of the untouched large tensors. Inference stays float."""

from pathlib import Path

import numpy as np


def compress(weight, mode):
    x = weight.astype(np.float32).reshape(-1)
    padded = np.pad(x, (0, (-x.size) % 64)).reshape(-1, 64)
    if mode == 8:
        scales = (np.abs(padded).max(1) / 127.0).clip(min=1e-7).astype(np.float16)
        q = (
            np.rint(padded / scales.astype(np.float32)[:, None])
            .clip(-127, 127)
            .astype(np.int8)
        )
        return q.ravel(), scales
    assert mode == 4
    amp = np.abs(padded).max(1)
    best = np.full(len(amp), np.inf)
    scales = np.zeros(len(amp), np.float16)
    codes = np.zeros(padded.shape, np.uint8)
    for alpha in (1.0, 0.975, 0.95, 0.925, 0.90, 0.875, 0.85, 0.825, 0.80):
        s = (alpha * amp / 7.0).clip(min=1e-7).astype(np.float16)
        v = s.astype(np.float32)[:, None]
        r = np.rint(padded / v).clip(-7, 7)
        val = np.square(r * v - padded).sum(1)
        ok = val < best
        scales[ok] = s[ok]
        codes[ok] = (r[ok] + 7).astype(np.uint8)
        best[ok] = val[ok]
    c = codes.ravel()
    return c[::2] | (c[1::2] << 4), scales


def expand(code, scale, shape):
    if code.dtype == np.int8:
        v = code
    else:
        v = np.stack([code & 15, code >> 4], axis=1).astype(np.int8).ravel() - 7
    w = scale.astype(np.float32)[:, None] * v.reshape(-1, 64).astype(np.float32)
    return w.ravel()[: np.prod(shape)].reshape(shape)


def repackage(tag, mode):
    if mode not in ["u8", "u4", "mid"]:
        raise ValueError(mode)
    folder = Path("runs")
    d = {}
    with np.load(folder / (tag + ".npz")) as a:
        for k in a:
            v = a[k]
            if (
                v.dtype == np.float16
                and (k.endswith(".weight") or k == "pretrained.pos_embed")
                and v.size >= 4096
                and not k.startswith("pretrained.blocks")
            ):
                bits = (
                    8
                    if mode == "u8"
                    or (
                        mode == "mid"
                        and (
                            k.startswith("pretrained.")
                            or k.startswith("depth_head.projects")
                        )
                    )
                    else 4
                )
                d[k + ".small"], d[k + ".mult"] = compress(v, bits)
            else:
                d[k] = v
    name = tag + "_" + mode
    np.savez(folder / (name + ".npz"), **d)
    return name
