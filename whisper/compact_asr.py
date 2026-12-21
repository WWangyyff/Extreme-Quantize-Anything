"""Optional final packing. Group scales: one FP16 maximum per row plus uint8 fractions.
All non-block conv and position tensors are INT8. Biases and LayerNorm stay in FP16.
"""

import numpy as np
import torch as t
from basic import check
from gcode import integer_grid
from packasr import put, weights
from wio import model_fn, now, out

others = [
    "encoder.conv1.weight",
    "encoder.conv2.weight",
    "encoder.positional_embedding",
    "decoder.positional_embedding",
]


def mini(d, k):
    v = t.from_numpy(d.pop(k)).cuda().float()
    w = v.reshape(v.shape[0], -1)
    g = 64 if w.shape[1] % 64 == 0 else 16
    s, z = integer_grid(w, 255, g)
    q = (
        ((w.view(*s.shape, g) / s.float()[:, :, None]).round() + z.float()[:, :, None])
        .clamp(0, 255)
        .byte()
        .reshape_as(w)
    )
    put(d, k, 8, (q, s, z))


def fewer_scales(d, k):
    s = d.pop(k + ".s")
    amp = np.max(s, axis=1, keepdims=True).astype(np.float16)
    q = np.clip(
        np.rint(255 * s.astype(np.float32) / amp.astype(np.float32)), 1, 255
    ).astype(np.uint8)
    d[k + ".sq"] = q
    d[k + ".amp"] = amp


@t.inference_mode()
def compact(src, name, mode="both"):
    m = model_fn(src)
    t.cuda.reset_peak_memory_stats()
    t0 = now()
    with np.load(out / (src + ".npz")) as a:
        d = dict(a)
    if mode in ("both", "scale"):
        for k in list(d):
            if k.endswith(".s"):
                fewer_scales(d, k[:-2])
    if mode in ("both", "extra"):
        for k in others:
            if k in d:
                mini(d, k)
    for k, v in m.state_dict().items():
        if k + ".sq" in d or k in others:
            v.copy_(weights(d, k, v.shape))
    return check(m, d, name, dict(mode=mode, source=src), t0)
