"""G64 clipped rounding baseline. Shared word matrix is stored once."""

import hashlib
import json

import torch as t
from gcode import integer_grid, material
from packasr import load_pack, put, save_pack
from wio import now, out


def grid(w, bits):
    assert w.ndim == 2 and w.shape[1] % 64 == 0
    s, z = integer_grid(w, 2**bits - 1)
    q = (
        ((w.view(*s.shape, 64) / s.float()[:, :, None]).round() + z.float()[:, :, None])
        .clamp(0, 2**bits - 1)
        .byte()
        .reshape_as(w)
    )
    return q, s, z


def quant_plain(w, bits):
    chunks = [grid(v, bits) for v in w.split(2048)]
    return tuple(t.cat(a) for a in zip(*chunks))


def round_weight(archive, key, w, bits):
    if bits >= 16:
        return
    codes = quant_plain(w, bits)
    put(archive, key, bits, codes)
    w.copy_(material(*codes))


def check(m, d, name, params, start, extra=None):
    file = out / (name + ".npz")
    assert not file.exists(), name
    save_pack(m, d, file)
    elapsed = now() - start
    size = file.stat().st_size
    peak = t.cuda.max_memory_allocated()
    back = load_pack(file).to("cuda")
    changes = [
        k for k, v in m.state_dict().items() if not t.equal(v, back.state_dict()[k])
    ]
    assert not changes, changes
    groups = {}
    for k, v in m.state_dict().items():
        bits = int(d.get(k + ".bits", 16))
        groups[bits] = groups.get(bits, 0) + v.numel()
    rec = dict(
        name=name,
        params=params,
        size=size,
        peak=peak,
        seconds=elapsed,
        groups=groups,
        changes=changes,
        hash=hashlib.sha256(file.read_bytes()).hexdigest(),
        **(extra or {}),
    )
    (out / (name + ".fit")).write_text(json.dumps(rec, indent=2))
    print(
        "fit",
        name,
        "seconds",
        round(elapsed, 2),
        "MB",
        round(size / 1e6, 3),
        "peak",
        round(peak / 2**30, 2),
        groups,
        flush=True,
    )
    return rec
