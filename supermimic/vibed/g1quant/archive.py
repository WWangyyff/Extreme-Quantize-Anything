"""Lossless little-endian packing, unsigned affine codes, per-output groups of 64 input channels."""

import numpy as np
import torch as t
from .actor import LAYERS, Actor

GROUP = 64


def pack(a, bits):
    a = np.asarray(a).reshape(-1)
    assert bits in (2, 3) and a.dtype == np.uint8 and a.max() < (1 << bits)
    pad = (-len(a)) % 8
    blocks = np.pad(a, (0, pad)).reshape(-1, 8)
    words = np.zeros(len(blocks), np.uint32)
    for i in range(8):
        words |= blocks[:, i].astype(np.uint32) << (bits * i)
    return np.stack(
        [(words >> (8 * j)).astype(np.uint8) for j in range(bits)], 1
    ).reshape(-1)[: (len(a) * bits + 7) // 8]


def unpack(a, n, bits):
    assert bits in (2, 3) and a.dtype == np.uint8 and a.size == (n * bits + 7) // 8
    blocks = np.pad(a, (0, (-len(a)) % bits)).reshape(-1, bits)
    words = np.zeros(len(blocks), np.uint32)
    for i in range(bits):
        words |= blocks[:, i].astype(np.uint32) << (8 * i)
    out = np.empty((len(words), 8), dtype=np.uint8)
    for i in range(8):
        out[:, i] = (words >> (bits * i)) & ((1 << bits) - 1)
    return out.reshape(-1)[:n]


def material(q, s, z):
    i = t.arange(q.size(1), device=q.device) // GROUP
    return ((q.float() - z[:, i].float()) * s[:, i].float()).contiguous()


def encode(q):
    a = np.asarray(q, dtype=np.int8).reshape(-1)
    if np.any(a < -1) or np.any(a > 1):
        raise ValueError("non-ternary matrix")
    x = np.pad(a, (0, -len(a) % 5)).astype(np.uint8) + np.uint8(1)
    return (x.reshape(-1, 5) @ np.array([1, 3, 9, 27, 81], dtype=np.uint8)).astype(
        np.uint8
    )


def decode(raw, n):
    if np.max(raw) > 242:
        raise ValueError("invalid base-three byte")
    return ((raw[:, None] // np.array([1, 3, 9, 27, 81], dtype=np.uint8)) % 3).reshape(
        -1
    )[:n].astype(np.int8) - 1


def save(path, w, ops, method):
    """Preserve the original G64 NPZ layout, including FP16 scales."""
    trits = method in ("geod", "qtri")
    bits = 2 if method == "int2" else 3
    raw = {
        k: v.cpu().numpy()
        for k, v in w.items()
        if k not in [x + ".weight" for x in ops]
    }
    for k, (q, s, z) in ops.items():
        q = q.cpu().numpy()
        if trits:
            if not (z == 1).all():
                raise ValueError("Expected symmetric ternary codes")
            raw[k + ".code"] = encode(q.astype(np.int8) - 1)
        else:
            raw[k + ".code"] = pack(q, bits)
        raw[k + ".scale"] = s.cpu().numpy()
        if not trits:
            raw[k + ".zero"] = pack(z.cpu().numpy(), bits)
        raw[k + ".shape"] = np.array(q.shape, dtype="int32")
    meta = {"levels": np.int32(3)} if trits else {"bits": np.int32(bits)}
    np.savez(path, **raw, group=np.int32(GROUP), version=np.int32(1), **meta)


def format_name(d):
    if int(d["group"]) != GROUP or int(d["version"]) != 1:
        raise ValueError("Expected G64 archive version 1")
    if "levels" in d and int(d["levels"]) == 3 and "bits" not in d:
        return "geod"
    if "bits" in d and int(d["bits"]) in (2, 3) and "levels" not in d:
        return "int" + str(int(d["bits"]))
    raise ValueError("Unknown G64 codebook")


def load_actor(path, device="cpu", dtype=t.float32):
    """Expand one compressed Actor. Calibration assets and MuJoCo are not needed."""
    with np.load(path, allow_pickle=False) as d:
        method = format_name(d)
        w = {
            k: t.from_numpy(d[k]).to(device)
            for k in d.files
            if k.endswith((".bias", ".weight", ".mean", ".var", ".count"))
        }
        dims = [730, 2048, 1024, 512, 256, 32, 1022, 2048, 1024, 512, 256]
        shapes = list(zip(dims[1:6], dims[:5])) + list(zip(dims[7:], dims[6:10]))
        for k, (r, c) in zip(LAYERS[:-1], shapes):
            if tuple(d[k + ".shape"]) != (r, c):
                raise ValueError("Invalid layer shape: " + k)
            s = t.from_numpy(d[k + ".scale"]).to(device)
            if (
                s.shape != (r, (c + GROUP - 1) // GROUP)
                or s.dtype != t.float16
                or not (s > 0).all()
            ):
                raise ValueError("Invalid scale: " + k)
            raw = d[k + ".code"]
            if method == "geod":
                if raw.dtype != np.uint8 or raw.size != (r * c + 4) // 5:
                    raise ValueError("Invalid trit length")
                q = (decode(raw, r * c) + 1).astype(np.uint8)
                z = t.ones_like(s, dtype=t.uint8)
            else:
                bits = int(d["bits"])
                q = unpack(raw, r * c, bits)
                z = (
                    t.from_numpy(unpack(d[k + ".zero"], s.numel(), bits))
                    .reshape_as(s)
                    .to(device)
                )
            w[k + ".weight"] = material(t.from_numpy(q.reshape(r, c)).to(device), s, z)
    if len(w) != 26 or not all(t.isfinite(x).all() for x in w.values()):
        raise ValueError("Nonfinite or incomplete policy")
    return Actor(w, dtype)
