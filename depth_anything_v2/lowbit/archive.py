"""Lossless little-endian packing, unsigned affine codes, per-output groups of 64 input channels."""

import numpy as np
import torch as t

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
