"""Portable Depth Anything V2 Small checkpoint loader for grouped archives.

Requires the original depth_anything_v2 package, torch, torchvision, OpenCV and NumPy.
No teacher or CUDA compiler is used. Weights decompress to FP32 at load time.
"""

import sys
from pathlib import Path

import numpy as np


def codes(raw, n, bits):
    if bits not in (2, 3) or raw.dtype != np.uint8 or raw.size != (n * bits + 7) // 8:
        raise ValueError("Invalid low-bit array")
    # Read little-endian bits. Independent of the calibration implementation.
    stream = np.unpackbits(raw, bitorder="little")[: n * bits]
    return stream.reshape(n, bits) @ np.array([1, 2, 4][:bits], np.uint8)


def matrix(d, k, shape, bits):
    no, ni = shape
    keep = (
        d[k + ".keep"].astype(np.int64) if k + ".keep" in d else np.empty(0, np.int64)
    )
    if not (np.all((keep >= 0) & (keep < ni)) and np.all(np.diff(keep) > 0)):
        raise ValueError(k)
    nc = ni - len(keep)
    s = d[k + ".scale"].astype(np.float32)
    if k + ".amp" in d:
        amp = d[k + ".amp"].astype(np.float32)
        if amp.shape != (no, 1) or d[k + ".scale"].dtype != np.uint8:
            raise ValueError(k)
        s = (s * (amp / np.float32(255.0))).astype(np.float16).astype(np.float32)
    g = int(d[k + ".group"]) if k + ".group" in d else 64
    if g not in (8, 16, 32, 64):
        raise ValueError("Unsupported group")
    if s.shape != (no, (nc + g - 1) // g) or not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError(k)
    if bits:
        q = codes(d[k + ".codes"], no * nc, bits).reshape(no, nc)
        z = codes(d[k + ".zero"], s.size, bits).reshape(s.shape)
    else:
        u = d[k + ".ternary"]
        if u.dtype != np.uint8 or u.size != (no * nc + 4) // 5 or np.any(u > 242):
            raise ValueError(k)
        q = (
            ((u[:, None] // np.array([1, 3, 9, 27, 81], np.uint8)) % 3)
            .ravel()[: no * nc]
            .reshape(no, nc)
        )
        z = np.ones(s.shape, np.uint8)
    idx = np.arange(nc) // g
    q = (q.astype(np.float32) - z[:, idx]) * s[:, idx]
    if k + ".perm" in d:
        idx = d[k + ".perm"].astype(np.int64)
        if not np.array_equal(np.sort(idx), np.arange(nc)):
            raise ValueError(k)
        q = q[:, np.argsort(idx)]
    if k + ".gain" in d:
        q = q * d[k + ".gain"].astype(np.float32)
    if len(keep):
        mask = np.ones(ni, bool)
        mask[keep] = False
        w = np.empty(shape, np.float32)
        w[:, mask] = q
        w[:, keep] = d[k + ".fp"]
        q = w
    if k + ".left" in d:
        q += d[k + ".left"].astype(np.float32) @ d[k + ".right"].astype(np.float32)
    return q


def unpack_state(path, shapes):
    with np.load(path, allow_pickle=False) as d:
        bits = int(d["qa_bits"])
        if bits not in (0, 2, 3):
            raise ValueError("Unsupported bits")
        out = {}
        for k, shape in shapes.items():
            if k in d:
                v = d[k].astype(np.float32)
            elif k + ".small" in d:
                u = d[k + ".small"]
                if u.dtype != np.int8:
                    u = np.stack([u & 15, u >> 4], axis=1).astype(np.int8).ravel() - 7
                v = (
                    (u.reshape(-1, 64) * d[k + ".mult"].astype(np.float32)[:, None])
                    .ravel()[: np.prod(shape)]
                    .reshape(shape)
                )
            elif k + ".scale" in d:
                v = matrix(d, k, shape, bits)
            else:
                raise ValueError("Missing tensor " + k)
            if v.shape != tuple(shape) or not np.isfinite(v).all():
                raise ValueError(k)
            out[k] = np.ascontiguousarray(v)
        return out


def load_depth(path, device="cpu"):
    import torch

    local = Path(__file__).resolve().parent / "Depth-Anything-V2-main"
    if local.is_dir():
        sys.path.insert(0, str(local))
    from depth_anything_v2.dpt import DepthAnythingV2

    m = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    state = unpack_state(path, {k: tuple(v.shape) for k, v in m.state_dict().items()})
    m.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()}, strict=True)
    return m.to(device).eval()


def predict(m, bgr):
    import torch
    import torch.nn.functional as F

    # Respect the actual model device even if the host exposes several backends.
    with torch.inference_mode():
        x, hw = m.image2tensor(bgr, 518)
        pred = m(x.to(next(m.parameters()).device))
        return (
            F.interpolate(pred[:, None], hw, mode="bilinear", align_corners=True)[0, 0]
            .cpu()
            .numpy()
        )


if __name__ == "__main__":
    import argparse

    import cv2

    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("image")
    parser.add_argument("depth_npy")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    m = load_depth(args.archive, args.device)
    bgr = cv2.imread(args.image)
    if bgr is None:
        raise ValueError(args.image)
    np.save(args.depth_npy, predict(m, bgr))
