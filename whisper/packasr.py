"""Small, self-contained loader for tied-embedding Whisper archives. No calibration needed."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch as t
from whisper.model import ModelDimensions, Whisper


def pack(a, bits):
    assert bits in [2, 3, 4, 5, 6, 7, 8]
    if isinstance(a, t.Tensor):
        a = a.cpu().numpy()
    x = np.ascontiguousarray(a, dtype="uint8").reshape(-1)
    assert int(x.max()) < 2**bits
    if bits == 8:
        return x
    if bits == 4:
        p = np.pad(x, (0, len(x) % 2))
        return p[::2] | (p[1::2] << 4)
    blocks = np.pad(x, (0, (-x.size) % 8)).reshape(-1, 8)
    dtype = "uint32" if bits <= 4 else "uint64"
    words = np.zeros(len(blocks), dtype=dtype)
    for i in range(8):
        words |= blocks[:, i].astype(dtype) << (bits * i)
    return np.stack(
        [(words >> (8 * j)).astype("uint8") for j in range(bits)], 1
    ).reshape(-1)[: (len(x) * bits + 7) // 8]


def unpack(a, n, bits):
    assert (
        bits in [2, 3, 4, 5, 6, 7, 8]
        and a.size == (n * bits + 7) // 8
        and a.dtype == np.uint8
    )
    if bits == 8:
        return a
    if bits == 4:
        return np.stack([a & 15, a >> 4], 1).reshape(-1)[:n]
    buf = np.pad(a, (0, (-len(a)) % bits)).reshape(-1, bits)
    dtype = "uint32" if bits <= 4 else "uint64"
    words = np.zeros(len(buf), dtype=dtype)
    for j in range(bits):
        words |= buf[:, j].astype(dtype) << (8 * j)
    v = np.empty((len(buf), 8), np.uint8)
    for i in range(8):
        v[:, i] = (words >> (bits * i)) & ((1 << bits) - 1)
    return v.reshape(-1)[:n]


def put(d, k, bits, codes):
    q, s, z = codes
    assert (
        q.ndim == 2
        and z.shape == s.shape
        and s.shape[0] == q.shape[0]
        and q.shape[1] % s.shape[1] == 0
    )
    d[k + ".bits"] = np.uint8(bits)
    d[k + ".q"] = pack(q, bits)
    d[k + ".s"] = s.half().cpu().numpy()
    d[k + ".z"] = pack(z, bits)


def weights(a, k, shape):
    if k in a:
        v = t.from_numpy(a[k]).float()
        assert v.shape == shape and v.isfinite().all()
        return v
    r = shape[0]
    c = int(np.prod(shape[1:]))
    bits = int(a[k + ".bits"])
    if k + ".sq" in a:
        sq = a[k + ".sq"]
        assert sq.ndim == 2 and sq.dtype == np.uint8
        value = t.from_numpy(a[k + ".amp"]).float()
        assert value.shape == (r, 1)
        s = t.from_numpy(sq).float() * (value / 255.0)
    else:
        s = t.from_numpy(a[k + ".s"]).float()
    assert s.ndim == 2 and s.shape[0] == r and c % s.shape[1] == 0 and (s > 0).all()
    z = t.from_numpy(unpack(a[k + ".z"], s.numel(), bits)).view_as(s)
    q = t.from_numpy(unpack(a[k + ".q"], r * c, bits)).view(r, s.shape[1], -1)
    v = ((q.float() - z.float().unsqueeze(-1)) * s.unsqueeze(-1)).reshape(r, c)
    if k + ".basis" in a:
        v = v @ t.from_numpy(a[k + ".basis"]).float()
    if k + ".perm" in a:
        ix = t.from_numpy(a[k + ".perm"]).long()
        assert ix.numel() == c and t.equal(ix.sort().values, t.arange(c))
        v = v[:, ix.argsort()]
    if k + ".mult" in a:
        v = v * t.from_numpy(a[k + ".mult"]).float()
    if k + ".mean" in a:
        v += t.from_numpy(a[k + ".mean"]).float()
    if k + ".idx" in a:
        v[t.from_numpy(a[k + ".idx"]).long()] = t.from_numpy(a[k + ".fp"]).float()
    if k + ".col" in a:
        v[:, t.from_numpy(a[k + ".col"]).long()] = t.from_numpy(a[k + ".fpcol"]).float()
    assert v.isfinite().all()
    return v.reshape(shape)


def save_pack(m, d, path):
    z = dict(d)
    for k, v in m.state_dict().items():
        if k + ".bits" not in z and k not in z:
            z[k] = v.half().cpu().numpy()
    z["dims"] = np.array(json.dumps(asdict(m.dims)))
    z["version"] = np.uint8(1)
    np.savez(path, **z)


def load_pack(path):
    with np.load(path, allow_pickle=False) as a:
        assert int(a["version"]) == 1
        model = Whisper(ModelDimensions(**json.loads(str(a["dims"]))))
        sd = {k: weights(a, k, v.shape) for k, v in model.state_dict().items()}
        model.load_state_dict(sd, strict=True)
    return model.eval()


if __name__ == "__main__":
    import sys

    for bits in range(2, 9):
        for r in range(1, 33):
            x = np.random.randint(0, 2**bits, 37 * r, dtype="uint8")
            assert np.array_equal(x, unpack(pack(x, bits), len(x), bits))
    print("pack tests OK")
    for name in sys.argv[1:]:
        m = load_pack(Path("runs") / (name + ".npz"))
        print(name, sum(x.numel() for x in m.parameters()))
