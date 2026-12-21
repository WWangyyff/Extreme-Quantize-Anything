"""Single-policy INT3 G64 inference, NumPy + portable Armv8.2 DotProd."""

import ctypes as ct
from pathlib import Path
import platform
import json
import numpy as np

ENGINES = ("dense", "group", "row", "packed", "residual")
SPEC = {
    "nodes": [
        {"h": "H0", "id": "n0", "op": "joint_attention", "r": "R0"},
        {"id": "n1", "input": "n0.H", "op": "swiglu"},
        {"id": "n2", "input": "n0.R", "op": "swiglu"},
    ],
    "readout": {"sources": ["n1", "n2"]},
    "schema": "supermimic.policy.token_dag.v1",
}


def library():
    if platform.machine().lower() not in ("arm64", "aarch64"):
        raise RuntimeError("Native AArch64 required")
    if platform.system() == "Linux":
        libc = ct.CDLL(None)
        libc.getauxval.restype = ct.c_ulong
        if not libc.getauxval(16) & (1 << 20):
            raise RuntimeError(
                "Linux HWCAP_ASIMDDP missing, use the original CPU loader"
            )
    elif platform.system() != "Darwin":
        raise RuntimeError("Use Arm Linux or Apple Silicon")
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("libactor.so")))
    lib.forward_cpu.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
    lib.forward_cpu.restype = None
    return lib


def unpack(q, n):
    if q.dtype != np.uint8 or q.shape != ((n * 3 + 7) // 8,):
        raise ValueError("invalid INT3 stream")
    a = np.pad(q, (0, (-len(q)) % 3)).reshape(-1, 3).astype(np.uint32)
    w = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)
    return (
        ((w[:, None] >> (3 * np.arange(8, dtype=np.uint32))) & 7)
        .astype("b")
        .reshape(-1)[:n]
    )


def plane(w):
    b = w.reshape(-1, 8, 16)
    return np.stack(
        [
            b[:, 0] | (b[:, 1] << 3) | (b[:, 6] << 6),
            b[:, 2] | (b[:, 3] << 3) | (b[:, 7] << 6),
            b[:, 4] | (b[:, 5] << 3) | ((b[:, 6] & 4) << 4) | ((b[:, 7] & 4) << 5),
        ],
        1,
    ).copy()


def panel(a, key, n, k, mode):
    if tuple(a[key + ".shape"]) != (n, k):
        raise ValueError(key)
    ng = (k + 63) // 64
    s = a[key + ".scale"].astype("f")
    if s.shape != (n, ng) or not np.isfinite(s).all() or not (s > 0).all():
        raise ValueError("invalid scales")
    z = unpack(a[key + ".zero"], n * ng).reshape(n, ng)
    q = unpack(a[key + ".code"], n * k).reshape(n, k)
    q = np.pad(q, ((0, 0), (0, ng * 64 - k))).reshape(n, ng, 64)
    w = q - z[:, :, None]
    if mode in ("dense", "row"):
        fp = (w * s[:, :, None]).reshape(n, -1)[:, :k]
        if mode == "dense":
            return fp.reshape(-1, 16, k).transpose(0, 2, 1).copy(), None
        s = np.maximum(np.max(np.abs(fp), axis=1, keepdims=True), 1e-20) / 127
        w = np.pad(np.rint(fp / s).astype("b"), ((0, 0), (0, ng * 64 - k)))

    def tile(x):
        return x.reshape(n // 16, 16, -1).transpose(0, 2, 1)

    def layout(x):
        return x.reshape(n // 16, 16, -1, 4).transpose(0, 2, 1, 3).copy()

    if mode == "packed":
        return plane(layout(q.astype("uint8"))), np.stack(
            [tile(s), tile(4 - z)], axis=2
        ).astype("f")
    return layout(w), tile(s).copy()


def shapes(tf):
    if not tf:
        return [
            (f"{name}.{2 * i}", n, k)
            for name, start, stop in [("enc", 730, 32), ("dec", 1022, 29)]
            for i, (k, n) in enumerate(
                zip([start, 2048, 1024, 512, 256], [2048, 1024, 512, 256, stop])
            )
        ]
    return (
        [("stem_r", 192, 73), ("stem_h", 192, 99)]
        + [("blocks.n0." + key, 192, 192) for key in "q qc k kc v vc o oc".split()]
        + [
            (f"blocks.n{i}." + key, n, k)
            for i in (1, 2)
            for key, n, k in [
                ("gate", 512, 192),
                ("value", 512, 192),
                ("down", 192, 512),
            ]
        ]
        + [("read", 192, 3840), ("action", 29, 192)]
    )


class ArmActor:
    def __init__(self, path, kind, engine="group"):
        if kind not in ("transformer", "vibed"):
            raise ValueError(kind)
        self.tf = int(kind == "transformer")
        self.engine = ENGINES.index(engine)
        self.lib = library()
        self._items = []
        ptr = []

        def add(x):
            if x is None:
                ptr.append(0)
                return
            x = np.ascontiguousarray(x)
            if (
                x.dtype not in (np.int8, np.uint8, np.float32)
                or not np.isfinite(x).all()
            ):
                raise ValueError("invalid panel")
            self._items.append(x)
            ptr.append(x.ctypes.data)

        if (
            self.tf
            and json.loads(Path(path).with_suffix(".json").read_text())["spec"] != SPEC
        ):
            raise ValueError("Only Joint Muon iteration-1600 policy graph supported")
        with np.load(path, allow_pickle=False) as a:
            if [int(a[i]) for i in ("bits", "group", "version")] != [3, 64, 1]:
                raise ValueError("Expected INT3 G64 v1")

            def read(k, *shape):
                v = a[k].astype("f")
                if v.shape != shape:
                    raise ValueError(k)
                return v

            for key, n in [("obs_norm", 99), ("goal_norm", 730)]:
                add(read(key + ".mean", n))
                var = read(key + ".var", n)
                if (var < 0).any():
                    raise ValueError(key)
                add(1 / np.sqrt(var + 1e-4))
            for name, n, k in shapes(self.tf):
                w, s = (
                    (read(name + ".weight", n, k), None)
                    if n == 29
                    else panel(a, name, n, k, engine)
                )
                add(w)
                add(s)
                add(
                    np.zeros(n, "f")
                    if name.startswith("blocks.n0.")
                    else read(name + ".bias", n)
                )
            if self.tf:
                for name in ("n0.nq", "n0.nc", "n1.norm", "n2.norm"):
                    for suffix in (".weight", ".bias"):
                        add(read("blocks." + name + suffix, 192))
                for i in (1, -9):
                    phase = np.arange(i, i + 10, dtype="f")[:, None] / (
                        10000 ** (np.arange(0, 192, 2, dtype="f") / 192)
                    )
                    add(np.stack([np.sin(phase), np.cos(phase)], 2).astype("f"))
        if len(ptr) != (68 if self.tf else 34):
            raise ValueError("invalid descriptor")
        self.ptr = np.array(ptr + [0] * (68 - len(ptr)), np.uintp)
        self.nbytes = sum(x.nbytes for x in self._items) + self.ptr.nbytes

    def batch(self, h, g):
        if (
            h.ndim != 3
            or h.shape[1:] != (10, 99)
            or g.shape != (len(h), 730)
            or not 0 < len(h) < 100000
        ):
            raise ValueError("Expected [B,10,99] and [B,730]")
        if not all(
            x.dtype == np.float32
            and x.flags.c_contiguous
            and x.flags.aligned
            and np.isfinite(x).all()
            for x in (h, g)
        ):
            raise ValueError("Need finite C-order FP32 buffers")
        out = np.empty((len(h), 29), "f")
        self.lib.forward_cpu(
            self.ptr.ctypes.data,
            h.ctypes.data,
            g.ctypes.data,
            out.ctypes.data,
            self.tf,
            self.engine,
            len(h),
        )
        if not np.isfinite(out).all():
            raise FloatingPointError("Non-finite action")
        return out
