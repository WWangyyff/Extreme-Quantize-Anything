from native import Native
from common import torch as t, np
import ctypes as ct
from pathlib import Path

lib = ct.CDLL(str(Path(__file__).with_name("sme.dylib").resolve()))
lib.streamenc.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 5
lib.streamenc.restype = None
if lib.lanes() != 16:
    raise RuntimeError("The M5 kernel requires 512-bit streaming vectors")


class Encoder(Native):
    def __init__(self, key="g16", stride=1):
        super().__init__(key, stride)
        self.nw = 10
        self.tile = 64
        self.ft = 64
        nw = self.nw
        tile = self.tile
        self.buf = t.empty(1504 * 3456)
        self.scratch = t.empty(nw * 2 * tile * 1504)
        self.params = []

        def push(w, b):
            if w.ndim == 2:
                out, k = w.shape
                w = w.view(out // 32, 32, k).transpose(1, 2).contiguous()
            assert (
                w.dtype == b.dtype == t.float32
                and w.is_contiguous()
                and b.is_contiguous()
            )
            self.params.extend([w, b])

        enc = self.m.encoder
        for i, b in enumerate(enc.blocks):
            push(b.attn_ln.weight, b.attn_ln.bias)
            push(*self.encw[i])
            push(b.attn.out.weight, b.attn.out.bias)
            push(b.mlp_ln.weight, b.mlp_ln.bias)
            for l in [b.mlp[0], b.mlp[2]]:
                push(l.weight, l.bias)
        push(enc.ln_post.weight, enc.ln_post.bias)
        push(*self.cross)
        if len(self.params) != 52 or any(
            x.device.type != "cpu" or x.dtype != t.float32 or not x.is_contiguous()
            for x in self.params
        ):
            raise ValueError("Expected contiguous CPU FP32 Tiny parameters")
        self.ptr = np.array([v.data_ptr() for v in self.params], dtype=np.uintp)
        del enc.blocks, self.encw, self.cross

    compute = staticmethod(lib.streamenc)

    def encode(self, y):
        h, mask = self.front(y)
        m = len(h)
        n = (m + 31) // 32 * 32
        if m < n:
            h = t.nn.functional.pad(h, (0, 0, 0, n - m))
            att = t.full((n,), -1e20)
            if mask is not None:
                att[:m] = mask * 8
            else:
                att[:m] = 0
        else:
            att = mask * 8 if mask is not None else None
        out = t.empty(4, 2, 6, m, 64)
        if (
            h.shape != (n, 384)
            or h.dtype != t.float32
            or not h.is_contiguous()
            or h.device.type != "cpu"
            or not 0 < m <= 1500
        ):
            raise ValueError("Invalid front-end buffer")
        if (
            self.nw != 10
            or self.tile != 64
            or self.ft != 64
            or out.dtype != t.float32
            or out.device.type != "cpu"
        ):
            raise RuntimeError("Invalid scratch configuration")
        self.compute(
            self.ptr.ctypes.data,
            h.data_ptr(),
            self.buf.data_ptr(),
            self.scratch.data_ptr(),
            None if att is None else att.data_ptr(),
            out.data_ptr(),
            n,
            m,
            self.nw,
            self.tile,
            self.ft,
        )
        return out, mask
