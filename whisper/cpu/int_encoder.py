"""W3A8 (unchanged group codes), or W8A8 repacked from the deployed W3 file."""

from common import paths, np
from encoder import Encoder
from packasr import unpack
from check4 import lib, panel, scale, parts
import ctypes as ct

P = ct.c_void_p
I = ct.c_int
lib.intenc.argtypes = [P] * 6 + [I] * 5 + [P, P, I]
lib.intenc.restype = None


def names():
    for i in range(4):
        root = f"encoder.blocks.{i}."
        yield [root + "attn." + p for p in ("query", "key", "value")]
        yield [root + "attn.out"]
        yield [root + "mlp.0"]
        yield [root + "mlp.2"]
    yield [
        f"decoder.blocks.{i}.cross_attn.{p}" for i in range(4) for p in ("key", "value")
    ]


def original(a, layer, g, k):
    name = layer + ".weight."
    s = a[name + "sq"]
    n = len(s)
    assert int(a[name + "bits"]) == 3 and s.shape == (n, k // g)
    q = unpack(a[name + "q"], n * k, 3).astype("b").reshape(n, -1, g)
    z = unpack(a[name + "z"], s.size, 3).astype("b").reshape(n, -1, 1)
    return (q - z).reshape(n, k), s * (a[name + "amp"].astype("f") / 255)


class Integer(Encoder):
    def __init__(self, key="g64", stride=1, engine="group"):
        if key not in ("g16", "g64") or engine not in ("group", "row", "split"):
            raise ValueError("Expected g16/g64, group/row/split")
        super().__init__(key, stride)
        g = self.group
        self.grp = g if engine == "group" else (-1 if engine == "split" else 0)
        layers = iter(names())
        items = []
        with np.load(paths[key]) as a:
            for w, bias in zip(self.params[::2], self.params[1::2]):
                if w.ndim == 1:
                    items.extend([w.detach().numpy(), bias.detach().numpy()])
                    continue
                k = w.shape[1]
                fp = w.detach().numpy().transpose(0, 2, 1).reshape(-1, k)
                active = next(layers)
                codes, ss = [
                    np.concatenate(t)
                    for t in zip(*(original(a, l, g, k) for l in active))
                ]
                if not np.array_equal(
                    (codes.reshape(len(fp), -1, g) * ss[:, :, None]).reshape(-1, k), fp
                ):
                    raise ValueError("Archive layout differs from V3")
                if not self.grp:
                    ss = np.maximum(1e-16, np.max(abs(fp), axis=1, keepdims=True)) / 127
                    codes = np.rint(fp / ss).astype("b")
                if self.grp < 0:
                    sq, ss = [
                        np.concatenate(arr)
                        for arr in zip(
                            *[
                                (
                                    a[l + ".weight.sq"],
                                    a[l + ".weight.amp"].astype("f") / 255,
                                )
                                for l in active
                            ]
                        )
                    ]
                    exact = (
                        codes.reshape(len(fp), -1, g).astype("int16") * sq[:, :, None]
                    ).reshape(-1, k)
                    packed = parts(exact)
                else:
                    packed = panel(codes)
                items.extend([packed, scale(ss), bias.detach().numpy()])
        assert next(layers, None) is None and len(items) == 69
        assert all(
            x.flags.c_contiguous and x.dtype in (np.float32, np.int8) for x in items
        )
        self.params = items
        self.ptr = np.array([x.ctypes.data for x in items], dtype=np.uintp)
        size = 1504 * 384 + self.nw * self.ft * 1536
        self.act = np.empty(size, "b")
        self.sc = np.empty(size // g, "f")

    def compute(self, *args):
        lib.intenc(*args, self.act.ctypes.data, self.sc.ctypes.data, self.grp)
