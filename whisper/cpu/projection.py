import ctypes as ct
from pathlib import Path
from common import paths, np, torch, load, clock
from packasr import unpack

lib = ct.CDLL(str(Path(__file__).resolve().with_name("neon.dylib")))
P = ct.c_void_p
lib.project.argtypes = [P] * 5 + [ct.c_int] * 5
lib.dense.argtypes = [P] * 3 + [ct.c_int] * 3
lib.dense.restype = lib.project.restype = None
VOC = "decoder.token_embedding.weight"


class Projection:
    def __init__(self, key, mode, workers=4, dense=None):
        self.mode = mode
        self.workers = workers
        self.out = np.empty(51865, np.float32)
        if mode in ("f32", "f16"):
            self.w = np.ascontiguousarray(
                dense, dtype=np.float16 if mode == "f16" else np.float32
            )
            assert self.w.shape == (51865, 384)
            self.ptr = self.w.ctypes.data
            return
        with np.load(paths[key]) as a:
            s = a[VOC + ".sq"]
            self.g = 384 // s.shape[1]
            self.amp = a[VOC + ".amp"].astype("f") / 255
            self.mean = a[VOC + ".mean"].astype("f").reshape(384)
            q = unpack(a[VOC + ".q"], 51865 * 384, 3).reshape(51865, 384)
            z = unpack(a[VOC + ".z"], s.size, 3).reshape(s.shape)
        assert s.dtype == np.uint8 and s.shape[0] == 51865 and self.g in (16, 64)
        if (
            self.amp.shape != (51865, 1)
            or self.mean.size != 384
            or not self.amp.flags.c_contiguous
        ):
            raise ValueError("Expected Tiny row scales and channel mean")
        if mode.startswith("i3"):
            v = q.reshape(-1, 8, 16)
            w = np.empty((len(v), 3, 16), np.uint8)
            w[:, 0] = v[:, 0] | (v[:, 1] << 3) | (v[:, 6] << 6)
            w[:, 1] = v[:, 2] | (v[:, 3] << 3) | (v[:, 7] << 6)
            w[:, 2] = (
                v[:, 4] | (v[:, 5] << 3) | ((v[:, 6] & 4) << 4) | ((v[:, 7] & 4) << 5)
            )
            self.s = np.concatenate([s, z], axis=1)
            self.w = w.reshape(51865, -1)
        else:
            assert mode.startswith("i4")
            v = (q.reshape(*s.shape, -1) - z[:, :, None]).reshape(-1, 2, 16)
            self.w = ((v[:, 0] & 15) | (v[:, 1] << 4)).reshape(51865, -1)
            self.s = s
        self.ptr = (self.w.ctypes.data, self.s.ctypes.data, self.amp.ctypes.data)
        self.bits = int(mode[1])
        self.hi = int(mode.endswith("h"))

    def __call__(self, x):
        assert x.flags.c_contiguous and x.dtype == np.float32 and x.size == 384
        if self.mode[0] == "f":
            lib.dense(
                self.ptr,
                x.ctypes.data,
                self.out.ctypes.data,
                len(self.out),
                self.workers,
                int(self.mode == "f16"),
            )
        else:
            lib.project(
                *self.ptr,
                x.ctypes.data,
                self.out.ctypes.data,
                len(self.out),
                self.workers,
                self.g,
                self.bits,
                self.hi,
            )
        return self.out


if __name__ == "__main__":
    for key in ["g16", "g64"]:
        w = load(key).decoder.token_embedding.weight.detach()
        x = np.random.default_rng(16).normal(size=384).astype("f")
        for mode in ("f32", "f16", "i3h", "i4h", "i3", "i4"):
            p = Projection(key, mode, dense=w.numpy())
            gold = (w @ torch.from_numpy(x)).numpy()
            if mode.startswith("i"):
                gold -= p.mean @ x
            err = np.max(np.abs(gold - p(x)))
            tms = []
            for th in (1, 2, 4, 6, 8):
                p.workers = th
                for _ in range(5):
                    p(x)
                ts = []
                for _ in range(4):
                    t = clock()
                    for _ in range(50):
                        p(x)
                    ts.append((clock() - t) * 2e4)
                tms.append(round(np.median(ts)))
            print(key, mode, err, tms)
