from fast import Fast
from common import torch, np, paths
from packasr import unpack
import ctypes as ct
from pathlib import Path

lib = ct.CDLL(str(Path(__file__).resolve().with_name("native.dylib")))
P = ct.c_void_p
I = ct.c_int
lib.blockstep.argtypes = [P, P, P, P, I, P, P, P, I, I, I, I, I, P]
lib.blockstep.restype = None


def rearrange(a, keys):
    def fetch(k):
        ss = a[k + ".sq"]
        assert ss.dtype == np.uint8 and int(a[k + ".bits"]) == 3
        n = ss.shape[0]
        cols = 1536 if ".mlp.2." in k else 384
        z = unpack(a[k + ".z"], ss.size, 3).reshape(ss.shape)
        v = unpack(a[k + ".q"], n * cols, 3).reshape(-1, 8, 16)
        w = np.empty((len(v), 3, 16), np.uint8)
        w[:, 0] = v[:, 0] | (v[:, 1] << 3) | (v[:, 6] << 6)
        w[:, 1] = v[:, 2] | (v[:, 3] << 3) | (v[:, 7] << 6)
        w[:, 2] = v[:, 4] | (v[:, 5] << 3) | ((v[:, 6] & 4) << 4) | ((v[:, 7] & 4) << 5)
        return (
            w.reshape(n, -1),
            np.concatenate([ss, z], axis=1),
            a[k + ".amp"].astype("f") / 255,
        )

    return [
        np.concatenate(c, axis=0) for c in zip(*(fetch(k + ".weight") for k in keys))
    ]


class Native(Fast):
    def __init__(self, key="g16", stride=1, body=None, workers=1, threads=3):
        if stride not in (1, 8) or key not in paths:
            raise ValueError(
                "Supported strides are full (1) and fast (8) for fp/g16/g64"
            )
        super().__init__(key, stride)
        if (
            self.m.dims.n_text_state != 384
            or self.m.dims.n_text_layer != 4
            or self.m.dims.n_vocab != 51865
            or self.m.dims.n_audio_state != 384
        ):
            raise ValueError("Expected multilingual Whisper Tiny")
        if (
            torch.get_default_dtype() != torch.float32
            or self.cache.device.type != "cpu"
        ):
            raise ValueError("Use CPU and default FP32 tensors")
        if body is None:
            body = "half" if key == "fp" else "q"
        if key == "fp" and body == "q":
            raise ValueError("Expected a quantized archive")
        self.workers = workers
        self.threads = threads
        self.group = {"q": 16 if key == "g16" else 64, "fp": 0, "half": -1}[body]
        a = np.load(paths[key]) if self.group > 0 else None
        self.mem = []
        ptrs = []

        def ptr(x):
            if x is None:
                return 0
            if isinstance(x, torch.Tensor):
                x = x.detach().numpy()
            x = np.ascontiguousarray(x)
            self.mem.append(x)
            return x.ctypes.data

        def norm(ln):
            ptrs.extend([ptr(ln.weight), ptr(ln.bias)])

        def mat(keys, wb):
            wt, bias = wb
            rows, cols = wt.shape
            if self.group > 0:
                w, s, amp = rearrange(a, [root + k for k in keys])
                assert (
                    w.shape == (rows, cols * 3 // 8)
                    and s.shape == (rows, 2 * cols // self.group)
                    and amp.shape == (rows, 1)
                )
                ptrs.extend(map(ptr, [w, s, amp, bias]))
            else:
                ptrs.extend([ptr(wt.half() if self.group < 0 else wt), 0, 0, ptr(bias)])

        for i, b in enumerate(self.blocks):
            root = f"decoder.blocks.{i}."
            for ln in (b.attn_ln, b.cross_attn_ln, b.mlp_ln):
                norm(ln)
            mat(["attn.query", "attn.key", "attn.value"], self.qkv[i])
            for name, l in [
                ("attn.out", b.attn.out),
                ("cross_attn.query", b.cross_attn.query),
                ("cross_attn.out", b.cross_attn.out),
                ("mlp.0", b.mlp[0]),
                ("mlp.2", b.mlp[2]),
            ]:
                mat([name], (l.weight, l.bias))
        assert len(ptrs) == 120
        norm(self.m.decoder.ln)
        self.pos = ptr(self.m.decoder.positional_embedding)
        # mem owns all storage referenced by the flat native layer descriptors.
        self.layers = np.array(ptrs, dtype=np.uintp)
        self.final = self.layers[120:].ctypes.data
        if a is not None:
            a.close()
        del self.m.decoder, self.qkv, self.blocks

    def decode(self, data):
        kv, mask = data
        assert (
            kv.dtype == torch.float32
            and kv.is_contiguous()
            and kv.shape == (4, 2, 6, kv.shape[3], 64)
            and 0 < kv.shape[3] <= 1500
        )
        if kv.device.type != "cpu" or (
            mask is not None
            and (
                mask.dtype != torch.float32
                or not mask.is_contiguous()
                or mask.device.type != "cpu"
                or mask.numel() != kv.shape[3]
            )
        ):
            raise ValueError("Invalid native attention buffers")
        args = (
            self.layers.ctypes.data,
            self.final,
            kv.data_ptr(),
            None if mask is None else mask.data_ptr(),
            kv.shape[3],
            self.cache.data_ptr(),
        )
        ids = self.start
        seq = []
        start = 0
        x = np.empty(384, np.float32)
        for _ in range(224):
            inp = self.lookup(ids)
            lib.blockstep(
                *args,
                inp.ctypes.data,
                self.pos,
                start,
                len(ids),
                self.group,
                self.workers,
                self.threads,
                x.ctypes.data,
            )
            j = self.choose(x, start == 0)
            if j == self.tok.eot:
                break
            seq.append(j)
            start += len(ids)
            ids = np.array([j], dtype="i")
            if (
                mask is not None
                and len(seq) >= 12
                and any(
                    seq[-l:] == seq[-2 * l : -l] == seq[-3 * l : -2 * l]
                    for l in range(2, min(16, len(seq) // 3) + 1)
                )
            ):
                return None
        if mask is not None and len(seq) == 224:
            return None
        return self.tok.decode(seq).strip(), len(seq)

    @torch.inference_mode()
    def run(self, y):
        from time import perf_counter

        if (
            y.dtype != np.float32
            or y.ndim != 1
            or not 0 < len(y) <= 480000
            or not np.isfinite(y).all()
        ):
            raise ValueError("Need mono 16 kHz float32 audio up to 30 seconds")
        start = perf_counter()
        data = self.encode(y)
        self.frames = data[0].shape[3]
        self.enc = perf_counter() - start
        result = self.decode(data)
        self.fallback = result is None
        if self.fallback:
            saved = self.stride
            try:
                self.stride = 1
                start = perf_counter()
                data = self.encode(y)
                self.enc += perf_counter() - start
                result = self.decode(data)
            finally:
                self.stride = saved
        return result
