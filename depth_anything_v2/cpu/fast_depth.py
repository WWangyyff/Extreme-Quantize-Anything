"""Batch-one ViT-S on M5 CPU. Load Depth Anything V2 Small with the repository loader."""

import ctypes as ct
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

P = ct.c_void_p
I = ct.c_int
lib = ct.CDLL(str(Path(__file__).with_name("depth.dylib").resolve()))
lib.vit.argtypes = [P] * 6 + [I, I, P, P]
lib.vit.restype = None
if lib.lanes() != 16:
    raise RuntimeError("Need 512-bit SME streaming mode")


def pack(w, integer):
    n, k = w.shape
    if integer:
        s = w.abs().amax(1).clamp_min(1e-16) / 127
        q = torch.round(w / s[:, None]).to(torch.int8)
        return q.reshape(n // 16, 16, k // 4, 4).transpose(1, 2).contiguous(), s
    return w.view(n // 32, 32, k).transpose(1, 2).contiguous(), None


class FastDepth:
    @torch.inference_mode()
    def __init__(self, m, mode):
        if mode not in ("float", "row"):
            raise ValueError(mode)
        self.mode = mode
        self.lock = threading.Lock()

        if m.training or m.depth_head.use_clstoken:
            raise ValueError("Expected ViT-S in eval mode")
        self.net = m.pretrained
        self.head = fuse(m.depth_head)
        self.mem = []
        ptr = []

        def add(x, shape=None):
            if x is None:
                if shape is not None:
                    raise ValueError("Required weight missing")
                ptr.append(0)
                return
            if (
                x.device.type != "cpu"
                or x.dtype not in (torch.float32, torch.int8)
                or (shape and x.dtype != torch.float32)
                or not x.is_contiguous()
                or (shape and tuple(x.shape) != shape)
            ):
                raise ValueError("Wrong weight shape or dtype")
            self.mem.append(x)
            ptr.append(x.data_ptr())

        for b in self.net.blocks:
            for norm in [b.norm1, b.norm2]:
                add(norm.weight, (384,))
                add(norm.bias, (384,))
            for l, n, k in [
                (b.attn.qkv, 1152, 384),
                (b.attn.proj, 384, 384),
                (b.mlp.fc1, 1536, 384),
                (b.mlp.fc2, 384, 1536),
            ]:
                if (
                    l.weight.shape != (n, k)
                    or l.weight.dtype != torch.float32
                    or l.weight.device.type != "cpu"
                ):
                    raise ValueError("Expected ViT-S")
                integer = mode == "row"
                w, s = pack(l.weight, integer)
                add(w)
                add(s)
                add(l.bias, (n,))
            add(b.ls1.gamma, (384,))
            add(b.ls2.gamma, (384,))
        if len(ptr) != 216 or self.net.num_register_tokens:
            raise ValueError("Expected DINOv2 ViT-S without registers")
        self.ptr = np.array(ptr, dtype=np.uintp)
        del self.net.blocks
        self.capacity = 0
        self.param_bytes = sum(x.nbytes for x in self.mem)

    def _features(self, x):
        if (
            x.ndim != 4
            or x.shape[:2] != (1, 3)
            or x.device.type != "cpu"
            or x.dtype != torch.float32
            or any(s <= 0 or s % 14 for s in x.shape[2:])
        ):
            raise ValueError("Expected one FP32 CPU image with sides divisible by 14")
        if 1 + (x.shape[2] // 14) * (x.shape[3] // 14) > 16384:
            raise ValueError("Maximum of 16,384 tokens")
        tok = self.net.prepare_tokens_with_masks(x)
        m = tok.shape[1]
        if tok.shape != (1, m, 384) or tok.dtype != torch.float32 or not 0 < m <= 16384:
            raise ValueError("Invalid token input")
        n = (m + 31) // 32 * 32
        nw = 10
        h = F.pad(tok, (0, 0, 0, n - m)).contiguous()
        mask = h.new_zeros(n)
        mask[m:] = -1e20
        if n > self.capacity:
            self.work = h.new_empty(n * 3456)
            self.scratch = h.new_empty(nw * 128 * n)
            self.act = h.new_empty(max(n * 384, nw * 64 * 1536), dtype=torch.int8)
            self.sc = h.new_empty(max(n, nw * 64))
            self.capacity = n
        taps = h.new_empty((4, n, 384))
        lib.vit(
            self.ptr.ctypes.data,
            h.data_ptr(),
            self.work.data_ptr(),
            self.scratch.data_ptr(),
            mask.data_ptr(),
            taps.data_ptr(),
            n,
            nw,
            self.act.data_ptr(),
            self.sc.data_ptr(),
        )
        return [(self.net.norm(z[:m])[None, 1:], None) for z in taps]

    @torch.inference_mode()
    def __call__(self, x):
        with self.lock:
            f = self._features(x)
            return self.head(f, x.shape[-2] // 14, x.shape[-1] // 14).relu().squeeze(1)


lib.conv.argtypes = [P] * 4 + [I] * 4 + [P, ct.c_float]
lib.conv.restype = None


class Spatial(torch.nn.Module):
    def __init__(self, op, last=None):
        super().__init__()
        n, k, h, w = op.weight.shape
        if (
            n not in (32, 64)
            or k > 384
            or (h, w) != (3, 3)
            or op.stride != (1, 1)
            or op.padding != (1, 1)
            or op.groups != 1
            or op.dilation != (1, 1)
        ):
            raise ValueError("Unsupported convolution")
        self.n, self.k = n, k
        self.w = op.weight.reshape(n // 32, 32, k * 9).transpose(1, 2).contiguous()
        self.b = op.bias.contiguous() if op.bias is not None else self.w.new_zeros(n)
        self.last = None
        self.bias = 0.0
        if last is not None:
            if n != 32 or last.weight.shape != (1, 32, 1, 1):
                raise ValueError("Unexpected final map")
            self.last = last.weight.flatten().contiguous()
            self.bias = float(last.bias[0])
        for v in (self.w, self.b, self.last):
            if v is not None and (v.device.type != "cpu" or v.dtype != torch.float32):
                raise ValueError("CPU FP32 required")

    def forward(self, x):
        b, k, h, w = x.shape
        if (
            b != 1
            or k != self.k
            or x.device.type != "cpu"
            or x.dtype != torch.float32
            or (h + 2) * (w + 33) * max(k, self.n) > 2**30
        ):
            raise ValueError("Unexpected feature map")
        padded = F.pad(x.contiguous(), (1, 32, 1, 1)).contiguous()
        out = x.new_empty((1, self.n if self.last is None else 1, h, w))
        lib.conv(
            padded.data_ptr(),
            self.w.data_ptr(),
            self.b.data_ptr(),
            out.data_ptr(),
            h,
            w,
            self.k,
            self.n,
            self.last.data_ptr() if self.last is not None else None,
            self.bias,
        )
        return out


def fuse(head):
    s = head.scratch
    s.output_conv2 = Spatial(s.output_conv2[0], s.output_conv2[2])
    for name, child in list(s.named_modules()):
        if (
            isinstance(child, torch.nn.Conv2d)
            and child.kernel_size == (3, 3)
            and child.stride == (1, 1)
        ):
            parent, _, attr = name.rpartition(".")
            setattr(s.get_submodule(parent), attr, Spatial(child))
    return head
