import time

import cv2
import torch as t
from bench import read

B = 8
N = 256
names = ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]


def now():
    t.cuda.synchronize()
    return time.perf_counter()


def preprocess(b):
    im = read(b)
    h, w = im.shape[:2]
    n = min(h, w)
    im = im[(h - n) // 2 : (h + n) // 2, (w - n) // 2 : (w + n) // 2]
    im = cv2.cvtColor(
        cv2.resize(im, (518, 518), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB
    )
    return im


def tokens(net, x):
    return t.cat([net.prepare_tokens_with_masks(b) for b in x.split(B)])


def runblock(block, x, idx, outputs=(), inputs=(), propagate=True):
    res = {k: [] for k in list(outputs) + list(inputs)}
    hooks = []

    def hook(k, pre):
        def save(mod, inp, out):
            res[k].append((inp[0] if pre else out)[rows, ii])

        return save

    for k in res:
        hooks.append(block.get_submodule(k).register_forward_hook(hook(k, k in inputs)))
    rows = t.arange(B, device="cuda")[:, None]
    y = t.empty_like(x) if propagate else None
    for j in range(0, N, B):
        ii = idx[j : j + B]
        out = block(x[j : j + B])
        if propagate:
            y[j : j + B].copy_(out)
    for h in hooks:
        h.remove()
    return y, {k: t.cat(v).flatten(0, 1) for k, v in res.items()}
