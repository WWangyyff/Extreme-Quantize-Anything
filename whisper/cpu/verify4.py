"""Independent FP32 simulation of dequantized linear maps and A8 in Whisper Tiny."""

import torch as t
import torch.nn.functional as F
from common import np
from int_encoder import Integer
from fast import Fast
from pathlib import Path
import json


def reference(net, y, variant, group, hook=None):
    h, mask = net.front(y)

    def linear(x, w, b):
        if variant == "row":
            sw = t.amax(w.abs(), dim=-1, keepdim=True).clamp_min(1e-16) / 127
            w = t.round(w / sw) * sw
        g = group if variant == "group" else x.shape[-1]
        u = x.view(len(x), -1, g)
        maxv = t.amax(u.abs(), dim=-1, keepdim=True).clamp_min(1.0e-16)
        q = t.round(u * (t.full_like(maxv, 127) / maxv)) * (maxv / 127)
        ref = F.linear(q.view_as(x), w, b)
        return ref if hook is None else hook(x, w, b, ref)

    for i, b in enumerate(net.m.encoder.blocks):
        q, k, v = (
            linear(b.attn_ln(h), *net.encw[i])
            .view(-1, 3, 6, 64)
            .permute(1, 2, 0, 3)
            .unbind(0)
        )
        y = F.scaled_dot_product_attention(
            q[None], k[None], v[None], attn_mask=None if mask is None else mask[None, :]
        )
        h = h + linear(
            y[0].transpose(0, 1).reshape(-1, 384), b.attn.out.weight, b.attn.out.bias
        )
        inter = linear(b.mlp_ln(h), b.mlp[0].weight, b.mlp[0].bias)
        h = h + linear(F.gelu(inter), b.mlp[2].weight, b.mlp[2].bias)
    return linear(net.m.encoder.ln_post(h), *net.cross).view(-1, 4, 2, 6, 64).permute(
        1, 2, 3, 0, 4
    ), mask


@t.inference_mode()
def check():
    rng = np.random.default_rng(345)
    rows = {}
    inputs = [
        np.zeros(1, "f"),
        rng.normal(0, 0.05, 321).astype("f"),
        rng.normal(0, 0.03, 163 * 320).astype("f"),
        rng.normal(0, 0.03, 479999).astype("f"),
        rng.normal(0, 0.03, 480000).astype("f"),
    ]
    for key in ("g16", "g64"):
        net = Fast(key, 1)
        for engine in ("group", "split", "row"):
            m = Integer(key, engine=engine)
            errors = []
            for step in [1, 8]:
                net.stride = m.stride = step
                for y in inputs:
                    kv, mask = reference(net, y, engine, m.group)
                    actual, am = m.encode(y)
                    assert kv.shape == actual.shape and (
                        (am is None and mask is None) or t.equal(mask, am)
                    )
                    val = float(
                        t.linalg.vector_norm(kv - actual) / t.linalg.vector_norm(kv)
                    )
                    assert np.isfinite(val)
                    errors.append(val)
            rows[key + "_" + engine] = errors
            print(key, engine, max(errors), np.median(errors))
    Path("verification.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    check()
