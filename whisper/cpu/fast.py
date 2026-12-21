from tiny_cpu import TinyCPU, F
from common import torch, whisper, np
import math


class Fast(TinyCPU):
    def __init__(self, key="g16", stride=1, edge=24):
        super().__init__(key, "f16" if key == "fp" else "i3h")
        self.stride = stride
        self.edge = edge
        self.encw = []
        for b in self.m.encoder.blocks:
            att = b.attn
            self.encw.append(
                (
                    torch.cat([l.weight for l in (att.query, att.key, att.value)]),
                    torch.cat([att.query.bias, torch.zeros(384), att.value.bias]),
                )
            )
            del att.query, att.key, att.value

    def front(self, y):
        n = min(1500, math.ceil(len(y) / 320) + 8)
        if n > 1494:
            n = 1500
        x = whisper.log_mel_spectrogram(
            torch.from_numpy(y), 80, padding=n * 320 - len(y)
        )
        en = self.m.encoder
        a = F.gelu(en.conv2(F.gelu(en.conv1(x[None]))))[0].T
        if n == 1500:
            return a.contiguous() + en.positional_embedding, None
        # The last convolutional row depends on the boundary, interior padding is constant.
        keep = min(1500, n + self.edge)
        tail = 1500 - self.edge
        if self.stride > 1 and tail - keep >= self.stride:
            left = np.arange(keep, tail, self.stride)
            count = np.minimum(self.stride, tail - left)
            ix = np.concatenate(
                [np.arange(keep), left + count // 2, np.arange(tail, 1500)]
            )
            pos = en.positional_embedding.index_select(0, torch.from_numpy(ix))
            # Add log(group count) to the key score in both encoder and decoder.
            # Attention would be exact for identical keys and values. Absolute
            # positions and contextualization make this approximation lossy.
            mask = torch.zeros(len(ix))
            mask[keep : keep + len(left)] = torch.from_numpy(np.log(count).astype("f"))
        else:
            pos = en.positional_embedding
            mask = None
        h = pos + a[-2]
        h[: n - 1] = a[:-1] + pos[: n - 1]
        h[-1] = a[-1] + pos[-1]
        return h, mask

    def encode(self, y):
        en = self.m.encoder
        h, mask = self.front(y)
        for i, b in enumerate(en.blocks):
            q, k, v = (
                F.linear(b.attn_ln(h), *self.encw[i])
                .view(-1, 3, 6, 64)
                .permute(1, 2, 0, 3)
                .unbind(0)
            )
            z = F.scaled_dot_product_attention(
                q[None],
                k[None],
                v[None],
                attn_mask=mask[None] if mask is not None else None,
            )
            h = h + b.attn.out(z[0].transpose(0, 1).reshape(-1, 384))
            h = h + b.mlp(b.mlp_ln(h))
        kv = (
            F.linear(en.ln_post(h), *self.cross)
            .reshape(-1, 4, 2, 6, 64)
            .permute(1, 2, 3, 0, 4)
            .contiguous()
        )
        return kv, mask
