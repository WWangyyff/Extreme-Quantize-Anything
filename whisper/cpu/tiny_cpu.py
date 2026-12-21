"""Single utterance English, greedy decoding. Does not compute no-speech or token logprobs."""

from projection import Projection, lib, P, ct
from common import paths, load, opts, torch, np, mel, json
from packasr import weights
from whisper.model import Whisper, ModelDimensions, AudioEncoder, TextDecoder
from whisper.decoding import DecodingTask
import torch.nn.functional as F

lib.embed3.argtypes = [P] * 6 + [ct.c_int] * 2
lib.embed3.restype = None


def packed_body(key):
    with np.load(paths[key]) as a:
        dims = ModelDimensions(**json.loads(str(a["dims"])))
        assert (
            dims.n_vocab == 51865
            and dims.n_text_state == 384
            and dims.n_text_layer == 4
        )
        m = Whisper.__new__(Whisper)
        torch.nn.Module.__init__(m)
        m.dims = dims
        with torch.device("meta"):
            m.encoder = AudioEncoder(80, 1500, 384, 6, 4)
            m.decoder = TextDecoder(51865, 448, 384, 6, 4)
        del m.decoder.token_embedding
        sd = {k: weights(a, k, v.shape) for k, v in m.state_dict().items()}
        m.load_state_dict(sd, strict=True, assign=True)
        return m.eval()


class TinyCPU:
    def __init__(self, key, mode, workers=8):
        self.mode = mode
        self.low = mode == "i3h"
        m = packed_body(key) if self.low else load(key)
        self.m = m
        task = DecodingTask(m, opts)
        self.tok = task.tokenizer
        self.start = np.array(task.initial_tokens, dtype="i")
        self.suppress = np.array(task._get_suppress_tokens())
        self.blank = np.array(self.tok.encode(" ") + [self.tok.eot])
        self.embed = (
            None if self.low else m.decoder.token_embedding.weight.detach().numpy()
        )
        self.proj = Projection(key, mode, workers, self.embed)
        if mode == "f16":
            self.embed = self.proj.w
            del m.decoder.token_embedding
        if self.low:
            self.proj.bound = float(self.proj.amp.max()) * 255 * 7 * 384**0.5
        self.blocks = m.decoder.blocks

        def fuse(layers):
            w = torch.cat([layer.weight for layer in layers])
            b = torch.cat(
                [
                    layer.bias if layer.bias is not None else torch.zeros(384)
                    for layer in layers
                ]
            )
            return w, b

        self.qkv = [fuse([b.attn.query, b.attn.key, b.attn.value]) for b in self.blocks]
        self.cross = fuse(
            [l for b in self.blocks for l in (b.cross_attn.key, b.cross_attn.value)]
        )
        for b in self.blocks:
            del (
                b.attn.query,
                b.attn.key,
                b.attn.value,
                b.cross_attn.key,
                b.cross_attn.value,
            )
        self.cache = torch.empty(4, 2, 6, 232, 64)
        self.checks = 0

    def lookup(self, ids):
        if not self.low:
            return self.embed[ids].astype(np.float32, copy=False)
        p = self.proj
        assert (
            ids.dtype == np.int32
            and ids.flags.c_contiguous
            and ids.min() >= 0
            and ids.max() < 51865
        )
        a = np.empty((len(ids), 384), np.float32)
        lib.embed3(
            *p.ptr, p.mean.ctypes.data, ids.ctypes.data, a.ctypes.data, len(ids), p.g
        )
        return a

    def choose(self, x, first):
        y = self.proj(x)
        y[self.suppress] = -np.inf
        if first:
            y[self.blank] = -np.inf
        j = int(y.argmax())
        if self.low:
            # Include competitors near a possible rounding boundary. Ignore common mean for ranking.
            limit = self.proj.bound * float(np.linalg.norm(x)) / (127 * 128) + 0.0005
            ids = np.flatnonzero(y >= y[j] - limit).astype("i")
            if len(ids) > 1:
                self.checks += 1
                j = int(ids[(self.lookup(ids) @ x).argmax()])
        return j

    def encode(self, y):
        h = self.m.encoder(mel(y)[None])[0]
        kv = (
            F.linear(h, *self.cross)
            .reshape(1500, 4, 2, 6, 64)
            .permute(1, 2, 3, 0, 4)
            .contiguous()
        )
        return kv

    def decode(self, kv):
        d = self.m.decoder
        ids = self.start
        seq = []
        start = 0
        for _ in range(224):
            n = len(ids)
            end = start + n
            x = torch.from_numpy(self.lookup(ids)) + d.positional_embedding[start:end]
            for i, b in enumerate(self.blocks):
                q, k, v = (
                    F.linear(b.attn_ln(x), *self.qkv[i])
                    .reshape(n, 3, 6, 64)
                    .permute(1, 2, 0, 3)
                    .unbind(0)
                )
                self.cache[i, 0, :, start:end] = k
                self.cache[i, 1, :, start:end] = v

                def att(q, k, v, mask=False):
                    z = F.scaled_dot_product_attention(
                        q[None], k[None], v[None], is_causal=mask
                    )
                    return z[0].transpose(0, 1).reshape(n, 384)

                x = x + b.attn.out(att(q, *self.cache[i, :, :, :end], n > 1))
                q = (
                    b.cross_attn.query(b.cross_attn_ln(x))
                    .reshape(n, 6, 64)
                    .transpose(0, 1)
                )
                x = x + b.cross_attn.out(att(q, *kv[i]))
                x = x + b.mlp(b.mlp_ln(x))
            j = self.choose(d.ln(x[-1:]).numpy().ravel(), start == 0)
            if j == self.tok.eot:
                break
            seq.append(j)
            ids = np.array([j], dtype="i")
            start = end
        return self.tok.decode(seq).strip(), len(seq)

    @torch.inference_mode()
    def run(self, y):
        return self.decode(self.encode(y))


if __name__ == "__main__":
    import argparse
    from transcribe_one import read_audio

    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--key", choices=list(paths), default="g16")
    args = ap.parse_args()
    y = read_audio(args.audio)
    if not (0 < len(y) <= 480000 and np.isfinite(y).all()):
        raise ValueError("Need 0–30 s of valid audio")
    with torch.inference_mode():
        m = TinyCPU(args.key, "f32" if args.key == "fp" else "i3h")
        print(m.run(y)[0])
