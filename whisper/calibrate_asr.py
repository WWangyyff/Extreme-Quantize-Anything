"""One-pass paired calibration with a frozen multilingual Whisper model. No labels or gradients."""

import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F
from basic import check, quant_plain, round_weight
from cdsolve import closed, direct, fastkernel
from gcode import integer_grid, material
from packasr import put
from whisper.tokenizer import get_tokenizer
from wio import data, emb, model_fn, now, out


@dataclass
class Config:
    name: str
    enc: int = 3
    dec: int = 3
    vocab: int = 3
    reg: float = 0.1
    beta: float = 1.0
    solver: str = "cd"
    grid: str = "both"
    extra: str = ""
    n: int = 512
    audio: int = 128
    cover: int = 32
    seed: int = 0
    dreg: float = -1.0
    dbeta: float = -1.0
    mixed: str = ""
    table: str = "round"
    enconly: str = ""
    prompt: int = 0
    alpha: float = 1.0
    bits: int = 3
    mode: str = ""
    bsize: int = 16
    weighted: float = 0.0
    group: int = 64
    vgroup: int = 64


def select(hidden, ij):
    return hidden[ij[0], ij[1]]


def sample_setup(p):
    segs, mel = data("train")
    pred = json.loads((out / "fp_train.json").read_text())["segments"]
    assert [(z[0], z[1]) for z in segs] == [(z["id"], z["segment"]) for z in pred]
    keys = set(json.loads(Path("plan.json").read_text())["train"][: p.n])
    assert len(keys) == p.n
    keep = [i for i, r in enumerate(pred) if r["id"] in keys]
    pp = get_tokenizer(True, num_languages=99, language="en", task="transcribe")
    sos = list(pp.sot_sequence_including_notimestamps)
    x = [sos + pred[i]["tokens"] for i in keep]
    maxtext = max(map(len, x))
    ids = t.full((len(x), maxtext), pp.eot, dtype=t.long)
    mask = t.zeros_like(ids, dtype=t.bool)
    sp = []
    rng = t.Generator().manual_seed(p.seed)
    for j, (i, vec) in enumerate(zip(keep, x)):
        ids[j, : len(vec)] = t.tensor(vec)
        mask[j, p.prompt : len(vec)] = True
        L = min(1500, math.ceil(segs[i][2] / 320))

        def stratified(count, total):
            if not count:
                return t.empty(0, dtype=t.long)
            return (
                ((t.arange(count) + t.rand(count, generator=rng)) * total / count)
                .long()
                .clamp_max(total - 1)
            )

        sp.append(t.cat([stratified(p.audio - p.cover, L), stratified(p.cover, 1500)]))
    idxa = (
        t.arange(len(sp), device="cuda")[:, None].expand(-1, p.audio).reshape(-1),
        t.stack(sp).flatten().cuda(),
    )
    idxt = mask.cuda().nonzero(as_tuple=True)
    return mel[keep].cuda(), ids.cuda(), idxa, idxt


def fconv(m, y):
    x = F.gelu(m.conv1(y))
    x = F.gelu(m.conv2(x))
    return (x.transpose(1, 2) + m.positional_embedding).to(y.dtype)


def ftoken(m, ids):
    return (m.token_embedding(ids) + m.positional_embedding[: ids.shape[1]]).half()


def attn_input(a, src, mem, causal):
    kv = src if mem is None else mem
    return a.qkv_attention(
        a.query(src), a.key(kv), a.value(kv), True if causal else None
    )[0]


def rel(x, y):
    return float((x.float() - y.float()).norm() / x.float().norm().clamp_min(1e-6))


def memo(func, *args, batch=16):
    out = None
    for j in range(0, len(args[0]), batch):
        y = func(*(x[j : j + batch] if x is not None else None for x in args))
        if out is None:
            out = y.new_empty(len(args[0]), *y.shape[1:])
        out[j : j + batch].copy_(y)
    return out


def adjust(p, key):
    dec = key.startswith("decoder")
    bits = p.dec if dec else p.enc
    reg = p.dreg if dec and p.dreg >= 0 else p.reg
    beta = p.dbeta if dec and p.dbeta >= 0 else p.beta
    for kv in p.mixed.split(","):
        if not kv:
            continue
        name, b = kv.split("=")
        if name in key:
            bits = int(b)
    return replace(p, bits=bits, reg=reg, beta=beta)


class Calibrator:
    def __init__(self, p, m):
        self.p = p
        self.t = m
        self.s = deepcopy(m)
        self.d = {}
        self.err = {}
        self.logs = []

    def linear(self, key, tl, sl, x, y):
        p = adjust(self.p, key)
        b = p.bits
        if b == 16:
            return
        assert tl.weight.ndim == 2 and x.ndim == 2 and y.ndim == 2
        w = tl.weight
        x = x.float()
        y = y.float()
        if p.alpha < 1 and not key.endswith((".out", ".2")):
            y = p.alpha * y + (1 - p.alpha) * tl(x)
        if b == 15:
            a, bias = closed(x, y, w, p.reg)
            sl.weight.copy_(a.half())
        else:
            if p.solver in ("std", "qonly"):
                from qonly import standard

                fixed = (
                    (tl.bias if tl.bias is not None else 0.0)
                    if p.solver == "qonly"
                    else None
                )
                a, bias, codes = standard(
                    w,
                    x,
                    y,
                    p.reg,
                    integer_grid(w, 2**b - 1, p.group),
                    2**b - 1,
                    fixed,
                    self.logs,
                )
            elif p.solver == "rtn":
                codes = quant_plain(w, b)
                a = material(*codes)
                bias = y.mean(0) - x.mean(0) @ a.T
            else:
                a, bias, codes = direct(w, x, y, p, key)
            put(self.d, key + ".weight", b, codes)
            sl.weight.copy_(a)
        if sl.bias is not None:
            sl.bias.copy_(bias.half())
        assert t.isfinite(sl.weight).all() and (
            sl.bias is None or t.isfinite(sl.bias).all()
        ), key

    def branch(
        self,
        key,
        xt,
        xs,
        idx,
        tl,
        sl,
        tn,
        sn,
        memt=None,
        mems=None,
        idxkv=None,
        causal=False,
        mlp=False,
    ):
        p = self.p
        a = tn(select(xt, idx))
        b = sn(select(xs, idx))
        if not mlp:
            if memt is not None:
                ka, kb = select(memt, idxkv), select(mems, idxkv)
            else:
                ka, kb = a, b
            for sub, ta, sa in [("query", a, b), ("key", ka, kb), ("value", ka, kb)]:
                lin = getattr(tl, sub)
                self.linear(key + "." + sub, lin, getattr(sl, sub), sa, lin(ta))

            def get(att, ln, x, mem):
                return memo(
                    lambda v, m: attn_input(att, ln(v), m, causal),
                    x,
                    mem,
                    batch=p.bsize,
                )

            vt = get(tl, tn, xt, memt)
            vs = get(sl, sn, xs, mems)
            qt, qs = select(vt, idx), select(vs, idx)
            ot, os = tl.out, sl.out
            last = key + ".out"
        else:
            self.linear(key + ".0", tl[0], sl[0], b, tl[0](a))
            qt, qs = F.gelu(tl[0](a)), F.gelu(sl[0](b))
            ot, os = tl[2], sl[2]
            last = key + ".2"
        y = ot(qt).float()
        delta = select(xt, idx).float() - select(xs, idx).float()
        beta = adjust(p, last).beta
        self.linear(last, ot, os, qs, y + beta * delta)
        if mlp:
            xt = memo(lambda v: v + tl(tn(v)), xt, batch=p.bsize)
            xs = memo(lambda v: v + sl(sn(v)), xs, batch=p.bsize)
        else:
            xt = memo(lambda v, q: v + ot(q), xt, vt, batch=p.bsize)
            xs = memo(lambda v, q: v + os(q), xs, vs, batch=p.bsize)
        self.err[key] = rel(select(xt, idx), select(xs, idx))
        assert np.isfinite(self.err[key]), key
        return xt, xs

    def blocks(self, xt, xs, idx, enc=True, memt=None, mems=None, idxkv=None):
        path = "encoder" if enc else "decoder"
        tm = getattr(self.t, path)
        sm = getattr(self.s, path)
        for j, (tb, sb) in enumerate(zip(tm.blocks, sm.blocks)):
            base = f"{path}.blocks.{j}."
            xt, xs = self.branch(
                base + "attn",
                xt,
                xs,
                idx,
                tb.attn,
                sb.attn,
                tb.attn_ln,
                sb.attn_ln,
                causal=not enc,
            )
            if not enc:
                xt, xs = self.branch(
                    base + "cross_attn",
                    xt,
                    xs,
                    idx,
                    tb.cross_attn,
                    sb.cross_attn,
                    tb.cross_attn_ln,
                    sb.cross_attn_ln,
                    memt,
                    mems,
                    idxkv,
                )
            xt, xs = self.branch(
                base + "mlp",
                xt,
                xs,
                idx,
                tb.mlp,
                sb.mlp,
                tb.mlp_ln,
                sb.mlp_ln,
                mlp=True,
            )
        ln = tm.ln_post if enc else tm.ln
        xt = memo(ln, xt, batch=self.p.bsize)
        xs = memo(ln, xs, batch=self.p.bsize)
        self.err[path] = rel(select(xt, idx), select(xs, idx))
        return xt, xs

    def table(self, ids, idx, at, aq):
        if self.p.table == "round":
            round_weight(
                self.d, emb, self.s.decoder.token_embedding.weight, self.p.vocab
            )
        else:
            from tables import quant_table

            quant_table(self, ids, idx, at, aq)

    def run(self):
        p = self.p
        mel, ids, ia, it = sample_setup(p)
        at = memo(lambda y: fconv(self.t.encoder, y), mel, batch=p.bsize)
        aq = at.clone()
        at, aq = self.blocks(at, aq, ia)
        print(
            "audio",
            p.name,
            round(self.err["encoder"], 5),
            "elapsed",
            round(now() - self.t0, 2),
            flush=True,
        )
        self.table(ids, it, at, aq)
        dt = ftoken(self.t.decoder, ids)
        dq = ftoken(self.s.decoder, ids)
        dt, dq = self.blocks(dt, dq, it, False, at, aq, ia)
        assert not p.mode
        elapsed = now() - self.t0
        print(
            "text",
            p.name,
            round(self.err["decoder"], 5),
            "elapsed",
            round(elapsed, 2),
            flush=True,
        )
        return check(
            self.s,
            self.d,
            p.name,
            asdict(p),
            self.t0,
            dict(
                rel=self.err, texttokens=len(it[0]), samples=len(mel), extra=self.logs
            ),
        )


@t.inference_mode()
def fit(p, m=None):
    if m is None:
        m = model_fn()
    assert not (out / (p.name + ".npz")).exists(), p.name
    if p.solver not in ["std", "rtn", "qonly"]:
        fastkernel()
    t.manual_seed(p.seed)
    t.cuda.reset_peak_memory_stats()
    t0 = now()
    obj = Calibrator(p, m)
    obj.t0 = t0
    rec = obj.run()
    return rec
