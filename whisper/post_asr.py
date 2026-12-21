"""Optional closed-form update of the *existing* decoder final LayerNorm, no new parameters.
Use matched prefix decisions in an unlabeled teacher transcript. Fit centered top-token logits.
"""

import json

import numpy as np
import torch as t
import torch.nn.functional as F
from basic import check
from calibrate_asr import Config, ftoken, memo, rel, sample_setup
from whisper.tokenizer import get_tokenizer
from wio import model_fn, now, out


def hidden(m, mel, ids, it):
    a = memo(m.encoder, mel, batch=16)

    def text(x, y):
        for b in m.decoder.blocks:
            x = b(x, y, mask=m.decoder.mask)
        return x

    raw = memo(text, ftoken(m.decoder, ids), a, batch=16)[it]
    z = F.layer_norm(raw.float(), (raw.size(-1),), eps=m.decoder.ln.eps)
    h = m.decoder.ln(raw).float()
    return z, h


def info(wt, wq, x, ht, hq, k=8):
    # A centered logit regression is equivalent to fitting all pairwise logit differences.
    tok = get_tokenizer(True, num_languages=99, language="en", task="transcribe")
    eot = tok.eot
    scales = hq.square().mean(0).sqrt().clamp_min(1)
    H = t.zeros((2 * x.size(-1), 2 * x.size(-1)), device=x.device)
    C = t.zeros((2 * x.size(-1),), device=x.device)
    rss = 0
    count = 0
    for i in range(0, len(x), 512):
        b = slice(i, i + 512)
        zs = x[b]
        ft = ht[b] @ wt[: eot + 1].T
        fq = hq[b] @ wq[: eot + 1].T
        half = k // 2
        ind = t.cat([ft.topk(half, -1).indices, fq.topk(half, -1).indices], 1)
        delta = ft.gather(1, ind) - fq.gather(1, ind)
        delta = (delta - delta.mean(1, True)).flatten()
        rows = wq[ind]
        rows = (rows - rows.mean(1, True)) * scales
        A = t.cat((zs[:, None, :] * rows, rows), 2).reshape(-1, H.size(0))
        H += A.T @ A
        C += A.T @ delta
        rss += float(delta @ delta)
        count += len(delta)
    return H, C, rss, scales


def modify(obj, x, y, reg, factor):
    H, C, rss, scales = obj
    r = reg * H.diagonal().mean()
    h = H.clone()
    h.diagonal().add_(r)
    d = t.linalg.solve(h, C) * factor
    wr = d[: scales.numel()] * scales
    br = d[scales.numel() :] * scales
    gamma = x + wr
    bias = y + br
    after = float(d @ H @ d - 2 * d @ C) + rss
    assert t.isfinite(d).all() and (after + 1e-4) < rss
    return (
        gamma.half(),
        bias.half(),
        dict(shrink=(after / rss) ** 0.5, dscale=rel(x, gamma), dbias=rel(y, bias)),
    )


@t.inference_mode()
def trial(source, specs):
    if all((out / (name + ".fit")).is_file() for name, *_ in specs):
        return
    teacher = model_fn()
    student = model_fn(source)
    cfg = json.loads((out / (source + ".fit")).read_text())["params"]
    if "source" in cfg:
        cfg = json.loads((out / (cfg["source"] + ".fit")).read_text())["params"]
    p = Config(**cfg)
    t.cuda.reset_peak_memory_stats()
    begin = now()
    mel, ids, ia, it = sample_setup(p)
    iv = it[1] >= 3
    keep = it[0][iv], it[1][iv]
    _, ht = hidden(teacher, mel, ids, keep)
    z, hq = hidden(student, mel, ids, keep)
    wt = teacher.decoder.token_embedding.weight
    wq = student.decoder.token_embedding.weight
    pre = now() - begin
    a = student.decoder.ln.weight.clone()
    b = student.decoder.ln.bias.clone()
    cache = {}
    with np.load(out / (source + ".npz")) as d:
        common = dict(d)
    for name, k, reg, factor in specs:
        if (out / (name + ".fit")).is_file():
            continue
        if k not in cache:
            set0 = now()
            calc = info(wt, wq, z, ht, hq, k)
            cache[k] = (calc, now() - set0)
        calc, duration = cache[k]
        start = now()
        gamma, bias, metrics = modify(calc, a, b, reg, factor)
        student.decoder.ln.weight.copy_(gamma)
        student.decoder.ln.bias.copy_(bias)
        common["decoder.ln.weight"] = gamma.cpu().numpy()
        common["decoder.ln.bias"] = bias.cpu().numpy()
        params = dict(source=source, reg=reg, mode="logit", k=k, alpha=factor)
        check(student, common, name, params, start - pre - duration, metrics)
