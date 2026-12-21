"""Calibrate the tied vocabulary on *uncentred* decoder features, preserving raw logits."""

from dataclasses import replace

import torch as t
from cdsolve import direct
from gcode import material
from packasr import put
from wio import emb


def ref_hidden(m, ids, at):
    from calibrate_asr import ftoken, memo

    def run(x, y):
        for block in m.blocks:
            x = block(x, y, mask=m.mask)
        return m.ln(x)

    return memo(run, ftoken(m, ids), at, batch=16)


def table_fit(w, h, bits, p, reg, mode="cd", batch=8192):
    # Trade output-logit error against input embedding error with ridge.
    assert bits in (2, 3, 4, 5)
    H = h.T @ h / len(h)
    H.diagonal().add_(H.diagonal().mean() * reg)
    qpar = replace(
        p, bits=bits, grid="orig", solver=mode, extra="single", group=p.vgroup
    )
    result = []
    for r in w.split(batch):
        a, b, codes = direct(r, (H, H @ r.T), None, qpar, "table")
        result.append(codes)
    return tuple(t.cat(a) for a in zip(*result))


def quant_table(cal, ids, idx, at, aq):
    p = cal.p
    w = cal.t.decoder.token_embedding.weight
    target = cal.s.decoder.token_embedding.weight
    d = cal.d
    parts = p.table.split(":")
    opt = parts[0]
    if opt in ("std", "cal", "full", "fast", "mean", "rms", "sign"):
        hidden = ref_hidden(cal.t.decoder, ids, at)
        # Only next-token decisions affect transcription; prompt has four positions.
        iv = idx[1] >= 3
        h = hidden[idx][iv].float()
        if opt == "mean":
            h = h.mean(0, True)
        if opt == "rms":
            h = h / h.norm(dim=1, keepdim=True).clamp_min(1e-6)
        if opt == "sign":
            h = t.cat([h, h.mean(0, True).expand(len(h), -1) * 3], 0)
        reg = float(parts[1])
        if opt == "std":
            from qonly import table_std

            codes = table_std(w, h, p.vocab, reg, p.vgroup)
        else:
            codes = table_fit(
                w, h, p.vocab, p, reg, mode="cd" if opt != "fast" else "round"
            )
        put(d, emb, p.vocab, codes)
        target.copy_(material(*codes))
        if opt != "mean":
            hv = h[:1024]
            # Shared-input error and output error over all words.
            dw = target - w
            metrics = dict(
                embedding=float(dw.norm() / w.norm()),
                logits=float((hv @ dw.T).square().mean().sqrt()),
            )
            cal.logs.append(metrics)
    else:
        from alternatives import alternative

        alternative(cal, ids, idx, at, aq)
