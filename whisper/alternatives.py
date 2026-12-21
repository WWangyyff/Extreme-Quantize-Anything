"""Adjust tied embedding quantization for differences in channel statistics."""

import torch as t
from basic import quant_plain
from packasr import put, weights
from tables import ref_hidden, table_fit
from wio import emb


def alternative(cal, ids, idx, at, aq):
    p = cal.p
    w = cal.t.decoder.token_embedding.weight
    d = cal.d
    target = cal.s.decoder.token_embedding.weight
    parts = p.table.split(":")
    opt = parts[0]
    assert opt in (
        "perm",
        "eq",
        "center",
        "cstd",
        "direct",
        "top",
        "had",
        "all",
        "split",
    )
    h = ref_hidden(cal.t.decoder, ids, at)[idx][idx[1] >= 3].float()
    reg = float(parts[1])
    # g is the inverse scale applied to weights and the matching activation multiplier.
    wm = w.float()
    if opt in ["center", "cstd", "all"]:
        d[emb + ".mean"] = wm.mean(0, True).half().cpu().numpy()
        wm = wm - t.from_numpy(d[emb + ".mean"]).cuda().float()
    v = wm.square().mean(0).sqrt().clamp_min(1e-7)
    a = h.square().mean(0).sqrt().clamp_min(1e-7)
    if opt in ["eq", "all"]:
        alpha, beta = map(float, parts[2:4])
        g = (
            ((v / v.median()) ** alpha / (a / a.median()) ** beta)
            .clamp(1 / 16, 16)
            .half()
        )
        d[emb + ".mult"] = g.cpu().numpy()
        wm = (wm / g.float()).contiguous()
        h = h * g.float()
    if opt in ["perm", "all"]:
        by = parts[-1]
        score = {"w": v, "act": a, "joint": v * a, "max": wm.abs().amax(0)}[by]
        idx = score.argsort(descending=True)
        d[emb + ".perm"] = idx.short().cpu().numpy()
        wm = wm[:, idx].contiguous()
        h = h[:, idx].contiguous()
    if opt == "top":
        k = int(parts[2])
        ix = (v * a).topk(k).indices.sort().values
        d[emb + ".col"] = ix.short().cpu().numpy()
        d[emb + ".fpcol"] = wm[:, ix].half().cpu().numpy()
        wm = wm.clone()
        wm[:, ix] = 0
        h = h.clone()
        h[:, ix] = 0
    if opt == "had":
        # Identity-extended orthogonal 128 transform. Save the actual inverse once.
        b = int(parts[2])
        assert b in (16, 32, 64, 128)
        m = t.tensor([[1.0]], device="cuda")
        while m.shape[0] < b:
            m = t.cat((t.cat((m, m), 1), t.cat((m, -m), 1)))
        U = t.block_diag(*([m] * (w.shape[-1] // b))) / b**0.5
        U = U * (t.randint(0, 2, (U.shape[0], 1), device="cuda") * 2 - 1)
        U = U.half().float()
        d[emb + ".basis"] = U.T.contiguous().half().cpu().numpy()
        wm = wm @ U
        h = h @ U
    if opt == "cstd":
        from qonly import table_std

        codes = table_std(wm, h, p.vocab, reg, p.vgroup)
    elif opt == "direct":
        codes = quant_plain(wm, p.vocab)
    else:
        codes = table_fit(wm, h, p.vocab, p, reg)
    put(d, emb, p.vocab, codes)
    fitted = weights(d, emb, w.shape).cuda()
    target.copy_(fitted)
