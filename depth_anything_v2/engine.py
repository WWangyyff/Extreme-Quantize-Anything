"""ViT-S single-pass calibration. Shared student-prefix calibration."""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np
import torch as t
from bench import load, make
from fit import N, names, now, runblock, tokens
from lowbit import archive as ar
from lowbit.archive import material, pack, unpack
from proxy import base
from proxy import picset as picset

F = t.nn.functional


@dataclass
class Plan:
    tag: str
    bits: int = 3  # 0=ternary
    fp: str = ""
    where: str = ""
    blocks: str = ""
    beta: float = 0.0
    gamma: str = ""
    alpha: float = 1.0
    lam: float = 0.01
    rank: int = 0
    cls: int = 0
    reg: float = 0.01
    blend: float = 1.0
    grid: str = "orig"
    extra: str = ""
    solver: str = "std"
    head: float = 0.01
    patch: int = 128
    seed: int = 0


def match(string, k):
    return (
        "all" == string
        or k.split(".")[-1] in string.split(",")
        or k in string.split(",")
    )


def active(p, i):
    return not p.blocks or str(i + 1) in p.blocks.split(",")


def field(p):
    return 3 if p.bits == 3 else 2


def outfile(name):
    return base / (name + ".npz")


def archive_layer(archive, key, codes, p):
    q, s, z = codes
    if p.bits:
        archive[key + ".codes"] = pack(q.cpu().numpy(), p.bits)
        archive[key + ".zero"] = pack(z.cpu().numpy(), p.bits)
    else:
        assert t.all(z == 1)
        archive[key + ".ternary"] = ar.encode(q.cpu().numpy().astype(np.int8) - 1)
    archive[key + ".scale"] = s.cpu().numpy()


def save_model(model, archive, name, p):
    d = dict(archive)
    for k, v in model.state_dict().items():
        if k + ".scale" not in archive:
            d[k] = v.half().cpu().numpy()
    np.savez(outfile(name), **d, qa_bits=np.uint8(p.bits))


def restore(name):
    if not outfile(name).is_file():
        return load(name)
    m = make()
    sd = {}
    with np.load(outfile(name), allow_pickle=False) as a:
        bits = int(a["qa_bits"])
        for k, v in m.state_dict().items():
            if k in a:
                sd[k] = t.from_numpy(a[k]).float()
                continue
            if k + ".small" in a:
                from compact import expand

                sd[k] = t.from_numpy(
                    expand(a[k + ".small"], a[k + ".mult"], tuple(v.shape))
                )
                continue
            r, c = v.shape
            if k + ".keep" in a:
                nc = c
                keep = t.from_numpy(a[k + ".keep"]).long()
                c -= len(keep)
            s = t.from_numpy(a[k + ".scale"])
            if k + ".amp" in a:
                assert s.dtype == t.uint8
                s = (s.float() * (t.from_numpy(a[k + ".amp"]).float() / 255.0)).half()
            if bits:
                q = t.from_numpy(unpack(a[k + ".codes"], r * c, bits).reshape(r, c))
                z = t.from_numpy(
                    unpack(a[k + ".zero"], s.numel(), bits).reshape(s.shape)
                )
            else:
                q = t.from_numpy(
                    (ar.decode(a[k + ".ternary"], r * c) + 1)
                    .astype(np.uint8)
                    .reshape(r, c)
                )
                z = t.ones_like(s, dtype=t.uint8)
            if k + ".group" in a:
                from flex import material_g

                w = material_g(q, s, z)
            else:
                w = material(q, s, z)
            if k + ".perm" in a:
                w = w[:, t.from_numpy(a[k + ".perm"]).long().argsort()].contiguous()
            if k + ".gain" in a:
                w = w * t.from_numpy(a[k + ".gain"]).float()
            if k + ".keep" in a:
                ind = t.ones(nc, dtype=t.bool)
                ind[keep] = False
                full = t.empty_like(v)
                full[:, ind] = w
                full[:, keep] = t.from_numpy(a[k + ".fp"]).float()
                w = full
            if k + ".left" in a:
                w += (
                    t.from_numpy(a[k + ".left"]).float()
                    @ t.from_numpy(a[k + ".right"]).float()
                )
            sd[k] = w
    m.load_state_dict(sd, strict=True)
    return m.cuda().eval()


def statistics(x, y, w, lam):
    xm = x.mean(0, True)
    ym = y.mean(0, True)
    x = x - xm
    y = y - ym
    H = x.T @ x / len(x)
    rho = lam * H.diagonal().mean()
    H.diagonal().add_(rho)
    C = x.T @ y / len(x) + rho * w.T
    return H, C, xm, ym


def closed(x, y, w, lam):
    h, c, xm, ym = statistics(x, y, w, lam)
    a = t.linalg.solve(h, c)
    return a.T.contiguous(), (ym - xm @ a).flatten()


def solve(w, x, y, p, key, archive, i, k):
    from flex import optimize

    return optimize(w, x, y, p, key, archive, i, k)


def samples(x, idx):
    return x[t.arange(len(idx), device="cuda")[:, None], idx].flatten(0, 1)


class Experiment:
    def run(self, p):
        assert p.tag and not (base / (p.tag + ".json")).exists(), p.tag
        t.manual_seed(p.seed)
        teacher = self.teacher
        student = deepcopy(self.init)
        idx = self.idxs[:, : p.patch].clone()
        if p.cls:
            idx[:, : p.cls] = 0
        t.cuda.reset_peak_memory_stats()
        t0 = now()
        xt = tokens(teacher.pretrained, self.images)
        xs = tokens(student.pretrained, self.images)
        archive = {}
        feats = []
        errors = []
        for i, (tb, sb) in enumerate(
            zip(teacher.pretrained.blocks, student.pretrained.blocks)
        ):
            oldt, olds = xt, xs
            xt, ys = runblock(tb, oldt, idx, outputs=names)
            da = samples(oldt, idx) - samples(olds, idx)
            dm = da
            for k in names:
                _, inputs = runblock(sb, olds, idx, inputs=[k], propagate=False)
                x, y = inputs[k], ys[k]
                layer = sb.get_submodule(k)
                tl = tb.get_submodule(k)
                w = tl.weight
                key = f"pretrained.blocks.{i}.{k}.weight"
                if k == "attn.proj" or k == "mlp.fc2":
                    if k == "attn.proj":
                        ls = sb.ls1
                        diff = da
                    else:
                        ls = sb.ls2
                        diff = dm
                    g = ls.gamma
                    target = y
                    if p.beta and (not p.where or match(p.where, k)) and active(p, i):
                        target = y + p.beta * diff * (g / (g.square() + 0.01**2))
                else:
                    target = y
                    if p.alpha != 1:
                        target = p.alpha * y + (1 - p.alpha) * tl(x)
                m, b = solve(w, x, target, p, key, archive, i, k)
                layer.weight.copy_(m)
                layer.bias.copy_(b.half())
                if k in ["attn.proj", "mlp.fc2"] and p.gamma and active(p, i):
                    raise ValueError("Unsupported scale option")
                if k == "attn.proj" and (p.beta or p.gamma):
                    dm = da + ys[k] * tb.ls1.gamma - layer(x) * sb.ls1.gamma
                elif k == "attn.proj":
                    dm = da
            xs, _ = runblock(sb, olds, idx)
            err = float((xs - xt).norm() / xt.norm())
            assert np.isfinite(err), (i, p)
            errors.append(err)
            if i in (2, 5, 8, 11):
                r = t.arange(N, device="cuda")[:, None]
                feats.append(
                    (
                        student.pretrained.norm(xs[r, idx]),
                        teacher.pretrained.norm(xt[r, idx]),
                    )
                )
        t1 = now()
        raw = p.tag + "_raw"
        save_model(student, archive, raw, p)
        t2 = now()
        if p.solver == "qonly":
            stats = dict(
                plan=asdict(p),
                block=errors,
                raw_total=t2 - t0,
                bytes=outfile(raw).stat().st_size,
            )
            (base / (p.tag + ".json")).write_text(json.dumps(stats, indent=2))
            return stats
        prjs = []
        for j, (x, yt) in enumerate(feats):
            proj = student.depth_head.projects[j]
            pt = teacher.depth_head.projects[j]
            x = x.flatten(0, 1)
            yt = yt.flatten(0, 1)
            w = pt.weight[:, :, 0, 0]
            y = yt @ w.T + pt.bias

            def err():
                return float(
                    (x @ proj.weight[:, :, 0, 0].T + proj.bias - y).norm() / y.norm()
                )

            a = err()
            weight, bias = closed(x, y, w, p.head)
            proj.weight.copy_(weight.half()[:, :, None, None])
            proj.bias.copy_(bias.half())
            prjs.append([a, err()])
        t3 = now()
        save_model(student, archive, p.tag, p)
        t4 = now()
        peak = t.cuda.max_memory_allocated()
        z = restore(p.tag)
        d = max(
            float((u - v).abs().max())
            for u, v in zip(z.state_dict().values(), student.state_dict().values())
        )
        assert d < 1e-5, d
        print(
            "fit",
            p.tag,
            "err",
            ",".join("%.3g" % errors[j] for j in (2, 5, 8, 11)),
            round(t1 - t0, 2),
            "sec",
            flush=True,
        )
        stats = dict(
            plan=asdict(p),
            block=errors,
            proj=prjs,
            backbone=t1 - t0,
            raw_pack=t2 - t1,
            raw_total=t2 - t0,
            ridge=t3 - t2,
            pack=t4 - t3,
            total=t1 - t0 + t4 - t2,
            peak=peak,
            bytes=outfile(p.tag).stat().st_size,
            err=d,
        )
        (base / (p.tag + ".json")).write_text(json.dumps(stats, indent=2))
        return stats
