"""G64 INT3, INT2 and ternary. Same sampling procedure as g1quant, using the release's own frozen world model."""

import hashlib
import json
import time
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch as t
from g1quant import pipeline as p
from g1quant.archive import material, save
from g1quant.geod import kernel, optimize
from g1quant.qronos import integer_grid, qronos, quant, ternary_grid
from jbase import nets, restore, teacher

root = Path("runs")


def for_rollout(net):
    def actor(h, g, hook=None):
        if hook is None:
            return net(h, g)
        # The original collector dispatches its last-layer tap by name.
        handle = net.action.register_forward_pre_hook(
            lambda mod, args: hook(p.LAYERS[-1], args[0])
        )
        a = net(h, g)
        handle.remove()
        return a

    return actor


def fit(lab, fp, tape, draft, method):
    maxq = {"int3": 7, "int2": 3, "qtri": 2, "geod": 2}[method]
    grid = ternary_grid if maxq == 2 else partial(integer_grid, maxq=maxq)
    t.manual_seed(0)
    t.backends.cuda.matmul.allow_tf32 = False
    h, g, *_ = p.getpair(lab.m, tape, 24576, 0)
    student = deepcopy(fp)
    target = {}
    ops = {}
    names = [
        k
        for k, m in fp.named_modules()
        if isinstance(m, t.nn.Linear) and (draft or k != "action")
    ]
    assert len(names) == 17 + int(draft)

    # Upstream joint Attention.forward computes unused k(b),v(b) once before
    # overwriting them with the two actual branches. Ignore exactly these calls.
    def hooker(model, func):
        handles = []
        for k in names:
            times = [0]

            def visit(layer, args, k=k, times=times):
                times[0] += 1
                if k in ("blocks.n0.k", "blocks.n0.v") and times[0] == 1:
                    return
                func(k, layer, args[0].reshape(-1, args[0].size(-1)))

            handles.append(model.get_submodule(k).register_forward_pre_hook(visit))
        y = model._forward(h, g)
        for hdl in handles:
            hdl.remove()
        return y

    def capture(k, m, x):
        assert k not in target
        target[k] = x

    def replace(k, m, x):
        w = m.weight
        y = target.pop(k) @ w.T
        if method == "geod" and not draft:
            mw, db, op = optimize(w, x, y, grid, bias=m.bias is not None)
            if m.bias is not None:
                m.bias.add_(db)
            else:
                assert db is None
        elif m.bias is not None:
            mw, db, op = quant(w, x, y, grid, maxq)
            m.bias.add_(db)
        else:
            # No bias term in Q/K/V/O: constrain the intercept to zero.
            rho = 0.01 * x.square().mean()
            H = x.T @ x / len(x)
            H.diagonal().add_(rho)
            C = x.T @ y / len(x) + rho * w.T
            scale, z = grid(w)
            q = qronos(H, C, w.T, scale, z, maxq)
            op = (q, scale, z)
            mw = material(*op)
        w.copy_(mw)
        ops[k] = op

    y = hooker(fp, capture)
    yy = hooker(student, replace)
    assert not target and set(ops) == set(names) and t.isfinite(yy).all()
    print(
        "stage",
        draft,
        "layers",
        len(ops),
        "fit action RMSE",
        (yy - y).square().mean().sqrt().item(),
    )
    return student, ops


def ridge(student, X, Y):
    x = X.double()
    y = Y.double()
    xm = x.mean(0)
    ym = y.mean(0)
    x -= xm
    y -= ym
    G = x.T @ x / len(x)
    C = x.T @ y / len(x)
    reg = 0.01 * G.diagonal().mean()
    w0 = student.action.weight.T.double()
    W = t.linalg.solve(
        G + reg * t.eye(len(G), device=G.device, dtype=G.dtype), C + reg * w0
    )
    b = ym - xm @ W
    assert (G @ W - C + reg * (W - w0)).abs().max() < 1e-8
    student.action.weight.copy_(W.T)
    student.action.bias.copy_(b)


@t.no_grad()
def main(name, windows, frames):
    assert name in ("int3", "int2", "qtri", "geod")
    compile_time = 0
    if name == "geod":
        st = time.perf_counter()
        kernel()
        compile_time = time.perf_counter() - st
        print("CUDA compile/setup", compile_time)
    t.manual_seed(0)
    nets.AMP_DTYPE = t.bfloat16
    t.backends.cuda.matmul.allow_tf32 = True
    start = time.perf_counter()
    fp, c = teacher()
    wm = nets.WorldModel(structured=c["args"]["wm_structured"])
    wm.load_state_dict(c["wm"], strict=True)
    wm = wm.requires_grad_(False).eval().cuda()
    motion, mdp = windows("data", "cuda:0")
    lab = SimpleNamespace(m=motion, mdp=mdp, wm=wm)
    teacherpi = for_rollout(fp)
    t.cuda.reset_peak_memory_stats()
    t0 = p.sync()
    last = t0
    rec = {"name": name, "compile_sec": compile_time, "init": t0 - start, "sec": {}}

    def lap(k):
        nonlocal last
        z = p.sync()
        rec["sec"][k] = z - last
        last = z
        print(
            k,
            round(rec["sec"][k], 4),
            "peak MiB",
            round(t.cuda.max_memory_allocated() / 2**20),
        )

    a = p.collect(lab, teacherpi, 0, frame_sampler=frames)
    lap("teacher_rollout")
    draft, _ = fit(lab, fp, a, True, name)
    lap("draft_fit")
    b = p.collect(lab, for_rollout(draft), 710, frame_sampler=frames)
    lap("draft_rollout")
    body, ops = fit(lab, fp, b, False, name)
    lap("body_fit")
    X, Y = p.collect(lab, for_rollout(body), 710, teacherpi, frame_sampler=frames)
    lap("head_rollout")
    ridge(body, X, Y)
    lap("ridge")
    path = root / (name + ".npz")
    save(path, body.state_dict(), ops, name)
    lap("pack_save")
    rec.update(
        spec=c["policy_architecture"]["spec"],
        iteration=c["iteration"],
        seconds=last - t0,
        peakMiB=t.cuda.max_memory_allocated() / 2**20,
        bytes=path.stat().st_size,
        quant_weights=sum(x[0].numel() for x in ops.values()),
        groups=sum(x[1].numel() for x in ops.values()),
        wm_valid=[int(a["length"].sum()), int(b["length"].sum()), len(X)],
        layers=list(ops),
    )
    loaded = restore(deepcopy(fp), path)
    for k, w in body.state_dict().items():
        assert t.equal(w, loaded.state_dict()[k]), k
    assert rec["quant_weights"] == 1655040
    assert len([k for k in ops if k.startswith("blocks.n0.")]) == 8
    rec["roundtrip"] = True
    rec["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    print("VERIFIED", rec)
    (root / (name + ".json")).write_text(json.dumps(rec, indent=2))
