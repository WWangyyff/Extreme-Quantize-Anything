"""Transfer the paper's spectral damping and per-block reset to the DA-V2 encoder."""

import json
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import torch as t
from engine import archive_layer, outfile, restore, save_model
from fit import names, now, runblock, tokens
from flex import material_g
from lowbit.qronos import ternary_grid
from paper_q import paper_solve
from proxy import base


@t.inference_mode()
def one(exp, p):
    if (base / (p.tag + ".json")).is_file():
        return
    mode, groups = p.extra.split(":")
    group = int(groups)
    t.manual_seed(0)
    teacher = exp.teacher
    student = deepcopy(exp.init)
    idx = exp.idxs[:, :128].clone()
    idx[:, 0] = 0
    t.cuda.reset_peak_memory_stats()
    start = now()
    xt = tokens(teacher.pretrained, exp.images)
    xs = tokens(student.pretrained, exp.images) if mode == "global" else None
    arch = {}
    log = []
    for j, (tb, sb) in enumerate(
        zip(teacher.pretrained.blocks, student.pretrained.blocks)
    ):
        if mode == "block":
            xs = xt
        xt, ft = runblock(tb, xt, idx, inputs=names)
        for sub in names:
            _, quant = runblock(sb, xs, idx, inputs=[sub], propagate=False)
            w = tb.get_submodule(sub).weight
            layer = sb.get_submodule(sub)
            key = f"pretrained.blocks.{j}.{sub}.weight"
            sz = None if p.bits else ternary_grid(w)
            q, s, z, r = paper_solve(
                w, quant[sub], ft[sub], p.bits, group, p.reg, sz, p.grid
            )
            layer.weight.copy_(material_g(q, s, z))
            archive_layer(arch, key, (q, s, z), p)
            if group != 64:
                arch[key + ".group"] = np.uint8(group)
            log.append([key, r])
        if mode == "global":
            xs, _ = runblock(sb, xs, idx)
    raw = p.tag + "_raw"
    save_model(student, arch, raw, p)
    total = now() - start
    peak = t.cuda.max_memory_allocated()
    loaded = restore(raw)
    for k, v in loaded.state_dict().items():
        assert t.equal(v, student.state_dict()[k])
        if k + ".scale" not in arch:
            assert t.equal(v, teacher.state_dict()[k].half().float())
    obj = dict(
        plan=asdict(p),
        total=total,
        peak=peak,
        bytes=outfile(raw).stat().st_size,
        relative_damping=log,
    )
    (base / (p.tag + ".json")).write_text(json.dumps(obj, indent=2))
    print(raw, "time", total, "peak", peak / 1024**3, "size", obj["bytes"])
