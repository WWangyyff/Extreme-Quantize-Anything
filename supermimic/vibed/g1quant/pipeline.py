"""Teacher rollout, draft, student calibration, then a closed-form action head."""

import json
import time
import hashlib
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import torch as t
import numpy as np
from .actor import Actor, LAYERS
from .archive import load_actor, save
from .qronos import quant, integer_grid, ternary_grid
from ._vibed import networks as nets
from ._vibed.kinematics import G1Kinematics
from ._vibed.mdp import MDP, normalize_xi
from ._vibed.motion import MotionLib
from ._vibed.robot import default_joint_pos_list

dev = "cuda:0"
METHODS = ("int3", "int2", "geod", "qtri")


def checkpoint(path):
    ck = t.load(path, map_location="cpu", weights_only=True)
    if "pi" not in ck or "wm" not in ck:
        raise ValueError("Expected a joint checkpoint with pi and wm")
    fp = Actor(ck["pi"])
    wm = nets.WorldModel()
    wm.load_state_dict(ck["wm"], strict=True)
    return fp, wm.eval().requires_grad_(False)


def reference_data(data, device):
    path = Path(data)
    kin = G1Kinematics(device, path / "g1_description/g1_29dof.xml")
    motion = MotionLib.from_dir(str(path / "lafan1_g1"), kin, device)
    expected = json.loads(Path(__file__).with_name("motions.json").read_text())
    if motion.names != expected:
        raise ValueError("Expected the 40 G1 LAFAN1 CSVs in the original order")
    mdp = MDP(kin, motion, t.tensor(default_joint_pos_list(), device=device))
    return motion, mdp


def sync():
    t.cuda.synchronize()
    return time.perf_counter()


def nominal(n):
    xi = t.zeros(n, 33, device=dev)
    xi[:, 0] = 1.0
    return xi


def prep(lab, f):
    m = lab.m
    S = list(m.ref_state(f))
    S[4] = S[4].clamp(lab.mdp.kin.q_lo, lab.mdp.kin.q_hi)
    return S


def frames(m, B, T, seed):
    ids = np.arange(len(m.names))
    rng = np.random.default_rng(seed)
    ids = np.resize(ids[ids % 5 < 3], B)
    rng.shuffle(ids)
    ids = t.as_tensor(ids, device=m.clip_start.device)
    cap = m.clip_len[ids] - T - 10
    assert cap.min() > 0
    return m.clip_start[ids] + t.as_tensor(
        rng.integers(0, cap.cpu().numpy()), device=m.clip_start.device
    )


def getpair(m, data, n, key):
    # Sample actual histories at paired times. The first window is left-padded by the reset observation.
    T, N, _ = data["obs"].shape
    g = t.Generator(device=dev).manual_seed(key)
    rows = t.randint(0, N, (n * 2,), device=dev, generator=g)
    r = t.rand(n * 2, device=dev, generator=g)
    dt = 2 ** t.randint(0, 5, rows.shape, device=dev, generator=g)
    left = data["length"][rows] - dt
    ix = (left > 0).nonzero().ravel()[:n]
    assert len(ix) == n
    starts = (left[ix] * r[ix]).long()
    j = t.cat([starts, starts + dt[ix]])
    b = rows[ix].repeat(2)

    fh = (j[:, None] + t.arange(-9, 1, device=dev)).clamp_min(0)
    hist = data["obs"][fh, b[:, None]]
    f = data["f"][b] + j
    goals = t.cat([m.goal(v, 10) for v in f.split(16384)])
    assert t.equal(data["clip"][b], m.clip_id[f])
    return hist, goals, f, b, j


def fit(lab, fp, tape, all_layers, method):
    maxq = {"int3": 7, "int2": 3, "geod": 2, "qtri": 2}[method]
    grid = (
        ternary_grid if method in ("geod", "qtri") else partial(integer_grid, maxq=maxq)
    )
    t.manual_seed(0)
    t.backends.cuda.matmul.allow_tf32 = False
    h, g, _, _, _ = getpair(lab.m, tape, 24576, 0)
    target = {}
    ops = {}
    net = Actor(fp.w)
    names = LAYERS if all_layers else LAYERS[:-1]

    def capture(k, x):
        if k in names:
            target[k] = x

    def replace(k, x):
        if k not in names:
            return
        wt = fp.w[k + ".weight"]
        if method == "geod" and not all_layers:
            from .geod import optimize

            m, delta, ops[k] = optimize(wt, x, target.pop(k) @ wt.T, grid)
        else:
            m, delta, ops[k] = quant(wt, x, target.pop(k) @ wt.T, grid, maxq)
        net.w[k + ".weight"] = m
        net.w[k + ".bias"] = fp.w[k + ".bias"] + delta

    fp(h, g, capture)
    net(h, g, replace)
    assert not target and tuple(ops) == names
    return net.w, ops


def collect(lab, pi, seed, teacher=None, frame_sampler=frames):
    m = lab.m
    t.backends.cuda.matmul.allow_tf32 = True
    f = frame_sampler(m, 4096, 128, seed)
    if hasattr(m, "plans"):
        start = m.plans[seed]
        assert t.equal(m.clip_id[f], t.arange(start, start + len(f), device=f.device))
    else:
        assert (m.clip_id[f] % 5 < 3).all()
    S = prep(lab, f)
    xi = nominal(len(f))
    xn = normalize_xi(xi)
    prev = t.zeros_like(S[4])
    length = t.zeros_like(f)
    live = length == 0
    obs = []
    X = []
    Y = []
    mask = []

    def take(k, x):
        if k == LAYERS[-1]:
            X.append(x.bfloat16())

    h = None
    for j in range(128):
        o = lab.mdp.obs(S, prev, xi, f + j)
        h = t.cat([h[:, 1:], o[:, None]], 1) if j else o[:, None].expand(-1, 10, -1)
        g = m.goal(f + j, 10)
        if teacher is None:
            obs.append(o)
            a = pi(h, g)
        else:
            a = pi(h, g, take)
            Y.append(teacher(h, g))
            mask.append(live)
        new = lab.wm.step(S, a, xn)
        length += live
        live = live & ~lab.mdp.termination(new, f + j + 1)
        S = [
            t.where(live.view(len(f), *([1] * (s.ndim - 1))), s, r)
            for s, r in zip(new, S)
        ]
        prev = t.where(live[:, None], a, prev)
    if teacher is not None:
        good = t.stack(mask)
        return t.stack(X)[good], t.stack(Y)[good]
    return dict(obs=t.stack(obs), length=length, f=f, clip=m.clip_id[f])


def ridge(X, Y, w):
    x = X.double()
    y = Y.double()
    xm = x.mean(0)
    ym = y.mean(0)
    x -= xm
    y -= ym
    g = x.T @ x / len(x)
    c = x.T @ y / len(x)
    reg = 0.01 * g.diagonal().mean()
    w0 = w["dec.8.weight"].T.double()
    W = t.linalg.solve(
        g + reg * t.eye(256, device=g.device, dtype=g.dtype), c + reg * w0
    )
    b = ym - xm @ W
    assert (g @ W - c + reg * (W - w0)).abs().max() < 1e-8
    w["dec.8.weight"] = W.T.float().contiguous()
    w["dec.8.bias"] = b.float()


@t.no_grad()
def run(source, data, root, method):
    if method not in METHODS:
        raise ValueError(method)
    if not t.cuda.is_available() or not t.cuda.is_bf16_supported():
        raise RuntimeError("Full calibration requires an NVIDIA GPU supporting BF16")
    t.manual_seed(0)
    t.backends.cuda.matmul.allow_tf32 = True
    nets.AMP_DTYPE = t.bfloat16
    maxq = {"int3": 7, "int2": 3, "geod": 2, "qtri": 2}[method]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if method == "geod":
        from .geod import kernel

        kernel()
    start = time.perf_counter()
    actor, wm = checkpoint(source)
    fp = Actor({k: v.to(dev) for k, v in actor.w.items()})
    teacher = Actor(fp.w, t.bfloat16)
    motion, mdp = reference_data(data, dev)
    lab = SimpleNamespace(m=motion, mdp=mdp, wm=wm.to(dev))
    t0 = sync()
    times = {"init": t0 - start}
    last = t0

    def lap(label):
        nonlocal last
        st = sync()
        times[label] = st - last
        last = st
        print(label, round(times[label], 4))

    a = collect(lab, teacher, 0)
    lap("teacher_rollout")
    draft, _ = fit(lab, fp, a, True, method)
    lap("draft_fit")
    b = collect(lab, Actor(draft, t.bfloat16), 710)
    lap("draft_rollout")
    w, ops = fit(lab, fp, b, False, method)
    lap("body_fit")
    X, Y = collect(lab, Actor(w, t.bfloat16), 710, teacher)
    lap("head_rollout")
    ridge(X, Y, w)
    lap("ridge")
    path = root / (method + ".npz")
    save(path, w, ops, method)
    lap("pack_save")
    times["loaded_to_file"] = last - t0
    checknet = load_actor(path, dev)
    assert set(checknet.w) == set(w)
    for k in w:
        assert t.equal(checknet.w[k], w[k]) and t.isfinite(w[k]).all(), k
    held = Actor(w, t.bfloat16)
    pred = load_actor(path, dev, t.bfloat16)
    h = a["obs"][:10].transpose(0, 1).contiguous()
    g = lab.m.goal(a["f"] + 9, 10)
    assert t.equal(held(h, g), pred(h, g))
    info = {
        "method": method,
        "times": times,
        "valid": [int(a["length"].sum()), int(b["length"].sum()), len(Y)],
        "bytes": path.stat().st_size,
        "quantized": sum(q.numel() for q, s, z in ops.values()),
        "groups": sum(s.numel() for q, s, z in ops.values()),
        "peak_MiB": t.cuda.max_memory_allocated() / 2**20,
        "device": t.cuda.get_device_name(),
        "files": lab.m.names,
        "codes": sum(
            t.bincount(q.flatten().long(), minlength=maxq + 1)
            for q, s, z in ops.values()
        ).tolist(),
    }

    info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if info["quantized"] != 9101312 or info["groups"] != 143488:
        raise RuntimeError("Unexpected G1 architecture")
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(method, path, info["bytes"], "bytes", info["sha256"])
