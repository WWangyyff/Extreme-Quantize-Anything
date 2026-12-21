"""Native MuJoCo validation on paired starts from the G1 calibration study."""

import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
import torch as t
from ._vibed import robot as r
from ._vibed.rotations import quat_to_mat, mat_to_quat
from .actor import Actor
from .archive import load_actor
from .pipeline import reference_data

names = r.G1_JOINT_NAMES
default = t.tensor(r.default_joint_pos_list())
scale = t.tensor([r.action_scale(n) for n in names])


def model(data):
    mjcf = data / "g1_description/g1_29dof.xml"
    root = ET.parse(mjcf).getroot()
    root.find("compiler").set("meshdir", str(Path(mjcf).resolve().parent))
    ET.SubElement(
        root, "option", timestep="0.005", integrator="implicitfast", cone="pyramidal"
    )
    for g in root.iter("geom"):
        if g.get("contype", "1") != "0":
            g.set("contype", "1")
            g.set("conaffinity", "2")
    ET.SubElement(
        root.find("worldbody"),
        "geom",
        name="floor",
        type="plane",
        size="0 0 .1",
        contype="2",
        conaffinity="1",
        friction="1 0.005 0.0001",
    )
    act = ET.SubElement(root, "actuator")
    for name in names:
        limit, _, arm = r.motor_of(name)
        root.find(f".//joint[@name='{name}']").set("armature", str(arm))
        ET.SubElement(
            act,
            "position",
            joint=name,
            kp=str(r._kp(arm)),
            kv=str(r._kd(arm)),
            forcerange=f"{-limit} {limit}",
        )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert (m.nq, m.nv, m.nu) == (36, 35, 29) and [
        m.joint(j + 1).name for j in range(29)
    ] == names
    assert (m.actuator_trnid[:, 0] == np.arange(1, 30)).all() and np.allclose(
        m.actuator_forcerange, m.jnt_actfrcrange[1:]
    )
    assert np.allclose(m.dof_armature[6:], [r.motor_of(n)[2] for n in names])
    return m


def state(buf):
    R = quat_to_mat(buf[:, 3:7])
    return (
        buf[:, :3],
        R,
        buf[:, 36:39],
        (R @ buf[:, 39:42, None]).squeeze(-1),
        buf[:, 7:36],
        buf[:, 42:71],
    )


def initial(M, K, f):
    p, R, v, w, q, qd = M.ref_state(f)
    return t.cat(
        [
            p,
            mat_to_quat(R),
            q.clamp(K.q_lo, K.q_hi),
            v,
            (R.mT @ w.unsqueeze(-1)).squeeze(-1),
            qd,
        ],
        1,
    )


class Pool:
    """One independent MuJoCo state per start, including solver warm start."""

    def __init__(self, m, n):
        self.m = m
        self.ds = [mj.MjData(m) for _ in range(n)]

    def reset(self, init):
        for d, x in zip(self.ds, init.numpy()):
            mj.mj_resetData(self.m, d)
            d.qpos[:] = x[:36]
            d.qvel[:] = x[36:]
            d.ctrl[:] = x[7:36]

    def run(self, targets, live, buf):
        actions = targets.numpy()
        out = buf.numpy()
        for i in np.flatnonzero(live.numpy()):
            d = self.ds[i]
            d.ctrl[:] = actions[i]
            mj.mj_step(self.m, d, nstep=4)
            out[i, :36] = d.qpos
            out[i, 36:] = d.qvel


def batch(env, pi, design, pool):
    m, K, M, D = env
    f = M.clip_start[design["ids"]] + design["offsets"]
    n = len(f)
    horizon = design["steps"]
    assert (f + horizon <= M.clip_end[design["ids"]]).all()
    steps = int(horizon.max())
    b = initial(M, K, f)
    pool.reset(b)
    xi = t.zeros(n, 33)
    xi[:, 0] = 1.0
    prev = t.zeros(n, 29)
    h = None
    dead = t.zeros(n, dtype=t.bool)
    size = 50
    endstate = t.empty(size, n, 71)
    actions = t.empty(size, n, 29)
    prevs = t.empty_like(actions)
    valid = t.empty(size, n, dtype=t.bool)
    frames = t.empty(size, n, dtype=t.long)
    reward = t.zeros(n, dtype=t.float64)
    length = t.zeros(n, dtype=t.long)
    terr = t.zeros(n, dtype=t.float64)
    maxerr = t.zeros(n)
    for j in range(steps):
        live = (~dead) & (j < horizon)
        frame = f + t.minimum(t.full_like(f, j), horizon - 1)
        o = D.obs(state(b), prev, xi, frame)
        h = t.cat((h[:, 1:], o[:, None]), dim=1) if j else o[:, None].expand(-1, 10, -1)
        a = pi(h, M.goal(frame, 10))
        targets = default + scale * a
        pool.run(targets, live, b)
        dead |= live & D.termination(state(b), frame + 1)
        length += live
        i = j % size
        endstate[i] = b
        valid[i] = live
        frames[i] = frame + 1
        actions[i] = a
        prevs[i] = prev
        prev = a
        if i == size - 1 or j + 1 == steps:
            sl = slice(0, i + 1)
            shape = (i + 1, n)
            S = state(endstate[sl].flatten(0, 1))
            fr = frames[sl].flatten()
            re = D.reward(S, fr, actions[sl].flatten(0, 1), prevs[sl].flatten(0, 1))
            err = (S[0][:, 2] - M.root_p[fr, 2]).abs().view(shape)
            if not (t.isfinite(re).all() and t.isfinite(b).all()):
                raise ValueError("nonfinite")
            maxerr = t.maximum(maxerr, (err * valid[sl]).max(0).values)
            reward += (re.view(shape) * valid[sl]).sum(0, dtype=t.float64)
            terr += (((S[4] - M.q[fr]) ** 2).mean(1).view(shape) * valid[sl]).sum(
                0, dtype=t.float64
            )
    assert all(not d.warning.number.any() for d in pool.ds)
    assert all(
        abs(d.time - elapsed * 0.02) < 1e-6
        for d, elapsed in zip(pool.ds, length.tolist())
    )
    result = dict(
        ok=~dead,
        length=length,
        total=reward,
        r=reward / (horizon.double() * 0.1),
        maxerr=maxerr,
        joint_sq=terr,
    )
    return {k: v.numpy() for k, v in result.items()}


@t.no_grad()
def evaluate(args):
    if not 1 <= args.starts <= 8:
        raise ValueError("--starts must be 1 through 8")
    t.set_num_threads(3)
    if args.actor.suffix == ".npz":
        pi = load_actor(args.actor)
    else:
        ck = t.load(args.actor, map_location="cpu", weights_only=True)
        pi = Actor(ck.get("pi", ck))
    M, D = reference_data(args.data, "cpu")
    m = model(args.data)
    starts = json.loads(Path(__file__).with_name("starts.json").read_text())[
        str(args.seconds)
    ]
    f = t.tensor(starts)[:, : args.starts].flatten()
    ids = t.arange(len(starts)).repeat_interleave(args.starts)
    results = []
    for j in range(0, len(f), 160):
        sl = slice(j, j + 160)
        design = dict(
            ids=ids[sl], offsets=f[sl], steps=t.full_like(f[sl], 50 * args.seconds)
        )
        data = batch((m, D.kin, M, D), pi, design, Pool(m, len(f[sl])))
        for i, clip in enumerate(ids[sl].tolist()):
            results.append(
                dict(
                    motion=M.names[clip],
                    offset=int(f[j + i]),
                    steps=int(data["length"][i]),
                    success=int(data["ok"][i]),
                    normalized_return=float(data["r"][i]),
                )
            )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(
        args.actor,
        "passed",
        sum(row["success"] for row in results),
        "/",
        len(f),
        "return",
        np.mean([row["normalized_return"] for row in results]),
    )
