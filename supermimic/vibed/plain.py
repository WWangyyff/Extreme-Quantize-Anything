"""One fixed teacher data set and one body fit. Use native MuJoCo or an external physical rollout."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from g1quant import pipeline as p
from g1quant.actor import Actor
from g1quant.archive import save
from g1quant.evaluate import Pool, default, initial, model, scale, state


def collect(data, fp, batch):
    motion, mdp = p.reference_data(data, "cpu")
    mj = model(data)
    starts = p.frames(motion, 4096, 128, 710).cpu()
    groups = []
    counts = []
    for f in starts.split(batch):
        n = len(f)
        pool = Pool(mj, n)
        b = initial(motion, mdp.kin, f)
        pool.reset(b)
        live = torch.ones(n, dtype=torch.bool)
        steps = torch.zeros_like(f)
        xi = torch.zeros(n, 33)
        xi[:, 0] = 1
        prev = torch.zeros(n, 29)
        rows = []
        h = None
        for i in range(128):
            o = mdp.obs(state(b), prev, xi, f + i)
            rows.append(o)
            h = (
                torch.cat((h[:, 1:], o[:, None]), 1)
                if i
                else o[:, None].expand(-1, 10, -1)
            )
            prev = fp(h, motion.goal(f + i, 10))
            pool.run(default + scale * prev, live, b)
            steps += live
            live &= ~mdp.termination(state(b), f + i + 1)
        groups.append(torch.stack(rows))
        counts.append(steps)
    return dict(
        f=starts,
        clip=motion.clip_id[starts],
        obs=torch.cat(groups, 1),
        length=torch.cat(counts),
    )


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/plain"))
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tape", type=Path, help="Optional fixed physical teacher tape")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        ap.error("Use an empty destination")
    teacher, _ = p.checkpoint(args.checkpoint)
    if args.tape:
        tape = torch.load(args.tape, weights_only=True, map_location="cpu")
    else:
        tape = collect(args.data, teacher, args.batch)
        torch.save(tape, args.out / "tape.pt")
    tape = {k: tape[k].to(p.dev) for k in ("f", "clip", "length", "obs")}
    motion, _ = p.reference_data(args.data, p.dev)
    assert tape["obs"].shape == (128, 4096, 99) and torch.isfinite(tape["obs"]).all()
    assert torch.equal(tape["f"], p.frames(motion, 4096, 128, 710))
    assert torch.equal(tape["clip"], motion.clip_id[tape["f"]])
    assert (tape["length"] <= 128).all() and (tape["length"] >= 1).all()
    fp = Actor({k: v.to(p.dev) for k, v in teacher.w.items()})
    for method in ("int3", "int2", "qtri"):
        w, ops = p.fit(SimpleNamespace(m=motion), fp, tape, False, method)
        save(args.out / (method + ".npz"), w, ops, method)


if __name__ == "__main__":
    main()
