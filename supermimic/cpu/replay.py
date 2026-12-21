"""Capture paired actor inputs and run short independent, native MuJoCo rollouts."""

import argparse, json, sys, csv
from pathlib import Path
import numpy as np
import torch as t
from g1quant import evaluate as ev
from g1quant.archive import load_actor


def teacher(kind, path, external):
    ck = t.load(path, weights_only=True, map_location="cpu")
    if kind == "vibed":
        from g1quant.actor import Actor

        return Actor(ck.get("pi", ck))
    sys.path.insert(0, str(Path(external).resolve()))
    from dag import TokenDAGPolicy

    pi = TokenDAGPolicy(ck["policy_architecture"]["spec"])
    pi.load_state_dict(ck["pi"])
    return pi.eval()


def baseline(kind, path, external):
    if kind == "vibed":
        return load_actor(path)
    sys.path.insert(0, str(Path(external).resolve()))
    sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "transformer"))
    from jbase import load_actor as load

    return load(path)


@t.inference_mode()
def main(args):
    t.set_num_threads(1)
    m = ev.model(args.data)
    M, D = ev.reference_data(args.data, "cpu")
    ids = t.arange(len(M.names))
    start = json.loads(Path(ev.__file__).with_name("starts.json").read_text())["30"]
    design = dict(
        ids=ids, offsets=t.tensor(start)[:, 0], steps=t.full_like(ids, args.steps)
    )
    env = (m, D.kin, M, D)
    for kind in ("vibed", "transformer"):
        path = getattr(args, kind)
        ref = baseline(kind, path, args.external)
        for engine in args.engines:
            inputs = []
            if engine == "teacher":
                pi = teacher(kind, getattr(args, kind + "_teacher"), args.external)

                def actor(h, g):
                    return t.cat([pi(x[None], y[None]) for x, y in zip(h, g)])
            elif engine == "torch":

                def actor(h, g):
                    if len(inputs) < 80:
                        inputs.append((h.clone(), g.clone()))
                    return t.cat([ref(x[None], y[None]) for x, y in zip(h, g)])
            else:
                from arm_actor import ArmActor

                model = ArmActor(path, kind, engine)

                def actor(h, g):
                    return t.from_numpy(
                        model.batch(h.contiguous().numpy(), g.contiguous().numpy())
                    )

            out = ev.batch(env, actor, design, ev.Pool(m, len(ids)))
            if engine == "torch":
                hs, gs = [t.stack(v).transpose(0, 1) for v in zip(*inputs)]
                # Use only pre-termination states. Four frames per clip when available.
                records = [
                    (i, j)
                    for i, n in enumerate(out["length"])
                    for j in [0, 10, 30, 70]
                    if j < n
                ]
                idx = tuple(zip(*records))
                np.savez(
                    args.out / (kind + ".npz"), h=hs[idx].numpy(), g=gs[idx].numpy()
                )
            print(
                kind, engine, int(out["ok"].sum()), flush=True
            )
            with (args.out / (kind + "_" + engine + ".csv")).open("w") as f:
                w = csv.writer(f)
                w.writerow(["clip", "offset", "horizon", "success", "length"])
                for i in ids.tolist():
                    w.writerow(
                        [
                            i,
                            start[i][0],
                            args.steps,
                            int(out["ok"][i]),
                            out["length"][i],
                        ]
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "vibed", "transformer", "external", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("vibed", "transformer"):
        p.add_argument("--" + k + "-teacher", type=Path)
    p.add_argument(
        "--engines",
        nargs="+",
        choices=["torch", "teacher", "packed", "dense", "residual", "group", "row"],
        default=["torch"],
    )
    p.add_argument("--steps", type=int, default=500)
    args = p.parse_args()
    if not 80 <= args.steps <= 1500:
        p.error("use 80..1500 steps")
    args.out.mkdir(exist_ok=True, parents=True)
    main(args)
