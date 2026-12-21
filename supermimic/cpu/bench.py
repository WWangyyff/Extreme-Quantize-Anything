"""Batch-one actor latency on captured inputs. Keep raw states outside Git."""

import argparse, csv, hashlib, time, random
from pathlib import Path
import numpy as np
import torch as t
from arm_actor import ArmActor, ENGINES
from replay import baseline, teacher


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def runner(kind, key, args):
    path = getattr(args, kind)
    if key in ENGINES:
        model = ArmActor(path, kind, key)
        return model.batch, model.nbytes
    model = (
        baseline(kind, path, args.external)
        if key == "torch"
        else teacher(kind, getattr(args, kind + "_teacher"), args.external)
    )
    return model, None


def closed(path, ref):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    pairs = [(i["clip"], i["offset"], i["horizon"]) for i in rows]
    if pairs != [(i["clip"], i["offset"], i["horizon"]) for i in ref]:
        raise ValueError(path)
    d = np.array([int(i["success"]) - int(j["success"]) for i, j in zip(rows, ref)])
    return dict(
        starts=len(rows),
        horizon=rows[0]["horizon"],
        passed=sum(int(r["success"]) for r in rows),
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
    )


@t.inference_mode()
def run(args):
    t.set_num_threads(1)
    out = []
    rounds = []
    for kind in ("vibed", "transformer"):
        with np.load(args.out / (kind + ".npz")) as data:
            xy = [
                (h[None].copy(), g[None].copy()) for h, g in zip(data["h"], data["g"])
            ]
        tt = [(t.from_numpy(h), t.from_numpy(g)) for h, g in xy]
        keys = ["torch", *ENGINES]
        if getattr(args, kind + "_teacher") is not None:
            keys.append("teacher")
        functions = {}
        saved = {}
        values = {}
        sizes = {}
        for key in keys:
            functions[key], sizes[key] = runner(kind, key, args)
            saved[key] = xy if key in ENGINES else tt
            values[key] = np.concatenate(
                [np.asarray(functions[key](*z)) for z in saved[key]]
            )
        np.testing.assert_allclose(
            values["dense"], values["torch"], rtol=3e-5, atol=3e-5
        )
        np.testing.assert_allclose(
            values["packed"], values["group"], rtol=1e-6, atol=1e-6
        )
        times = {k: [] for k in keys}
        for r in range(args.rounds):
            order = keys.copy()
            rng = random.Random(1020 + r)
            ix = list(range(len(xy)))
            rng.shuffle(ix)
            rng.shuffle(order)
            for key in order:
                fn = functions[key]
                inputs = [saved[key][i] for i in ix]
                for pair in inputs[:32]:
                    fn(*pair)
                ts = []
                for pair in inputs:
                    start = time.perf_counter_ns()
                    _output = fn(*pair)
                    ts.append((time.perf_counter_ns() - start) / 1e3)
                times[key].extend(ts)
                rounds.append(
                    dict(
                        actor=kind,
                        engine=key,
                        trial=r,
                        n=len(ts),
                        median_us=round(float(np.median(ts)), 3),
                        p95_us=round(float(np.percentile(ts, 95)), 3),
                    )
                )
        with (args.out / (kind + "_torch.csv")).open() as f:
            ref = list(csv.DictReader(f))
        for key in keys:
            diff = values[key].astype(float) - values["torch"]
            med, p95, p99 = np.percentile(times[key], [50, 95, 99])
            path = getattr(args, kind + "_teacher" if key == "teacher" else kind)
            row = dict(
                actor=kind,
                engine=key,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                inputs=len(xy),
                timed=len(times[key]),
                median_us=round(med, 3),
                p95_us=round(p95, 3),
                p99_us=round(p99, 3),
                speedup_vs_torch=round(np.median(times["torch"]) / med, 4),
                arrays_bytes=sizes[key],
                action_rmse=round(np.sqrt(np.mean(diff**2)), 9),
                action_max_abs=round(np.abs(diff).max(), 9),
                **closed(args.out / (kind + "_" + key + ".csv"), ref),
            )
            print(
                kind,
                key,
                row["median_us"],
                row["p95_us"],
                row["action_rmse"],
                row["passed"],
            )
            out.append(row)
    write(args.out / "results.csv", out)
    write(args.out / "trials.csv", rounds)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("vibed", "transformer", "external", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ("vibed", "transformer"):
        p.add_argument("--" + k + "-teacher", type=Path)
    p.add_argument("--rounds", type=int, default=9)
    run(p.parse_args())
