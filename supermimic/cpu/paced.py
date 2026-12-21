"""Offline latency probe. No simulator, actuator access or clock guarantee."""

import argparse
import csv
import random
from pathlib import Path
from time import perf_counter_ns as ns, sleep
import numpy as np
from arm_actor import ArmActor, ENGINES


def measure(kind, path, inputs, rounds, gap, engines, external=None):
    with np.load(inputs, allow_pickle=False) as a:
        pairs = [
            (h[None].copy(), g[None].copy())
            for h, g in zip(a["h"], a["g"], strict=True)
        ]
    if not pairs:
        raise ValueError("Empty replay")
    rows = []
    for engine in engines:
        if engine == "torch":
            import torch
            from replay import baseline

            torch.set_num_threads(1)
            fn = baseline(kind, path, external)
            batch = [(torch.from_numpy(h), torch.from_numpy(g)) for h, g in pairs]
        else:
            model = ArmActor(path, kind, engine)
            fn = model.batch
            batch = pairs
        for pair in batch[:32]:
            fn(*pair)
        samples = []
        for r in range(rounds):
            order = batch.copy()
            random.Random(580 + r).shuffle(order)
            for pair in order:
                sleep(gap / 1000)
                start = ns()
                _output = fn(*pair)
                samples.append((ns() - start) / 1e3)
        mid, tail, extreme = np.percentile(samples, [50, 95, 99])
        row = dict(
            actor=kind,
            engine=engine,
            sleep_ms=gap,
            n=len(samples),
            median_us=round(mid, 3),
            p95_us=round(tail, 3),
            p99_us=round(extreme, 3),
            max_us=round(max(samples), 3),
        )
        rows.append(row)
        print(row, flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["vibed", "transformer"])
    p.add_argument("path", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--gap", type=float, default=20.0)
    p.add_argument(
        "--engines", choices=(*ENGINES, "torch"), nargs="+", default=list(ENGINES)
    )
    p.add_argument("--csv", type=Path)
    p.add_argument("--external", type=Path, default=Path("../transformer/external"))
    args = p.parse_args()
    if args.rounds < 1 or args.gap < 0:
        p.error("Expected positive rounds and nonnegative gap")
    from contextlib import nullcontext

    ctx = nullcontext()
    if "torch" in args.engines:
        import torch

        ctx = torch.inference_mode()
    with ctx:
        rows = measure(
            args.kind,
            args.path,
            args.inputs,
            args.rounds,
            args.gap,
            args.engines,
            args.external,
        )
    if args.csv:
        with args.csv.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
