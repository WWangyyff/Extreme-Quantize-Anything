"""Paired batch-one latency. Images are decoded outside the timer."""

import argparse
import csv
import random
from pathlib import Path
from time import perf_counter_ns as now

from evaluate import inputs, read
from portable import PATHS, cv2, get_model, image_tensor, np, restore, torch


@torch.inference_mode()
def main(args):
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    z, labels = inputs(args.dataset)
    keys = list(labels)
    models = {
        k: get_model(k, args.teacher if k == "teacher" else args.archive)
        for k in args.paths
    }
    ids = np.random.default_rng(2301).permutation(len(keys))[: args.count + 2].tolist()

    def timed(net, bgr):
        a = now()
        x = image_tensor(bgr)
        b = now()
        y = net(x)
        c = now()
        depth = restore(y, bgr.shape[:2])
        d = now()
        if depth.shape != bgr.shape[:2] or not np.isfinite(depth).all():
            raise ValueError("Bad output")
        return {
            "height": x.shape[-2],
            "width": x.shape[-1],
            "prep_ms": (b - a) / 1e6,
            "model_ms": (c - b) / 1e6,
            "resize_ms": (d - c) / 1e6,
            "total_ms": (d - a) / 1e6,
        }

    for i in ids[:2]:
        bgr = read(z, keys[i])
        for net in models.values():
            timed(net, bgr)
    with args.out.open("w") as f:
        writer = None
        for r in range(args.rounds):
            rng = random.Random(741 + r)
            order = ids[2:]
            rng.shuffle(order)
            for i in order:
                bgr = read(z, keys[i])
                names = list(models)
                rng.shuffle(names)
                for key in names:
                    record = dict(engine=key, trial=r, id=i, **timed(models[key], bgr))
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(record), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(record)
                f.flush()
            print("finished", r + 1, args.count, "images per engine", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("archive", "teacher", "dataset", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--paths", choices=PATHS, nargs="+", default=PATHS)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.count <= 1031 or args.rounds < 1:
        p.error("Invalid count or rounds")
    main(args)
