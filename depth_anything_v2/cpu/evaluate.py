import argparse
import csv
import json
import time
import zipfile
from pathlib import Path

from input_cpu import cv2, image_tensor, np, restore, torch
from portable import get_model


def inputs(path):
    z = zipfile.ZipFile(path, metadata_encoding="utf-8")
    labels = json.loads(z.read("DA-2K/annotations.json"))
    assert len(labels) == 1033 and sum(map(len, labels.values())) == 2068
    return z, labels


def read(z, name):
    im = cv2.imdecode(
        np.frombuffer(z.read("DA-2K/" + name), np.uint8), cv2.IMREAD_COLOR
    )
    if im is None:
        raise ValueError(name)
    return im


def score(depth, labels):
    if not np.isfinite(depth).all():
        raise ValueError("nonfinite map")
    return "".join(
        "1"
        if (
            depth[tuple(r["point1"])] > depth[tuple(r["point2"])]
            if r["closer_point"] == "point1"
            else depth[tuple(r["point1"])] < depth[tuple(r["point2"])]
        )
        else "0"
        for r in labels
    )


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(8)
    z, labels = inputs(args.dataset)
    m = get_model(args.key, args.weights)
    order = np.random.default_rng(42).permutation(len(labels))
    keys = list(labels)
    start = time.perf_counter()
    total = good = 0
    with args.out.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "pairs", "correct", "mask", "height", "width"])
        for j, i in enumerate(order[: args.limit]):
            im = read(z, keys[i])
            x = image_tensor(im)
            depth = restore(m(x), im.shape[:2])
            row = score(depth, labels[keys[i]])
            total += len(row)
            good += row.count("1")
            w.writerow([i, len(row), row.count("1"), row, *x.shape[-2:]])
            if j % 32 == 31 or j == 0:
                f.flush()
                print(
                    args.key,
                    j + 1,
                    good,
                    total,
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    print(
        args.key,
        good,
        total,
        round(100 * good / total, 4),
        round(time.perf_counter() - start, 2),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key")
    for arg in ("weights", "dataset", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--limit", type=int, default=1033)
    run(p.parse_args())
