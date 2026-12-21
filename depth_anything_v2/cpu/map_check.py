"""Dense drift against the original INT3 loader, outside the timed runs."""

import argparse
import csv
from pathlib import Path

from evaluate import inputs, read
from portable import cv2, get_model, np, predict, torch


@torch.inference_mode()
def compare(args):
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    z, labels = inputs(args.dataset)
    names = list(labels)
    models = {k: get_model(k, args.archive) for k in ("torch", "sdpa", "float", "row")}
    ids = np.random.default_rng(2301).permutation(len(names))[2:26]
    with args.out.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["engine", "id", "relative_l2"])
        for i in ids:
            im = read(z, names[i])
            ref = predict(models["torch"], im).astype(np.float64)
            norm = np.sqrt(np.sum(ref**2))
            for key in ("sdpa", "float", "row"):
                pred = predict(models[key], im)
                err = np.sqrt(np.sum((pred - ref) ** 2)) / max(norm, 1e-12)
                if not np.isfinite(err):
                    raise ValueError("Nonfinite map")
                writer.writerow([key, i, err])
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("archive", "dataset", "out"):
        p.add_argument(k, type=Path)
    compare(p.parse_args())
