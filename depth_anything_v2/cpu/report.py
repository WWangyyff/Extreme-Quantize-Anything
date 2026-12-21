"""Summarize the full five-engine protocol. Keep per-image records private."""

import argparse
import csv
from pathlib import Path

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(path):
    rows = sorted(read(path), key=lambda r: int(r["id"]))
    if [int(r["id"]) for r in rows] != list(range(1033)):
        raise ValueError("Missing images or duplicate IDs")
    for r in rows:
        mask = r["mask"]
        if (
            set(mask) - set("01")
            or len(mask) != int(r["pairs"])
            or mask.count("1") != int(r["correct"])
        ):
            raise ValueError("Corrupt pair mask")
    if sum(int(r["pairs"]) for r in rows) != 2068:
        raise ValueError("Incomplete DA-2K evaluation")
    return rows


def paired(base, alt):
    for a, b in zip(base, alt, strict=True):
        if any(a[k] != b[k] for k in ("id", "pairs", "height", "width")):
            raise ValueError("Image mismatch")
    n = np.array([int(r["pairs"]) for r in base])
    diff = np.array([int(b["correct"]) - int(a["correct"]) for a, b in zip(base, alt)])
    before = "".join(r["mask"] for r in base)
    after = "".join(r["mask"] for r in alt)
    wins = sum(a < b for a, b in zip(before, after))
    losses = sum(a > b for a, b in zip(before, after))
    rng = np.random.default_rng(784)
    draws = []
    for _ in range(100):
        pick = rng.integers(len(n), size=(100, len(n)))
        draws.extend(100 * diff[pick].sum(axis=1) / n[pick].sum(axis=1))
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "correct": after.count("1"),
        "pairs": len(after),
        "accuracy_pct": 100 * after.count("1") / len(after),
        "wins": wins,
        "losses": losses,
        "delta_pp": 100 * diff.sum() / n.sum(),
        "low_pp": low,
        "high_pp": high,
    }


def report(folder, out):
    times = read(folder / "timing.csv")
    maps = read(folder / "maps.csv")
    base = scores(folder / "torch.csv")
    ids = set(np.random.default_rng(2301).permutation(len(base))[2:26])
    trials = []
    results = []
    for key in ("torch", "teacher", "sdpa", "float", "row"):
        subset = [r for r in times if r["engine"] == key]
        if len(subset) != 72:
            raise ValueError("Expected three rounds of 24 images")
        for trial in range(3):
            t = [r for r in subset if int(r["trial"]) == trial]
            if {int(r["id"]) for r in t} != ids or any(
                r[k] != base[int(r["id"])][k] for k in ("height", "width") for r in t
            ):
                raise ValueError("Unpaired timing")
            trials.append(
                dict(
                    engine=key,
                    trial=trial,
                    n=len(t),
                    **{
                        k: np.mean([float(r[k]) for r in t])
                        for k in ("prep_ms", "model_ms", "resize_ms", "total_ms")
                    },
                )
            )

        def midpoint(k):
            return np.median([r[k] for r in trials[-3:]])

        ms = midpoint("total_ms")
        if key == "torch":
            baseline = ms
        quality = dict.fromkeys(
            (
                "correct",
                "pairs",
                "accuracy_pct",
                "wins",
                "losses",
                "delta_pp",
                "low_pp",
                "high_pp",
            )
        )
        if key in ("torch", "float", "row"):
            quality = paired(base, scores(folder / (key + ".csv")))
        med = peak = None
        if key in ("float", "row", "sdpa"):
            errs = [r for r in maps if r["engine"] == key]
            if len(errs) != 24 or {int(r["id"]) for r in errs} != ids:
                raise ValueError("Unpaired dense maps")
            values = [float(r["relative_l2"]) for r in errs]
            med, peak = np.median(values), max(values)
        results.append(
            dict(
                engine=key,
                n=len(subset),
                total_ms=ms,
                model_ms=midpoint("model_ms"),
                p95_ms=np.percentile([float(r["total_ms"]) for r in subset], 95),
                speedup_vs_torch=baseline / ms,
                **quality,
                median_relative_l2=med,
                max_relative_l2=peak,
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    write(out / "trials.csv", trials)
    write(out / "results.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/summary"))
    args = p.parse_args()
    report(args.folder, args.out)
