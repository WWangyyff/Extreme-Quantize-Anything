"""Summarize disjoint audio, 3-trial median total for 64 plus one total for 192."""

import csv
from pathlib import Path
import numpy as np
from report4 import write
from collections import defaultdict


def records(p):
    return {r["method"]: r for r in csv.DictReader((p / "summary.csv").open())}


def pool():
    panels = [Path("."), Path("extra")]
    tables = [records(d) for d in panels]
    detail = defaultdict(dict)
    for d in panels:
        for r in csv.DictReader((d / "detail.csv").open()):
            if r["run"] == "0":
                key = r["method"]
                assert r["id"] not in detail[key]
                detail[key][r["id"]] = r
    out = []
    speakers = sorted({i.split("-")[0] for i in detail["g64_v3_full"]})
    rng = np.random.default_rng(427)
    draw = rng.multinomial(
        len(speakers), np.full(len(speakers), 1 / len(speakers)), size=10000
    )
    for name, clips in detail.items():
        k, e, m = name.split("_")
        base = k + "_v3_" + m
        assert clips.keys() == detail[base].keys() and len(clips) == 256

        def time(method, kind):
            return sum(
                float(t[method][kind]) * int(t[method]["n"]) for t in tables
            ) / len(clips)

        err = words = changes = better = worse = 0
        counts = np.zeros((len(speakers), 2), dtype=np.int64)
        for uid, r in clips.items():
            d = int(r["err"]) - int(detail[base][uid]["err"])
            words += int(r["words"])
            err += int(r["err"])
            changes += int(r["changed"])
            better += d < 0
            worse += d > 0
            counts[speakers.index(uid.split("-")[0])] += [d, int(r["words"])]
        v = draw @ counts
        lo, hi = np.percentile(v[:, 0] / v[:, 1] * 100, [2.5, 97.5])
        ms = time(name, "ms")
        enc = time(name, "encoder_ms")
        entry = dict(
            method=name,
            n=len(clips),
            speakers=len(speakers),
            words=words,
            errors=err,
            wer=round(err / words * 100, 3),
            delta_pp=round(counts[:, 0].sum() / words * 100, 3),
            lo_pp=round(lo, 3),
            hi_pp=round(hi, 3),
            encoder_ms=round(enc, 3),
            ms=round(ms, 3),
            encoder_speedup=round(time(base, "encoder_ms") / enc, 4),
            speedup_vs_v3=round(time(base, "ms") / ms, 4),
            changes=changes,
            better=better,
            worse=worse,
            retries=sum(int(x["retry"] == "True") for x in clips.values()),
        )
        out.append(entry)
    write(Path("pooled.csv"), out)


if __name__ == "__main__":
    pool()
