"""Summarize paired V3 and integer measurements. Local run JSON contains transcripts. CSV omits them."""

import csv
import json
from pathlib import Path
import statistics as st


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(d, nrun):
    runs = [json.loads((d / f"v4run{i}.json").read_text()) for i in range(nrun)]
    ids = {
        k for k, _ in json.loads((d / "ids.json").read_text())[2 if nrun > 1 else 0 :]
    }
    main = []
    detail = []
    lengths = []
    for name in runs[0]:
        family, engine, mode = name.split("_")
        other = name.replace(engine, "v3")
        full = other.replace("_fast", "_full")
        for i, r in enumerate(runs):
            assert len(r[name]) == len(ids) and {a["id"] for a in r[name]} == ids
            for a, b, c in zip(r[name], r[other], r[full]):
                assert (
                    a["id"] == b["id"] == c["id"]
                    and a["words"] == b["words"] == c["words"]
                )
                a["changed"] = int(a["text"] != b["text"])
                a["vs_full"] = int(a["text"] != c["text"])
                detail.append(
                    dict(
                        method=name,
                        run=i,
                        **{k: v for k, v in a.items() if k != "text"},
                    )
                )
        for lo, hi in [(0, 31), (0, 5), (5, 10), (10, 15), (15, 31)]:

            def total(k, v):
                return [
                    sum(a[v] or 0 for a in r[k] if lo <= a["dur"] < hi) for r in runs
                ]

            def duration(k, v):
                return st.median(total(k, v))

            rs = [a for a in runs[0][name] if lo <= a["dur"] < hi]
            n = len(rs)
            if not n:
                continue
            t = duration(name, "sec")
            e = duration(name, "encoder")
            speed = duration(other, "sec") / t
            encspeed = duration(other, "encoder") / e if e else 0
            audio = sum(a["dur"] for a in rs)

            def wer(split):
                z = [a for a in rs if split in a["split"]]
                return (
                    round(
                        100 * sum(a["err"] for a in z) / sum(a["words"] for a in z), 3
                    )
                    if z
                    else ""
                )

            row = dict(
                method=name,
                n=n,
                seconds=round(audio, 3),
                ms=round(t * 1000 / n, 3),
                encoder_ms=round(e * 1000 / n, 3) if e else "",
                speedup_vs_v3=round(speed, 4),
                encoder_speedup=round(encspeed, 4) if e else "",
                rtx=round(audio / t, 2),
                wer=wer(""),
                clean=wer("clean"),
                other=wer("other"),
                changes=max(total(name, "changed")),
                vs_full=max(total(name, "vs_full")),
                retries=max(total(name, "retry")),
                words=sum(a["words"] for a in rs),
                errors=sum(a["err"] for a in rs),
            )
            if hi - lo == 31:
                for j, value in enumerate(total(name, "sec")):
                    row[f"run{j}_s"] = round(value, 5)
                main.append(row)
                print(
                    name,
                    n,
                    row["ms"],
                    row["encoder_ms"],
                    row["wer"],
                    row["changes"],
                    row["vs_full"],
                    row["retries"],
                )
            else:
                lengths.append(dict(start=lo, stop=min(hi, 30), **row))
    write(d / "summary.csv", main)
    write(d / "by_duration.csv", lengths)
    write(d / "detail.csv", detail)


if __name__ == "__main__":
    report(Path("."), 3)
    if Path("extra/v4run0.json").exists():
        report(Path("extra"), 1)
