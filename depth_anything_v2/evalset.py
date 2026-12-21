import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch as t
from bench import prepare, read
from engine import F, restore
from proxy import base


# Preprocess once, pair all models on the same images.
@t.inference_mode()
def benchset(names):
    z, labels, files = prepare()
    models = [restore(n) for n in names]
    print(len(files), sum(map(len, labels.values())), names)

    def get(i):
        return read(z.read("DA-2K/" + files[i]))

    result = {k: [] for k in names}
    start = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        jobs = {j: pool.submit(get, j) for j in range(8)}
        for i, f in enumerate(files):
            if i + 8 < len(files):
                jobs[i + 8] = pool.submit(get, i + 8)
            im = jobs.pop(i).result()
            x, (h, w) = models[0].image2tensor(im, 518)
            a, b = zip(*[p[k] for p in labels[f] for k in ("point1", "point2")])
            a = t.tensor(a, device=x.device)
            b = t.tensor(b, device=x.device)
            depths = t.cat([m(x) for m in models])
            vals = (
                F.interpolate(
                    depths[:, None], (h, w), mode="bilinear", align_corners=True
                )[:, 0, a, b]
                .cpu()
                .numpy()
                .reshape(len(models), -1, 2)
            )
            assert np.isfinite(vals).all()
            for name, row in zip(names, vals):
                for j, (v1, v2) in enumerate(row):
                    good = bool(
                        v1 > v2 if labels[f][j]["closer_point"] == "point1" else v2 > v1
                    )
                    result[name].append([f, j, good, float(v1), float(v2)])
            if i % 200 == 199:
                print(
                    i + 1,
                    round(time.perf_counter() - start, 2),
                    {
                        k: round(sum(a[2] for a in v) / len(v) * 100, 3)
                        for k, v in result.items()
                    },
                )
    sec = time.perf_counter() - start
    for k, v in result.items():
        assert len(v) == 2068
        report = dict(
            name=k,
            images=len(files),
            pairs=len(v),
            correct=sum(a[2] for a in v),
            ties=sum(a[3] == a[4] for a in v),
            seconds_combined=sec,
            peak=t.cuda.max_memory_allocated(),
            rows=v,
        )
        (base / (k + ".scores")).write_text(json.dumps(report))
        print(k, report["correct"], len(v), report["correct"] / 20.68, sec)


if __name__ == "__main__":
    benchset(sys.argv[1:])
