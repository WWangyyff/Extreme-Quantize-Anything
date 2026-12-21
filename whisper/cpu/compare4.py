import random, json, os
from common import clips, row, clock, torch
from int_encoder import Integer
from encoder import Encoder
from pathlib import Path


@torch.inference_mode()
def bench():
    warm = clips()[:2]
    models = {}
    for key in ["g64", "g16"]:
        models[key, "v3"] = Encoder(key)
        for version in ["group", "split", "row"]:
            models[key, version] = Integer(key, engine=version)

    def run(cfg, y):
        key, version, mode = cfg.split("_")
        m = models[key, version]
        m.stride = 8 if mode == "fast" else 1
        start = clock()
        text, n = m.run(y)
        return text, n, clock() - start, m.enc, m.fallback

    names = [f"{k}_{v}_{mode}" for k, v in models for mode in ("full", "fast")]
    for name in names:
        for *_, y in warm:
            run(name, y)
    for extra in (False, True):
        if extra:
            os.chdir("extra")
        data = clips() if extra else clips()[2:]
        methods = names
        for r in range(1 if extra else 3):
            rng = random.Random(141 + r)
            rng.shuffle(data)
            rows = {name: [] for name in methods}
            for i, (uid, s, ref, y) in enumerate(data):
                order = methods.copy()
                rng.shuffle(order)
                for name in order:
                    text, n, t, enc, fallback = run(name, y)
                    rec = row(uid, s, ref, y, t, text, n)
                    rec.update(encoder=enc, retry=fallback)
                    rows[name].append(rec)
                if (i + 1) % 32 == 0:
                    print("extra" if extra else "main", r, i + 1)
            for name, rs in rows.items():
                base = rows[name.replace(name.split("_")[1], "v3")]
                changes = sum(x["text"] != y["text"] for x, y in zip(rs, base))
                print(
                    name,
                    round(sum(x["sec"] for x in rs) * 1e3 / len(rs), 2),
                    changes,
                    sum(x["retry"] for x in rs),
                    sum(x["err"] for x in rs),
                )
            Path(f"v4run{r}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    bench()
