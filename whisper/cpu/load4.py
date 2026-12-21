from common import torch, clock
from int_encoder import Integer
from encoder import Encoder
import gc, statistics, random, json
from pathlib import Path


@torch.inference_mode()
def measure():
    order = [(k, e) for k in ("g16", "g64") for e in ("v3", "group", "split", "row")]
    out = {}
    for i in range(6):
        random.Random(887 + i).shuffle(order)
        for k, e in order:
            gc.collect()
            start = clock()
            obj = Encoder(k) if e == "v3" else Integer(k, engine=e)
            ms = 1000 * (clock() - start)
            r = out.setdefault(
                k + "_" + e,
                dict(
                    ms=[],
                    params_bytes=sum(p.nbytes for p in obj.params),
                    scratch_extra=0 if e == "v3" else obj.act.nbytes + obj.sc.nbytes,
                ),
            )
            if i:
                r["ms"].append(ms)
            del obj
    for k, r in out.items():
        r["median"] = round(statistics.median(r["ms"]), 2)
        print(k, r["median"], r["params_bytes"], r["scratch_extra"])
    Path("load.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    measure()
