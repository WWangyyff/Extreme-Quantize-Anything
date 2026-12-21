import json
from pathlib import Path

import numpy as np
import torch as t
from dag import TokenDAGPolicy
from dag import networks as nets
from g1quant.archive import decode, format_name, material, unpack


def teacher(device="cuda"):
    c = t.load("joint.pt", map_location="cpu", weights_only=True)
    assert c["args"]["wm_structured"] == False and c["iteration"] == 1600
    p = TokenDAGPolicy(c["policy_architecture"]["spec"])
    p.load_state_dict(c["pi"], strict=True)
    assert sum(x.numel() for x in p.parameters()) == 1665181
    return p.requires_grad_(False).eval().to(device), c


def restore(model, filename):
    sd = model.state_dict()
    with np.load(filename) as d:
        method = format_name(d)
        for k, w in sd.items():
            if k in d:
                val = t.from_numpy(d[k])
            else:
                assert k.endswith(".weight")
                key = k[:-7]
                nr, nc = w.shape
                ns = (nc + 63) // 64
                assert tuple(d[key + ".shape"]) == (nr, nc)
                if method == "geod":
                    q = t.from_numpy(
                        (decode(d[key + ".code"], nr * nc) + 1)
                        .astype(np.uint8)
                        .reshape(nr, nc)
                    )
                    z = t.ones((nr, ns), dtype=t.uint8)
                else:
                    bits = int(d["bits"])
                    q = t.from_numpy(
                        unpack(d[key + ".code"], nr * nc, bits).reshape(nr, nc)
                    )
                    z = t.from_numpy(
                        unpack(d[key + ".zero"], nr * ns, bits).reshape(nr, ns)
                    )
                val = material(q, t.from_numpy(d[key + ".scale"]), z)
            w.copy_(val)
    return model


def load_actor(filename, device="cpu"):
    """The matching JSON contains the architecture only plus run statistics."""
    path = Path(filename)
    meta = json.loads(path.with_suffix(".json").read_text())
    policy = TokenDAGPolicy(meta["spec"]).requires_grad_(False).eval()
    return restore(policy, path).to(device)


def evaluate(k):
    p = teacher()[0] if k == "fp" else load_actor(Path("runs") / (k + ".npz"), "cuda")
    nets.AMP_DTYPE = t.bfloat16
    return p
