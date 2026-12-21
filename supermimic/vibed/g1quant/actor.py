"""Dense inference and intermediate-layer calibration hooks for the G1 tracking policy."""

import torch as t
import torch.nn.functional as F

LAYERS = tuple(k + "." + str(i) for k in ("enc", "dec") for i in range(0, 10, 2))


def validate(w):
    for name, shape in [
        ("obs_norm.mean", (99,)),
        ("goal_norm.mean", (730,)),
        ("enc.0.weight", (2048, 730)),
        ("dec.0.weight", (2048, 1022)),
        ("dec.8.weight", (29, 256)),
    ]:
        if name not in w or tuple(w[name].shape) != shape:
            actual = tuple(w[name].shape) if name in w else "missing"
            raise ValueError(
                f"G1 v1 expects {name} {shape}, got {actual}. Use the 99-observation, 730-goal checkpoint with a matching world model."
            )


def norm(x, d, k):
    return (x - d[k + "_norm.mean"]) / t.sqrt(d[k + "_norm.var"] + 0.0001)


class Actor:
    """Same ELU/tanh topology as Policy. An optional hook is called on each linear input."""

    def __init__(self, state, dtype=t.float32):
        validate(state)
        self.w = state.copy()
        self.dtype = dtype
        if dtype != t.float32:
            for k in LAYERS:
                for suffix in (".weight", ".bias"):
                    self.w[k + suffix] = self.w[k + suffix].to(dtype=dtype)

    def __call__(self, h, g, hook=None, emit=False):
        w = self.w
        v = norm(g, w, "goal")
        for i, k in enumerate(LAYERS):
            if hook is not None:
                hook(k, v)
            v = F.linear(v.to(self.dtype), w[k + ".weight"], w[k + ".bias"])
            if i == 4:
                z = t.tanh(v.float())
                v = t.cat([z, norm(h, w, "obs").flatten(-2)], -1)
            elif i != 9:
                v = F.elu(v)
        return (v.float(), z) if emit else v.float()
