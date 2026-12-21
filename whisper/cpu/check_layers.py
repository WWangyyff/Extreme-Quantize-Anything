"""Run the packed kernels on exactly the same layer inputs as an independent reference."""

import numpy as np
import torch as t
from pathlib import Path
from int_encoder import Integer
from fast import Fast
from check4 import lib
from verify4 import reference
import json


@t.inference_mode()
def check():
    y = np.random.default_rng(341).normal(0, 0.03, 53280).astype("f")
    data = {}
    for key in ("g64", "g16"):
        net = Fast(key, 8)
        for method in ("group", "split", "row"):
            eng = Integer(key, 8, method)
            weights = iter(
                [
                    (p, eng.params[i + 1])
                    for i, p in enumerate(eng.params)
                    if p.dtype == np.int8
                ]
            )
            errors = []

            def replay(x, w, b, ref):
                a, s = next(weights)
                # First and last rows span observed audio and synthetic padding.
                u = t.cat((x[:32], x[-32:])).contiguous()
                m, k = u.shape
                n = w.shape[0]
                src = u.reshape(-1, 32, k).transpose(1, 2).contiguous()
                z = np.empty((m, n), "f")
                aa = np.array([eng.act.ctypes.data, eng.sc.ctypes.data], np.uintp)
                bb = np.array([a.ctypes.data, s.ctypes.data], np.uintp)
                arg = eng.grp or k
                lib.testmul(
                    src.data_ptr(),
                    aa.ctypes.data,
                    bb.ctypes.data,
                    z.ctypes.data,
                    m,
                    n,
                    k,
                    arg,
                    1,
                )
                result = t.from_numpy(z) + b
                target = t.cat((ref[:32], ref[-32:]))
                err = float(
                    t.linalg.vector_norm(result - target) / t.linalg.vector_norm(target)
                )
                errors.append(err)
                return ref

            reference(net, y, method, eng.group, hook=replay)
            assert len(errors) == 17 and next(weights, None) is None
            assert max(errors) < 1e-5
            data[key + "_" + method] = errors
            print(key, method, max(errors), np.median(errors))
    Path("layers.json").write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    check()
