"""Rebuild one frozen variant from the teacher and 512 unlabeled utterances."""

import json
from pathlib import Path

import numpy as np
import torch as t
from calibrate_asr import Config, fit
from compact_asr import compact
from post_asr import trial
from wio import out


def from_recipe(source, target, book):
    item = book[source]
    q = item["params"]
    if "source" in q:
        parent = q["source"]
        inner = target + "_base"
        from_recipe(parent, inner, book)
        if q["mode"] == "logit":
            trial(inner, [(target, q["k"], q["reg"], q["alpha"])])
        else:
            compact(inner, target, q["mode"])
    else:
        conf = Config(**dict(q, name=target))
        fit(conf)


@t.inference_mode()
def run(name, target, compare=False):
    book = json.loads(Path(__file__).with_name("recipes.json").read_text())
    assert not (out / (target + ".npz")).exists(), target
    from_recipe(name, target, book)
    if compare:
        with np.load(out / (name + ".npz")) as a, np.load(out / (target + ".npz")) as b:
            assert set(a) == set(b)
            changed = [k for k in a if not np.array_equal(a[k], b[k])]
            print("changed", len(changed), "of", len(a.files))
            assert not changed, changed[:10]
    return target
