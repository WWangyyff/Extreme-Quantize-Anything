"""Joint1 G64 with BONES-SEED-only reference windows."""

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch as t
from refseed import base, keys, library, res, setup


def windows(data, device):
    start = time.perf_counter()
    src = t.load(
        library / "bones_seed_compact.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    lens = np.asarray(src["lengths"])
    starts = np.asarray(src["starts"])
    ix = np.load(library / "indices.npz", allow_pickle=False)
    outside = ix["remaining90"]
    assert len(outside) == 116538 and len(lens) == 129487
    allow = set((base / "split/remaining90.txt").read_text().splitlines())
    ev = set((base / "split/eval10.txt").read_text().splitlines())
    assert not ev & allow and len(allow) == len(outside)
    assert set(keys([src["names"][i] for i in outside])) == allow
    pool = outside[lens[outside] > 138]
    plans = {}
    refs = []
    selected = []
    offsets = []
    for seed in (0, 710):
        rng = np.random.default_rng(seed)
        idx = rng.choice(pool, size=4096, replace=False)
        off = rng.integers(0, lens[idx] - 138)
        assert np.all(off + 139 <= lens[idx])
        plans[seed] = len(selected)
        selected.extend(idx.tolist())
        offsets.extend(off.tolist())
        refs.append(t.stack([src["ref"][i : i + 139] for i in starts[idx] + off]))
    ids = keys([src["names"][i] for i in selected])
    assert not set(ids) & ev and set(ids) <= allow
    with tempfile.TemporaryDirectory(dir=res) as d:
        filename = Path(d) / "windows.pt"
        t.save(
            dict(
                names=[str(i) for i in range(len(ids))],
                starts=[i * 139 for i in range(len(ids))],
                lengths=[139] * len(ids),
                ref=t.cat(refs).reshape(-1, 71),
            ),
            filename,
        )
        m, mdp = setup(filename)
    m.plans = plans
    stats = dict(
        pool=len(pool),
        remaining=len(outside),
        excluded_short=len(outside) - len(pool),
        windows=len(ids),
        unique=len(set(ids)),
        overlap=len(set(ids) & ev),
        prep_sec=time.perf_counter() - start,
    )
    print("Calibration", stats)
    (res / "calib.json").write_text(json.dumps(stats, indent=2))
    return m, mdp


def frames(m, B, T, seed):
    assert B == 4096 and T == 128 and seed in m.plans
    a = m.plans[seed]
    return m.clip_start[a : a + B]
