"""Draw by ID only. Reproducible on the published MetaCircle per-clip inventory."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent
source = Path(sys.argv[1]).read_bytes()
assert (
    hashlib.sha1(b"blob " + str(len(source)).encode() + b"\0" + source).hexdigest()
    == "d260b6eebff2115b3cb45c12ce922013b0faf34c"
)
meta = json.loads(source)
assert meta["clip_key"] == "sha256 of the UTF-8 clip name"
ids = sorted(meta["per_clip"])
assert len(ids) == 129487 and all(len(bytes.fromhex(x)) == 32 for x in ids)
n = round(len(ids) / 10)
seed = 0
idx = np.random.Generator(np.random.PCG64(seed)).choice(len(ids), n, replace=False)
selection = set(idx.tolist())
ev = [ids[i] for i in sorted(selection)]
other = [s for i, s in enumerate(ids) if i not in selection]
assert not set(ev).intersection(other) and len(set(ev + other)) == len(ids)
cfg = dict(
    source="https://github.com/MetaCircleAI/supermimic-speedrun/blob/d5a951904b001d3ab948fd5cb32b318dc69f6336/records/2026-11-26_joint_muon/original/eval/001600.json",
    source_git_blob="d260b6eebff2115b3cb45c12ce922013b0faf34c",
    official_compact_sha256=meta["experiment_identity"]["data"],
    clip_key=meta["clip_key"],
    sampling="Lexicographic SHA256 IDs, numpy.random.Generator(PCG64(0)).choice(N, round(N/10), replace=False), sorted result",
    seed=seed,
    numpy=np.__version__,
    total=len(ids),
    eval_count=n,
    complement_count=len(other),
    checksums={},
)
for name, keys in [("eval10", ev), ("remaining90", other)]:
    path = base / (name + ".txt")
    path.write_bytes(("\n".join(keys) + "\n").encode("ascii"))
    cfg["checksums"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
(base / "split.json").write_text(json.dumps(cfg, indent=2) + "\n")
print(cfg)
