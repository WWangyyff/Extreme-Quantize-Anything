"""Create a calibration-only index with no reference transcriptions."""

import json
from pathlib import Path

import torch as t
from wio import data, index

if __name__ == "__main__":
    segs, mel = data("train")
    keys = index("train")[1]
    positions = [v[0] for v in segs]
    assert set(keys) == set(positions) and len(keys) == 512
    t.save(mel, "train_audio.pt")
    Path("train_audio.json").write_text(json.dumps(dict(segs=segs, keys=keys)))
