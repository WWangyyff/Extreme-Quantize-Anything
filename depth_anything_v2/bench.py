import json
import sys
import zipfile

import cv2
import numpy as np
import torch as t

sys.path.insert(0, "Depth-Anything-V2-main")
from depth_anything_v2.dpt import DepthAnythingV2

cv2.setNumThreads(1)
t.set_num_threads(4)
t.backends.cuda.matmul.allow_tf32 = False
t.backends.cudnn.allow_tf32 = False
ckpt = "depth_anything_v2_vits.pth"


def make():
    return DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])


def load(name):
    m = make()
    if name != "fp":
        raise FileNotFoundError(f"Missing packed model runs/{name}.npz")
    sd = t.load(ckpt, weights_only=True, map_location="cpu")
    m.load_state_dict(sd, strict=True)
    return m.cuda().eval()


def prepare():
    z = zipfile.ZipFile("DA-2K.zip", metadata_encoding="utf-8")
    labels = json.loads(z.read("DA-2K/annotations.json"))
    files = list(labels)
    assert len(files) == 1033
    assert all(
        e["closer_point"] in ["point1", "point2"] for v in labels.values() for e in v
    )
    return z, labels, files


def read(buf):
    im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    assert im is not None
    return im
