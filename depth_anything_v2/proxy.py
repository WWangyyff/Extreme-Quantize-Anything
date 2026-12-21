"""Load the fixed unlabeled COCO calibration subset."""

import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch as t
from fit import preprocess

base = Path("runs")


def picset(fname):
    z = zipfile.ZipFile(fname)
    with ThreadPoolExecutor(8) as pool:
        arr = np.stack(
            list(pool.map(preprocess, [z.read(k) for k in sorted(z.namelist())]))
        )
    x = t.from_numpy(arr).cuda().float() / 255
    return (
        (
            (x - x.new_tensor([0.485, 0.456, 0.406]))
            / x.new_tensor([0.229, 0.224, 0.225])
        )
        .permute(0, 3, 1, 2)
        .contiguous()
    )
