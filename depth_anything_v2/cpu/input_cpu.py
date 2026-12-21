"""Match the upstream 518 lower-bound transform, with no automatic MPS transfer."""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(base), str(base / "Depth-Anything-V2-main")]
from depth_anything_v2.dpt import DepthAnythingV2
from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize
from depth_load import load_depth

__all__ = [
    "F",
    "cv2",
    "image_tensor",
    "load_depth",
    "np",
    "restore",
    "teacher",
    "torch",
]

resize = Resize(
    width=518,
    height=518,
    resize_target=False,
    keep_aspect_ratio=True,
    ensure_multiple_of=14,
    resize_method="lower_bound",
    image_interpolation_method=cv2.INTER_CUBIC,
)
normal = NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
prepare = PrepareForNet()


def image_tensor(bgr):
    raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) / 255.0
    return torch.from_numpy(prepare(normal(resize({"image": raw})))["image"])[None]


def restore(d, hw):
    return F.interpolate(d[:, None], size=hw, mode="bilinear", align_corners=True)[
        0, 0
    ].numpy()


def teacher(path):
    model = DepthAnythingV2(
        encoder="vits", features=64, out_channels=[48, 96, 192, 384]
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
