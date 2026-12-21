"""Render registered relative-depth comparisons with four models on CPU."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from bundle import bundle

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS.parent / "depth_anything_v2" / "cpu"))
from portable import get_model, predict


def render(photo, teacher, weights, out, stem):
    if not stem.isascii() or not stem.isalnum():
        raise ValueError("Use an alphanumeric scene name")
    bgr = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Unreadable input image")
    h, w = bgr.shape[:2]
    if max(h, w) > 3 * min(h, w):
        raise ValueError("Use a photo with an aspect ratio between 1:3 and 3:1")
    if max(w, h) > 1200:
        scale = 1200 / max(w, h)
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    out.mkdir(exist_ok=True, parents=True)

    def save(label, img, quality):
        dest = out / f"{stem}-{label}.webp"
        if not cv2.imwrite(str(dest), img, [cv2.IMWRITE_WEBP_QUALITY, quality]):
            raise OSError(dest)

    save("rgb", bgr, 89)
    # Every model receives exactly the same image, including WebP encoding.
    bgr = cv2.imread(str(out / f"{stem}-rgb.webp"))
    for name in ["fp", "int3", "int2", "ternary"]:
        path = (
            teacher
            if name == "fp"
            else weights / f"depth-anything-v2-small-{name}-g32.npz"
        )
        model = get_model("teacher" if name == "fp" else "torch", path)
        z = predict(model, bgr)
        if z.shape != bgr.shape[:2] or not np.isfinite(z).all():
            raise ValueError("Invalid depth output")
        if name == "fp":
            low, high = np.percentile(z, [1, 99])
            if high <= low:
                raise ValueError("Teacher depth has no contrast")
        # One common display range per image. Never fit a student to the teacher map.
        u = np.clip((z - low) / (high - low), 0, 1)
        palette = cv2.applyColorMap(
            np.rint(255 * np.sqrt(u)).astype(np.uint8), cv2.COLORMAP_INFERNO
        )
        save(name, palette, 97)
        print(stem, name, z.shape, np.percentile(z, [1, 99]))
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("photo", type=Path)
    p.add_argument("teacher", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/depth-demo"))
    p.add_argument("--stem", default="custom")
    args = p.parse_args()
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    render(args.photo, args.teacher, args.weights, args.out, args.stem)
    bundle(args.out / "index.html", custom=args.out, stem=args.stem)
