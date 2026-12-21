"""One-image CPU inference and an optional stock PyTorch SDPA control."""

import argparse
from pathlib import Path

from input_cpu import F, cv2, image_tensor, load_depth, np, restore, teacher, torch

PATHS = ("teacher", "torch", "sdpa", "float", "row")


def attention(self, x):
    b, n, d = x.shape
    q, k, v = self.qkv(x).reshape(b, n, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind(0)
    return self.proj(
        F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
    )


def get_model(key, path):
    if key == "teacher":
        return teacher(path)
    model = load_depth(path)
    if key == "torch":
        return model
    if key == "sdpa":
        for block in model.pretrained.blocks:
            block.attn.forward = attention.__get__(block.attn)
        return model
    if key not in ("float", "row"):
        raise ValueError("Unknown path")
    with np.load(path, allow_pickle=False) as archive:
        groups = [int(archive[k]) for k in archive if k.endswith(".group")]
        if int(archive["qa_bits"]) != 3 or groups != [32] * 48:
            raise ValueError("Tested with the released INT3 G32 model only")
    from fast_depth import FastDepth

    return FastDepth(model, key)


@torch.inference_mode()
def predict(net, bgr):
    return restore(net(image_tensor(bgr)), bgr.shape[:2])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=PATHS)
    p.add_argument("weights", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    net = get_model(args.key, args.weights)
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise ValueError(args.image)
    depth = predict(net, bgr)
    if not np.isfinite(depth).all():
        raise ValueError("Nonfinite depth")
    np.save(args.out, depth)
