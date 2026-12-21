"""Joint Muon G1. Run from supermimic/transformer after preparing sources."""

import argparse
import sys
from pathlib import Path


def cpu_check(method, limit, batch_size):
    import jbase
    import numpy as np
    import refseed
    import torch
    from g1quant.evaluate import Pool, batch, model

    mj = model(Path("data"))
    motion, mdp = refseed.evaluation("cpu")
    actor = (
        jbase.teacher("cpu")[0]
        if method == "fp"
        else jbase.load_actor(Path("runs") / (method + ".npz"))
    )
    success = []
    rewards = []
    with torch.inference_mode():
        for ids in torch.arange(min(limit, len(motion.names))).split(batch_size):
            plan = dict(
                ids=ids, offsets=torch.zeros_like(ids), steps=motion.clip_len[ids] - 1
            )
            result = batch((mj, mdp.kin, motion, mdp), actor, plan, Pool(mj, len(ids)))
            success.extend(result["ok"])
            rewards.extend(result["r"])
    print(
        "Native MuJoCo check",
        method,
        len(success),
        float(np.mean(success)),
        float(np.mean(rewards)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["quantize", "cpu-check", "check"])
    parser.add_argument(
        "method",
        nargs="?",
        choices=["fp", "int3", "int2", "qtri", "geod"],
        default="fp",
    )
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if not Path("external/dag.py").is_file():
        parser.error("Run prepare_sources.py first")
    sys.path.insert(0, str(Path("external").resolve()))
    import jbase

    if args.command == "check":
        if args.method == "fp":
            model, ckpt = jbase.teacher("cpu")
            print("iteration", ckpt["iteration"])
        else:
            model = jbase.load_actor(Path("runs") / (args.method + ".npz"))
        import torch

        with torch.inference_mode():
            act = model(torch.zeros(1, 10, 99), torch.zeros(1, 730))
            assert act.shape == (1, 29) and torch.isfinite(act).all()
        print("parameters", sum(p.numel() for p in model.parameters()))
    if args.command == "cpu-check":
        if min(args.limit, args.batch_size) < 1:
            parser.error("Use positive sizes")
        cpu_check(args.method, args.limit, args.batch_size)
    if args.command == "quantize":
        if args.method == "fp":
            parser.error("Choose a quantization method")
        import fitj
        from windows import frames, windows

        Path("runs").mkdir(exist_ok=True)
        if (Path("runs") / (args.method + ".npz")).exists():
            parser.error("Archive exists. Move it first.")
        fitj.main(args.method, windows, frames)


if __name__ == "__main__":
    main()
