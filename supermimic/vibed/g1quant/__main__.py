"""Command-line entry points for SuperMimic G1 policy compression."""

import argparse
from pathlib import Path
import numpy as np
import torch
from .archive import format_name, load_actor


def main():
    p = argparse.ArgumentParser(prog="python -m g1quant")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser(
        "inspect", help="Decode a local Actor and run a CPU forward pass"
    )
    a.add_argument("actor", type=Path)
    q = sub.add_parser("quantize", help="Calibrate complete G64 policies on CUDA")
    q.add_argument(
        "--method", choices=["all", "int3", "int2", "geod", "qtri"], default="all"
    )
    q.add_argument("--out", type=Path, default=Path("artifacts"))
    c = sub.add_parser(
        "check", help="Check a joint teacher and dynamics checkpoint on CPU"
    )
    for cmd in (c, q):
        cmd.add_argument("--checkpoint", type=Path, required=True)
    q.add_argument("--data", type=Path, required=True)
    e = sub.add_parser("evaluate", help="Evaluate a local policy in native MuJoCo")
    e.add_argument(
        "--actor", type=Path, required=True, help="Packed .npz or teacher .pt"
    )
    e.add_argument("--data", type=Path, required=True)
    e.add_argument("--seconds", choices=[30, 60], type=int, default=60)
    e.add_argument("--starts", type=int, default=8, help="Starts per motion, 1 to 8")
    e.add_argument("--out", type=Path, required=True, help="Destination CSV")
    args = p.parse_args()
    if args.command == "inspect":
        with np.load(args.actor, allow_pickle=False) as d:
            print(
                "ternary" if format_name(d) == "geod" else format_name(d),
                args.actor.stat().st_size,
                "bytes",
            )
        act = load_actor(args.actor)
        y = act(torch.zeros(1, 10, 99), torch.zeros(1, 730))
        if not torch.isfinite(y).all() or y.shape != (1, 29):
            raise ValueError("Invalid output")
        print("CPU FP32 output", list(y.shape))
    elif args.command == "check":
        from .pipeline import checkpoint

        checkpoint(args.checkpoint)
        print(
            "Compatible G1 v1 Actor and world model shapes. Verify the training data and feature order separately."
        )
    elif args.command == "evaluate":
        from .evaluate import evaluate

        evaluate(args)
    elif args.command == "quantize":
        from .pipeline import run

        for method in (
            ("int3", "int2", "geod") if args.method == "all" else [args.method]
        ):
            run(args.checkpoint, args.data, args.out, method)


if __name__ == "__main__":
    main()
