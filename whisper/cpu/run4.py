"""CPU-only English greedy decoding. Use the V3 weights without modification."""

import argparse
from common import torch, clock
from transcribe_one import read_audio
from encoder import Encoder
from int_encoder import Integer

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", nargs="+")
    p.add_argument("--key", choices=["g16", "g64"], default="g64")
    p.add_argument(
        "--engine",
        choices=["group", "v3", "split", "row"],
        default="group",
        help="group: direct W3A8 | split: two exact weight limbs | row: W8A8 converted from W3 | v3: FP32 from W3",
    )
    p.add_argument("--mode", choices=["full", "fast"], default="full")
    args = p.parse_args()
    stride = 1 if args.mode == "full" else 8
    with torch.inference_mode():
        model = (
            Encoder(args.key, stride)
            if args.engine == "v3"
            else Integer(args.key, stride, args.engine)
        )
        for f in args.audio:
            y = read_audio(f)
            t = clock()
            text, n = model.run(y)
            print(
                f"{f}  {(clock() - t) * 1e3:.1f} ms  enc={model.enc * 1e3:.1f} ms  {n} tokens  fallback={model.fallback}"
            )
            print(text)
