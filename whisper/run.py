"""Generate pseudo labels, quantize and/or evaluate one multilingual Whisper size."""

import argparse
import hashlib
import json
import os
from pathlib import Path

RECIPES = {
    "full16": "f16v16_sm_ln",
    "q16": "qf16_sm",
    "full64": "centerV_sm_ln",
    "q64": "q3reg03_sm",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=["tiny", "base", "small"])
    ap.add_argument("--method", choices=["all", *RECIPES], default="all")
    ap.add_argument("--stage", choices=["quantize", "evaluate", "both"], default="both")
    ap.add_argument("--output", type=Path, default=Path("runs"))
    args = ap.parse_args()
    os.environ["WHISPER_CHECKPOINT"] = args.model + ".pt"
    os.environ["WHISPER_RUNS"] = str(args.output / args.model)
    import reproduce_asr
    import wio
    from cdsolve import fastkernel

    import whisper

    root = wio.out
    checkpoint = Path(os.environ["WHISPER_CHECKPOINT"])
    if not checkpoint.is_file():
        ap.error(f"Missing official multilingual checkpoint {checkpoint}")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != whisper._MODELS[args.model].split("/")[-2]:
        ap.error("Checkpoint does not match the upstream SHA-256")
    jobs = list(RECIPES) if args.method == "all" else [args.method]
    if not wio.t.cuda.is_available():
        ap.error("Calibration and evaluation require CUDA")
    if args.stage != "evaluate":
        if not Path("train_audio.pt").exists():
            ap.error("Run data.py dev-clean and select_asr.py first")
        plan = json.loads(Path("plan.json").read_text())["train"]
        if sorted(plan) != sorted(wio.index("train")[1]):
            raise ValueError("Calibration IDs do not match")
        signature = dict(
            teacher=digest,
            calibration=hashlib.sha256(Path("train_audio.pt").read_bytes()).hexdigest(),
            index=hashlib.sha256(Path("train_audio.json").read_bytes()).hexdigest(),
            recipes=hashlib.sha256(
                Path(__file__).with_name("recipes.json").read_bytes()
            ).hexdigest(),
        )
        stamp = root / "inputs.json"
        if stamp.exists() and json.loads(stamp.read_text()) != signature:
            ap.error("Inputs changed. Use a fresh --output directory")
        if not stamp.exists() and any(root.iterdir()):
            ap.error("Choose an empty output directory")
        stamp.write_text(json.dumps(signature, indent=2))
        wio.main("fp", "train")
        if any(k.startswith("full") for k in jobs):
            fastkernel()
        for tag in jobs:
            if any(root.glob(tag + "*.npz")):
                ap.error(
                    f"{tag} already exists. Evaluate it or choose a fresh --output"
                )
            wio.t.cuda.empty_cache()
            start = wio.now()
            reproduce_asr.run(RECIPES[tag], tag)
            seconds = wio.now() - start
            peak = max(
                json.loads(p.read_text())["peak"] for p in root.glob(tag + "*.fit")
            )
            info = dict(seconds=seconds, peak_allocated_bytes=peak, recipe=RECIPES[tag])
            print(tag, info)
            (root / (tag + ".timing")).write_text(json.dumps(info))
    if args.stage != "quantize":
        for tag in ["fp", *jobs]:
            for split in ["test-clean", "test-other"]:
                wio.main(tag, split)


if __name__ == "__main__":
    main()
