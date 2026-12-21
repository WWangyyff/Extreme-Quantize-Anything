"""Prepare COCO, quantize the ViT-S encoder, or evaluate packed outputs on DA-2K."""

import argparse
import json
import zipfile
from pathlib import Path

RECIPES = json.loads(Path(__file__).with_name("recipes.json").read_text())


def prepare(src):
    files = Path(__file__).with_name("calibration.txt").read_text().splitlines()
    if len(set(files)) != 256:
        raise ValueError("Expected 256 unique filenames")
    target = Path("cal256.zip")
    if target.exists():
        raise FileExistsError(target)
    with zipfile.ZipFile(src) as z:
        if not set(files) <= set(z.namelist()):
            raise ValueError("Use the COCO val2017.zip archive")
        with zipfile.ZipFile(target, "x") as out:
            for name in files:
                out.writestr(name, z.read(name))


def final(tag):
    out = tag + ("_raw" if RECIPES[tag]["solver"] in ("qonly", "paper") else "")
    return out + ("_u8_s8" if RECIPES[tag]["bits"] == 3 else "")


def quantize(tag):
    import engine as e
    from compact import repackage
    from compactscale import squeeze

    p = e.Plan(**dict(RECIPES[tag], tag=tag))
    if (e.base / (tag + ".json")).exists() or e.outfile(final(tag)).exists():
        raise FileExistsError("Output exists for " + tag)
    with e.t.inference_mode():
        e.t.manual_seed(0)
        exp = e.Experiment()
        exp.teacher = e.load("fp")
        exp.init = e.load("fp").half().float()
        exp.images = e.picset("cal256.zip")
        assert len(exp.images) == e.N
        exp.idxs = e.t.stack([e.t.randperm(1369) + 1 for _ in range(e.N)]).cuda()
        if p.solver == "paper":
            from paper_depth import one

            one(exp, p)
        else:
            if p.solver == "qonly":
                from flex import remember_bias

                remember_bias(exp.teacher)
            exp.run(p)
        if p.bits == 3:
            raw = tag + ("_raw" if p.solver in ("qonly", "paper") else "")
            squeeze(repackage(raw, "u8"))
        print("Packed", e.outfile(final(tag)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare").add_argument("coco_zip", type=Path)
    for stage in ["quantize", "evaluate"]:
        sub.add_parser(stage).add_argument(
            "methods",
            nargs="+",
            choices=list(RECIPES) + (["fp"] if stage == "evaluate" else []),
        )
    args = ap.parse_args()
    if args.stage == "prepare":
        return prepare(args.coco_zip)
    Path("runs").mkdir(exist_ok=True)
    if args.stage == "quantize":
        for method in args.methods:
            quantize(method)
    else:
        from evalset import benchset

        for method in args.methods:
            benchset(["fp" if method == "fp" else final(method)])


if __name__ == "__main__":
    main()
