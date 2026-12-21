"""Map private clip names to the fixed public inventory and export the 10% library. No model inference."""

import argparse
import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent


def digest(name):
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


def read_ids(base=BASE):
    cfg = json.loads((base / "split.json").read_text())

    def get(file):
        data = (base / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != cfg["checksums"][file]:
            raise ValueError(file + " changed")
        keys = data.decode("ascii").splitlines()
        if len(keys) != len(set(keys)) or any(
            len(bytes.fromhex(k)) != 32 for k in keys
        ):
            raise ValueError(file + " malformed")
        return set(keys)

    ev, rest = get("eval10.txt"), get("remaining90.txt")
    if (
        len(ev) != cfg["eval_count"]
        or len(rest) != cfg["complement_count"]
        or ev & rest
        or len(ev | rest) != cfg["total"]
    ):
        raise ValueError("Split inconsistency")
    return ev, rest


def load(p):
    import torch

    data = torch.load(str(p), mmap=True, map_location="cpu", weights_only=True)
    ref = data["ref"]
    names = data["names"]
    starts = data["starts"]
    lengths = data["lengths"]
    if ref.dtype != torch.float16 or ref.ndim != 2 or ref.size(1) != 71:
        raise ValueError("Expected FP16 [frames,71]")
    j = 0
    for a, n in zip(starts, lengths, strict=True):
        if a != j or n < 2:
            raise ValueError("Invalid frame bounds")
        j += n
    if len(names) != len(starts) or j != len(ref):
        raise ValueError("Bad library")
    return data


def materialize(source, out, base=BASE):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    ev, rest = read_ids(base)
    data = load(source)
    ids = list(map(digest, data["names"]))
    if len(ids) != len(ev) + len(rest) or set(ids) != ev | rest:
        raise ValueError(
            "Source must match the complete MetaCircle 129487-clip inventory. Refusing a partial or reordered-by-count substitute."
        )
    sel = [i for i, k in enumerate(ids) if k in ev]
    remain = [i for i, k in enumerate(ids) if k in rest]
    lengths = [data["lengths"][i] for i in sel]
    names = [data["names"][i] for i in sel]
    out.mkdir(parents=True, exist_ok=True)
    target = out / "bones_seed_eval10.pt"
    if target.resolve() == source.resolve():
        raise ValueError("Source and destination must differ")
    import tempfile

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        ref = torch.from_file(
            str(tmp / "scratch"),
            shared=True,
            size=sum(lengths) * 71,
            dtype=torch.float16,
        ).reshape(-1, 71)
        starts = []
        j = 0
        for i, n in zip(sel, lengths, strict=True):
            a = data["starts"][i]
            starts.append(j)
            ref[j : j + n].copy_(data["ref"][a : a + n])
            j += n
        for b in ref.split(65536):
            if not torch.isfinite(b).all():
                raise ValueError("Invalid motion values")
        staged = tmp / "part.pt"
        torch.save(dict(ref=ref, names=names, starts=starts, lengths=lengths), staged)
        check = load(staged)
        assert (
            check["names"] == names
            and check["lengths"] == lengths
            and torch.equal(ref, check["ref"])
        )
        np.savez(
            tmp / "indices.npz",
            eval10=np.array(sel, dtype=np.int64),
            remaining90=np.array(remain, dtype=np.int64),
        )
        os.replace(tmp / "indices.npz", out / "indices.npz")
        os.replace(staged, target)
        print("Verified", len(names), "clips,", j, "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, default=BASE.parent / "library")
    args = parser.parse_args()
    if args.source is not None:
        materialize(args.source, args.out)
    else:
        print("Verified disjoint ID manifests:", *[len(x) for x in read_ids()])
