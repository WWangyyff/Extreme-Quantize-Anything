"""Stream the licensed G1 archive through Uni-SuperMimic d78a5e2 on CPU. Keep only official clip IDs."""

import concurrent.futures as cf
import importlib.util
import multiprocessing as mp
import os
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

for k in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[k] = "1"
import numpy as np
from split.materialize import digest, load, materialize, read_ids

here = Path(__file__).resolve().parent
mesh = here / "data/g1_description/meshes"


def module(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


def init(uni):
    global mod, model
    import mujoco

    module(
        "unisupermimic.tasks.motion_tracking.g1.supermimic.robot",
        uni / "tasks/motion_tracking/g1/supermimic/robot.py",
    )
    mod = module("pinned_bones", uni / "data/boneseed.py")
    xml = (
        (uni / "assets/robots/g1/supermimic.xml")
        .read_text()
        .replace('meshdir="assets"', f'meshdir="{mesh.resolve()}"')
    )
    model = mujoco.MjModel.from_xml_string(xml)
    assert [model.joint(i).name for i in range(1, model.njnt)] == mod.G1_JOINT_NAMES


def convert(job):
    key, content, dst = job
    with tempfile.TemporaryDirectory(dir=dst.parent) as td:
        csv = Path(td) / "data.csv"
        npz = Path(td) / "data.npz"
        csv.write_bytes(content)
        mod.convert_csv_to_npz(csv, npz, 120.0, 50.0, model=model)
        a = mod._read_npz_reference(npz).astype(np.float16)
        if a.shape[1] != 71 or not np.isfinite(a).all():
            raise ValueError(key)
        np.save(Path(td) / "out.npy", a, allow_pickle=False)
        os.replace(Path(td) / "out.npy", dst)


def build(archive, work, workers=4, base=here / "split"):
    ev, rest = read_ids(base)
    wanted = ev | rest
    cache = work / "clips"
    cache.mkdir(parents=True, exist_ok=True)
    names = {}
    pending = set()
    uni = Path(os.environ["UNI_CHECKOUT"]).resolve() / "src/unisupermimic"
    with (
        cf.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=init,
            initargs=(uni,),
        ) as pool,
        tarfile.open(archive, mode="r|gz", bufsize=2**20) as f,
    ):
        for m in f:
            if not m.isfile() or not m.name.endswith(".csv"):
                continue
            name = PurePosixPath(m.name).stem
            key = digest(name)
            if key not in wanted:
                continue
            if name in names or m.size > 512 * 2**20:
                raise ValueError("Duplicate or oversized clip")
            names[name] = key
            dst = cache / (key + ".npy")
            if dst.exists():
                continue
            while len(pending) >= 2 * workers:
                done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                for task in done:
                    task.result()
            payload = f.extractfile(m).read()
            pending.add(pool.submit(convert, (key, payload, dst)))
            if len(names) % 1000 == 0:
                print(len(names), "matched", flush=True)
        for task in pending:
            task.result()
    if set(names.values()) != wanted:
        raise ValueError(
            "Archive missing %d required motions" % len(wanted - set(names.values()))
        )
    print("All matching clips converted", len(names), flush=True)
    import torch

    torch.set_num_threads(1)
    dest = work / "library"
    dest.mkdir(exist_ok=True)
    keys = sorted(names, key=lambda n: n + ".npz")
    files = [cache / (names[n] + ".npy") for n in keys]
    lengths = [len(np.load(file, mmap_mode="r", allow_pickle=False)) for file in files]
    target = dest / "bones_seed_compact.pt"
    with tempfile.TemporaryDirectory(dir=dest) as td:
        td = Path(td)
        ref = torch.from_file(
            str(td / "mapped"), shared=True, size=sum(lengths) * 71, dtype=torch.float16
        ).view(-1, 71)
        j = 0
        starts = []
        for file, n in zip(files, lengths, strict=True):
            a = np.load(file, allow_pickle=False)
            if a.shape != (n, 71) or a.dtype != np.float16 or not np.isfinite(a).all():
                raise ValueError("Bad packed reference")
            starts.append(j)
            ref[j : j + n].copy_(torch.from_numpy(a))
            j += n
        torch.save(
            dict(ref=ref, names=keys, starts=starts, lengths=lengths), td / "full.pt"
        )
        tmp = load(td / "full.pt")
        assert tmp["names"] == keys and torch.equal(tmp["ref"], ref)
        os.replace(td / "full.pt", target)
    materialize(target, dest, base=base)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("uni_checkout", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.environ["UNI_CHECKOUT"] = str(args.uni_checkout)
    if (here / "library/bones_seed_compact.pt").exists():
        parser.error("Library already exists")
    build(args.archive, here, args.workers)
