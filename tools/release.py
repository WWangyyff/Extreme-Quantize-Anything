"""Export a source-only ZIP from reviewed tracked files. Run after git add."""

from pathlib import Path
from subprocess import check_output
from zipfile import ZipFile, ZIP_DEFLATED
import argparse
import re

ROOT = Path(__file__).resolve().parents[1]
TEXT = {".py", ".cu", ".md", ".csv", ".svg", ".toml", ".json", ".sh", ".in", ".txt"}
FORBIDDEN = {
    "data",
    "library",
    "clips",
    "external",
    "runs",
    "weights",
    "artifacts",
    "checkpoints",
    "Depth-Anything-V2-main",
}
ALLOWED_JSON = {
    "depth_anything_v2/recipes.json",
    "whisper/recipes.json",
    "whisper/small_costs.json",
    "supermimic/transformer/sources.json",
    "supermimic/vibed/g1quant/motions.json",
    "supermimic/vibed/g1quant/starts.json",
    "supermimic/vibed/benchmarks/models.json",
}
SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:hf_|ghp_|github_pat_)[A-Za-z0-9_]{18,}|root@\d+\.|/[U]sers/[^/]+/|/[r]oot/"
)


def export(dest):
    entries = (
        check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT)
        .decode()
        .split("\x00")
    )
    files = {}
    for entry in filter(None, entries):
        meta, name = entry.split("\t", 1)
        mode, oid, stage = meta.split()
        p = Path(name)
        if (
            mode not in ("100644", "100755")
            or stage != "0"
            or p.is_absolute()
            or ".." in p.parts
            or FORBIDDEN.intersection(p.parts)
        ):
            raise ValueError("Unexpected path or index entry " + name)
        if p.name not in (".gitignore", "LICENSE") and p.suffix not in TEXT:
            raise ValueError(name)
        if p.suffix == ".json" and name not in ALLOWED_JSON:
            raise ValueError(name)
        if p.suffix == ".csv" and p.name != "results.csv":
            raise ValueError(name)
        if p.suffix == ".txt" and p.name not in (
            "requirements.txt",
            "calibration.txt",
            "Brevitas.txt",
        ):
            raise ValueError(name)
        data = check_output(["git", "cat-file", "blob", oid], cwd=ROOT)
        if (
            len(data) > 512 * 1024
            or b"\x00" in data
            or SECRET.search(data.decode("utf8"))
        ):
            raise ValueError("Review " + name)
        files[name] = data
    if not {"README.md", "LICENSE", "REFERENCES.md"} <= files.keys():
        raise ValueError("Missing root documentation")
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as out:
        for name, data in sorted(files.items()):
            out.writestr("Extreme-Quantize-Anything/" + name, data)
    print(dest, len(files), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    export(parser.parse_args().destination)
