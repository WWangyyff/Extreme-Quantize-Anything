"""Stage the small runtime subset from two user-provided pinned checkouts."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path


def prepare(meta, uni):
    roots = dict(meta=meta, uni=uni)
    here = Path(__file__).resolve().parent
    dest = here / "external"
    if dest.exists():
        raise FileExistsError("Move external/ before staging a different runtime")
    manifest = json.loads((here / "sources.json").read_text())
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        staging = Path(tmp) / "runtime"
        for target, (repo, src, expected) in manifest.items():
            contents = (roots[repo] / src).read_bytes()
            if hashlib.sha256(contents).hexdigest() != expected:
                raise ValueError("Source revision mismatch: " + src)
            output = staging / target
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(contents)
        for pkg in staging.rglob("*"):
            if pkg.is_dir():
                (pkg / "__init__.py").touch()
        staging.rename(dest)
    print("Verified", len(manifest), "files for local use only.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("meta", type=Path)
    ap.add_argument("uni", type=Path)
    args = ap.parse_args()
    prepare(args.meta, args.uni)
