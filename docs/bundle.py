"""Produce a self-contained offline demo. Only Python's standard library is needed."""

import argparse
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def uri(path):
    mime = {".webp": "image/webp", ".mp4": "video/mp4"}[path.suffix]
    return (
        "data:"
        + mime
        + ";base64,"
        + base64.b64encode(path.read_bytes()).decode("ascii")
    )


def bundle(target, *, custom=None, stem=None):
    page = (HERE / "index.html").read_text(encoding="utf-8")
    style = (HERE / "style.css").read_text(encoding="utf-8")
    page = page.replace(
        '<link rel="stylesheet" href="style.css">', "<style>" + style + "</style>"
    )
    movies = ("cover.webp", "g1.mp4", "transformer.webp", "transformer.mp4")
    if custom is None:
        media = HERE / "media"
        keys = ("dog", "tokyo", "cat", "river", "city")
        for filename in movies:
            page = page.replace("media/" + filename, uri(media / filename))
        page = page.replace(
            'href="downloads/', 'href="https://wwangyyff.github.io/Extreme-Quantize-Anything/downloads/'
        )
        data = (HERE / "samples.js").read_text(encoding="utf-8")
    else:
        if not stem or not stem.isascii() or not stem.isalnum():
            raise ValueError("Unexpected scene name")
        media, keys = custom, (stem,)
        page = page.replace("<nav ", "<nav hidden ")
        for filename in movies:
            attr = "poster" if filename.endswith(".webp") else "src"
            page = page.replace(f'{attr}="media/{filename}"', "")
        page = page.replace(
            "Extreme Quantize Anything · Demos", "Depth Anything V2 · Compare"
        )
        data = "window.localDepth = " + json.dumps(keys) + ";"
    assets = {}
    for key in keys:
        for suffix in ("rgb", "fp", "int3", "int2", "ternary"):
            filename = f"{key}-{suffix}.webp"
            assets[filename] = uri(media / filename)
    data += "\nwindow.embedded = " + json.dumps(assets) + ";"
    page = page.replace(
        '<script src="samples.js"></script>', "<script>" + data + "</script>"
    )
    page = page.replace(
        '<script src="app.js"></script>',
        "<script>" + (HERE / "app.js").read_text(encoding="utf-8") + "</script>",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    print("Offline demo", target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path, nargs="?", default=Path("runs/eqa-demo.html"))
    args = p.parse_args()
    if (
        args.target.suffix.lower() != ".html"
        or args.target.resolve() == (HERE / "index.html").resolve()
    ):
        p.error("Choose an HTML output separate from the template")
    bundle(args.target)
