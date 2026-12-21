"""Smoke tests for the offline demos. No browser, weights or ML environment needed."""

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class Demo(unittest.TestCase):
    def test_offline_report(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "offline.html"
            subprocess.run(
                [sys.executable, str(DOCS / "bundle.py"), str(path)],
                cwd=d,
                check=True,
                capture_output=True,
            )
            html = path.read_text(encoding="utf-8")
            self.assertNotIn("<script src=", html)
            self.assertNotIn('href="style.css"', html)
            self.assertEqual(html.count("data:video/mp4;base64,"), 2)
            self.assertEqual(html.count("data:image/webp;base64,"), 27)
        for name in ("motion", "depth"):
            image = DOCS / "media" / (name + ".webp")
            header = image.read_bytes()[:64]
            self.assertEqual(header[8:12], b"WEBP")
            if name == "motion":
                self.assertIn(b"ANIM", header)

    def test_transformer_release(self):
        package = DOCS / "downloads/supermimic-g1-bones-int3-g64.zip"
        with zipfile.ZipFile(package) as z:
            self.assertCountEqual(
                z.namelist(), ["int3.npz", "int3.json", "README.md", "LICENSE", "NOTICE"]
            )
            weights = z.read("int3.npz")
            meta = json.loads(z.read("int3.json"))
        digest = "02f54a1f8d16f164a3ca7fd3e708f672646891959c43b451c5436e4af0c2f770"
        self.assertEqual(hashlib.sha256(weights).hexdigest(), digest)
        self.assertEqual(meta["sha256"], digest)
        self.assertEqual(meta["spec"]["schema"], "supermimic.policy.token_dag.v1")
        with (ROOT / "supermimic/transformer/results.csv").open() as stream:
            rows = {r["method"]: r for r in csv.DictReader(stream)}
        fp, q = rows["fp"], rows["int3"]
        self.assertEqual(len(weights), int(q["bytes"]))
        ratio = float(q["mean_return"]) / float(fp["mean_return"])
        page = (DOCS / "index.html").read_text(encoding="utf-8")
        self.assertIn(f'{ratio:.2%}', page)
        self.assertIn(f'href="{package.relative_to(DOCS).as_posix()}"', page)

    def test_replay_and_transcripts(self):
        raw = (DOCS / "samples.js").read_text(encoding="utf-8")
        heights, clips = raw.split("const heightCM = ")[1].split(
            ";\nconst speechSamples = "
        )
        traces = json.loads(heights)
        self.assertEqual([len(row) for row in traces], [23 * 25] * 4)
        self.assertEqual(len(set(traces[-1][474:])), 1)
        samples = json.loads(clips.strip().removesuffix(";"))
        self.assertEqual(len(samples), 4)
        for row in samples:
            self.assertEqual(len(row["wave"]), 144)
            self.assertEqual(len(row["pred"]), 3)
            self.assertEqual(len(row["edits"]), 3)
        self.assertEqual(samples[1]["edits"], [0, 0, 1])
        self.assertNotIn(" yet ", samples[1]["pred"][2])
