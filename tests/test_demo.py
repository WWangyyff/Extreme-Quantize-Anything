"""Smoke tests for the offline demos. No browser, weights or ML environment needed."""

import json
import subprocess
import sys
import tempfile
import unittest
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
            self.assertEqual(html.count("data:video/mp4;base64,"), 1)
            self.assertEqual(html.count("data:image/webp;base64,"), 26)
        for name in ("motion", "depth"):
            image = DOCS / "media" / (name + ".webp")
            header = image.read_bytes()[:64]
            self.assertEqual(header[8:12], b"WEBP")
            if name == "motion":
                self.assertIn(b"ANIM", header)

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
