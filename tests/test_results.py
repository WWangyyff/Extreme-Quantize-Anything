"""Check the published aggregates without training, weights or optional dependencies."""

import csv
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def results(model):
    with (ROOT / model / "results.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Reports(unittest.TestCase):
    def test_vibed(self):
        rows = results("supermimic/vibed")
        self.assertEqual(len(rows), 16)
        teachers = {
            r["seconds"]: float(r["mean_return"]) for r in rows if r["method"] == "fp"
        }
        for r in rows:
            passed = int(r["pass1"]) + int(r["pass2"] or 0)
            n = int(r["starts"]) * int(r["repeats"])
            self.assertAlmostEqual(100 * passed / n, float(r["success_pct"]))
            self.assertAlmostEqual(
                100 * float(r["mean_return"]) / teachers[r["seconds"]],
                float(r["retained_pct"]),
            )
        scores = {
            r["method"]: float(r["success_pct"]) for r in rows if r["seconds"] == "60"
        }
        self.assertEqual(round(scores["int2"] - scores["plain2"], 2), 9.34)
        self.assertEqual(round(scores["geod"], 2), 98.83)

    def test_transformer(self):
        rows = {r["method"]: r for r in results("supermimic/transformer")}
        self.assertEqual(set(rows), {"fp", "int3", "int2", "geod", "qtri"})
        for r in rows.values():
            self.assertEqual(int(r["clips"]), 12949)
            self.assertAlmostEqual(
                100 * (1 - int(r["failed"]) / 12949), float(r["success_pct"])
            )
        self.assertEqual(rows["qtri"]["bytes"], rows["geod"]["bytes"])
        self.assertEqual(int(rows["qtri"]["failed"]) - int(rows["geod"]["failed"]), 21)

    def test_depth(self):
        rows = {r["method"]: r for r in results("depth_anything_v2")}
        recipes = json.loads((ROOT / "depth_anything_v2/recipes.json").read_text())
        self.assertEqual(set(rows), set(recipes) | {"fp"})
        self.assertEqual(
            len(
                set(
                    (ROOT / "depth_anything_v2/calibration.txt")
                    .read_text()
                    .splitlines()
                )
            ),
            256,
        )
        for r in rows.values():
            self.assertEqual(int(r["pairs"]), 2068)
            self.assertAlmostEqual(
                100 * int(r["correct"]) / 2068, float(r["accuracy_pct"])
            )
        for left, right in [
            ("spectral3", "full3"),
            ("q2", "full2"),
            ("qtri", "full_ternary"),
        ]:
            self.assertEqual(rows[left]["bytes"], rows[right]["bytes"])
        self.assertEqual(
            int(rows["full3"]["correct"]) - int(rows["spectral3"]["correct"]), 28
        )

    def test_whisper(self):
        rows = results("whisper")
        self.assertEqual(len(rows), 30)
        scores = {}
        for r in rows:
            errors = sum(int(r[k]) for k in ("sub", "delete", "insert"))
            self.assertAlmostEqual(errors * 100 / int(r["words"]), float(r["wer"]))
            self.assertEqual(
                int(r["utterances"]),
                {"test-clean": 2620, "test-other": 2939}[r["split"]],
            )
            scores[r["model"], r["split"], r["method"]] = errors
        self.assertEqual(len(scores), 30)
        for model in ("tiny", "base", "small"):
            for split in ("test-clean", "test-other"):
                for g in ("16", "64"):
                    self.assertLess(
                        scores[model, split, "full" + g], scores[model, split, "q" + g]
                    )

    def test_bilingual_guides(self):
        guides = [
            ROOT,
            ROOT / "supermimic",
            ROOT / "supermimic/vibed",
            ROOT / "supermimic/transformer",
            ROOT / "depth_anything_v2",
            ROOT / "whisper",
        ]
        paths = [folder / "README_zh.md" for folder in guides]
        for zh_path in paths:
            d = zh_path.parent
            with self.subTest(folder=d.relative_to(ROOT)):
                en = (d / "README.md").read_text(encoding="utf-8")
                zh = zh_path.read_text(encoding="utf-8")
                self.assertIn("[简体中文](README_zh.md)", en)
                self.assertIn("[English](README.md)", zh)
                if d not in (ROOT, ROOT / "supermimic"):
                    self.assertTrue((d / "requirements.txt").is_file())
                for guide, filename in [(en, "README.md"), (zh, "README_zh.md")]:
                    for link in re.findall(r"\]\(([^)]+)\)", guide):
                        if link.startswith(("http://", "https://", "#")):
                            continue
                        local = link.split("#")[0]
                        self.assertTrue((d / local).exists(), local)
                        if "/README" in local:
                            self.assertEqual(Path(local).name, filename)

                def examples(guide):
                    return re.findall(r"```(?:bash|python)\n(.*?)\n```", guide, re.S)

                self.assertEqual(examples(en), examples(zh))

                def measurements(guide):
                    tables = re.findall(r"(?:^\|.*\n)+", guide + "\n", re.M)
                    return [
                        [
                            [
                                re.findall(r"[+−-]?\d+(?:[.,]\d+)*[%×]?", cell)
                                for cell in line.split("|")[1:-1]
                            ]
                            for line in table.splitlines()[2:]
                            if re.search(r"\d+\.\d+|\d+%", line)
                        ]
                        for table in tables
                    ]

                self.assertEqual(measurements(en), measurements(zh))
