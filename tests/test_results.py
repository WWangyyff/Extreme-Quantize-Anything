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

    def test_arm_cpu(self):
        rows = results("supermimic/cpu")

        def read(file):
            with (ROOT / "supermimic/cpu" / file).open() as f:
                return list(csv.DictReader(f))

        times, spaced = read("trials.csv"), read("paced.csv")
        self.assertEqual(len(rows), 14)
        self.assertEqual(len(times), 126)
        self.assertEqual(len(spaced), 12)
        for actor in ("transformer", "vibed"):
            engines = {r["engine"]: r for r in rows if r["actor"] == actor}
            self.assertEqual(len(engines), 7)
            ref = engines["torch"]
            for key, r in engines.items():
                select = [
                    v for v in times if v["actor"] == actor and v["engine"] == key
                ]
                self.assertEqual(sum(int(v["n"]) for v in select), int(r["timed"]))
                self.assertAlmostEqual(
                    float(ref["median_us"]) / float(r["median_us"]),
                    float(r["speedup_vs_torch"]),
                    delta=0.0001,
                )
                self.assertEqual(
                    int(r["passed"]) - int(ref["passed"]),
                    int(r["wins"]) - int(r["losses"]),
                )
                if key != "teacher":
                    self.assertEqual(r["source_sha256"], ref["source_sha256"])
            for field in ("action_rmse", "action_max_abs", "passed"):
                self.assertEqual(engines["packed"][field], engines["group"][field])
            for r in spaced:
                if r["actor"] == actor:
                    self.assertEqual(int(r["n"]), 2 * int(ref["inputs"]))
                    t = [
                        float(r[k]) for k in ("median_us", "p95_us", "p99_us", "max_us")
                    ]
                    self.assertEqual(sorted(t), t)

    def test_depth_cpu(self):
        rows = {r["engine"]: r for r in results("depth_anything_v2/cpu")}
        with (ROOT / "depth_anything_v2/cpu/trials.csv").open() as f:
            times = list(csv.DictReader(f))
        self.assertEqual(set(rows), {"torch", "teacher", "sdpa", "float", "row"})
        ref = rows["torch"]
        for key, row in rows.items():
            trials = [r for r in times if r["engine"] == key]
            self.assertEqual(len(trials), 3)
            self.assertEqual(sum(int(r["n"]) for r in trials), 72)
            for measure in ("total_ms", "model_ms"):
                self.assertAlmostEqual(
                    sorted(float(r[measure]) for r in trials)[1], float(row[measure])
                )
            for trial in trials:
                self.assertAlmostEqual(
                    sum(float(trial[k]) for k in ("prep_ms", "model_ms", "resize_ms")),
                    float(trial["total_ms"]),
                )
            self.assertAlmostEqual(
                float(ref["total_ms"]) / float(row["total_ms"]),
                float(row["speedup_vs_torch"]),
            )
            if key in ("teacher", "sdpa"):
                self.assertFalse(row["correct"])
                continue
            self.assertEqual(int(row["pairs"]), 2068)
            self.assertAlmostEqual(
                100 * int(row["correct"]) / 2068, float(row["accuracy_pct"])
            )
            self.assertEqual(
                int(row["correct"]) - int(ref["correct"]),
                int(row["wins"]) - int(row["losses"]),
            )
        self.assertLess(float(rows["float"]["max_relative_l2"]), 1e-4)

    def test_tiny_cpu(self):
        def read(file):
            with (ROOT / "whisper/cpu" / file).open() as f:
                return {r["method"]: r for r in csv.DictReader(f)}

        a, b, pooled = (
            read("summary.csv"),
            read("extra/summary.csv"),
            read("pooled.csv"),
        )
        self.assertEqual(set(a), set(b))
        self.assertEqual(set(a), set(pooled))
        for k, r in pooled.items():
            for f in ("words", "errors", "n"):
                self.assertEqual(int(r[f]), int(a[k][f]) + int(b[k][f]))
            self.assertAlmostEqual(
                float(r["wer"]), 100 * int(r["errors"]) / int(r["words"]), delta=0.00051
            )
            self.assertAlmostEqual(
                float(r["ms"]),
                0.25 * float(a[k]["ms"]) + 0.75 * float(b[k]["ms"]),
                delta=0.00051,
            )

    def test_bilingual_guides(self):
        guides = [
            ROOT,
            ROOT / "supermimic",
            ROOT / "supermimic/cpu",
            ROOT / "whisper/cpu",
            ROOT / "supermimic/vibed",
            ROOT / "supermimic/transformer",
            ROOT / "depth_anything_v2",
            ROOT / "depth_anything_v2/cpu",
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
                    return re.findall(
                        r"```(?:bash|python)\n(.*?)\n```", guide, re.DOTALL
                    )

                self.assertEqual(examples(en), examples(zh))

                def measurements(guide):
                    tables = re.findall(r"(?:^\|.*\n)+", guide + "\n", re.MULTILINE)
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
