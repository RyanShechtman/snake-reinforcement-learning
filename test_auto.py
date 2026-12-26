"""Offline calibration and holdout checks. Never opens browser tabs."""
import json
import subprocess
import unittest

from auto_study import ARCHIVE, SITES, FRESH, FINAL, EXTRA, audit, summarize
from snake_player import ROOT, model


class AutoTests(unittest.TestCase):
    def test_motion_and_wrap(self):
        for name, options, targets, moves in [
                ("blind", dict(fixedEdges=True), 141, 15686),
                ("after_wrap", {}, 147, 16129),
                ("confirm_wrap", dict(first=2320000), 144, 15343)]:
            with self.subTest(name=name):
                raw = subprocess.check_output(["node", "transfer/blind.cjs"], cwd=ROOT,
                                              input=json.dumps(dict(**model(), **options)), text=True)
                rows = json.loads(raw)
                self.assertEqual(rows, json.loads((ROOT / "transfer" / (name + ".json")).read_text()))
                self.assertEqual(len(rows), 160)
                self.assertEqual(sum(r["stop"] == "target" for r in rows), targets)
                self.assertEqual(sum(r["steps"] for r in rows), moves)
                self.assertTrue(all(r["stop"] != "mismatch" for r in rows))

    def test_public_archive(self):
        first = []
        for name, sites in [("first_attempts", SITES), ("fresh", FRESH),
                            ("final_sites", FINAL), ("extra", EXTRA)]:
            first.extend(audit(ARCHIVE.parent / name, sites))
        self.assertEqual(len({r[0] for r in first}), 20)
        self.assertEqual(summarize(first), dict(attempts=20, initialized=3, moved=2, ate=1, target=0))
        for folder in ("recheck", "revised"):
            rows = audit(ARCHIVE.parent / folder)
            self.assertEqual(sum(r[1] == "target" for r in rows), 1)

    def test_auto_trace(self):
        for name in ["auto-wasm-1", "auto-tiles-1", "auto-button", "auto-glow", "auto-countdown"]:
            log = json.loads((ROOT/"transfer"/"runs"/(name+".json")).read_text())
            result = subprocess.check_output(["node", "transfer/verify_pixels.cjs"], cwd=ROOT,
                                             input=json.dumps(dict(log=log, **model())), text=True)
            self.assertIn("Verified", result)
            if name == "auto-wasm-1":
                self.assertEqual(log["delayAt"], 0)
                self.assertEqual(log["crop"], [2, 50, 764, 382])


if __name__ == "__main__":
    unittest.main()
