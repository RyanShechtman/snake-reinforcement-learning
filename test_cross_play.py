"""Regression checks for independent engines and the shared policy interface."""
import json
import subprocess
import unittest

import cross_play
from build_replay import trace, engine_data


class CrossPlayTests(unittest.TestCase):
    def test_audit(self):
        data = json.loads(cross_play.ARCHIVE.read_text())
        rows = cross_play.audit(data)
        self.assertEqual(len(rows), 400)
        self.assertEqual(sum(r["steps"] for r in rows), 1_624_107)
        self.assertEqual(sum(r["stop"] == "invalid_reset" for r in rows), 21)
        self.assertEqual(sum(r["stop"] == "filled" for r in rows), 119)
        self.assertEqual(sum(r["stop"] == "target" for r in rows), 141)
        self.assertEqual(sum(r["score"] >= 100 for r in rows), 375)
        rows[-1]["crossings"] = 1
        with self.assertRaisesRegex(ValueError, "solid wall"):
            cross_play.audit(data)

    def test_offline_viewer(self):
        replay = trace(0, "engines")
        self.assertEqual(len(replay["crossings"]), 224)
        self.assertEqual(len(replay["growth"]), 224)
        left, right = replay["games"]
        self.assertEqual([left["frames"][-1]["len"], right["frames"][-1]["len"]], [225, 224])
        self.assertEqual([left["summary"]["steps"], replay["last"]], [3365, 6045])

    def test_upstream_engines(self):
        config = cross_play.read_model(cross_play.DEFAULT_NEURAL)
        subprocess.run(["node", "transfer/test_engines.cjs"], text=True, check=True,
                       input=json.dumps(config), cwd=cross_play.ROOT)
        self.assertEqual(cross_play.recording(), json.loads(engine_data()))


if __name__ == "__main__":
    unittest.main()
