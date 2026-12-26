"""Portable regression tests for published results and interactive examples."""
import json
from pathlib import Path
import unittest
import demo

from build_replay import trace
from portable_benchmark import read_model
from review import combined
from window_study import ROOT, check_weights, checkpoints


class ReviewTests(unittest.TestCase):
    def test_packaged_demos(self):
        for flags, path in [
            ([], demo.DEFAULT_NEURAL), (["--neural"], demo.DEFAULT_NEURAL),
            (["--fast"], demo.FAST_NEURAL), (["--forage"], demo.DEFAULT_FORAGE),
            (["--route"], demo.DEFAULT_STUDENT),
            (["--dqn"], demo.DEFAULT_DQN / "baseline_3500.pth"),
        ]:
            with self.subTest(flags=flags):
                self.assertEqual(demo.parse_args(flags).path, path)

    def test_headline(self):
        report = combined()
        current = report["policies"]["current"]
        self.assertEqual((current["wins"], current["games"]), (5457, 6000))
        self.assertEqual(current["last_three_losses"], 199)
        self.assertEqual(report["paired"]["gained"], 196)
        self.assertEqual(report["paired"]["lost"], 132)

    def test_window_is_only_change(self):
        w = {k: read_model(p)["weights"] for k, p in checkpoints(ROOT).items()}
        check_weights(w)
        w["new8"] = (w["new8"][0]+1,) + w["new8"][1:]
        with self.assertRaises(ValueError):
            check_weights(w)

    def test_examples(self):
        cases = (("current", Path("runs_prevent/test"), ("parent", "17"), (1650387, 1650086)),
                 ("window", ROOT, ("new8", "new12"), (1800038, 1800031)))
        for mode, root, names, seeds in cases:
            logs = []
            for name in names:
                rows = (root/name/"games.jsonl").read_text().splitlines()
                logs.append({r["seed"]: r for r in map(json.loads, rows)})
            for winner, seed in zip((1, 0), seeds):
                with self.subTest(mode=mode, seed=seed):
                    replay = trace(seed, mode)
                    games, split = replay["games"], replay["split"]
                    self.assertGreaterEqual(split, 0)
                    self.assertEqual(games[winner]["summary"]["outcome"], "win")
                    self.assertNotEqual(games[1-winner]["summary"]["outcome"], "win")
                    self.assertEqual(games[0]["path"][:split+3], games[1]["path"][:split+3])
                    for game, log in zip(games, logs):
                        for key in ("score", "steps", "outcome", "max_stall", "direct", "steps_to_50"):
                            self.assertEqual(game["summary"][key], log[seed][key])
                    if seed == 1650387:
                        self.assertEqual(split+1, 4693)
                        self.assertEqual([g["frames"][split]["action"] for g in games], [0, 1])
                    if mode == "window":
                        self.assertIn(games[0]["frames"][split]["len"]-3, range(210, 214))


if __name__ == "__main__":
    unittest.main()
