"""Cross-check the external observation adapter without a browser or network."""
import hashlib
import json
from pathlib import Path
import subprocess
import unittest

from demo import DEFAULT_NEURAL
from build_replay import trace
from portable_benchmark import read_model
import transfer_study
import finish_study
import survival_study
import late_study
from transfer.ceiling import enumerate_boards


class TransferTests(unittest.TestCase):
    def test_late_comparison(self):
        report = late_study.audit()
        base, candidate = report["late"][241], report["late"][249]
        self.assertEqual((base["seeded"]["wins"], candidate["seeded"]["wins"]), (101, 88))
        self.assertEqual((base["draws"]["wins"], candidate["draws"]["wins"]), (520, 517))
        self.assertEqual((candidate["shared249"], candidate["extra_moves"]), (519, -8.05))
        self.assertEqual(len(report["pace"]), 21)
        rows = late_study.load("late")
        rows[0]["scores"][1]["wins"] = 3
        with self.assertRaises(ValueError):
            late_study.summarize(rows, late_study.STUDIES["late"])

    def test_long_replay(self):
        log = json.loads(Path("transfer/runs/live19.json").read_text())
        result = trace(0, "long")
        game = result["games"][1]
        observed = [m for m in log["moves"] if "apple" in m]
        self.assertEqual(result["last"], len(observed))
        self.assertEqual(len(result["meals"])-1, int(log["displayed"]))
        self.assertEqual(game["frames"][-1]["len"], log["score"]+3)
        self.assertGreaterEqual(log["score"], 150)
        self.assertTrue(result["tailChoices"])
        self.assertEqual([f["seen"] for f in game["frames"][1:]], [m.get("seen") for m in observed])
        self.assertEqual([f["action"] for f in game["frames"][1:]], [m["action"] for m in observed])

    def test_release_schedule(self):
        report = survival_study.audit()
        self.assertEqual(report["pilot"], {0: 57, 145: 78, 220: 92, 241: 94, 252: 94})
        for k, expected in [(248, (325, 538, 243, 30)), (252, (53, 92, 82, 43))]:
            r = report["outcomes"][k]
            self.assertEqual((r["before"], r["after"], r["gained"], r["lost"]), expected)
        self.assertEqual(report["early"][241], {"timeout": 31, "collision": 31})
        self.assertAlmostEqual(report["outcomes"][248]["extra_moves"], 65.54576, places=4)

    def test_counterexample(self):
        replay = finish_study.explain(1950523)
        self.assertEqual(replay["first"]["parent"], 0)
        self.assertEqual(replay["first"]["candidate"], 1)
        for key, score, wins in (("parent", 251, 2), ("candidate", 252, 1)):
            self.assertEqual(len(replay[key]["trace"]), 6)
            self.assertEqual(replay[key]["game"]["score"], score)
            self.assertEqual(replay[key]["game"]["wins"], wins)

    def test_three_empty_cells(self):
        self.assertEqual(enumerate_boards(3, 3), [48, 40, 40, 0, 0, 0, 0])
        self.assertEqual(enumerate_boards(5, 3), [1604, 344, 156, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            enumerate_boards(4, 3)

    def test_strict_tail_student(self):
        report = finish_study.audit()
        self.assertEqual(report["parent"]["wins"], 56)
        self.assertEqual(report["candidate"]["wins"], 54)
        self.assertEqual(report["parent"]["integrated"], 286)
        self.assertEqual(report["candidate"]["integrated"], 283)
        self.assertEqual(report["at249"], dict(lower=286, upper=286, unresolved=0))
        self.assertEqual(report["at248"], dict(lower=316, upper=351, unresolved=42))
        self.assertEqual(report["integrated"]["p"], 0.53125)
        self.assertEqual(finish_study.paired_p([0, 0]), 1)
        data = json.loads(finish_study.ARCHIVE.read_text())
        data["results"][0]["parent"]["wins"] = 3
        with self.assertRaisesRegex(ValueError, "bound"):
            finish_study.analyze(data)

    def test_stress_test_logs(self):
        report = transfer_study.audit()
        self.assertEqual(report["games"], 300)
        self.assertEqual(set(report["methods"]), set(transfer_study.METHODS))
        rows = transfer_study.read_rows("games.jsonl")
        successes = {name: {r["seed"] for r in rows if r["encoding"] == name and r["score"] >= 100}
                     for name in transfer_study.METHODS}
        original, danger, history = (successes[m] for m in transfer_study.METHODS)
        self.assertEqual((len(original), len(danger - original), len(original - danger)), (21, 229, 0))
        self.assertEqual((len(history - danger), len(danger - history)), (41, 41))

    def test_last_cell(self):
        rows = transfer_study.read_rows("games.jsonl")
        observations = transfer_study.read_rows("last_cell.jsonl")
        counts = transfer_study.last_cell_counts(rows, observations)
        self.assertEqual(counts["danger"], {"trapped": 126, "filled": 24})
        self.assertEqual(counts["history"], {"trapped": 53, "filled": 24})
        self.assertEqual(transfer_study.distance(16, 17), 17)
        with self.assertRaises(ValueError):
            transfer_study.last_cell_counts(rows, observations[:-1])

    def test_browser_trace(self):
        replay = trace(0, "transfer")
        self.assertEqual(replay["last"], 2097)
        self.assertEqual(replay["meals"][-1], 2097)
        self.assertEqual(len(replay["meals"])-1, 100)
        self.assertEqual(replay["tailChoices"], [1164, 1220, 1765, 1951, 1952, 1953])
        frames = replay["games"][1]["frames"]
        self.assertEqual(frames[1164]["tail"], dict(index=1, cell=241, alternate=1, choice=0))
        self.assertEqual(frames[-1]["len"], 103)

    def test_observations_and_logs(self):
        logs = sorted(Path("transfer/runs").glob("live*.json"))
        self.assertTrue(logs)
        logs.extend(Path("transfer/runs") / name for name in ("showcase.json", "recording.json"))
        config = dict(weights=read_model(DEFAULT_NEURAL)["weights"],
                      sha256=hashlib.sha256(DEFAULT_NEURAL.read_bytes()).hexdigest(),
                      logs=[str(path) for path in logs])
        subprocess.run(["node", "transfer/test.cjs"], input=json.dumps(config),
                       text=True, check=True)


if __name__ == "__main__":
    unittest.main()
