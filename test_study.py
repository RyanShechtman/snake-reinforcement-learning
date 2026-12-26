"""Fast release checks. Python's standard library plus Node for real replays."""
import json
from pathlib import Path
import unittest

import build_replay
from study import analyze, paired, read_games, FINAL

ROOT = Path("evidence")


class StudyTests(unittest.TestCase):
    def test_release_matches_logs(self):
        self.assertEqual(analyze(ROOT),json.loads((ROOT/"report.json").read_text()))
        self.assertEqual(Path("replay.html").read_text(encoding="utf-8"),build_replay.render())

    def test_pairing(self):
        a = [dict(seed=i,size=15,steps=10,outcome="timeout") for i in range(6)]
        b = [dict(row,outcome="win") for row in a]
        self.assertEqual(paired(a,a)["exact_p"],1.)
        self.assertEqual(paired(a,b)["exact_p"],2/64)
        with self.assertRaises(ValueError):
            paired(a,b[::-1])

    def test_browser_traces(self):
        previous = read_games(ROOT/"previous",build_replay.PARENT)
        final = read_games(ROOT/"endgame",FINAL)
        # Exercise a recovered win, a regression, a collision and identical play.
        indices = [next(i for i,(x,y) in enumerate(zip(previous,final))
                        if x["outcome"]==left and y["outcome"]==right)
                   for left,right in (("timeout","win"),("win","timeout"))]
        indices += [next(i for i,r in enumerate(final) if r["outcome"]=="collision"),1]
        for i in indices:
            replay = build_replay.trace(final[i]["seed"], "original")
            for game,row in zip(replay["games"],(previous[i],final[i])):
                for key in ("score","steps","max_stall","direct","outcome","steps_to_50"):
                    self.assertEqual(game["summary"][key],row[key])
                self.assertEqual(len(game["frames"]),row["steps"]+1)
                self.assertEqual(game["frames"][-1]["len"],row["score"]+3)
                for f in game["frames"][-4:]:
                    cells = game["path"][f["end"]-f["len"]:f["end"]]
                    self.assertEqual(len(set(cells)),f["len"])
                    self.assertNotIn(f["food"],cells)
            if replay["split"]>=0:
                l,r = [g["frames"][replay["split"]] for g in replay["games"]]
                self.assertGreaterEqual(l["len"],217)
                self.assertNotEqual(l["action"],r["action"])

    def test_featured_game(self):
        replay = build_replay.trace(1240438, "original")
        self.assertEqual(replay["split"]+1,4718)
        self.assertEqual([(g["summary"]["score"],g["summary"]["steps"]) for g in replay["games"]],
                         [(220,5045),(222,5268)])
        self.assertEqual(build_replay.trace(1240055,"original")["split"],-1)


if __name__=="__main__":
    unittest.main()
