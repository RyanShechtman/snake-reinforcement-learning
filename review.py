"""Recompute the portfolio results from paired logs, without ML dependencies."""
import json
from pathlib import Path

import analyze_prevent
from build_replay import CURRENT, FINAL, render
from snake_metrics import summarize
from study import paired, read_games
import window_study


def check(path, actual):
    if json.loads(path.read_text()) != actual:
        raise ValueError(f"Saved results differ from logs in {path}")


def combined():
    """Pool only the two 3,000-seed sets with the same frozen checkpoints."""
    confirmation = Path("runs_prevent/confirm")
    fresh = window_study.ROOT
    check(confirmation/"report.json", analyze_prevent.analyze(confirmation.parent, confirm=True))
    check(fresh/"report.json", window_study.analyze(fresh))
    policies, logs = {}, {}
    for name, checkpoint, old_dir, new_dir in (
            ("previous", FINAL, "parent", "old8"), ("current", CURRENT, "17", "new12")):
        rows = read_games(confirmation/old_dir, checkpoint, first=1700000, games=3000)
        rows += read_games(fresh/new_dir, checkpoint, first=window_study.FIRST, games=3000)
        if len({r["seed"] for r in rows}) != len(rows):
            raise ValueError("Overlapping evaluation games")
        logs[name] = rows
        policies[name] = dict(summarize(rows),
                              before_210=sum(r["score"] < 210 for r in rows),
                              at_210_218=sum(210 <= r["score"] < 219 for r in rows),
                              last_three_losses=sum(219 <= r["score"] < 222 for r in rows))
    return dict(policies=policies, paired=paired(logs["previous"], logs["current"]))


if __name__ == "__main__":
    report = combined()
    if Path("replay.html").read_text(encoding="utf-8") != render():
        raise ValueError("Replay is stale. Run python build_replay.py")
    for name, m in report["policies"].items():
        print(f"{name:9} {m['wins']}/{m['games']} wins ({m['win_rate']:.2%}), "
              f"{m['moves_per_win']:.1f} moves/win, {m['last_three_losses']} last-three losses")
    effect = report["paired"]
    print(f"{effect['gained']} gained, {effect['lost']} lost, paired p = {effect['exact_p']:.4g}")
    print("Checkpoint hashes, paired seeds, saved reports and offline replay verified.")
