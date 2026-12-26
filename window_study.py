"""Cross two frozen Snake networks with two activation windows on paired games."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from portable_benchmark import read_model, run
from snake_metrics import summarize
from build_replay import CURRENT, FINAL
from study import paired, read_games


ROOT = Path("runs_window")
FIRST, GAMES = 1800000, 3000


def checkpoints(root):
    return {"old8": Path(FINAL), "old12": root/"old12.npz",
            "new8": root/"new8.npz", "new12": Path(CURRENT)}


def reproduce(root, jobs):
    import numpy as np
    from survival_policy import load, SHAPES, WINDOW

    root.mkdir(parents=True)
    paths = checkpoints(root)
    for name, source, window in (("old12", FINAL, 12), ("new8", CURRENT, 8)):
        w = np.r_[load(source)[:WINDOW-1], float(window)]
        np.savez(paths[name], weights=w, inputs=SHAPES[WINDOW])

    def evaluate(name):
        subprocess.run([sys.executable, "-B", "benchmark_research.py", str(paths[name]),
                        "--first", str(FIRST), "--games", str(GAMES), "--verify", "2",
                        "--out", str(root/name)], check=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(evaluate, paths))


def check_weights(weights):
    old, new = weights["old8"], weights["new12"]
    if (len(old) != 12460 or len(new) != 12461 or new[-1] != 12
            or old[:6250] != new[:6250] or weights["old12"] != old + (12.,)
            or weights["new8"] != new[:-1] + (8.,)):
        raise ValueError("Expected identical weights within each window comparison")


def analyze(root, verify=0):
    paths = checkpoints(root)
    check_weights({k: read_model(p)["weights"] for k, p in paths.items()})
    logs, metrics = {}, {}
    for name, path in paths.items():
        rows = read_games(root/name, path.as_posix(), first=FIRST, games=GAMES)
        logs[name] = rows
        metrics[name] = dict(summarize(rows),
                             before_210=sum(r["score"] < 210 for r in rows),
                             at_210_218=sum(210 <= r["score"] <= 218 for r in rows),
                             at_219_221=sum(219 <= r["score"] < 222 for r in rows))
        if verify:
            sample = [dict(row, model=str(path)) for row in rows[:verify]]
            run([path], [15], FIRST, verify, reference=sample)
    for games in zip(*logs.values()):
        if min(r["score"] for r in games) < 210:
            if len({(r["score"], r["steps"], r["outcome"]) for r in games}) != 1:
                raise ValueError("The common early policy diverged")
    comparisons = [("new8", "new12"), ("old8", "old12"), ("old8", "new8"),
                   ("old12", "new12"), ("old8", "new12")]
    effects = {a+"_to_"+b: paired(logs[a], logs[b]) for a, b in comparisons}
    return dict(first=FIRST, games=GAMES, primary="new8_to_new12", metrics=metrics, effects=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce", type=Path, help="Run all four arms in a new folder")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--verify", type=int, default=0, help="Replay this many games per arm in Node")
    args = parser.parse_args()
    if not 0 <= args.verify <= GAMES:
        parser.error("Replay count out of range")
    root = args.reproduce or ROOT
    if args.reproduce:
        reproduce(root, args.jobs)
    report = analyze(root, args.verify)
    if args.reproduce:
        (root/"report.json").write_text(json.dumps(report, indent=2))
    elif report != json.loads((root/"report.json").read_text()):
        raise ValueError("Report differs from logs")
    print("Policy  Wins   Mean moves/win   Losses at 210-218   Losses at 219-221")
    for name, m in report["metrics"].items():
        print(f"{name:6} {m['wins']:5} {m['moves_per_win']:16.1f} {m['at_210_218']:19} {m['at_219_221']:19}")
    print("Current policy, 8 to 12 apples", report["effects"][report["primary"]])


if __name__ == "__main__":
    main()
