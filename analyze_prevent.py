"""Audit the matched endgame experiment with the Python standard library."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from snake_metrics import summarize
from study import FINAL, paired, read_games


def analyze(root, confirm=False):
    selection = json.loads((root/"selection.json").read_text())
    primary = selection["primary"]
    fits = selection["fits"]
    names = ["17", "73", "311"]
    if primary != max(names, key=lambda name: fits[name]["12"]["value"]):
        raise ValueError("Selection disagrees with the validation scores")
    if confirm:
        names = [primary]
        split, first, games = "confirm", 1700000, 3000
    else:
        split, first, games = "test", 1650000, 1000
    metrics, logs = {}, {}
    for name in ["parent", *names]:
        path = Path(FINAL) if name == "parent" else root/name/"fit/best.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != fits[name]["sha256"]:
            raise ValueError(f"Checkpoint changed after validation for {name}")
        rows = read_games(root/split/name, path.as_posix(), first=first, games=games)
        logs[name] = rows
        losses = Counter(r["score"] for r in rows if r["score"] < 222)
        metrics[name] = dict(summarize(rows),
                             before_210=sum(v for k, v in losses.items() if k < 210),
                             at_210_218=sum(v for k, v in losses.items() if 210 <= k < 219),
                             at_219_221=sum(v for k, v in losses.items() if k >= 219),
                             losses_by_score={str(k): losses[k] for k in sorted(losses)})
        if name != "parent":
            metrics[name]["vs_parent"] = paired(logs["parent"], rows)
            for ref, row in zip(logs["parent"], rows):
                if min(ref["score"], row["score"]) < 210 and any(
                        ref[k] != row[k] for k in ("score", "steps", "outcome")):
                    raise ValueError("A model diverged before the endgame")
    return dict(primary=primary, first=first, metrics=metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, default=Path("runs_prevent"), nargs="?")
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    result = analyze(args.root, args.confirm)
    for name, m in result["metrics"].items():
        print(name, m["wins"], m["at_219_221"], m["moves_per_win"], m.get("vs_parent"))
    output = args.root/"confirm" if args.confirm else args.root
    (output/"report.json").write_text(json.dumps(result, indent=2))
