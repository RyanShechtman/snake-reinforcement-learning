"""Paired 17 by 15 stress test of the frozen observation adapter."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

from demo import DEFAULT_NEURAL
from portable_benchmark import read_model

ROOT = Path(__file__).resolve().parent / "transfer"
FIRST, GAMES = 1920000, 300
METHODS = ("simulator", "danger", "history")


def read_rows(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def distance(a, b):
    return abs(a // 17 - b // 17) + abs(a % 17 - b % 17)


def summarize(rows):
    keys = [(r["seed"], r["encoding"]) for r in rows]
    if keys != [(s, m) for s in range(FIRST, FIRST+GAMES) for m in METHODS]:
        raise ValueError("Expected three observations of each seed in order")
    for r in rows:
        if (r["stop"] not in {"collision", "timeout", "tail", "filled"}
                or not 0 <= r["score"] <= 252 or (r["stop"] == "filled") != (r["score"] == 252)
                or not r["score"] <= r["steps"] <= 252*255):
            raise ValueError("Invalid game result")
    data = {m: [r for r in rows if r["encoding"] == m] for m in METHODS}
    result = {}
    for name, games in data.items():
        scores = [r["score"] for r in games]
        result[name] = dict(mean=statistics.mean(scores), median=statistics.median(scores),
                            reached100=sum(x >= 100 for x in scores),
                            stops=dict(Counter(r["stop"] for r in games)))
    return dict(sha256=hashlib.sha256(DEFAULT_NEURAL.read_bytes()).hexdigest(),
                first=FIRST, games=GAMES, methods=result)


def last_cell_counts(rows, observations):
    finals = [r for r in rows if r["score"] >= 251]
    counts = {name: Counter() for name in METHODS}
    for row, obs in zip(finals, observations, strict=True):
        if any(obs[k] != row[k] for k in ("seed", "encoding")):
            raise ValueError("Last cell record does not match game")
        head, food, to = obs["head"], obs["food"], obs["to"]
        if not (0 <= head < 255 and 0 <= food < 255 and head != food and 0 <= to <= 255):
            raise ValueError("Invalid cell index")
        if (to != 255 and distance(head, to) != 1) or (to == food) != (row["stop"] == "filled"):
            raise ValueError("Invalid last move")
        status = "filled" if to == food else "missed" if distance(head, food) == 1 else "trapped"
        counts[row["encoding"]][status] += 1
    return counts


def audit():
    rows = read_rows("games.jsonl")
    report = summarize(rows)
    last_cell_counts(rows, read_rows("last_cell.jsonl"))
    if report != json.loads((ROOT/"results.json").read_text()):
        raise ValueError("Transfer benchmark differs from logs")
    return report


if __name__ == "__main__":
    params = dict(first=FIRST, games=GAMES, weights=read_model(DEFAULT_NEURAL)["weights"])
    log = subprocess.run(["node", str(ROOT/"benchmark.cjs")], check=True, text=True,
                         input=json.dumps(params), stdout=subprocess.PIPE).stdout
    rows = list(map(json.loads, log.splitlines()))
    observations = [r.pop("lastCell") for r in rows if "lastCell" in r]
    report = summarize(rows)
    counts = last_cell_counts(rows, observations)
    if (ROOT/"games.jsonl").exists():
        if rows != read_rows("games.jsonl"):
            raise ValueError("Fresh games differ from archived results")
    else:
        (ROOT/"games.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), newline="\n")
        (ROOT/"results.json").write_text(json.dumps(report, indent=2))
    path = ROOT/"last_cell.jsonl"
    if not path.exists():
        path.write_text("".join(json.dumps(r)+"\n" for r in observations), newline="\n")
    if observations != read_rows("last_cell.jsonl") or report != audit():
        raise ValueError("Fresh last moves or summary differ from archived results")
    print(json.dumps(dict(report, last_cell=counts), indent=2))
