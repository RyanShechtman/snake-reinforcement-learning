"""Verify the blocked-tail observation experiment. Use --replay to rerun all games."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess

from demo import DEFAULT_NEURAL
from finish_study import paired_p
from portable_benchmark import read_model

ROOT = Path(__file__).resolve().parent / "transfer"
MILESTONES = (100, 150, 200, 241, 248)
DESIGN = {"pilot": (1960000, 100, [0, 145, 220, 241, 252]),
          "confirmation": (1970000, 600, [0, 241])}


def read(split, replay=False):
    first, n, cuts = DESIGN[split]
    header, *rows = map(json.loads, (ROOT / f"survival-{split}.jsonl").read_text().splitlines())
    expected = dict(first=first, n=n, until=cuts, sha256=sha256(DEFAULT_NEURAL.read_bytes()).hexdigest())
    if header != expected or [r["seed"] for r in rows] != list(range(first, first+n)):
        raise ValueError("Wrong model, experiment design or seed order")
    for row in rows:
        if row["switchAt"] != 241 or len(row["scores"]) != len(cuts):
            raise ValueError("Unexpected observation schedule")
        for g in row["scores"]:
            s, steps, stop = g["score"], g["steps"], g["stop"]
            if (not 0 <= s <= 252 or (s == 252) != (stop == "filled")
                    or not s <= steps <= 252*255 or stop not in ("collision", "tail", "timeout", "filled")):
                raise ValueError("Invalid game result")
            reached = [k for k in MILESTONES if k <= s]
            moves = g["milestones"]
            if set(moves) != set(map(str, reached)):
                raise ValueError("Missing or unexpected milestone")
            prev = 0
            for k in reached:
                t = moves[str(k)]
                if not max(k, prev+1) <= t < steps:
                    raise ValueError("Invalid milestone time")
                prev = t
    if replay:
        config = dict(header, weights=read_model(DEFAULT_NEURAL)["weights"])
        raw = subprocess.run(["node", str(ROOT/"survival.cjs")], check=True, text=True,
                             input=json.dumps(config), stdout=subprocess.PIPE)
        if list(map(json.loads, raw.stdout.splitlines())) != rows:
            raise ValueError("Fresh survival games differ from archive")
    return dict(zip(cuts, zip(*(row["scores"] for row in rows)), strict=True))


def compare(left, right, score):
    delta, steps = [], []
    for a, b in zip(left, right, strict=True):
        delta.append(int(b["score"] >= score) - int(a["score"] >= score))
        if min(a["score"], b["score"]) >= score:
            def time(g):
                return g["steps"] if score == 252 else g["milestones"][str(score)]
            steps.append(time(b)-time(a))
    return dict(before=sum(g["score"] >= score for g in left),
                after=sum(g["score"] >= score for g in right),
                gained=delta.count(1), lost=delta.count(-1), p=paired_p(delta),
                matched=len(steps), extra_moves=mean(steps) if steps else None)


def audit(replay=False):
    pilot = read("pilot", replay)
    data = read("confirmation", replay)
    return dict(pilot={k: sum(g["score"] >= 248 for g in games) for k, games in pilot.items()},
                outcomes={k: compare(data[0], data[241], k) for k in (*MILESTONES, 252)},
                early={k: dict(Counter(g["stop"] for g in games if g["score"] < 248))
                       for k, games in data.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Refit nothing. Replay 1,700 games offline")
    print(json.dumps(audit(parser.parse_args().replay), indent=2))
