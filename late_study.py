"""Audit the pace and late switching experiments with Python and optional Node replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess

from demo import DEFAULT_NEURAL
from finish_study import paired_p
from portable_benchmark import read_model


ROOT = Path(__file__).resolve().parent / "transfer"
STUDIES = {"pace": dict(pace=True),
           "late-pilot": dict(first=1980000, n=160, cuts=[241, 242, 244, 246, 248, 249, 252]),
           "late": dict(first=1990000, n=600, cuts=[241, 249])}


def load(name, replay=False):
    header, *rows = map(json.loads, (ROOT / (name + ".jsonl")).read_text().splitlines())
    expected = dict(STUDIES[name], sha256=sha256(DEFAULT_NEURAL.read_bytes()).hexdigest())
    if header != expected:
        raise ValueError("Wrong experiment design or checkpoint")
    if replay:
        params = dict(header, weights=read_model(DEFAULT_NEURAL)["weights"])
        raw = subprocess.run(["node", str(ROOT / "late.cjs")], input=json.dumps(params),
                             text=True, stdout=subprocess.PIPE, check=True)
        if list(map(json.loads, raw.stdout.splitlines())) != rows:
            raise ValueError(f"{name} differs from fresh replays")
    return rows


def pace(rows):
    results = []
    if len(rows) != 21 or len({(r["index"], r["delta"]) for r in rows}) != len(rows):
        raise ValueError("Expected the baseline and 20 unique development variants")
    for r in rows:
        valid = [s for s in r["steps"] if s is not None]
        if len(r["steps"]) != 96 or not valid or not all(150 <= s <= 150*255 for s in valid):
            raise ValueError("Bad milestone data")
        results.append(dict(index=r["index"], delta=r["delta"], reached=len(valid),
                            moves=round(mean(valid), 2)))
    return results


def summarize(rows, design):
    cuts = design["cuts"]
    first, n = design["first"], design["n"]
    if [row["seed"] for row in rows] != list(range(first, first+n)):
        raise ValueError("Unpaired or out-of-order seeds")
    for row in rows:
        if len(row["scores"]) != len(cuts):
            raise ValueError("Missing intervention")
        opening = row["at241"]
        for run in row["scores"]:
            score, stop = run["score"], run["stop"]
            if (not 0 <= score <= 252 or stop not in ("filled", "collision", "tail", "timeout")
                    or (score == 252) != (stop == "filled")
                    or not score <= run["steps"] <= 252*255
                    or run["wins"] not in (0, 1, 2)
                    or (score < 249 and run["wins"]) or (score == 252 and not run["wins"])):
                raise ValueError("Invalid result or impossible number of winning draws")
            if opening is None:
                if score >= 241 or run != row["scores"][0]:
                    raise ValueError("Intervention diverged before it began")
            elif not 241 <= opening < run["steps"] or score < 241:
                raise ValueError("Invalid opening")
            if ((score >= 249) != (run.get("at249") is not None) or
                    (score >= 249 and not opening < run["at249"] < run["steps"])):
                raise ValueError("Invalid late milestone")
    result = {}
    base = [r["scores"][0] for r in rows]
    for index, cutoff in enumerate(cuts):
        games = [r["scores"][index] for r in rows]
        paired = [(a,b) for a,b in zip(base, games) if min(a["score"], b["score"]) >= 249]
        metrics = dict(reached248=sum(g["score"] >= 248 for g in games),
                       reached249=sum(g["score"] >= 249 for g in games),
                       shared249=len(paired),
                       extra_moves=round(mean(b["at249"]-a["at249"] for a,b in paired), 2)
                       if paired else None)
        for key in ("draws", "seeded"):
            def wins(g):
                return g["wins"] if key == "draws" else int(g["score"] == 252)
            diffs = [wins(b)-wins(a) for a,b in zip(base, games)]
            metrics[key] = dict(wins=sum(map(wins, games)), gained=sum(d>0 for d in diffs),
                                lost=sum(d<0 for d in diffs), p=paired_p(diffs))
        result[cutoff] = metrics
    return result


def audit(replay=False):
    speed = pace(load("pace", replay))
    variants = {k: summarize(load(k, replay), STUDIES[k]) for k in ("late-pilot", "late")}
    selection = max(variants["late-pilot"], key=lambda c: variants["late-pilot"][c]["draws"]["wins"])
    if selection != STUDIES["late"]["cuts"][1]:
        raise ValueError("Holdout differs from the development selection")
    return dict(variants, pace=speed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Regenerate and compare all games")
    print(json.dumps(audit(parser.parse_args().replay), indent=2))
