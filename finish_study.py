"""Train and evaluate the strict-tail endgame student with Python and Node."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import statistics
import subprocess

from demo import DEFAULT_NEURAL
from portable_benchmark import read_model


ROOT = Path(__file__).resolve().parent / "transfer"
ARCHIVE = ROOT / "finish.json"
SPLITS = {"train": [1930000, 600], "dev": [1940000, 180], "test": [1950000, 600]}


def paired_p(deltas):
    """Two-sided paired randomization test. Flip the sign of each game as a unit."""
    distribution = Counter({0: 1})
    for d in filter(None, deltas):
        updated = Counter()
        for total, count in distribution.items():
            updated[total + d] += count
            updated[total - d] += count
        distribution = updated
    cutoff = abs(sum(deltas))
    return sum(n for d, n in distribution.items() if abs(d) >= cutoff) / distribution.total()


def train(splits):
    params = dict(splits, weights=read_model(DEFAULT_NEURAL)["weights"])
    raw = subprocess.run(["node", str(ROOT / "experiment.cjs")], check=True,
                         text=True, input=json.dumps(params), stdout=subprocess.PIPE)
    return dict(json.loads(raw.stdout), splits=splits,
                sha256=sha256(DEFAULT_NEURAL.read_bytes()).hexdigest())


def analyze(data, splits=SPLITS):
    if data["splits"] != splits or data["sha256"] != sha256(DEFAULT_NEURAL.read_bytes()).hexdigest():
        raise ValueError("Unexpected experiment splits or parent model")
    seeds = [set(range(start, start + n)) for start, n in splits.values()]
    if len(set.union(*seeds)) != sum(map(len, seeds)):
        raise ValueError("Overlapping game seeds")
    rows = data["results"]
    first, n = splits["test"]
    if [r["seed"] for r in rows] != list(range(first, first+n)):
        raise ValueError("Missing, duplicated or reordered test games")
    if [r["depth"] for r in data["trials"]] != [3, 5, 7, 9]:
        raise ValueError("Unexpected depth candidates")
    best = max(data["trials"], key=lambda r: r["wins"])
    if any(data["best"][k] != v for k, v in best.items()):
        raise ValueError("Selected model does not match development results")
    result = {}
    for method in ("parent", "candidate"):
        games = [r[method] for r in rows]
        for g in games:
            if (g["stop"] not in ("tail", "collision", "timeout", "filled")
                    or not 0 <= g["score"] <= 252 or (g["stop"] == "filled") != (g["score"] == 252)
                    or not g["score"] <= g["steps"] <= 252*255 or g["wins"] not in (0, 1, 2)
                    or (g["score"] < 249 and g["wins"]) or (g["score"] == 252 and not g["wins"])):
                raise ValueError("Invalid outcome or parity bound violation")
        wins = [g for g in games if g["stop"] == "filled"]
        result[method] = dict(games=n, wins=len(wins), reached249=sum(g["score"] >= 249 for g in games),
                              losses251=sum(g["score"] == 251 for g in games),
                              integrated=sum(g["wins"] for g in games),
                              moves_per_win=statistics.mean(g["steps"] for g in wins) if wins else None)
    for r in rows:
        a, b = r["parent"], r["candidate"]
        if min(a["score"], b["score"]) < 248 and a != b:
            raise ValueError("Results diverged before the student activated")
    for key in ("at248", "at249"):
        lower, upper, unresolved = 0, 0, 0
        for r in rows:
            # The parent supplies a feasible lower bound even on a cutoff.
            feasible = r["parent"]["wins"]
            if key == "at248":
                feasible = max(feasible, r["candidate"]["wins"])
            value = r["oracle"][key]
            if value is None:
                unresolved += 1
                lower += feasible
                upper += 2
            elif value not in range(feasible, 3):
                raise ValueError("Invalid optimal value")
            else:
                lower += value
                upper += value
        result[key] = dict(lower=lower, upper=upper, unresolved=unresolved)
    for metric in ("integrated", "seeded"):
        def measure(g):
            return g["wins"] if metric == "integrated" else int(g["score"] == 252)
        delta = [measure(r["candidate"]) - measure(r["parent"]) for r in rows]
        result[metric] = dict(gains=sum(d > 0 for d in delta), losses=sum(d < 0 for d in delta),
                              change=sum(delta) / (n * (6 if metric == "integrated" else 1)),
                              p=paired_p(delta))
    return result


def audit():
    return analyze(json.loads(ARCHIVE.read_text()))


def explain(seed):
    data = json.loads(ARCHIVE.read_text())
    analyze(data)
    row = next((r for r in data["results"] if r["seed"] == seed), None)
    if row is None:
        raise ValueError("Choose a test seed from 1950000 through 1950599")
    params = dict(seed=seed, model=data["best"]["model"],
                  weights=read_model(DEFAULT_NEURAL)["weights"])
    raw = subprocess.run(["node", str(ROOT / "experiment.cjs")], check=True,
                         text=True, input=json.dumps(params), stdout=subprocess.PIPE)
    replay = json.loads(raw.stdout)
    for name in ("parent", "candidate"):
        branch = replay[name]
        if (branch["game"] != row[name] or
                sum(t["stop"] == "filled" for t in branch["trace"]) != row[name]["wins"]):
            raise ValueError("Replayed outcomes differ from the archive")
    return replay


def print_example(seed):
    replay = explain(seed)
    first = replay["first"]
    if first:
        names = ["straight", "left", "right"]
        print(f"First difference at 248 apples. Head {first['head']}, food {first['food']}, "
              f"parent {names[first['parent']]}, student {names[first['candidate']]}.")
    else:
        print("These policies agree throughout this opening.")
    for name in ("parent", "candidate"):
        game = replay[name]["game"]
        print(f"{name} scored {game['score']} on seed {seed}. "
              f"It wins {game['wins']}/6 across final draws.")
        for branch in replay[name]["trace"]:
            second = branch["second"] if branch["second"] is not None else "both draws"
            print(f"  Food cells {branch['food']} then {second}  "
                  f"{branch['score']} ({branch['stop']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Smoke test on a subset, no files written")
    mode.add_argument("--audit", action="store_true", help="Read paired logs without training")
    mode.add_argument("--explain", type=int, metavar="SEED",
                      help="Replay a test opening and vary the final food draws")
    args = parser.parse_args()
    if args.explain is not None:
        if not 1950000 <= args.explain < 1950600:
            parser.error("Choose a test seed from 1950000 through 1950599")
        return print_example(args.explain)
    splits = SPLITS
    if args.audit:
        data = json.loads(ARCHIVE.read_text())
    else:
        if args.quick:
            splits = {k: [v[0], n] for (k, v), n in zip(SPLITS.items(), (48, 16, 32))}
            print("Smoke test only. Use the full run for estimates.")
        data = train(splits)
        if not args.quick and data != json.loads(ARCHIVE.read_text()):
            raise ValueError("Refit differs from the saved model or game logs")
    report = analyze(data, splits)
    print("Training", data["training"])
    print("Development", data["trials"], "selected depth", data["best"]["depth"])
    for method in ("parent", "candidate"):
        r = report[method]
        print(f"{method:10} {r['wins']}/{r['games']} seeded wins, "
              f"{r['integrated']}/{6*r['games']} wins over final draws, "
              f"{r['losses251']} losses at 251")
    for metric in ("integrated", "seeded"):
        r = report[metric]
        print(f"{metric:10} {r['change']:+.2%}, {r['gains']} seeds gained, "
              f"{r['losses']} lost, paired p = {r['p']:.4g}")
    for key in ("at248", "at249"):
        r = report[key]
        print(f"Optimal from {key[2:]} apples, {r['lower']} to {r['upper']} wins "
              f"over final draws ({r['unresolved']} unresolved)")


if __name__ == "__main__":
    main()
