"""Reproduce or audit the matched Snake checkpoint study from project4."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from build_replay import PARENT, FINAL
from snake_metrics import summarize, compare


POLICIES = {
    "vision": "runs_pockets/vision/42/best.npz",
    "previous": PARENT,
    "endgame": FINAL,
    "geometry": "runs_research/calibrated/42/best.json",
}
FIRST = 1500000
GAMES = 1000


def read_games(folder, model, *, first=FIRST, games=GAMES):
    """Require the same checkpoint, seed order, board and episode accounting."""
    config = json.loads((folder/"config.json").read_text())
    expected = config["models"]
    if (len(expected)!=1 or expected[0].replace(chr(92),"/")!=model
            or config["sizes"]!=[15] or config["first"]!=first or config["games"]!=games):
        raise ValueError(f"Unexpected experiment in {folder}")
    if hashlib.sha256(Path(model).read_bytes()).hexdigest()!=config["sha256"][expected[0]]:
        raise ValueError(f"Checkpoint changed since evaluation: {model}")
    rows = list(map(json.loads,(folder/"games.jsonl").read_text().splitlines()))
    if len(rows)!=games:
        raise ValueError(f"Incomplete log in {folder}")
    for seed,r in enumerate(rows,first):
        score,stall = r["score"],r["max_stall"]
        if (r["seed"]!=seed or r["model"]!=expected[0] or r["size"]!=15 or r["overrides"]
                or not 0<=score<=222 or not score<=r["steps"]<=225*222
                or r["outcome"] not in ("win","collision","timeout")
                or (r["outcome"]=="win")!=(score==222)
                or (r["outcome"]=="timeout" and stall!=225)):
            raise ValueError(f"Inconsistent game for {model}, seed {seed}")
    return rows


def paired(before,after):
    """Exact two-sided McNemar test of equal win probability on paired seeds."""
    result = compare(before,after)
    a,b = result["gained"],result["lost"]
    n = a+b
    result["exact_p"] = min(1.,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/2**n)
    result["win_rate_change"] = (a-b)/len(before)
    return result


def analyze(root):
    games = {k:read_games(root/k,p) for k,p in POLICIES.items()}
    metrics = {}
    for name,rows in games.items():
        m = summarize(rows)
        m["last_three_losses"] = sum(219<=r["score"]<222 for r in rows)
        metrics[name] = m
    return {"first":FIRST,"games":GAMES,"policies":metrics,
            "endgame_vs":{k:paired(v,games["endgame"]) for k,v in games.items() if k!="endgame"}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reproduce",type=Path,help="Run 4,000 games in a new directory")
    p.add_argument("--verify",action="store_true",help="Replay all logged games with Node.js")
    args = p.parse_args()
    root = args.reproduce or Path("evidence")
    if args.reproduce:
        root.mkdir(parents=True)
        for name,model in POLICIES.items():
            subprocess.run([sys.executable,"-B","benchmark_research.py",model,
                            "--first",str(FIRST),"--games",str(GAMES),"--verify","2",
                            "--out",str(root/name)],check=True)
    report = analyze(root)
    if args.reproduce:
        (root/"report.json").write_text(json.dumps(report,indent=2))
    elif report!=json.loads((root/"report.json").read_text()):
        raise ValueError("Saved report differs from game logs")
    print("Policy       Wins    Steps/win   Last-three losses")
    for name,m in report["policies"].items():
        print(f"{name:12} {m['wins']:4}    {m['moves_per_win']:9.1f}   {m['last_three_losses']:3}")
    effect = report["endgame_vs"]["previous"]
    print(f"Endgame vs previous, {effect['gained']} gained and {effect['lost']} lost, "
          f"exact paired p = {effect['exact_p']:.4g}")
    if args.verify:
        from portable_benchmark import verify
        for name in POLICIES:
            verify(root/name)


if __name__=="__main__":
    main()
