"""Offline experiment runner using only standard Python and Node. Run from project4."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time
import zipfile
from snake_metrics import summarize, compare


def read_model(path):
    neural = path.suffix == ".npz"
    if neural:
        with zipfile.ZipFile(path) as z:
            payload = z.read("weights.npy")
        if payload[:8] != b"\x93NUMPY\x01\x00":
            raise ValueError("Expected a NumPy v1 array")
        length = int.from_bytes(payload[8:10],"little")
        meta = ast.literal_eval(payload[10:10+length].decode("ascii").strip())
        supported = (168,178,208,234,259,279,304,335,361,392,418,2377,2379,6250,12460,12461)
        if meta["descr"] != "<f8" or meta["shape"] not in [(width,) for width in supported]:
            raise ValueError("Unsupported neural weight array")
        w = struct.unpack("<"+"d"*meta["shape"][0],payload[10+length:])
        if len(w)==12461 and w[-1] not in range(1,13):
            raise ValueError("Invalid endgame window")
    else:
        w = json.loads(path.read_text())["weights"]
        if len(w) not in (12,24,26,32):
            raise ValueError("Unsupported model")
    return dict(name=str(path),weights=w,neural=neural)


def run(paths, sizes, first, games, reference=None, out=None):
    models = [read_model(p) for p in paths]
    config = dict(sizes=sizes,first=first,games=games,models=models)
    result = {}
    if out:
        out.mkdir(parents=True,exist_ok=False)
        files = paths + list(map(Path,("portable_game.js","portable_rng.js","portable_benchmark.py","snake_metrics.py")))
        hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        (out/"config.json").write_text(json.dumps(dict(config,sha256=hashes),indent=2))
    start = time.perf_counter()
    process = subprocess.run(["node","portable_game.js"],input=json.dumps(config),
                             stdout=subprocess.PIPE,text=True,check=True)
    rows = [json.loads(line) for line in process.stdout.splitlines()]
    if len(rows)!=games*len(paths)*len(sizes):
        raise ValueError("Incomplete log")
    if reference:
        fields = ("score","steps","outcome","max_stall","direct","steps_to_50")
        index = {(str(Path(r["model"])),r["size"],r["seed"]):r for r in reference}
        for row in rows:
            ref = index[(row["model"],row["size"],row["seed"])]
            if any(row[k]!=ref[k] for k in fields):
                raise ValueError((row,ref))
        print("Exact matches",len(rows),"including",sum(r["verified"] for r in reference),
              "SnakeEnv-verified games",flush=True)
        return
    (out/"games.jsonl").write_text(process.stdout)
    for size in sizes:
        result[size] = {}
        baseline = None
        for model in models:
            subset = [r for r in rows if r["model"]==model["name"] and r["size"]==size]
            if [r["seed"] for r in subset] != list(range(first,first+games)):
                raise ValueError("Unpaired seeds")
            for r in subset:
                r["verified"] = False
            s = summarize(subset)
            if baseline is None:
                baseline = subset
            else:
                s["vs_first"] = compare(baseline,subset)
            result[size][model["name"]] = s
            print(size,model["name"],s["wins"],round(s["mean_score"],2),s["moves_per_win"],flush=True)
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    print(round(time.perf_counter()-start,2),"seconds",flush=True)


def verify(folder):
    reference = [json.loads(line) for line in (folder/"games.jsonl").read_text().splitlines()]
    # Historical benchmark logs were written on Windows.
    for row in reference:
        row["model"] = str(Path(row["model"].replace("\\","/")))
        row.setdefault("verified",False)
    paths = list(dict.fromkeys(Path(r["model"]) for r in reference))
    sizes = list(dict.fromkeys(r["size"] for r in reference))
    seeds = {r["seed"] for r in reference}
    run(paths,sizes,min(seeds),len(seeds),reference)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",nargs="+",type=Path)
    p.add_argument("--models",nargs="+",type=Path)
    p.add_argument("--sizes",nargs="+",type=int,default=[15])
    p.add_argument("--games",type=int)
    p.add_argument("--first",type=int)
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    for folder in a.verify or []:
        verify(folder)
    if a.models:
        if not a.games or not a.out or a.first is None:
            p.error("Specify --games, --out and --first")
        run(a.models,a.sizes,a.first,a.games,out=a.out)
