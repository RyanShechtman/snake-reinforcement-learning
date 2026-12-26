"""Bundle paired experiments and the portable Snake evaluator in an offline page."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from portable_benchmark import read_model

ROOT = Path(__file__).resolve().parent
PARENT = "runs_choices/traps/123/best.npz"
FINAL = "runs_final/fit/42/best.npz"
CURRENT = "runs_prevent/17/fit/best.npz"
TRANSFER = ROOT/"transfer/runs/live03.json"
LONG_RUN = ROOT/"transfer/runs/live19.json"


def engine_data():
    frames = json.loads((ROOT/"transfer/engine_frames.json").read_text())
    if len(frames) != 2 or any(len(row) != 5 or any(v is not None and type(v) is not int
                                                  for v in row)
                               for game in frames for row in game):
        raise ValueError("Invalid engine recording")
    return json.dumps(frames, separators=(",", ":"))


def long_data():
    log = json.loads(LONG_RUN.read_text())
    if (log["sha256"] != hashlib.sha256((ROOT/CURRENT).read_bytes()).hexdigest()
            or log["displayed"] != str(log["score"]) or log["clockVersion"] != 3
            or log["releaseUntil"] != 241 or not log["strictTail"]):
        raise ValueError("Inconsistent browser run")
    moves = []
    for i, move in enumerate(log["moves"]):
        if "apple" not in move:
            if i != len(log["moves"])-1 or log["stop"] == "target":
                raise ValueError("Missing camera confirmation")
            break
        # Keep an absent eye reading distinct from an inferred cell center.
        moves.append([move[k] for k in ("from", "food", "action", "dir", "apple", "ms")]
                     + move.get("seen", [None, None]) + [move.get("blue")])
    return json.dumps(dict(moves=moves, score=log["score"], stop=log["stop"],
                           until=log["releaseUntil"]), separators=(",", ":"))


def transfer_data():
    log = json.loads(TRANSFER.read_text())
    if (log["sha256"] != hashlib.sha256((ROOT/CURRENT).read_bytes()).hexdigest()
            or log["stop"] != "target" or log["displayed"] != "100"
            or log["score"] != 100 or not log["strictTail"]):
        raise ValueError("Expected the 100-apple live transfer log")
    # Embed a numeric observation trace only. The browser reruns the policy.
    return json.dumps([[int(m[k]) for k in ("from","food","action","dir","apple","ms")]
                       + [int(x) for x in m["seen"]] for m in log["moves"]],
                      separators=(",",":"))


def model_data():
    base, old, new = [read_model(ROOT/name)["weights"] for name in (PARENT, FINAL, CURRENT)]
    if (len(base)!=6250 or len(old)!=12460 or len(new)!=12461 or new[-1]!=12
            or old[:len(base)]!=base or new[:len(base)]!=base):
        raise ValueError("Expected two endgame heads with the same frozen parent")
    return json.dumps([old,new[len(base):]],separators=(",",":"),allow_nan=False)


def trace(seed, comparison="current"):
    """Run the viewer logic in Node for tests and the README animation."""
    if not isinstance(seed,int) or not 0<=seed<2**32:
        raise ValueError("Expected an unsigned 32-bit seed")
    script = ("const {geometry,makePlayer}=require('./portable_game');"
              "const {adapter,controller}=require('./transfer/adapter.cjs');"
              "const draws=require('./portable_rng');"
              f"const weights={model_data()},observations={transfer_data()};\n"+
              f"const longRun={long_data() if comparison=='long' else 'null'};\n"+
              f"const engineFrames={engine_data() if comparison=='engines' else 'null'};\n"+
              (ROOT/"viewer/player.js").read_text(encoding="utf-8")+
              f"\nconsole.log(JSON.stringify(comparePolicies({seed},{json.dumps(comparison)})))")
    result = subprocess.run(["node","-"],input=script.encode("utf-8"),cwd=ROOT,
                            stdout=subprocess.PIPE,check=True)
    return json.loads(result.stdout)


def render():
    scripts = []
    for file in ("portable_rng.js","portable_game.js","transfer/adapter.cjs","viewer/player.js"):
        scripts.append((ROOT/file).read_text(encoding="utf-8"))
    weights = model_data()
    code = ("const weights="+weights+",observations="+transfer_data()
            +",longRun="+long_data()+",engineFrames="+engine_data()+";\n"+"\n".join(scripts))
    template = (ROOT/"viewer/page.html").read_text(encoding="utf-8")
    return template.replace("/* bundle */",code)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"replay.html")
    args = p.parse_args()
    args.out.write_bytes(render().encode("utf-8"))
    print(args.out)
