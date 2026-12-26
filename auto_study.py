"""One URL-only attempt per public game. Run without arguments for offline checks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from snake_player import ROOT, model

SITES = json.loads((ROOT / "transfer/first_sites.json").read_text())
FRESH = json.loads((ROOT / "transfer/new_sites.json").read_text())
FINAL = json.loads((ROOT / "transfer/final_sites.json").read_text())
EXTRA = json.loads((ROOT / "transfer/extra_sites.json").read_text())
ARCHIVE = ROOT / "transfer/first_attempts"
HISTORICAL = {
    "first_attempts": "6f4178f945c3b5db8b6dd6e5ddcb424bc1ebcd9ad223114dc9cdf34e26562126",
    "recheck": "38480225238b70998bc28a02c939e5a1541d49fec949c61140a2ba32134a54d5",
    "revised": "b0a3ff3ef73e84548f9ce1ef051c373c06083d492fae02233b1aeb6bf66b8950",
    "fresh": "0bbb7e94f7d87f85f4321243d16b64875c73b972615ac06715ef4345738b2932",
    "final_sites": "6cedf49162a37dedafb9e3619b1b93b0f162173d0a27c669d9e1bfdcc02a5999",
}
CODE = ["snake_player.py", "portable_game.js", "transfer/adapter.cjs", "transfer/pixels.cjs",
        "transfer/calibrate.cjs", "transfer/browser_player.cjs", "package-lock.json"]


def protocol(sites):
    return dict(urls=sites, target=10, move_limit=500, checkpoint=model()["sha256"],
                sources={p: sha256((ROOT / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                         for p in CODE})


def collect(directory, sites):
    directory.mkdir(exist_ok=False, parents=True)
    (directory / "protocol.json").write_text(json.dumps(protocol(sites), indent=2))
    for index, url in enumerate(sites):
        print(url, flush=True)
        dest = directory / f"{index}.json"
        args = [sys.executable, "-B", "snake_player.py", "--url", url, "--auto", "--headless",
                "--target", "10", "--max-moves", "500", "--out", str(dest.resolve())]
        subprocess.run(args, cwd=ROOT, check=False)
        if not dest.exists():
            raise RuntimeError("Runner stopped before it could record an outcome")


def audit(directory=ARCHIVE, sites=SITES):
    raw = (directory / "protocol.json").read_bytes().replace(b"\r\n", b"\n")
    study = json.loads(raw)
    settings = protocol(sites)
    if directory.parent == ARCHIVE.parent and directory.name in HISTORICAL:
        if sha256(raw).hexdigest() != HISTORICAL[directory.name]:
            raise ValueError("Historical protocol changed")
        for key in ["transfer/browser_player.cjs", "transfer/calibrate.cjs", "transfer/pixels.cjs"]:
            settings["sources"][key] = study["sources"][key]
    if study != settings:
        raise ValueError("Study settings, code or model changed")
    rows = []
    for index, url in enumerate(sites):
        path = directory / f"{index}.json"
        data = json.loads(path.read_text())
        if data["sha256"] != settings["checkpoint"]:
            raise ValueError("Different checkpoint")
        if data["stop"] == "setup_failed":
            if data["moves"] or data["score"] or not data.get("error"):
                raise ValueError("Invalid setup outcome")
        else:
            if not data["auto"] or data["target"] != 10 or data["maxMoves"] != 500:
                raise ValueError("Unexpected configuration")
            subprocess.run(["node", "transfer/verify_pixels.cjs"], cwd=ROOT, text=True,
                           input=json.dumps(dict(log=data, **model())), stdout=subprocess.PIPE, check=True)
        rows.append((url, data["stop"], data["score"], len(data["moves"])))
    return rows


def summarize(rows):
    return {"attempts": len(rows), "initialized": sum(r[1] != "setup_failed" for r in rows),
            "moved": sum(r[3] > 0 for r in rows), "ate": sum(r[2] > 0 for r in rows),
            "target": sum(r[1] == "target" for r in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, help="New folder for a live repeat, requires Chrome and internet")
    parser.add_argument("--group", choices=("first","second","final","extra"), default="extra")
    args = parser.parse_args()
    if args.live:
        sites = {"first": SITES, "second": FRESH, "final": FINAL, "extra": EXTRA}[args.group]
        collect(args.live, sites)
        groups = [(args.live, sites)]
    else:
        groups = [(ARCHIVE, SITES), (ARCHIVE.parent / "recheck", SITES),
                  (ARCHIVE.parent / "revised", SITES), (ARCHIVE.parent / "fresh", FRESH),
                  (ARCHIVE.parent / "final_sites", FINAL), (ARCHIVE.parent / "extra", EXTRA)]
    first_runs = []
    for folder, sites in groups:
        print(folder.name)
        rows = audit(folder, sites)
        for row in rows:
            print(*row)
        print(sum(row[1] == "target" for row in rows), "of", len(rows), "reached 10 apples")
        if not args.live and folder.name not in ("recheck", "revised"):
            first_runs.extend(rows)
    if first_runs:
        print("Historical first attempts across player revisions")
        for metric, count in summarize(first_runs).items():
            print(f"{metric:>12} {count:2}/{len(first_runs)}  {count/len(first_runs):.1%}")
