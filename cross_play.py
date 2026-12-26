"""Run a frozen Snake policy in two independent, pinned npm engines."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess

from demo import DEFAULT_NEURAL
from portable_benchmark import read_model

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "transfer" / "cross_play.json"
ENGINES = {"functional": "@pedro-l9/functional-snake", "delayed": "snake-game-engine"}
BOARDS = [(15, 15), (16, 12)]
SEEDS = range(2_100_000, 2_100_100)


def schedule():
    return [dict(engine=name, width=w, height=h, seed=seed, target=w*h-1)
            for name in ENGINES for w, h in BOARDS for seed in SEEDS]


def metadata():
    deps = json.loads((ROOT / "package.json").read_text())["dependencies"]
    return dict(checkpoint=sha256(DEFAULT_NEURAL.read_bytes()).hexdigest(),
                engines={name: deps[name] for name in ENGINES.values()})


def run(jobs, fps=0, record=False):
    for name in {ENGINES[job["engine"]] for job in jobs}:
        manifest = ROOT / "node_modules" / name / "package.json"
        if not manifest.exists() or json.loads(manifest.read_text())["version"] != metadata()["engines"][name]:
            raise SystemExit("Run npm ci --ignore-scripts in the project directory first")
    config = dict(weights=read_model(DEFAULT_NEURAL)["weights"], jobs=jobs, fps=fps, record=record)
    proc = subprocess.run(["node", "transfer/run_engines.cjs"], cwd=ROOT,
                          input=json.dumps(config), text=True, stdout=subprocess.PIPE, check=True)
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    for job, row in zip(jobs, rows, strict=True):
        if any(row[k] != v for k, v in job.items()):
            raise ValueError("Engine result does not match request")
    return rows


def recording():
    jobs = [job for job in schedule() if job["width"] == 15 and job["seed"] == SEEDS.start]
    expected = [row for row in audit() if row["width"] == 15 and row["seed"] == SEEDS.start]
    frames = []
    for row, reference in zip(run(jobs, record=True), expected, strict=True):
        frames.append(row.pop("frames"))
        if row != reference or len(frames[-1]) != row["steps"]+1:
            raise ValueError("Recording differs from archived benchmark")
    return frames


def audit(data=None):
    if data is None:
        data = json.loads(ARCHIVE.read_text())
    if data["metadata"] != metadata():
        raise ValueError("Checkpoint or engine mismatch")
    rows = data["games"]
    for job, row in zip(schedule(), rows, strict=True):
        if any(row[k] != v for k, v in job.items()):
            raise ValueError("Unexpected trial or seed order")
        score, steps, stop = row["score"], row["steps"], row["stop"]
        if not (0 <= score <= row["target"] and score <= steps and
                (score >= 100) == (row["at100"] is not None) and
                (score < 100 or 100 <= row["at100"] <= steps) and
                0 <= row["crossings"] <= steps and len(bytes.fromhex(row["digest"])) == 32):
            raise ValueError("Inconsistent trial")
        if row["engine"] == "delayed" and row["crossings"]:
            raise ValueError("Crossed a solid wall")
        allowed = {"filled"} if row["engine"] == "functional" else {"target"}
        if score < row["target"]:
            allowed = {"stall_limit", "collision"}
            if not steps and row["engine"] == "delayed":
                allowed = {"invalid_reset"}
        if stop not in allowed:
            raise ValueError("Incorrect stop reason")
    return rows


def report(rows):
    for name in ENGINES:
        for w, h in BOARDS:
            group = [r for r in rows if (r["engine"], r["width"], r["height"]) == (name, w, h)]
            times = [r["at100"] for r in group if r["at100"] is not None]
            print(f"{name} {w}x{h}: {len(times)}/{len(group)} reached 100, "
                  f"{mean(times) if times else 0:.1f} moves to 100 among successes, "
                  f"{sum(r['crossings'] for r in group)} edge crossings, "
                  f"{dict(Counter(r['stop'] for r in group))}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Replay all archived seeds in upstream engines")
    mode.add_argument("--save", type=Path, help="Run the benchmark and write a new archive")
    mode.add_argument("--record", type=Path, help="Save both opening games for the replay viewer")
    mode.add_argument("--engine", choices=ENGINES, help="Play a single game")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--width", type=int, default=15)
    p.add_argument("--height", type=int, default=15)
    p.add_argument("--target", type=int)
    p.add_argument("--watch", action="store_true", help="Show native observations in an ANSI terminal")
    p.add_argument("--fps", type=int, default=30)
    args = p.parse_args()
    if args.engine:
        w, h = args.width, args.height
        if not (6 <= w <= 64 and 6 <= h <= 64 and 0 <= args.seed < 2**32 and 1 <= args.fps <= 240):
            p.error("Use dimensions 6..64, an unsigned 32-bit seed and 1..240 fps")
        target = w*h-1 if args.target is None else args.target
        if not 1 <= target < w*h:
            p.error("Target must be between 1 and the board area minus one")
        job = dict(engine=args.engine, width=w, height=h, seed=args.seed, target=target)
        row, = run([job], args.fps if args.watch else 0)
        print(json.dumps(row, indent=2))
        if row["stop"] == "invalid_reset":
            raise SystemExit("Engine spawned outside the board. Choose another seed.")
        return
    if args.watch or args.target is not None:
        p.error("--watch and --target require --engine")
    if args.record:
        frames = recording()
        with args.record.open("x", encoding="utf-8") as out:
            json.dump(frames, out, separators=(",", ":"))
        return
    if args.save:
        if args.save.exists():
            p.error("Choose a new output file")
        data = dict(metadata=metadata(), games=run(schedule()))
        rows = audit(data)
        with args.save.open("x", encoding="utf-8") as out:
            json.dump(data, out, indent=2)
            out.write("\n")
    else:
        rows = audit()
        if args.verify:
            for actual, expected in zip(run(schedule()), rows, strict=True):
                if actual != expected:
                    raise ValueError(f"Replay mismatch at {expected['engine']} seed {expected['seed']}")
            print("All engine outcomes and observation/action digests matched.")
    report(rows)


if __name__ == "__main__":
    main()
