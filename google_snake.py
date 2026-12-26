"""Play the live Google Snake board with the frozen neural checkpoint."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from demo import DEFAULT_NEURAL
from portable_benchmark import read_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--headless", action="store_true", help="Run in an isolated background browser")
    p.add_argument("--legacy", action="store_true", help="Use the original strict-tail observations")
    p.add_argument("--target", type=int, default=0, help="Stop at this many apples (0 plays until termination)")
    p.add_argument("--out", type=Path, help="Save a new JSON log of observations and decisions")
    p.add_argument("--record", type=Path, help="Capture Chrome frames and timestamps in a new directory")
    p.add_argument("--verify", type=Path, nargs="+", help="Replay saved decisions offline without Chrome")
    args = p.parse_args()
    if args.verify and (args.out or args.target or args.headless or args.legacy or args.record):
        p.error("Use --verify separately from live play")
    if args.target < 0 or args.target > 252:
        p.error("Target must be between 0 and 252")
    if args.out and args.out.exists():
        p.error("Choose a new log path")
    if args.record and args.record.exists():
        p.error("Choose a new recording directory")
    config = dict(weights=read_model(DEFAULT_NEURAL)["weights"],
                  sha256=sha256(DEFAULT_NEURAL.read_bytes()).hexdigest(),
                  target=args.target, headless=args.headless, legacy=args.legacy,
                  out=str(args.out.resolve()) if args.out else None,
                  record=str(args.record.resolve()) if args.record else None)
    runner = Path(__file__).resolve().parent/"transfer"/("verify.cjs" if args.verify else "google.cjs")
    if args.verify:
        config["logs"] = [str(path.resolve()) for path in args.verify]
    try:
        process = subprocess.run(["node", str(runner)], input=json.dumps(config), text=True)
    except FileNotFoundError:
        p.error("Install Node.js and run npm ci in the project directory")
    except KeyboardInterrupt:
        return
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
