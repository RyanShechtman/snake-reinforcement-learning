"""Use the frozen checkpoint with a new Snake game. Run --help for setup."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

from demo import DEFAULT_NEURAL
from portable_benchmark import read_model

ROOT = Path(__file__).resolve().parent
DIRECTIONS = ("up", "right", "down", "left")
# Calibration examples only. The tracker and policy never receive a game ID.
DEMOS = {
    "tiles": dict(url="https://sivarampg.github.io/JS_Snake_Game/", click="Start Game",
                  food="ff0f00"),
    "wasm": dict(url="https://gnikoloff.github.io/wasm-snake/", screen=True, grid="32x16",
                 crop=[0, 48, 768, 384], heading="right", startKey="3", delay=True),
}


def model():
    return dict(weights=read_model(DEFAULT_NEURAL)["weights"],
                sha256=sha256(DEFAULT_NEURAL.read_bytes()).hexdigest())


class SnakePolicy:
    """One persistent Node evaluator. Coordinates are zero-based (column, row)."""

    def __init__(self, width, height, *, wrap=False):
        if not 6 <= width <= 64 or not 6 <= height <= 64:
            raise ValueError("Use 6 to 64 cells per side")
        self.width, self.height = width, height
        self.proc = subprocess.Popen(["node", "transfer/policy_stream.cjs"], cwd=ROOT,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self._request(dict(width=width, height=height, wrap=wrap, **model()))
        except BaseException:
            self.close()
            raise

    def _request(self, request):
        self.proc.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Snake evaluator stopped")
        result = json.loads(line)
        if "error" in result:
            raise ValueError(result["error"])
        return result

    def _cell(self, point):
        x, y = point
        if not 0 <= x < self.width or not 0 <= y < self.height or int(x) != x or int(y) != y:
            raise ValueError("Cell outside board or non-integral")
        return int(y)*self.width + int(x)

    def act(self, body, food, heading, *, stall=0, tail_blocked=False):
        """Supply the ordered body head first. Return an absolute direction string."""
        result = self._request(dict(cells=[self._cell(p) for p in reversed(body)],
                                    food=self._cell(food), heading=DIRECTIONS.index(heading),
                                    stall=int(stall), tailBlocked=bool(tail_blocked)))
        return DIRECTIONS[result["direction"]]

    def close(self):
        self.proc.stdin.close()
        self.proc.stdout.close()
        self.proc.wait(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", choices=DEMOS, help="Play a public example using saved calibration")
    src.add_argument("--url", help="HTTP(S) game URL in a fresh Chrome window")
    src.add_argument("--html", type=Path, help="Local HTML game file")
    src.add_argument("--verify", type=Path, help="Check a saved visual run offline")
    p.add_argument("--auto", action="store_true",
                   help="Find a visible canvas, try a Play/Start button and infer board settings")
    p.add_argument("--selector", default="canvas", help="CSS selector of the game surface")
    p.add_argument("--screen", action="store_true", help="Capture rendered screen pixels for DOM or WebGL games")
    p.add_argument("--grid", help="Columns x rows, e.g. 20x15. Default estimates square tile size")
    p.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                   help="Board within the surface, in canvas pixels or screen CSS pixels")
    p.add_argument("--food", help="Opening food RGB hex from --inspect, e.g. ff0f00")
    p.add_argument("--heading", choices=DIRECTIONS, help="Starting direction if ambiguous")
    p.add_argument("--tolerance", default=18, type=int, help="Channel tolerance for background and food")
    p.add_argument("--keys", choices=("arrows", "wasd"), default="arrows")
    p.add_argument("--every-key", dest="everyKey", action="store_true", help="Press a direction on every tick")
    p.add_argument("--delay", action="store_true", help="One movement is already queued before each command")
    p.add_argument("--wrap", action="store_true", help="Opposite edges connect")
    p.add_argument("--strict-tail", dest="strictTail", action="store_true", help="Entering the tail is fatal")
    p.add_argument("--click", help="Click this exact visible start button text once")
    p.add_argument("--start-key", dest="startKey", choices=["Space","Enter","1","2","3","r","p"])
    p.add_argument("--wait", type=int, default=300, help="Milliseconds to wait before calibration")
    p.add_argument("--timeout", type=int, default=1200, help="Maximum milliseconds per move")
    p.add_argument("--inspect", action="store_true", help="Print tile colors without sending directions")
    p.add_argument("--debug", action="store_true", help="Print changes in measured foreground cells")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--target", type=int, default=10, help="Stop after this many observed apples, 0 for no target")
    p.add_argument("--max-moves", dest="maxMoves", type=int, default=0)
    p.add_argument("--out", type=Path, help="New JSON file for the measured trace")
    args = p.parse_args(argv)
    if args.verify:
        if args.out or args.inspect:
            p.error("Use --verify separately from capture")
        return args
    if args.demo:
        for key, value in DEMOS[args.demo].items():
            if getattr(args, key) in (None, False):
                setattr(args, key, value)
    del args.demo
    if args.html:
        if not args.html.is_file():
            p.error("Local HTML file not found")
        args.url = args.html.resolve().as_uri()
    elif urlsplit(args.url).scheme not in ("http", "https") or not urlsplit(args.url).hostname:
        p.error("Provide an HTTP(S) URL or use --html")
    del args.html
    if args.grid:
        if not re.fullmatch(r"\d+[xX]\d+", args.grid):
            p.error("Use --grid 20x15")
        args.grid = list(map(int, args.grid.lower().split("x")))
        if not all(6 <= v <= 64 for v in args.grid):
            p.error("Use 6 to 64 cells per side")
    if args.food:
        if not re.fullmatch(r"#?[0-9a-fA-F]{6}", args.food):
            p.error("Use a six-digit RGB hex value for --food")
        args.food = list(bytes.fromhex(args.food.lstrip("#")))
    if args.heading is not None:
        args.heading = DIRECTIONS.index(args.heading)
    if min(args.target, args.maxMoves, args.wait) < 0 or args.timeout < 1 or not 0 <= args.tolerance < 128:
        p.error("Invalid timing, target, move limit or color tolerance")
    if args.out:
        if args.out.exists() or args.inspect:
            p.error("Use a fresh --out path when playing")
        args.out = str(args.out.resolve())
    return args


def main():
    args = parse()
    config = model()
    if args.verify:
        runner = "verify_pixels.cjs"
        config["log"] = json.loads(args.verify.read_text())
    else:
        runner = "browser_player.cjs"
        config["opts"] = vars(args)
    try:
        result = subprocess.run(["node", str(ROOT/"transfer"/runner)], cwd=ROOT,
                                input=json.dumps(config), text=True)
    except KeyboardInterrupt:
        return
    except FileNotFoundError:
        raise SystemExit("Install Node 24 and run npm ci --ignore-scripts")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
