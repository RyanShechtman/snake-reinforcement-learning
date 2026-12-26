"""Deterministic reference policy for normal 15x15 SnakeEnv starts.

Based on the spanning theta graph in Graafsma et al., Playing Snake on
a Graph, Lemma 3.4. The policy assumes an aligned body. It does not try
to recover from arbitrary boards or from another policy's deviations.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import time

from snake_env import SnakeEnv


def common_path():
    """Return the shared path oriented to match the reset heading."""
    cells = [(r, 0) for r in range(1, 15)]
    for r in range(14, 1, -1):
        cols = range(1, 15) if r % 2 == 0 else range(14, 0, -1)
        cells.extend((r, c) for c in cols)
    for c in range(14, 1, -1):
        rows = (1, 0) if c % 2 == 0 else (0, 1)
        cells.extend((r, c) for r in rows)
    cells.append((0, 1))
    return tuple(reversed(cells))


PATH = common_path()
FORK = PATH[-1]
CORNER, INNER = (0, 0), (1, 1)
NEXT = dict(zip(PATH, PATH[1:]))
NEXT[CORNER] = NEXT[INNER] = PATH[0]


def action(head, direction, food):
    """Use only absolute head/food positions and current heading."""
    # Each lap takes 224 moves. At length 224 a repeated cell is at
    # worst the departing tail. The alternate branch can be chosen
    # whenever the current apple is there, even just after passing it.
    if head == FORK:
        target = INNER if food == INNER else CORNER
    else:
        target = NEXT[head]
    dr, dc = direction
    delta = target[0] - head[0], target[1] - head[1]
    return (direction, (-dc, dr), (dc, -dr)).index(delta)


def play(seed):
    env = SnakeEnv(grid_size=15, observation_mode="time22")
    steps = max_stall = max_wait = last_eat = 0
    milestones = {}
    start = time.perf_counter()
    try:
        env.reset(seed=seed)
        while True:
            move = action(env.snake[0], env.direction, env.food)
            _, _, terminated, truncated, _ = env.step(move)
            steps += 1
            max_stall = max(max_stall, env.steps_without_food)
            if env.steps_without_food == 0:
                max_wait = max(max_wait, steps - last_eat)
                last_eat = steps
                if env.score in (150, 180, 200, 218, 219, 220, 221, 222):
                    milestones[env.score] = steps
            if terminated or truncated:
                break
        outcome = "win" if env.score == 222 else "timeout" if truncated else "collision"
        return dict(policy="theta", checkpoint=None, training_seed=None,
                    evaluation_seed=seed, score=env.score, outcome=outcome,
                    steps=steps, max_stall=max_stall, max_food_wait=max_wait,
                    milestone_steps=milestones, action_overrides=0,
                    runtime_seconds=time.perf_counter() - start)
    finally:
        env.close()


def summarize(rows):
    wins = [r["steps"] for r in rows if r["outcome"] == "win"]
    failed = [r["evaluation_seed"] for r in rows if r["outcome"] != "win"]
    return dict(games=len(rows), wins=len(wins), win_rate=len(wins) / len(rows),
                collisions=sum(r["outcome"] == "collision" for r in rows),
                timeouts=sum(r["outcome"] == "timeout" for r in rows),
                failing_seeds=failed,
                max_stall=max(r["max_stall"] for r in rows),
                max_food_wait=max(r["max_food_wait"] for r in rows),
                mean_steps_per_win=statistics.mean(wins) if wins else None,
                min_steps_per_win=min(wins, default=None),
                max_steps_per_win=max(wins, default=None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.seed < 0 or min(args.games, args.workers) < 1:
        p.error("Use a nonnegative seed and positive game and worker counts")
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(first_seed=args.seed, games=args.games, workers=args.workers,
                  grid_size=15, observation_mode="time22", timeout=225,
                  policy_inputs=["head", "direction", "food"],
                  python=platform.python_version(),
                  packages={pkg: importlib.metadata.version(pkg)
                            for pkg in ("gymnasium", "numpy", "numba", "pygame")},
                  sha256={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                          for f in ("snake_env.py", "theta_teacher.py")})
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    seeds = range(args.seed, args.seed + args.games)
    rows = []
    start = time.perf_counter()
    with (args.out / "games.jsonl").open("x", encoding="utf-8") as log:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(play, seeds):
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
                if len(rows) % 10 == 0 or row["outcome"] != "win":
                    print(len(rows), "/", args.games, summarize(rows), flush=True)
    result = summarize(rows)
    result["wall_seconds"] = time.perf_counter() - start
    (args.out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["failing_seeds"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
