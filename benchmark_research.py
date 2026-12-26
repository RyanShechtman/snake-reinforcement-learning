"""Paired games with optional step-by-step verification against SnakeEnv."""
import argparse
import hashlib
import json
from snake_metrics import summarize, compare
from pathlib import Path
import platform
import statistics
import time
import importlib.metadata

import numpy as np

from fast_snake import game_draws, play, local_move
from local_policy import neighbors
from grid_policy import grid_move, ranks
from snake_env import SnakeEnv
import forage
import grid_policy
import local_policy
import connected_policy
import survival_policy




def verify(w, fn, n, seed, trace, output):
    survival = fn is survival_policy.survival_move
    env = SnakeEnv(grid_size=n, observation_mode="gap27" if survival else "time22")
    try:
        obs, _ = env.reset(seed=seed)
        steps = last = stall = direct = first50 = 0
        while True:
            if steps == last:
                lower = sum(abs(a-b) for a,b in zip(env.food,env.snake[0]))
            if survival:
                move = survival_policy.action(w,env,obs)
            elif fn is connected_policy.connected_move:
                move = connected_policy.action(w,env,obs)
            elif fn is local_move:
                move = local_policy.action(w,env)
            elif n == 15 and len(w) <= 26:
                move = forage.action(w,env,obs)
            else:
                move = grid_policy.action(w,env,obs)
            cells = tuple(r*n+c for r,c in (env.snake[0], env.snake[-1], env.food))
            if steps >= output[1] or tuple(trace[steps]) != (*cells,move):
                raise AssertionError((n,seed,steps,cells,move,trace[steps]))
            obs, _, term, trunc, _ = env.step(move)
            steps += 1
            stall = max(stall,env.steps_without_food)
            if env.steps_without_food == 0:
                direct += int(steps-last == lower)
                last = steps
                if env.score == 50:
                    first50 = steps
            if term or trunc:
                actual = (env.score, steps, int(term and env.food is not None),stall,direct,first50)
                if actual != output:
                    raise AssertionError((actual,output))
                return
    finally:
        env.close()




def latency(fn,w,n,nb,order):
    # Full action scorer on a reproducible reset, excluding JIT and display.
    head = (n//2)*(n+1)-2
    body = np.zeros(n*n+1,np.int64)
    body[head-2:head+1] = [1,2,3]
    args = (w,n,nb,order,body,1,3,head,head-2,0,0,2,np.empty(local_policy.D+6))
    fn(*args)
    batches = []
    for _ in range(7):
        t = time.perf_counter_ns()
        for _ in range(2000):
            fn(*args)
        batches.append((time.perf_counter_ns()-t)/2000)
    return statistics.median(batches)/1000


def run(a):
    if a.games<1 or a.first<0 or not 0<=a.verify<=a.games:
        raise ValueError("Invalid game or verification count")
    a.out.mkdir(parents=True,exist_ok=False)
    config = dict(vars(a), python=platform.python_version(),
                  packages={k:importlib.metadata.version(k) for k in ("numpy","numba","gymnasium")},
                  sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          a.models+[Path(f) for f in ("snake_env.py","local_policy.py","grid_policy.py",
                                                      "connected_policy.py","fast_snake.py","benchmark_research.py",
                                                      "survival_policy.py","choice_features.py","endgame.py","forage.py")]})
    (a.out/"config.json").write_text(json.dumps(config,indent=2,default=str))
    results = {}
    with (a.out/"games.jsonl").open("x") as log:
        for n in a.sizes:
            nb = neighbors(n)
            trace = np.empty((n*n*(n*n-3),4),np.int64)
            seeds = range(a.first,a.first+a.games)
            draws = [game_draws(n,s) for s in seeds]
            results[n] = {}
            reference = None
            for path in a.models:
                neural = path.suffix == ".npz"
                fn = local_move if neural else grid_move
                if neural:
                    with np.load(path,allow_pickle=False) as checkpoint:
                        width = len(checkpoint["weights"])
                    if width in survival_policy.SHAPES:
                        fn = survival_policy.survival_move
                        w = survival_policy.load(path)
                    elif width == connected_policy.WIDTH:
                        fn = connected_policy.connected_move
                        w = connected_policy.load(path)
                    else:
                        w = local_policy.load(path)
                else:
                    w = grid_policy.load(path)
                order = np.empty(0,np.int64) if neural else ranks(n)
                name = str(path)
                rows = []
                us = latency(fn,w,n,nb,order)
                for i,seed in enumerate(seeds):
                    check = i<a.verify
                    output = play(fn,w,n,nb,order,draws[i],trace if check else trace[:0])
                    if check:
                        verify(w,fn,n,seed,trace,output)
                    score,steps,collision,stall,direct,first50 = output
                    row = dict(model=name,size=n,seed=seed,score=score,steps=steps,
                               outcome="win" if score==n*n-3 else "collision" if collision else "timeout",
                               max_stall=stall,direct=direct,steps_to_50=first50 or None,
                               verified=check,overrides=0)
                    rows.append(row)
                    print(json.dumps(row),file=log)
                log.flush()
                summary = summarize(rows)
                summary["reset_latency_us"] = us
                if reference is None:
                    reference = rows
                else:
                    summary["vs_first"] = compare(reference,rows)
                results[n][name] = summary
                print(n,name,summary["wins"],summary["mean_score"],summary["moves_per_win"],flush=True)
                (a.out/"summary.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models",nargs="+",type=Path)
    p.add_argument("--sizes",nargs="+",type=int,default=[15])
    p.add_argument("--first",type=int,required=True)
    p.add_argument("--games",type=int,required=True)
    p.add_argument("--verify",type=int,default=1)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
