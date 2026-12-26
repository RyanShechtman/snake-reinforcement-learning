"""Neuroevolution using only episode returns. Train on 8, 10 and 15."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from numba import njit
from fast_snake import play, local_move
from local_policy import neighbors, INPUTS, PARAMS, D, load
from connected_policy import connected_move, EXTRA


@njit
def evaluate(policy, pop, n, nb, draws):
    stats = np.zeros((len(pop),4))
    trace = np.empty((0,4), np.int64)
    empty = np.empty(0, np.int64)
    goal = n*n-3
    for j in range(len(pop)):
        for draw in draws:
            score, steps, collision, stall, direct, early = play(policy, pop[j], n, nb, empty, draw, trace)
            won = int(score == goal)
            # Dense apple reward with a completion bonus and a small time cost.
            stats[j,0] += (score + .5*goal*won - steps/(12*n) - 2*collision)/goal
            stats[j,1] += score
            stats[j,2] += won
            stats[j,3] += steps
    return stats/len(draws)


def fit(args, seed):
    out = args.out/str(seed)
    out.mkdir()
    root = [seed, 91] if args.connect else seed
    rng, starts, validation = [np.random.default_rng(s) for s in np.random.SeedSequence(root).spawn(3)]
    sizes = (8,10,15)
    fixed = {n: validation.random((12, n*n-3)) for n in sizes}
    pop = rng.normal(size=(args.population, PARAMS))
    pop[:,D:] *= .4
    inputs, policy = INPUTS, local_move
    if args.connect:
        inputs, policy = INPUTS + EXTRA, connected_move
        parent = load(args.connect/str(seed)/"best.npz")
        pop = np.hstack((parent + pop*.1, rng.normal(size=(len(pop),len(EXTRA)))))
        pop[0] = np.r_[parent,np.zeros(len(EXTRA))]
    elite_n = args.population//8
    high = -np.inf
    start = time.perf_counter()
    with (out/'history.jsonl').open('x') as log:
        for gen in range(args.generations):
            n = sizes[gen%3] if gen < args.generations*2//3 else (15,8,15,10)[gen%4]
            stats = evaluate(policy, pop, n, neighbors(n), starts.random((args.games,n*n-3)))
            elite = pop[np.argsort(-stats[:,0])[:elite_n]]
            if gen%4 == 0 or gen == args.generations-1:
                checks = np.array([evaluate(policy, elite[:3], k, neighbors(k), fixed[k]) for k in sizes])
                rewards = np.average(checks[:,:,0], axis=0, weights=[1,1,2])
                j = rewards.argmax()
                if rewards[j] > high:
                    high = rewards[j]
                    best = elite[j].copy()
                    np.savez(out/"best.npz", weights=best, inputs=inputs, generation=gen, seed=seed)
                    info = dict(seed=seed,generation=gen,objective=high,validation=checks[:,j].tolist())
                    (out/"best.json").write_text(json.dumps(info,indent=2))
                    print(seed, gen, "validation mean scores", checks[:,j,1].round(1), flush=True)
            print(json.dumps(dict(epoch=gen, size=n, population=stats.mean(0).tolist(),
                                  leader=stats[:,1].max(), best=high)), file=log, flush=True)
            # Retain parents, explore their joint neighborhood and sample the
            # elite distribution. No teacher, legal move mask or action labels.
            pop = rng.normal(elite.mean(0), np.maximum(.04, elite.std(0)), size=pop.shape)
            pop[:elite_n] = elite
            pop[elite_n] = best
            offspring = pop[len(pop)//2:]
            scales = 10**rng.uniform(-1.9, -.25, (len(offspring),1))
            offspring[:] = elite[rng.integers(elite_n,size=len(offspring))] + scales*rng.normal(size=offspring.shape)
    (out/"runtime.json").write_text(json.dumps({"seconds":time.perf_counter()-start}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,123,2025])
    p.add_argument("--generations",type=int,default=84)
    p.add_argument("--population",type=int,default=72)
    p.add_argument("--games",type=int,default=5)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--connect",type=Path,help="Add time22 connectivity to the specified local runs")
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"config.json").write_text(json.dumps(vars(a),default=str,indent=2))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(fit,[a]*len(a.seeds),a.seeds))
