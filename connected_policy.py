"""Neural variant using the existing time22 connectivity measurements.

Only the fast simulator reproduces SnakeEnv's component calculation. The
deployed model consumes obs[11:17] and never searches for a path.
"""
from pathlib import Path
import numpy as np
from numba import njit
from local_policy import D, PARAMS, INPUTS, neighbors, observe, score

EXTRA = ("tail_access","area_fraction","area_relative","small_region","all_free",
         "food_tail","food_crowded","stall_approach","food_only_exit","free_deficit")
WIDTH = PARAMS + len(EXTRA)


@njit
def component_features(n, nb, body, first, head, food, forward, x):
    # Match analyze_move in SnakeEnv. Reuse the connected component for
    # non-growing candidates that lie in the same region.
    size = n*n
    seen = np.zeros(size+1, np.int64)
    stack = np.empty(size, np.int64)
    for a in range(3):
        p = nb[head,(forward+(0,-2,2)[a])%8]
        x[D+a] = 0.
        x[D+3+a] = 0.
        if len(x) >= D+9:
            x[D+6+a] = 0.
        if p == size or body[p] > first:
            continue
        if seen[p] and p != food:
            other = seen[p]-1
            x[D+a] = x[D+other]
            x[D+3+a] = x[D+3+other]
            if len(x) >= D+9:
                x[D+6+a] = x[D+6+other]
            continue
        stack[0] = p
        count = top = 1
        seen[p] = a+1
        cutoff = first + int(p!=food)
        while top:
            top -= 1
            here = stack[top]
            for j in range(0,8,2):
                q = nb[here,j]
                if q == size:
                    continue
                if body[q] == cutoff:
                    x[D+3+a] = 1.
                if body[q] < cutoff and seen[q] != a+1:
                    seen[q] = a+1
                    stack[top] = q
                    top += 1
                    count += 1
        x[D+a] = count
        if len(x) >= D+9:
            x[D+6+a] = int(seen[food] == a+1)
        # An eating move retains the tail, so its region is not reusable.
        if p == food:
            seen[:] = 0


@njit
def decide(w, n, nb, body, first, length, head, tail, food, stall, direction, x):
    high, best = -np.inf, 0
    most = max(1.,x[D],x[D+1],x[D+2])
    for a in range(3):
        d = (direction+(0,-2,2)[a])%8
        observe(x,n,nb,body,first,length,head,tail,food,stall,a,d)
        base = score(w,x)
        tail_access = x[D+3+a]
        fraction = x[D+a]/(n*n-length+1)
        relative = x[D+a]/most
        z = (base + w[PARAMS]*tail_access*4 + w[PARAMS+1]*fraction*2
             + w[PARAMS+2]*relative*3 + w[PARAMS+3]*(relative<.5)*3
             + w[PARAMS+4]*(fraction>=.98) + w[PARAMS+5]*x[1]*tail_access
             + w[PARAMS+6]*x[1]*x[16] + w[PARAMS+7]*x[17]*x[2]
             + w[PARAMS+8]*x[1]*x[7] + w[PARAMS+9]*(most-x[D+a])/(n*n))
        if z > high:
            high, best = z, a
    return best


@njit
def connected_move(w,n,nb,order,body,first,length,head,tail,food,stall,direction,x):
    component_features(n,nb,body,first,head,food,direction,x)
    return decide(w,n,nb,body,first,length,head,tail,food,stall,direction,x)


def load(path):
    with np.load(Path(path), allow_pickle=False) as f:
        w = f["weights"]
        if tuple(f["inputs"]) != INPUTS+EXTRA or w.shape != (WIDTH,) or not np.isfinite(w).all():
            raise ValueError("Invalid connectivity checkpoint")
        return w


def action(w,env,obs):
    n = env.grid_size
    body = np.zeros(n*n+1, dtype=np.int64)
    for i, (r,c) in enumerate(reversed(env.snake),1):
        body[r*n+c] = i
    x = np.empty(D+6)
    x[D:D+3] = np.rint(obs[11:14]*n*n)
    x[D+3:] = obs[14:17]
    def idx(p):
        return p[0]*n+p[1]
    d = 2*((-1,0),(0,1),(1,0),(0,-1)).index(env.direction)
    return decide(w,n,neighbors(n),body,1,len(env.snake),idx(env.snake[0]),
                  idx(env.snake[-1]),idx(env.food),env.steps_without_food,d,x)
