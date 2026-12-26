"""Size-aware transfer of the food-aware policy. No online planning."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from numba import njit
from local_policy import neighbors, manhattan


def load(path):
    from forage import load as legacy_load
    data = json.loads(Path(path).read_text())
    if data.get("kind") != "adaptive_space":
        return legacy_load(path)
    w = np.asarray(data["weights"],np.float64)
    if w.shape != (32,) or not np.isfinite(w).all():
        raise ValueError("Invalid adaptive space checkpoint")
    return w


@lru_cache(None)
def ranks(n):
    """Even grids have one cycle. Odd grids have two overlapping cycles."""
    if n < 8:
        raise ValueError("Grid size must be >= 8")
    odd = n%2
    path = [(r,0) for r in range(odd, n)]
    for r in range(n-1, 2*odd-1, -1):
        cols = range(1,n) if r%2 != odd else range(n-1,0,-1)
        path.extend((r,c) for c in cols)
    if odd:
        for c in range(n-1,1,-1):
            path.extend((r,c) for r in ((1,0) if c%2 == 0 else (0,1)))
        path.append((0,1))
        path.reverse()
        path.append((0,0))
    board = np.full((n,n), -1, dtype=np.int64)
    for i, cell in enumerate(path):
        board[cell] = i
    if odd:
        board[1,1] = board[0,0]
    # Keep the reset body in increasing order, including the 8x8 and
    # 9x9 starts whose tail is on the left edge.
    mid = n//2
    if mid < 5 or board[mid,mid-2] < board[mid,mid-3]:
        board = board[:,::-1]
    if board[mid,mid-2] < board[mid,mid-3]:
        board = len(path)-1-board
    if not (np.diff(board[mid, mid-4:mid-1]) == 1).all() or board.min() < 0:
        raise ValueError("Invalid reset alignment")
    return board.flatten()


@njit
def grid_move(w, n, nb, order, body, first, length, head, tail, food, stall, direction, x):
    area = n*n
    period = area-n%2
    gap = (order[tail]-order[head])%period
    target = (order[food]-order[head])%period
    if target == 0:
        target = period
    progress = (length-3)/(area-4)
    for j in range(12):
        x[j] = w[j]
        if len(w) >= 24:
            x[j] = (1.-progress)*w[j] + progress*w[12+j]
    dist = manhattan(head,food,n)
    high, best = -np.inf, 0
    for a in range(3):
        cell = nb[head,(direction+(0,-2,2)[a])%8]
        danger = cell == area or body[cell] > first
        pos = head if cell == area else cell
        d = (order[pos]-order[head])%period
        jump = int(d>1)
        margin = gap-d
        value = (12*x[0]*danger + 8*x[1]*(d>gap) + 8*x[2]*(d>target)
                 + 4*x[3]*(cell==food) + x[4]*(dist-manhattan(pos,food,n))
                 + x[5]*min(d,80)/20 + x[6]*(a!=0) + x[7]*jump
                 + x[8]*jump*length/(period/2)
                 + x[9]*jump*min(1.,max(0.,margin/40.))
                 + x[10]*jump*(target<gap) + x[11]*jump/max(1,dist))
        if len(w) >= 26:
            value += w[25]*jump*(margin<w[24])
        if len(w) == 32:
            # Is the proposed jump using up the remaining room? A short
            # shortcut can be useful even when a large one would be wasteful.
            reach = max(1, min(gap, target))
            value += jump * (w[26]*d/reach + w[27]*(d < n)
                             + w[28]*(target-gap)/period
                             + w[29]*gap/(area-length)
                             + w[30]*(target-d < n) + w[31]*(margin < n))
        if value > high:
            high, best = value, a
    return best


def action(w, env, obs):
    n = env.grid_size
    board = np.zeros(n*n+1, np.int64)
    r,c = env.snake[0]
    head = r*n+c
    f,g = env.food
    tr,tc = env.snake[-1]
    direction = ((-1,0),(0,1),(1,0),(0,-1)).index(env.direction)*2
    nb = neighbors(n)
    for a, offset in enumerate((0,-2,2)):
        board[nb[head,(direction+offset)%8]] = 2*int(obs[a])
    return grid_move(w,n,nb,ranks(n),board,1,len(env.snake),head,tr*n+tc,f*n+g,
                     env.steps_without_food,direction,np.empty(12))
