"""Shared neural action scorer using local occupancy and food. No route input."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit

INPUTS = ("danger", "food", "closer", "aligned", "turn", "wall", "exits",
          "no_exit", "one_exit", "local_split", "corner_cut", "tail_contact",
          "oldest_contact", "adjacent_body", "diagonal_body", "wall_ahead",
          "filled", "stall", "food_distance", "tail_distance", "free_ahead",
          "turn_right", "tail_step", "bias")
D = len(INPUTS)
H = 6
# A linear skip plus six nonlinear (ReLU) hidden units. Absorb output
# magnitudes into input weights, with three positive and three negative units.
PARAMS = (1+H)*D


@lru_cache(None)
def neighbors(n):
    if n < 8:
        raise ValueError("Minimum size is 8")
    table = np.full((n*n+1, 8), n*n, dtype=np.int64)
    for cell in range(n*n):
        r, c = divmod(cell, n)
        for j, (dr, dc) in enumerate(((-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1))):
            if 0 <= r+dr < n and 0 <= c+dc < n:
                table[cell,j] = (r+dr)*n+c+dc
    return table


@njit(cache=True)
def manhattan(i, j, n):
    return abs(i//n - j//n) + abs(i%n - j%n)


@njit(cache=True)
def observe(x, n, nb, body, first, length, head, tail, food, stall, move, direction):
    # body stores increasing insertion timestamps. Older than first means free.
    size = n*n
    p = nb[head,direction]
    eating = p == food
    cutoff = first + int(not eating)
    blocked = p == size or body[p] >= cutoff
    if p == size:
        p = head
    adjacent = diag = 0
    oldest = 0.
    # Five neighbors around the landing square, from left to right.
    # A pair of open sides separated by occupied cells can split free space.
    sides = 0
    for k in range(5):
        q = nb[p,(direction+k-2)%8]
        if q != size and body[q] < cutoff:
            sides |= 1 << k
        elif q != size:
            if k%2:
                diag += 1
            else:
                adjacent += 1
                oldest = max(oldest, (first+length-body[q])/length)
    left = sides & 1
    front = (sides>>2) & 1
    right = (sides>>4) & 1
    exits = left+front+right
    cut = int(left and front and not (sides & 2)) + int(right and front and not (sides & 8))
    dist = manhattan(head, food, n)
    x[0] = 5.*blocked
    x[1] = 3.*eating
    x[2] = dist-manhattan(p, food, n)
    x[3] = float(int(p//n == food//n or p%n == food%n))
    x[4] = int(move != 0)
    x[5] = int(p//n == 0 or p%n == 0 or p//n == n-1 or p%n == n-1)
    x[6] = exits/3.
    x[7] = 3.*(exits == 0)
    x[8] = int(exits == 1)
    x[9] = 2.*(left and right and not front)
    x[10] = 2.*cut
    x[11] = int(manhattan(p,tail,n) == 1)
    x[12] = oldest
    x[13] = adjacent/2.
    x[14] = diag/2.
    x[15] = int(nb[p,direction] == size)
    x[16] = length/size
    x[17] = stall/size
    x[18] = dist/n
    x[19] = manhattan(p,tail,n)/n
    x[20] = front
    x[21] = int(move == 2)
    x[22] = int(p == tail)
    x[23] = 1.


@njit(cache=True)
def score(w, x):
    value = 0.
    for j in range(1+H):
        z = 0.
        for k in range(D):
            z += w[j*D+k]*x[k]
        if j == 0:
            value = z
        elif z > 0:
            value += z if j <= H//2 else -z
    return value


@njit(cache=True)
def select(w, n, nb, body, first, length, head, tail, food, stall, forward, x):
    high, best = -np.inf, 0
    for move in range(3):
        direction = (forward + (0, -2, 2)[move]) % 8
        observe(x, n, nb, body, first, length, head, tail, food, stall, move, direction)
        value = score(w, x)
        if value > high:
            high, best = value, move
    return best


def load(path):
    with np.load(Path(path), allow_pickle=False) as f:
        w = f["weights"]
        if tuple(f["inputs"]) != INPUTS or w.shape != (PARAMS,) or not np.isfinite(w).all():
            raise ValueError("Invalid neural checkpoint")
        return w


def action(w, env):
    n = env.grid_size
    body = np.zeros(n*n+1, dtype=np.int64)
    for i, (r,c) in enumerate(reversed(env.snake), 1):
        body[r*n+c] = i
    def index(point):
        return point[0]*n + point[1]
    direction = ((-1,0),(0,1),(1,0),(0,-1)).index(env.direction)*2
    return select(w, n, neighbors(n), body, 1, len(env.snake), index(env.snake[0]),
                  index(env.snake[-1]), index(env.food), env.steps_without_food, direction,
                  np.empty(D))
