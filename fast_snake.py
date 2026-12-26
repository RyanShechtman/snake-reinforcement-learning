"""Training and batched evaluation with SnakeEnv-compatible food and reset rules."""
import numpy as np
from numba import njit

from local_policy import D, select


def game_draws(n, seed):
    # Same ordered free-cell indices as successive _spawn_food calls.
    rng = np.random.default_rng(seed)
    return np.array([(rng.integers(m)+.5)/m for m in range(n*n-3, 0, -1)])


@njit
def local_move(w, n, nb, order, body, first, length, head, tail, food, stall, direction, scratch):
    return select(w, n, nb, body, first, length, head, tail, food, stall, direction, scratch)


@njit
def play(policy, weights, n, nb, order, draws, trace, stop_score=0, snapshot=None):
    area = n*n
    ring = np.empty(area, np.int64)
    body = np.zeros(area+1, np.int64)
    head = (n//2)*(n+1)-2
    for j in range(3):
        ring[j] = head-2+j
        body[ring[j]] = j+1
    first, length, direction = 1, 3, 2
    stall = max_stall = direct = first50 = 0
    scratch = np.empty(D+6)
    food = -1
    lower = 0
    # Training snapshots are taken just after eating. Stall is zero and
    # draws still supplies the next apple. Normal games always start at zero.
    start = 0
    if snapshot is not None and snapshot[0]>0:
        start,first,length,direction,head,max_stall,direct,first50 = snapshot[:8]
        ring[:] = snapshot[8:8+area]
        body[:] = snapshot[8+area:]
    for step in range(start+1, (area-3)*area+1):
        if food == -1:
            idx = int(draws[length-3]*(area-length))
            for q in range(area):
                if body[q] < first:
                    if idx == 0:
                        food = q
                        break
                    idx -= 1
            lower = abs(food//n-head//n)+abs(food%n-head%n)
        tail = ring[(first-1)%area]
        a = policy(weights, n, nb, order, body, first, length, head, tail, food, stall, direction, scratch)
        if len(trace):
            trace[step-1,0] = head
            trace[step-1,1] = tail
            trace[step-1,2] = food
            trace[step-1,3] = a
        direction = (direction+(0,-2,2)[a])%8
        head = nb[head,direction]
        if head == area or body[head] > first:
            return length-3, step, 1, max(max_stall, stall+1), direct, first50
        ring[(step+2)%area] = head
        body[head] = step+3
        if head == food:
            direct += int(stall+1 == lower)
            length += 1
            if length == 53:
                first50 = step
            if length == area or length-3 == stop_score:
                if snapshot is not None and length-3 == stop_score:
                    snapshot[:8] = (step,first,length,direction,head,max_stall,direct,first50)
                    snapshot[8:8+area] = ring
                    snapshot[8+area:] = body
                return length-3, step, 0, max_stall, direct, first50
            food = -1
            stall = 0
        else:
            first += 1
            stall += 1
            max_stall = max(stall, max_stall)
            if stall == area:
                return length-3, step, 0, max_stall, direct, first50
    raise ValueError("Unreachable episode length")
