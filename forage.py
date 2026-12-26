"""Food-aware linear action policy for 15x15 Snake. No online planning."""
import json
from pathlib import Path

import numpy as np
from numba import njit

from theta_teacher import PATH, CORNER, INNER


# Both branch cells occupy the same place in the cyclic ordering.
ORDER = np.empty(225, dtype=np.int64)
for i, (r, c) in enumerate(PATH + (CORNER,)):
    ORDER[15*r+c] = i
ORDER[15*INNER[0]+INNER[1]] = ORDER[0]
FEATURES = (
    "danger", "past_tail", "past_apple", "eat", "approach",
    "advance", "turn", "shortcut", "crowded_shortcut",
    "tail_margin", "food_ahead_of_tail", "near_food_shortcut",
)
ADAPTIVE = tuple(phase + name for phase in ("start_", "end_") for name in FEATURES)
RESERVE = ADAPTIVE + ("tail_buffer", "tight_jump_weight")


@njit(cache=True)
def adjacent(head, delta):
    cell = head + delta
    if cell < 0 or cell >= 225 or (abs(delta) == 1 and cell//15 != head//15):
        return -1
    return cell


@njit(cache=True)
def distance(a, b):
    return abs(a//15-b//15) + abs(a%15-b%15)


@njit(cache=True)
def heading(forward, a):
    if a == 0:
        return forward
    left = -15 * forward if abs(forward) == 1 else forward // 15
    return left if a == 1 else -left


@njit(cache=True)
def choose(w, head, forward, tail, food, length, dangers):
    # Scores for all three relative moves. No masking, fallback or food override.
    buffer = penalty = 0.
    if len(w) == 26:
        buffer, penalty = w[24], w[25]
    if len(w) >= 24:
        # Linear interpolation between learned weights as the board fills.
        fraction = (length - 3) / 221.
        w = w[:12] * (1.-fraction) + w[12:24] * fraction
    start = ORDER[head]
    gap = (ORDER[tail] - start) % 224
    target = (ORDER[food] - start) % 224
    if target == 0:
        target = 224
    dist = distance(head, food)
    best = -np.inf
    choice = 0
    for a in range(3):
        cell = adjacent(head, heading(forward, a))
        pos = head if cell < 0 else cell
        advance = (ORDER[pos] - start) % 224
        jump = 1.0 if advance > 1 else 0.0
        # Larger scales on binary hazards keep units comparable to accumulated
        # progress. All coefficients, including their signs, are trained.
        score = (w[0] * 12 * dangers[a]
                 + w[1] * 8 * (advance > gap)
                 + w[2] * 8 * (advance > target)
                 + w[3] * 4 * (cell == food)
                 + w[4] * (dist - distance(pos, food))
                 + w[5] * min(advance, 80) / 20
                 + w[6] * (a != 0)
                 + w[7] * jump
                 + w[8] * jump * length / 112
                 + w[9] * jump * min(1., max(0., (gap - advance) / 40.))
                 + w[10] * jump * (target < gap)
                 + w[11] * jump / max(1, dist)
                 + penalty * jump * (gap - advance < buffer))
        if score > best:
            best, choice = score, a
    return choice


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    weights = np.asarray(data["weights"], dtype=np.float64)
    names = {12: FEATURES, 24: ADAPTIVE, 26: RESERVE}.get(weights.size, ())
    if data["features"] != list(names) or weights.shape != (len(names),) or not np.isfinite(weights).all():
        raise ValueError("Invalid forage policy")
    return weights


def cell_id(point):
    return 15 * point[0] + point[1]


def action(weights, env, obs):
    return choose(weights, cell_id(env.snake[0]), cell_id(env.direction),
                  cell_id(env.snake[-1]), cell_id(env.food), len(env.snake), obs[:3])
