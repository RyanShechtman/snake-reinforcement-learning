"""Fit independent endgame heads on disjoint games from a frozen policy."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
import torch

from final_rollouts import bank, continuation
from local_policy import neighbors
import survival_policy as net
from train_final import encode, fit


SEEDS = (17, 73, 311)
BLOCK = 768
WINDOW = 12


def partition(ids, first, seed):
    lo = first + BLOCK * SEEDS.index(seed)
    boundary = first + BLOCK * len(SEEDS)
    if (len(np.unique(ids)) != len(ids) or np.any(ids < first)
            or np.any(ids >= boundary + 512)):
        raise ValueError("Expected one snapshot per game in the specified bank")
    train = (ids >= lo) & (ids < lo + BLOCK)
    valid = ids >= boundary
    if not train.any() or not valid.any():
        raise ValueError("Empty split")
    return train, valid


@njit
def sample(w, nb, state, draws, keep, rows, votes):
    """Replay alternatives with the same future food ranks as the parent.

    For a potential rescue or regression, repeat the comparison on two
    fresh futures. Skip the expensive repeats for immediate collisions.
    """
    _, first, length, direction, head = state[:5]
    outcome, count = continuation(w, nb, state[8:233].copy(), state[233:].copy(),
                                  first, length, head, direction, -1, 0, draws[0], -1, rows)
    used = 0
    for i in range(count):
        if outcome > 0 and keep[i] >= .25:
            continue
        row = rows[i]
        length, head, food, stall, direction, original = row[:6].astype(np.int64)
        body = row[9:].astype(np.int64)
        ring = np.empty(225, np.int64)
        for q in range(225):
            if body[q]:
                ring[body[q]-1] = q
        votes[used] = 0
        for a in range(3):
            if a == original:
                # Only the outcome class matters. A positive entry here
                # counts steps from the snapshot, not from this decision.
                row[6+a] = outcome
                continue
            q = nb[head, (direction + (0, -2, 2)[a]) % 8]
            if q == 225 or body[q] > 1:
                row[6+a] = -1
                continue
            result, _ = continuation(w, nb, ring.copy(), body.copy(), 1, length,
                                     head, direction, food, stall, draws[0], a, rows[:0])
            row[6+a] = result
            if (result > 0) == (outcome > 0):
                continue
            votes[used, a] = 1 if result > 0 else -1
            for draw in draws[1:]:
                for move in (original, a):
                    r, _ = continuation(w, nb, ring.copy(), body.copy(), 1, length,
                                        head, direction, food, stall, draw, move, rows[:0])
                    if r > 0:
                        votes[used, a] += 1 if move == a else -1
        if used != i:
            rows[used] = row
        used += 1
    return used


def collect(w, states, ids, seed, repeats, out):
    rng = np.random.default_rng(seed)
    nb = neighbors(15)
    buf = np.empty((225*WINDOW, 235), np.int16)
    votes = np.empty((len(buf), 3), np.int8)
    parts, counts, sources = [], [], []
    for j in range(repeats):
        for state, game in zip(states, ids):
            n = sample(w, nb, state, rng.random((3, WINDOW)), rng.random(len(buf)), buf, votes)
            parts.append(buf[:n].copy())
            counts.append(votes[:n].copy())
            sources.extend([game]*n)
        print(seed, "batch", j+1, "positions", len(sources), flush=True)
    records, delta = np.vstack(parts), np.vstack(counts)
    np.savez_compressed(out/"labels.npz", records=records, delta=delta, seeds=sources)
    return records, delta


def dataset(w, rows, delta):
    packed = torch.from_numpy(encode(w, neighbors(15), rows))
    f, prior = packed[:, :, :-1], packed[:, :, -1]
    idx = torch.from_numpy(rows[:, 5:6]).long()
    preferred = f.gather(1, idx[:, :, None].expand(-1, -1, f.shape[-1]))
    margin = prior - prior.gather(1, idx)
    change = torch.from_numpy(delta).float()
    # Counteract oversampling failures. Demand stronger evidence to switch
    # when the alternative also loses some paired continuations.
    weight = .08 + change.relu() + 2*(-change).relu() + 2*(torch.from_numpy(rows[:, 6:9]) == -1)
    other = torch.arange(3) != idx
    return (torch.cat([f, f-preferred], dim=2)[other], margin[other],
            (change[other] > 0).float(), weight[other])


def validation_data(states):
    return (neighbors(15), states, np.random.default_rng(2947).random((2*len(states), WINDOW)))


def run(args):
    torch.set_num_threads(1)
    w, states, ids, first = bank(args.bank, 222-WINDOW)
    train, valid = partition(ids, first, args.seed)
    if len(w) != net.PAIRED or args.repeats < 1:
        raise ValueError("Expected paired parent and at least one draw per board")
    out = args.out / str(args.seed)
    out.mkdir(parents=True)
    rows, delta = collect(w, states[train], ids[train], args.seed, args.repeats, out)
    data = dataset(w, rows, delta)
    validation = validation_data(states[valid])
    selected = fit(w, args.seed, data, validation, out/"fit", 18,
                   window=WINDOW, biases=(.25, 1., 1.75, 2.5))
    info = dict(seed=args.seed, first=first, repeats=args.repeats,
                train_boards=int(train.sum()), validation_boards=int(valid.sum()),
                positions=len(rows), positive=int((delta > 0).sum()),
                validation_games=len(validation[-1]), selected=selected)
    (out/"result.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=Path("runs_prevent/bank.npz"))
    p.add_argument("--out", type=Path, default=Path("runs_prevent"))
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--repeats", type=int, default=4)
    run(p.parse_args())
