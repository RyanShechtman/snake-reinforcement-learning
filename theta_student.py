"""Train and play a feed-forward route imitation policy. No teacher at inference."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch
from torch import nn

from snake_env import SnakeEnv


def features(head, obs):
    # time22 contains the heading and three immediately adjacent food indicators.
    return (*head, int(obs[3:7].argmax()), int(obs[18] + 2*obs[19] + 3*obs[20]))


def encode(keys, mode):
    r, c, d, food = keys.T
    coords = torch.stack((r, c), dim=1).float() / 14
    if mode == "categorical":
        coords = torch.cat((torch.eye(15)[r], torch.eye(15)[c]), dim=1)
    return torch.cat((coords, torch.eye(4)[d], torch.eye(4)[food, 1:]), dim=1)


def network(mode):
    width = 37 if mode == "categorical" else 9
    return nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 64),
                         nn.ReLU(), nn.Linear(64, 3))


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = network(checkpoint["mode"])
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint["mode"], checkpoint["seed"]


def samples(root, seeds):
    counts = sum(np.load(root / f"{s}.npy", allow_pickle=False) for s in seeds)
    return counts


def unpack(counts, mode):
    idx = np.argwhere(counts)
    keys = torch.from_numpy(idx[:, :4]).long()
    return (keys, encode(keys, mode), torch.from_numpy(idx[:, 4]).long(),
            torch.from_numpy(counts[tuple(idx.T)]).long())


@torch.no_grad()
def metrics(model, data):
    keys, x, y, counts = data
    logits = model(x)
    correct = logits.argmax(1) == y
    fork = (keys[:, 0] == 1) & (keys[:, 1] == 0)
    margin = logits.gather(1, y[:, None]).flatten() - logits.scatter(1, y[:, None], -torch.inf).amax(1)
    return dict(actions=int(counts.sum()), distinct=len(y),
                errors=int(counts[~correct].sum()), distinct_errors=int((~correct).sum()),
                fork_actions=int(counts[fork].sum()), fork_errors=int(counts[fork & ~correct].sum()),
                min_margin=float(margin.min()), error_keys=keys[~correct][:10].tolist())


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def train(a):
    seeds = list(range(a.first_demo, a.first_demo + 12))
    tr = samples(a.demos, seeds[:9])
    va = samples(a.demos, seeds[9:])
    conflicts = int((((tr + va) > 0).sum(-1) > 1).sum())
    if conflicts:
        raise ValueError(f"{conflicts} observations have conflicting labels")
    training = unpack(tr, a.mode)
    validation = unpack(va, a.mode)
    torch.manual_seed(a.seed)
    model = network(a.mode)
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    _, x, y, _ = training
    best = None
    history = []
    for epoch in range(1, a.epochs + 1):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        if epoch % 50 == 0 or epoch == a.epochs:
            v = metrics(model, validation)
            history.append(dict(epoch=epoch, loss=loss.item(), validation=v))
            key = (-v["distinct_errors"], v["min_margin"])
            if best is None or key > best:
                best = key
                torch.save(dict(mode=a.mode, seed=a.seed, epoch=epoch,
                                state=model.state_dict()), a.out / "best.pth")
                result = dict(epoch=epoch, conflicts=conflicts, train_seeds=seeds[:9],
                              validation_seeds=seeds[9:], train=metrics(model, training),
                              validation=v, parameters=sum(p.numel() for p in model.parameters()))
    write(a.out / "history.json", history)
    write(a.out / "fit.json", result)
    print(result, flush=True)


@torch.inference_mode()
def play(env, model, inputs, seed):
    t = time.perf_counter()
    obs, _ = env.reset(seed=seed)
    steps = last = stall = wait = 0
    milestones = {}
    while True:
        key = features(env.snake[0], obs)
        move = int(model(inputs[key]).argmax())
        obs, _, term, trunc, _ = env.step(move)
        steps += 1
        stall = max(stall, env.steps_without_food)
        if env.steps_without_food == 0:
            wait = max(wait, steps - last)
            last = steps
            if env.score in (150, 180, 200, 218, 219, 220, 221, 222):
                milestones[env.score] = steps
        if term or trunc:
            outcome = "win" if env.score == 222 else "timeout" if trunc else "collision"
            return dict(evaluation_seed=seed, score=env.score, outcome=outcome,
                        steps=steps, max_stall=stall, max_food_wait=wait,
                        milestone_steps=milestones, action_overrides=0,
                        last_input=key, last_action=move, runtime_seconds=time.perf_counter()-t)


def play_batch(checkpoint, seeds):
    torch.set_num_threads(1)
    model, mode, train_seed = load(checkpoint)
    # Cache only the input encoding. Run the network on every move.
    shape = (15, 15, 4, 4)
    keys = torch.cartesian_prod(*(torch.arange(n) for n in shape))
    inputs = encode(keys, mode).reshape(*shape, -1)
    env = SnakeEnv(grid_size=15, observation_mode="time22")
    rows = []
    try:
        for seed in seeds:
            row = play(env, model, inputs, seed)
            row.update(policy=mode, checkpoint=str(checkpoint), training_seed=train_seed)
            rows.append(row)
    finally:
        env.close()
    return rows


def summarize(rows):
    wins = [r["steps"] for r in rows if r["outcome"] == "win"]
    result = dict(games=len(rows), wins=len(wins), win_rate=len(wins)/len(rows),
                  mean_score=statistics.mean(r["score"] for r in rows),
                  collisions=sum(r["outcome"] == "collision" for r in rows),
                  timeouts=sum(r["outcome"] == "timeout" for r in rows),
                  max_stall=max(r["max_stall"] for r in rows),
                  max_food_wait=max(r["max_food_wait"] for r in rows),
                  mean_steps_per_win=statistics.mean(wins) if wins else None,
                  failing_seeds=[r["evaluation_seed"] for r in rows if r["outcome"] != "win"])
    return result


def evaluate(a):
    rows = []
    with (a.out / "games.jsonl").open("x", encoding="utf-8") as log:
        for start in range(a.first, a.first + a.games, 10):
            batch = play_batch(a.checkpoint, range(start, min(start+10, a.first+a.games)))
            for row in batch:
                print(json.dumps(row), file=log, flush=True)
            rows.extend(batch)
            print(summarize(rows), flush=True)
    write(a.out / "summary.json", summarize(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--demos", type=Path, default=Path("runs_student/demos_710000"))
    t.add_argument("--first-demo", type=int, default=710000)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--epochs", type=int, default=800)
    t.add_argument("--mode", choices=["normalized", "categorical"], required=True)
    t.set_defaults(fn=train)
    e = sub.add_parser("eval")
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--first", type=int, required=True)
    e.add_argument("--games", type=int, required=True)
    e.set_defaults(fn=evaluate)
    for cmd in (t, e):
        cmd.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "fn"}
    config.update(grid_size=15, timeout=225, python=platform.python_version(),
                  packages={k: importlib.metadata.version(k) for k in ("numpy","torch","gymnasium","numba","pygame")},
                  sha256={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                          for f in ("theta_student.py", "snake_env.py", "collect_theta.py", "theta_teacher.py")})
    write(a.out / "config.json", config)
    a.fn(a)


if __name__ == "__main__":
    main()
