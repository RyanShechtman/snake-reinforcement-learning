"""Controlled hyperparameter and reward ablations for Snake."""
import argparse
import copy
from collections import deque
import json
from pathlib import Path
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from snake_env import SnakeEnv
from model import build_model, load_model, expand_legacy_model
from evaluation import evaluate


torch.set_num_threads(1)


@torch.no_grad()
def td_target(model, target_model, next_states, rewards, dones, gamma, algorithm):
    if algorithm == "ddqn":
        # Online network selects the action; target network evaluates it.
        next_actions = model(next_states).argmax(dim=1, keepdim=True)
        next_q = target_model(next_states).gather(1, next_actions).squeeze(1)
    elif algorithm == "dqn":
        # Original DQN target for the matched control experiment.
        next_q = target_model(next_states).max(dim=1).values
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return rewards + gamma * (1 - dones) * next_q


DEFAULTS = dict(gamma=0.99, learning_rate=0.00025, replay_capacity=50000,
                batch_size=64, epsilon_min=0.002, epsilon_decay=0.998,
                hidden_size=128, train_freq=4, target_update_freq=200,
                trap_penalty=1.0, trap_disable_score=None, win_reward=300.0,
                safe_exploration=False)


def experiment_name(algorithm, gap_penalty, gap_start_score, **settings):
    name = "double_dqn17" if algorithm == "ddqn" else "dqn17"
    if gap_penalty:
        name += f"_gap_{gap_penalty:g}_from_{gap_start_score}"
    labels = {"gamma":"gamma", "learning_rate":"lr", "replay_capacity":"replay",
              "batch_size":"batch", "epsilon_min":"epsmin", "epsilon_decay":"epsdecay",
              "hidden_size":"hidden", "train_freq":"trainfreq", "target_update_freq":"targetfreq",
              "trap_penalty":"trap", "trap_disable_score":"trapoff", "win_reward":"winreward",
              "safe_exploration":"safeexplore"}
    for key, default in DEFAULTS.items():
        value = settings.get(key, default)
        if value != default:
            name += f"_{labels[key]}" if isinstance(value, bool) else f"_{labels[key]}_{value:g}"
    return name


def train(seed, algorithm="dqn", gap_penalty=0.0, gap_start_score=200,
          episodes=3500, validation_episodes=30, run_root="runs_tuning",
          validation_interval=0, observation_mode="legacy17", init_checkpoint=None,
          epsilon_start=1.0, **overrides):
    settings = {**DEFAULTS, **overrides}
    if set(settings) != set(DEFAULTS):
        raise ValueError("Unknown training setting")
    gamma = settings["gamma"]
    learning_rate = settings["learning_rate"]
    replay_capacity = settings["replay_capacity"]
    batch_size = settings["batch_size"]
    epsilon_min = settings["epsilon_min"]
    epsilon_decay = settings["epsilon_decay"]
    train_freq = settings["train_freq"]
    target_update_freq = settings["target_update_freq"]
    name = experiment_name(algorithm, gap_penalty, gap_start_score, **settings)
    if observation_mode != "legacy17":
        name = name.replace("17", str({"food21": 21, "time22": 22}[observation_mode]), 1)
    if init_checkpoint is not None:
        name += "_transfer"
    if epsilon_start != 1.0:
        name += f"_epsstart_{epsilon_start:g}"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    run_dir = Path(run_root) / name / f"seed_{seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Existing results in {run_dir}; use a different --run-root to avoid overwriting them.")
    run_dir.mkdir(parents=True, exist_ok=True)
    env = SnakeEnv(grid_size=15, observation_mode=observation_mode,
                   gap_penalty=gap_penalty, gap_start_score=gap_start_score,
                   trap_penalty=settings["trap_penalty"], trap_disable_score=settings["trap_disable_score"],
                   win_reward=settings["win_reward"])
    env.action_space.seed(seed)

    epsilon = epsilon_start
    if init_checkpoint is not None:
        source = load_model(init_checkpoint)
        if source[0].out_features != settings["hidden_size"]:
            raise ValueError("Source hidden size must match --hidden-size")
        model = expand_legacy_model(source, observation_mode)
    else:
        model = build_model(observation_mode, grid_size=15, hidden_size=settings["hidden_size"])
    target_model = copy.deepcopy(model)
    target_model.eval()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    replay_buffer = deque(maxlen=replay_capacity)

    config = dict(seed=seed, algorithm=algorithm, gap_penalty=gap_penalty,
                  gap_start_score=gap_start_score, episodes=episodes,
                  observation_mode=observation_mode, grid_size=15, timeout=225,
                  init_checkpoint=str(init_checkpoint) if init_checkpoint else None,
                  movement_penalty=0.0, timeout_penalty=0.0, replay_capacity=replay_capacity,
                  gamma=gamma, epsilon_start=epsilon, epsilon_min=epsilon_min,
                  epsilon_decay=epsilon_decay, learning_rate=learning_rate,
                  batch_size=batch_size, train_freq=train_freq,
                  target_update_freq=target_update_freq, torch_threads=1,
                  validation_seed=20000, validation_episodes=validation_episodes,
                  development_eval_seed=10000, validation_interval=validation_interval,
                  hidden_size=settings["hidden_size"], trap_penalty=settings["trap_penalty"],
                  trap_disable_score=settings["trap_disable_score"], win_reward=settings["win_reward"],
                  safe_exploration=settings["safe_exploration"])
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Algorithm: {algorithm}; gap penalty: {gap_penalty:g}; gap start score: {gap_start_score}")
    print(f"Settings: {settings}; observations: {observation_mode}; init: {init_checkpoint}; epsilon start: {epsilon_start}")
    print(f"Output: {run_dir}")

    env_steps = 0
    gradient_updates = 0
    episode_returns, episode_scores, episode_steps = [], [], []
    episode_wins, episode_new_gaps, episode_gap_costs = [], [], []
    episode_final_opportunities, episode_final_taken = [], []
    episode_trap_costs, episode_exploration, episode_safe_exploration = [], [], []
    validation_records = []
    best_key = (-1.0, -1.0)
    best_checkpoint = None
    validation_time = 0.0
    checkpoints = {100, 300, 500, 1000, episodes // 2, 2500, 3000, episodes}
    # Preserve the old 3500-episode schedule unless explicitly requested.
    validation_points = {1000, episodes // 2, 2500, 3000, episodes}
    if episodes > 3500:
        validation_points |= set(range(3500, episodes + 1, 500))
    if validation_interval:
        validation_points |= set(range(validation_interval, episodes + 1, validation_interval))
    checkpoints |= validation_points

    torch.save(model.state_dict(), run_dir / "baseline_0.pth")
    start_time = time.perf_counter()

    try:
        if init_checkpoint is not None and validation_episodes:
            print("\nNormal-start validation at episode 0 (before fine-tuning)")
            t = time.perf_counter()
            results = evaluate(model, eval_seed=20000, eval_episodes=validation_episodes)
            validation_time += time.perf_counter() - t
            best_key = (float(results["eval_win_rate"]), float(np.mean(results["eval_scores"])))
            best_checkpoint = 0
            validation_records.append((0, *best_key))
            torch.save(model.state_dict(), run_dir / "baseline_best.pth")
            model.train()
            (run_dir / "validation_history.json").write_text(json.dumps([
                {"episode": 0, "win_rate": best_key[0], "mean_score": best_key[1]}], indent=2), encoding="utf-8")
        for episode in range(episodes):
            # Same episode-seed schedule as the original experiment.
            state, info = env.reset(seed=seed + episode)
            terminated = truncated = False
            episode_return = 0.0
            steps = new_gaps = 0
            gap_cost = trap_cost = 0.0
            exploration_steps = safe_exploration_steps = 0
            final_opportunities = final_taken = 0

            while not terminated and not truncated:
                if np.random.random() < epsilon:
                    exploration_steps += 1
                    safe = (state[:3] == 0).astype(np.int8) if settings["safe_exploration"] else None
                    if safe is not None and safe.any():
                        action = env.action_space.sample(mask=safe)
                        safe_exploration_steps += 1
                    else:
                        action = env.action_space.sample()
                else:
                    with torch.no_grad():
                        action = model(torch.from_numpy(state)).argmax().item()
                if info["score"] == env.grid_size**2 - 4:
                    r, c = env.snake[0]
                    dr, dc = env.direction
                    positions = [(r+dr,c+dc),(r-dc,c+dr),(r+dc,c-dr)]
                    if env.food in positions and state[positions.index(env.food)] == 0:
                        final_opportunities += 1
                        final_taken += int(action == positions.index(env.food))
                next_state, reward, terminated, truncated, info = env.step(action)
                episode_return += reward
                steps += 1
                env_steps += 1
                new_gaps += info["new_gap_regions"]
                gap_cost += info["gap_cost"]
                trap_cost += info["trap_cost"]
                replay_buffer.append((state, action, reward, next_state, terminated, truncated))
                state = next_state

                if env_steps % train_freq == 0 and len(replay_buffer) >= batch_size:
                    batch = random.sample(replay_buffer, batch_size)
                    states, actions, rewards, next_states, terminates, truncates = zip(*batch)
                    states = torch.tensor(np.array(states), dtype=torch.float32)
                    actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
                    rewards = torch.tensor(rewards, dtype=torch.float32)
                    next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
                    # Preserve original timeout bootstrapping for comparability.
                    dones = torch.tensor(terminates, dtype=torch.float32)
                    y = td_target(model, target_model, next_states, rewards, dones, gamma, algorithm)
                    loss = criterion(model(states).gather(1, actions).squeeze(1), y)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    gradient_updates += 1
                    if gradient_updates % target_update_freq == 0:
                        target_model.load_state_dict(model.state_dict())

            epsilon = max(epsilon_min, epsilon * epsilon_decay)
            episode_returns.append(episode_return)
            episode_scores.append(info["score"])
            episode_steps.append(steps)
            episode_wins.append(terminated and info["score"] == 222)
            episode_final_opportunities.append(final_opportunities)
            episode_final_taken.append(final_taken)
            episode_new_gaps.append(new_gaps)
            episode_gap_costs.append(gap_cost)
            episode_trap_costs.append(trap_cost)
            episode_exploration.append(exploration_steps)
            episode_safe_exploration.append(safe_exploration_steps)
            ep = episode + 1
            if ep % 100 == 0 or ep == episodes:
                print(f"Seed: {seed}, Episode {ep}/{episodes}, "
                      f"Average Return: {np.mean(episode_returns[-100:]):.2f}, "
                      f"Average Score: {np.mean(episode_scores[-100:]):.2f}, "
                      f"Wins: {sum(episode_wins[-100:])}, "
                      f"Final apples taken/opportunities: {sum(episode_final_taken[-100:])}/{sum(episode_final_opportunities[-100:])}, "
                      f"New penalized regions: {sum(episode_new_gaps[-100:])}, "
                      f"Trap cost: {sum(episode_trap_costs[-100:]):.1f}, "
                      f"Safe exploration: {sum(episode_safe_exploration[-100:])}/{sum(episode_exploration[-100:])}, "
                      f"Epsilon: {epsilon:.3f}, Time: {time.perf_counter()-start_time-validation_time:.1f}s")
            if ep in checkpoints:
                torch.save(model.state_dict(), run_dir / f"baseline_{ep}.pth")
            if ep in validation_points and validation_episodes:
                print(f"\nNormal-start validation at episode {ep}")
                t = time.perf_counter()
                results = evaluate(model, eval_seed=20000, eval_episodes=validation_episodes)
                validation_time += time.perf_counter() - t
                key = (float(results["eval_win_rate"]), float(np.mean(results["eval_scores"])))
                validation_records.append((ep, *key))
                if key > best_key:
                    best_key, best_checkpoint = key, ep
                    torch.save(model.state_dict(), run_dir / "baseline_best.pth")
                    print(f"New best validation checkpoint: {ep}")
                model.train()
                (run_dir / "validation_history.json").write_text(json.dumps([
                    {"episode": e, "win_rate": w, "mean_score": score}
                    for e, w, score in validation_records], indent=2), encoding="utf-8")
    except KeyboardInterrupt:
        # This is a weights-only snapshot, not a resumable training checkpoint.
        torch.save(model.state_dict(), run_dir / "baseline_interrupted.pth")
        np.savez(run_dir / "interrupted_training.npz", episode_scores=episode_scores,
                 episode_returns=episode_returns, episode_steps=episode_steps,
                 episode_wins=episode_wins, completed_episodes=len(episode_scores),
                 validation_records=np.asarray(validation_records).reshape(-1, 3),
                 best_checkpoint=-1 if best_checkpoint is None else best_checkpoint)
        print(f"\nInterrupted after {len(episode_scores)} completed episodes; saved current weights separately.")
        print(f"Best validated checkpoint: {best_checkpoint}; existing best weights retained.")
        raise SystemExit(130)
    finally:
        env.close()

    training_time = time.perf_counter() - start_time - validation_time
    torch.save(model.state_dict(), run_dir / "baseline_model.pth")
    if best_checkpoint is None:
        # With validation disabled, best is explicitly the final checkpoint.
        best_checkpoint = episodes
        torch.save(model.state_dict(), run_dir / "baseline_best.pth")
    print(f"Training Time (excluding validation): {training_time:.2f} seconds")
    print(f"Validation time: {validation_time:.2f}s; selected checkpoint: {best_checkpoint}")
    print(f"Average Score: {np.mean(episode_scores[-100:]):.2f}")

    plt.figure(figsize=(10, 6))
    plt.plot(episode_scores, alpha=0.4, label="Episode Score")
    if len(episode_scores) >= 100:
        moving_avg = np.convolve(episode_scores, np.ones(100) / 100, mode="valid")
        plt.plot(range(99, len(episode_scores)), moving_avg, label="100-Episode Moving Average")
    plt.xlabel("Episode")
    plt.ylabel("Score (Food Collected)")
    plt.title(f"{name} - Seed {seed}")
    plt.legend()
    plt.grid(True)
    plt.savefig(run_dir / "baseline_training_progress.png")
    plt.close()

    training_results = dict(seed=seed, algorithm=algorithm, gap_penalty=gap_penalty,
                            gap_start_score=gap_start_score, observation_mode=observation_mode,
                            episode_final_opportunities=episode_final_opportunities, episode_final_taken=episode_final_taken,
                            episode_returns=episode_returns, episode_scores=episode_scores,
                            episode_steps=episode_steps, episode_wins=episode_wins,
                            episode_new_gaps=episode_new_gaps, episode_gap_costs=episode_gap_costs,
                            episode_trap_costs=episode_trap_costs, episode_exploration=episode_exploration,
                            episode_safe_exploration=episode_safe_exploration,
                            training_time=training_time, validation_time=validation_time,
                            env_steps=env_steps, gradient_updates=gradient_updates,
                            best_checkpoint=best_checkpoint,
                            validation_records=np.asarray(validation_records).reshape(-1, 3))
    return model, training_results, run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=["dqn", "ddqn"], default="dqn")
    parser.add_argument("--gap-penalty", type=float, default=0.0,
                        help="Nonnegative cost per newly disconnected empty region")
    parser.add_argument("--gap-start-score", type=int, default=200)
    parser.add_argument("--episodes", type=int, default=3500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--validation-episodes", type=int, default=30)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--run-root", default="runs_tuning")
    parser.add_argument("--validation-interval", type=int, default=0,
                        help="Add validation/checkpoint points every N episodes; 0 preserves standard schedule")
    parser.add_argument("--gamma", type=float, default=DEFAULTS["gamma"])
    parser.add_argument("--learning-rate", "--lr", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--replay-capacity", type=int, default=DEFAULTS["replay_capacity"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--epsilon-min", type=float, default=DEFAULTS["epsilon_min"])
    parser.add_argument("--epsilon-decay", type=float, default=DEFAULTS["epsilon_decay"])
    parser.add_argument("--hidden-size", type=int, default=DEFAULTS["hidden_size"])
    parser.add_argument("--train-freq", type=int, default=DEFAULTS["train_freq"])
    parser.add_argument("--target-update-freq", type=int, default=DEFAULTS["target_update_freq"])
    parser.add_argument("--trap-penalty", type=float, default=DEFAULTS["trap_penalty"])
    parser.add_argument("--trap-disable-score", type=int, default=None,
                        help="Disable the old trap penalty when the score before a move is at least this value")
    parser.add_argument("--win-reward", type=float, default=DEFAULTS["win_reward"])
    parser.add_argument("--safe-exploration", action="store_true",
                        help="Mask immediate collisions only for random exploration; greedy decisions unchanged")
    parser.add_argument("--observation-mode", choices=["legacy17", "food21", "time22"], default="legacy17")
    parser.add_argument("--init-checkpoint", type=Path, default=None,
                        help="Expand a trained legacy17 checkpoint; fresh replay and optimizer")
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    args = parser.parse_args()
    if not np.isfinite(args.epsilon_start) or not args.epsilon_min <= args.epsilon_start <= 1:
        parser.error("epsilon-start must be between epsilon-min and 1")
    if args.init_checkpoint is not None and (args.observation_mode == "legacy17" or not args.init_checkpoint.is_file()):
        parser.error("Transfer requires food21/time22 and an existing checkpoint")
    if not np.isfinite(args.gap_penalty) or args.gap_penalty < 0 or not 0 <= args.gap_start_score <= 222:
        parser.error("Gap penalty must be finite and nonnegative; gap start score must be between 0 and 222")
    if args.episodes < 1 or args.validation_episodes < 0 or args.eval_episodes < 1:
        parser.error("Invalid episode count")
    settings = {key: getattr(args, key) for key in DEFAULTS}
    if not all(np.isfinite(settings[key]) for key in ("gamma", "learning_rate", "epsilon_min", "epsilon_decay", "trap_penalty", "win_reward")):
        parser.error("Hyperparameters must be finite")
    if not 0 <= args.gamma < 1 or args.learning_rate <= 0 or not 0 <= args.epsilon_min <= 1 or not 0 < args.epsilon_decay <= 1:
        parser.error("Invalid gamma, learning rate or epsilon schedule")
    if min(args.batch_size, args.hidden_size, args.train_freq, args.target_update_freq) < 1 or args.replay_capacity < args.batch_size:
        parser.error("Invalid network, replay or update sizes")
    if args.validation_interval < 0 or args.trap_penalty < 0 or args.win_reward <= 0 or (args.trap_disable_score is not None and not 0 <= args.trap_disable_score <= 222):
        parser.error("Invalid validation interval or reward parameters")
    for seed in args.seeds:
        print(f"\nTraining seed {seed}")
        model, training_results, run_dir = train(seed, args.algorithm, args.gap_penalty,
            args.gap_start_score, args.episodes, args.validation_episodes, args.run_root,
            validation_interval=args.validation_interval, observation_mode=args.observation_mode,
            init_checkpoint=args.init_checkpoint, epsilon_start=args.epsilon_start, **settings)
        print("\nFinal checkpoint evaluation (development seeds)")
        final_results = evaluate(model, eval_seed=10000, eval_episodes=args.eval_episodes)
        np.savez(run_dir / "baseline_results.npz", **training_results, **final_results)
        if training_results["best_checkpoint"] != args.episodes:
            print("\nBest validation checkpoint evaluation (development seeds)")
            best_model = load_model(run_dir / "baseline_best.pth")
            best_results = evaluate(best_model, eval_seed=10000, eval_episodes=args.eval_episodes)
        else:
            best_results = final_results
        np.savez(run_dir / "best_evaluation.npz", **best_results)


if __name__ == "__main__":
    main()
