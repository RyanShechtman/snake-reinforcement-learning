import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from snake_env import SnakeEnv
from model import load_model


def select_action(model, state, env, action_mask=False, final_food_override=False):
    """Return executed action, raw greedy action, final-food action, and override flag."""
    with torch.no_grad():
        q_values = model(torch.tensor(state, dtype=torch.float32))
        greedy_action = q_values.argmax().item()
        action = greedy_action
        safe = torch.as_tensor(state[:3] == 0, dtype=torch.bool, device=q_values.device)
        if action_mask and safe.any().item():
            action = q_values.masked_fill(~safe, float("-inf")).argmax().item()

    final_action = None
    if env.score == env.grid_size**2 - 4 and env.food is not None:
        r, c = env.snake[0]
        dr, dc = env.direction
        positions = [(r+dr,c+dc),(r-dc,c+dr),(r+dc,c-dr)]
        if env.food in positions:
            candidate = positions.index(env.food)
            if safe[candidate].item():
                final_action = candidate
    override_applied = final_food_override and final_action is not None and action != final_action
    if final_food_override and final_action is not None:
        action = final_action
    return action, greedy_action, final_action, override_applied


def evaluate(model, eval_seed=10000, eval_episodes=100, timeout=None,
             action_mask=False, final_food_override=False):
    grid_size = getattr(model, "grid_size", 15)
    mode = getattr(model, "observation_mode", None)
    if mode is None:
        first = next(layer for layer in model.modules() if isinstance(layer, torch.nn.Linear))
        mode = {17: "legacy17", 21: "food21", 22: "time22", 27: "gap27", 17+2*grid_size**2: "full_board"}[first.in_features]
    env = SnakeEnv(grid_size=grid_size, timeout=timeout, observation_mode=mode, gap_penalty=0.0, movement_penalty=0.0)
    model.eval()

    eval_returns = []
    eval_scores = []
    eval_steps = []
    eval_wins = []
    termination_reasons = []
    max_score = env.grid_size**2 - 3
    final_food_opportunities = 0
    final_food_skipped = 0
    final_food_greedy_skipped = 0
    final_food_episode_count = 0
    masked_actions = 0
    override_actions = 0
    no_safe_action_states = 0
    score220_states = 0
    score220_disconnected = 0
    final_q_margins = []
    print("Evaluation uses original rewards (no movement or gap penalty).")
    print(f"Action masking: {action_mask}; final-food override: {final_food_override}")

    for episode in range(eval_episodes):
        state, info = env.reset(seed=eval_seed + episode)
        terminated = False
        truncated = False
        episode_return = 0
        steps = 0
        had_final_opportunity = False

        while not terminated and not truncated:
            action, greedy_action, final_action, override_applied = select_action(
                model, state, env, action_mask, final_food_override
            )
            if np.all(state[:3] == 1):
                no_safe_action_states += 1
            if action_mask and state[greedy_action] == 1 and np.any(state[:3] == 0):
                masked_actions += 1
            override_actions += int(override_applied)

            if info["score"] == max_score - 2:
                occupied = set(env.snake)
                empty = [(r,c) for r in range(env.grid_size) for c in range(env.grid_size) if (r,c) not in occupied]
                if len(empty) == 2:
                    score220_states += 1
                    score220_disconnected += int(abs(empty[0][0]-empty[1][0]) + abs(empty[0][1]-empty[1][1]) != 1)
            if final_action is not None:
                final_food_opportunities += 1
                final_food_skipped += int(action != final_action)
                final_food_greedy_skipped += int(greedy_action != final_action)
                had_final_opportunity = True
                with torch.no_grad():
                    q = model(torch.from_numpy(state)).detach().cpu().numpy()
                final_q_margins.append(float(q[final_action] - max(q[a] for a in range(3) if a != final_action)))
            next_state, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            steps += 1
            state = next_state

        final_food_episode_count += int(had_final_opportunity)
        score = info["score"]
        won = terminated and score == max_score

        if won:
            reason = "victory"
        elif truncated:
            reason = "timeout"
        else:
            reason = "collision"

        eval_returns.append(episode_return)
        eval_scores.append(score)
        eval_steps.append(steps)
        eval_wins.append(won)
        termination_reasons.append(reason)

    win_rate = np.mean(eval_wins)
    total_food = np.sum(eval_scores)
    moves_per_food = np.sum(eval_steps) / total_food if total_food > 0 else np.nan

    print(f"Evaluation Mean Return: {np.mean(eval_returns):.2f}")
    print(f"Evaluation Mean Score: {np.mean(eval_scores):.2f}")
    print(f"Evaluation Max Score: {np.max(eval_scores)}")
    print(f"Evaluation Score Std: {np.std(eval_scores):.2f}")
    print(f"Win Rate: {win_rate:.2%}")
    print(f"Moves Per Food: {moves_per_food:.2f}")
    print(
        f"Victories: {termination_reasons.count('victory')}, "
        f"Collisions: {termination_reasons.count('collision')}, "
        f"Timeouts: {termination_reasons.count('timeout')}"
    )
    print(f"Final-food opportunities: {final_food_opportunities}, skipped: {final_food_skipped}")
    print(f"Two-empty-cell states: {score220_states}, disconnected: {score220_disconnected}")
    print(f"Episodes with final-food opportunity: {final_food_episode_count}")
    print(f"Raw greedy final-food skips: {final_food_greedy_skipped}")
    print(f"Masked greedy actions: {masked_actions}, final-food overrides: {override_actions}")
    print(f"States with no safe action: {no_safe_action_states}")
    if final_q_margins:
        print(f"Final-food Q margin (win vs best other): {np.mean(final_q_margins):.3f}")
    print("Episodes reaching scores 150/180/200/220/221:",
          [int(np.sum(np.asarray(eval_scores) >= k)) for k in (150,180,200,220,221)])
    env.close()

    return {
        "eval_final_q_margins": np.asarray(final_q_margins),
        "eval_action_mask": action_mask,
        "eval_final_food_override": final_food_override,
        "eval_final_food_greedy_skipped": final_food_greedy_skipped,
        "eval_final_food_episode_count": final_food_episode_count,
        "eval_masked_actions": masked_actions,
        "eval_override_actions": override_actions,
        "eval_no_safe_action_states": no_safe_action_states,
        "eval_seed": eval_seed,
        "eval_final_food_opportunities": final_food_opportunities,
        "eval_final_food_skipped": final_food_skipped,
        "eval_two_empty_states": score220_states,
        "eval_two_empty_disconnected": score220_disconnected,
        "eval_returns": np.array(eval_returns),
        "eval_scores": np.array(eval_scores),
        "eval_steps": np.array(eval_steps),
        "eval_wins": np.array(eval_wins),
        "eval_termination_reasons": np.array(termination_reasons),
        "eval_win_rate": win_rate,
        "eval_moves_per_food": moves_per_food
    }


def evaluate_checkpoints(run_dir, eval_seed=10000, eval_episodes=100, timeout=None,
                         action_mask=False, final_food_override=False):
    run_dir = Path(run_dir)
    # Keep the established comparison schedule; ignore unrelated older checkpoints.
    checkpoints = sorted(int(p.stem.split("_")[-1]) for p in run_dir.glob("baseline_*.pth") if p.stem.split("_")[-1].isdigit()) if (run_dir / "baseline_best.pth").exists() else [c for c in [0, 100, 300, 1000, 1750, 3500] if (run_dir / f"baseline_{c}.pth").is_file()]
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints in {run_dir}")

    suffix = ("_masked" if action_mask else "") + ("_final_food" if final_food_override else "")
    if timeout is not None:
        suffix += f"_timeout_{timeout}"
    if eval_seed != 10000 or eval_episodes != 100:
        suffix += f"_seed_{eval_seed}_n_{eval_episodes}"
    mean_scores = []
    std_scores = []
    max_scores = []
    win_rates = []
    moves_per_food = []
    final_food_skipped = []
    final_food_opportunities = []
    two_empty_states = []
    two_empty_disconnected = []
    final_food_episode_count = []
    final_food_greedy_skipped = []
    masked_actions = []
    override_actions = []
    no_safe_action_states = []

    for checkpoint in checkpoints:
        print(f"\nCheckpoint: {checkpoint}")
        model = load_model(run_dir / f"baseline_{checkpoint}.pth")
        results = evaluate(model, eval_seed=eval_seed, eval_episodes=eval_episodes,
                           timeout=timeout, action_mask=action_mask,
                           final_food_override=final_food_override)
        scores = results["eval_scores"]
        mean_scores.append(np.mean(scores))
        std_scores.append(np.std(scores))
        max_scores.append(np.max(scores))
        win_rates.append(results["eval_win_rate"])
        moves_per_food.append(results["eval_moves_per_food"])
        final_food_skipped.append(results["eval_final_food_skipped"])
        final_food_opportunities.append(results["eval_final_food_opportunities"])
        two_empty_states.append(results["eval_two_empty_states"])
        two_empty_disconnected.append(results["eval_two_empty_disconnected"])
        final_food_episode_count.append(results["eval_final_food_episode_count"])
        final_food_greedy_skipped.append(results["eval_final_food_greedy_skipped"])
        masked_actions.append(results["eval_masked_actions"])
        override_actions.append(results["eval_override_actions"])
        no_safe_action_states.append(results["eval_no_safe_action_states"])

    np.savez(
        run_dir / f"checkpoint_evaluation{suffix}.npz",
        action_mask=action_mask, final_food_override=final_food_override,
        eval_seed=eval_seed, eval_episodes=eval_episodes,
        checkpoints=checkpoints, mean_scores=mean_scores,
        std_scores=std_scores, max_scores=max_scores,
        win_rates=win_rates, moves_per_food=moves_per_food,
        final_food_skipped=final_food_skipped, final_food_opportunities=final_food_opportunities,
        two_empty_states=two_empty_states, two_empty_disconnected=two_empty_disconnected,
        final_food_episode_count=final_food_episode_count,
        final_food_greedy_skipped=final_food_greedy_skipped,
        masked_actions=masked_actions, override_actions=override_actions,
        no_safe_action_states=no_safe_action_states
    )

    plt.figure(figsize=(10, 6))
    plt.bar([str(c) for c in checkpoints], mean_scores, yerr=std_scores,
            capsize=5, color="seagreen")
    plt.axhline(y=222, linestyle="--", color="red", label="Maximum Possible Score")
    plt.xlabel("Training Episodes")
    plt.ylabel("Mean Evaluation Score")
    plt.title("DQN Performance Across Training Checkpoints" + (f" ({suffix[1:]})" if suffix else ""))
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_dir / f"checkpoint_comparison{suffix}.png", dpi=300)
    plt.show()
    plt.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/dqn17/seed_42")
    parser.add_argument("--checkpoint", type=str, default=None, help="Evaluate one checkpoint (number or best) without overwriting comparison files")
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--action-mask", action="store_true", help="Exclude immediately fatal actions when a safe action exists")
    parser.add_argument("--final-food-override", action="store_true", help="Collect the final apple whenever it is directly accessible")
    parser.add_argument("--timeout", type=int, default=None)
    args = parser.parse_args()
    if args.timeout is not None and args.timeout < 1:
        parser.error("Timeout must be positive")
    if args.eval_episodes < 1:
        parser.error("Evaluation episodes must be positive")
    if args.checkpoint is not None:
        if args.checkpoint not in ("best", "interrupted") and not args.checkpoint.isdigit():
            parser.error("Checkpoint must be a number, best or interrupted")
        model = load_model(Path(args.run_dir) / f"baseline_{args.checkpoint}.pth")
        evaluate(model, eval_seed=args.eval_seed, eval_episodes=args.eval_episodes,
                 timeout=args.timeout, action_mask=args.action_mask,
                 final_food_override=args.final_food_override)
    else:
        evaluate_checkpoints(args.run_dir, args.eval_seed, args.eval_episodes,
                             timeout=args.timeout, action_mask=args.action_mask,
                             final_food_override=args.final_food_override)
