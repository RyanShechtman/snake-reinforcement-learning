"""Watch food-aware, cycle-free neural, imitation or legacy DQN agents."""
import argparse
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
DEFAULT_STUDENT = ROOT / "runs_student/categorical42/best.pth"
DEFAULT_DQN = ROOT / "runs/dqn17/seed_42"
DEFAULT_FORAGE = ROOT / "runs_research/calibrated/42/best.json"
DEFAULT_NEURAL = ROOT / "runs_prevent/17/fit/best.npz"
FAST_NEURAL = ROOT / "runs_survival/pace/42/best.npz"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    policies = parser.add_mutually_exclusive_group()
    policies.add_argument("--forage", nargs="?", type=Path, const=DEFAULT_FORAGE,
                          help="Geometry-assisted comparison, optionally supply a .json policy")
    policies.add_argument("--neural", nargs="?", type=Path, const=DEFAULT_NEURAL,
                          help="Default neural policy (12-apple endgame, seed 17), optionally supply an .npz checkpoint")
    policies.add_argument("--fast", action="store_const",dest="neural",const=FAST_NEURAL,
                          help="Speed-focused neural policy (pace 42, lower win rate)")
    policies.add_argument("--student", type=Path, help="Route imitation student .pth file")
    policies.add_argument("--route", action="store_true", help="Play the fixed-route categorical student")
    policies.add_argument("--dqn", action="store_true", help="Play the original DQN")
    parser.add_argument("--run-dir", type=Path, help="DQN run directory (implies --dqn)")
    parser.add_argument("--checkpoint", help="DQN checkpoint, e.g. best or 3500 (implies --dqn)")
    parser.add_argument("--seed", type=int, help="Replay a game (default neural policy uses a random seed)")
    parser.add_argument("--fps", type=int, default=120, help="Moves per second, 0 for uncapped")
    parser.add_argument("--size", type=int, default=15, help="Board side length, minimum 8")
    args = parser.parse_args(argv)
    args.dqn = args.dqn or args.run_dir is not None or args.checkpoint is not None
    if args.dqn and (args.student or args.route or args.forage or args.neural):
        parser.error("DQN options cannot be combined with another policy")
    args.route = args.route or args.student is not None
    if not (args.route or args.dqn or args.forage or args.neural):
        args.neural = DEFAULT_NEURAL
    if args.size < 8:
        parser.error("--size must be at least 8")
    if args.size != 15 and (args.route or args.dqn):
        parser.error("The saved imitation and DQN models require --size 15")
    if args.seed is None:
        if args.dqn:
            args.seed = 10000
        elif args.route:
            args.seed = 42
        else:
            args.seed = random.randrange(760000, 770000)
    if args.seed < 0 or args.fps < 0:
        parser.error("--seed and --fps must be nonnegative")
    if args.dqn:
        checkpoint = args.checkpoint or ("best" if args.run_dir else "3500")
        args.path = (args.run_dir or DEFAULT_DQN) / f"baseline_{checkpoint}.pth"
    elif args.route:
        args.path = args.student or DEFAULT_STUDENT
    elif args.neural:
        args.path = args.neural
    else:
        args.path = args.forage
    if not args.path.is_file():
        parser.error(f"Checkpoint not found: {args.path}")
    return args


def load_policy(args):
    from snake_env import SnakeEnv

    if args.neural:
        import numpy as np
        import connected_policy
        import local_policy
        import survival_policy

        with np.load(args.path, allow_pickle=False) as f:
            width = f["weights"].size
        if width in survival_policy.SHAPES:
            env = SnakeEnv(grid_size=args.size, observation_mode="gap27")
            weights = survival_policy.load(args.path)
            return env, lambda obs: survival_policy.action(weights, env, obs), f"Survival {args.seed}"
        env = SnakeEnv(grid_size=args.size, observation_mode="time22")
        if width == connected_policy.WIDTH:
            weights = connected_policy.load(args.path)
            return env, lambda obs: connected_policy.action(weights, env, obs), f"Neural {args.seed}"
        weights = local_policy.load(args.path)
        return env, lambda obs: local_policy.action(weights, env), f"Local {args.seed}"

    if not args.route and not args.dqn:
        import grid_policy

        weights = grid_policy.load(args.path)
        env = SnakeEnv(grid_size=args.size, observation_mode="time22")

        def choose(obs):
            return grid_policy.action(weights, env, obs)

        return env, choose, f"Forage {args.seed}"

    if args.dqn:
        import torch
        from model import load_model

        model = load_model(args.path)
        env = SnakeEnv(grid_size=model.grid_size, observation_mode=model.observation_mode)

        def choose(obs):
            return model(torch.from_numpy(obs)).argmax().item()

        return env, choose, f"DQN {args.path.stem}"

    import torch
    from theta_student import encode, features, load as load_student
    model, mode, training_seed = load_student(args.path)
    env = SnakeEnv(grid_size=15, observation_mode="time22")

    def choose(obs):
        key = features(env.snake[0], obs)
        x = encode(torch.tensor([key]), mode)[0]
        return model(x).argmax().item()

    return env, choose, f"{mode.title()} student {training_seed}"


def main(argv=None):
    args = parse_args(argv)
    if args.route or args.dqn:
        import torch
        torch.set_num_threads(1)
        with torch.inference_mode():
            return watch(args)
    return watch(args)


def watch(args):
    import pygame

    env, choose, label = load_policy(args)
    print(f"{label} | Game seed {args.seed} | {args.path}", flush=True)
    print("Space pauses or resumes. Up/Down change speed. Esc exits.")
    try:
        obs, _ = env.reset(seed=args.seed)
        env.render()
        clock = pygame.time.Clock()
        steps = 0
        paused = False
        fps = args.fps
        speeds = sorted({15, 30, 60, 120, 240, 480, fps} - {0}) + [0]
        result = None
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key == pygame.K_SPACE:
                    paused = not paused
                if event.key in (pygame.K_UP, pygame.K_DOWN):
                    index = speeds.index(fps) + (1 if event.key == pygame.K_UP else -1)
                    fps = speeds[max(0, min(index, len(speeds) - 1))]

            if not paused and not result:
                obs, _, terminated, truncated, _ = env.step(choose(obs))
                steps += 1
                env.render()
                if terminated or truncated:
                    result = "Win" if env.food is None else "Timeout" if truncated else "Collision"
                    print(f"{result} | Score {env.score} | Steps {steps}")
                    close_at = pygame.time.get_ticks() + 3000

            speed = f"{fps} FPS" if fps else "Uncapped"
            status = result or ("Paused" if paused else speed)
            pygame.display.set_caption(
                f"{label} | Score {env.score}/{env.grid_size**2 - 3} | Steps {steps} | {status}"
            )
            if result and pygame.time.get_ticks() >= close_at:
                return
            clock.tick(30 if paused or result else fps)
    finally:
        env.close()


if __name__ == "__main__":
    main()
