# Reinforcement Learning Final Project: Snake DQN

This is the historical coursework report. The [current overview](README.md) covers the later neural policies and the current demo. Use `python demo.py --dqn` to watch this baseline.

## Project Overview

This project implements a Deep Q-Network (DQN) agent that learns to play Snake in a custom Gymnasium environment. The objective is to maximize food collection while avoiding collisions and self-trapping.

Research question: How do observation representation, reward design, and hyperparameter selection affect the performance of a Deep Q-Learning agent playing Snake?

## Environment

- Grid size: 15 x 15
- Starting snake length: 3
- Maximum possible score: 222
- Random food placement
- Truncation: 225 consecutive steps without collecting food
- Rendering: Pygame

### Action Space

- 0: Move straight
- 1: Turn left
- 2: Turn right

Actions are relative to the snake's current heading.

### Observation Space

The agent receives 17 observation features:

- 3 immediate collision indicators
- 4 current movement direction indicators
- 4 relative food direction indicators
- 3 reachable-space values calculated using flood fill
- 3 tail-reachability indicators

The additional spatial features estimate accessible space and potential escape routes after each possible action.

### Reward Function

| Event | Reward |
|---|---:|
| Food collection | +10 |
| Collision | -10 |
| Victory | +300 |
| Normal movement | 0 |
| Potentially trapping movement | Additional -1 |

The trap penalty is applied to nonterminal movements when the selected action provides less than 50% of the reachable space of the best available action. The victory reward replaces the ordinary food reward on the winning move.

## DQN Architecture

- Input layer: 17 features
- Hidden layer 1: 128 neurons, ReLU activation
- Hidden layer 2: 128 neurons, ReLU activation
- Output layer: 3 Q-values, one per action
- Optimizer: Adam
- Loss function: Mean Squared Error

The agent uses model-free reinforcement learning with experience replay, a target network, and epsilon-greedy exploration. The network approximates expected discounted returns for each action rather than learning an explicit transition model for planning.

## Hyperparameters

| Hyperparameter | Value |
|---|---:|
| Training episodes | 3500 |
| Replay buffer capacity | 50000 |
| Discount factor | 0.99 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.002 |
| Epsilon decay | 0.998 |
| Learning rate | 0.00025 |
| Batch size | 64 |
| Training frequency | Every 4 environment steps |
| Target network update | Every 200 gradient updates |

Epsilon is decayed after each episode. A low learning rate was selected for more gradual network updates, a high discount factor to account for long-term rewards, and a slow epsilon decay to allow prolonged exploration. A low minimum epsilon reduces disruptive random actions late in training.

## Random Seeds

- Training seed: 42
- Training environment seeds: 42 + episode index
- Evaluation environment seeds: 10000-10099

Python, NumPy, PyTorch, and the training environment's action space are seeded for reproducibility.

## Hardware and Runtime

- CPU: 11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz
- Training runtime: 2256.44 seconds (approximately 37.61 minutes)

## Evaluation Results

Each checkpoint was evaluated over 100 episodes using identical evaluation seeds and a greedy policy (epsilon = 0).

| Training Episodes | Mean Score | Max Score | Std. Dev. |
|---:|---:|---:|---:|
| 0 | 0.09 | 1 | 0.29 |
| 100 | 12.63 | 37 | 6.09 |
| 300 | 32.33 | 161 | 39.90 |
| 1000 | 125.69 | 219 | 55.81 |
| 1750 | 111.99 | 221 | 77.09 |
| 3500 | 188.92 | 221 | 39.46 |

### Final Model Performance

- Selected checkpoint: 3500 episodes
- Evaluation episodes: 100
- Mean evaluation score: 188.92
- Maximum evaluation score: 221
- Score standard deviation: 39.46
- Mean evaluation return: 1769.61
- Maximum possible score: 222
- Mean percentage of maximum possible score: 85.10%

The final agent collected approximately 85.1% of the maximum possible food on average. Its highest observed evaluation score was one food item away from winning.

Evaluation performance did not improve monotonically throughout training. Performance decreased between episodes 1000 and 1750 before improving substantially by episode 3500.

## Experiments

During development, several modifications were explored:

- Hyperparameter optimization
- Manhattan distance reward shaping
- Collision penalty adjustments
- Flood-fill spatial awareness
- Trap-avoidance reward shaping
- Tail-reachability observations
- Food-based truncation conditions

The original observation space consisted of 11 features. Flood-fill calculations expanded it to 14 features, and tail-reachability indicators further expanded it to 17 features.

These modifications were motivated by observed failure modes, including self-trapping, repetitive movement patterns, and premature truncation of successful episodes. Manhattan distance reward shaping was removed, and the total step limit was replaced with a consecutive-steps-without-food limit.

The final configuration was selected based on observed gameplay and evaluation performance. Not all intermediate experiments were systematically recorded, so the quantitative comparison focuses on checkpoints from the final training configuration.

## Limitations

- The agent can still trap itself or enter repetitive movement patterns.
- Flood fill increases computational overhead.
- The observation space does not capture the entire board.
- Reachable space and tail reachability estimate trapping risk but do not guarantee survival.
- Additional training does not guarantee better performance.
- Results are based on a single training seed.
- The evaluation seeds used for checkpoint selection do not constitute an independent held-out test set.

## Visualizations

- `baseline_training_progress.png`: Episode scores and 100-episode moving average throughout training.
- `checkpoint_comparison.png`: Mean greedy evaluation scores across training checkpoints, with error bars representing one standard deviation.

## Conclusion

The final DQN agent achieved a substantial improvement over its untrained state. Expanding the observation space, modifying the reward function, and adjusting hyperparameters helped produce an agent capable of filling most of the board. The results demonstrate the importance of observation representation, reward design, exploration, and checkpoint evaluation in reinforcement learning.
