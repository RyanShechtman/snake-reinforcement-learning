# Neural Snake · From Gymnasium to Google Snake

Can a policy trained on a 15×15 grid play Snake in a browser just by watching the screen?

A learned agent filled the board in **5,457 of 6,000 simulator games**. With its weights frozen, it reached **200 apples in Google Snake** using canvas pixels and arrow keys. Each turn, a neural scorer chooses straight, left or right without a route planner, action mask or forced move.

**[Open the interactive replay](https://ryanshechtman.github.io/snake-reinforcement-learning/)** · [Replay the 200-apple run](https://ryanshechtman.github.io/snake-reinforcement-learning/#long) · [Watch the 75-apple recording](https://github.com/RyanShechtman/snake-reinforcement-learning/releases/latest/download/google-snake.mp4) · [Reproduce the experiments](EXPERIMENTS.md) · [AI disclosure](#project-credits)

[![Screenshot of the interactive replay comparing the previous and current policies on move 4,693](viewer/replay.png)](https://ryanshechtman.github.io/snake-reinforcement-learning/)

**The move that changed the game.** On seed `1650387`, both agents reach the same position with 12 empty cells. The blue snake takes the apple and eventually times out at 220. The green snake turns left and fills the board in 4,966 moves.

In the replay, press **←** once to see the position before the split. Select **Finish** to compare outcomes or **Lost win** to see an example where the previous model wins. You can also [download the replay](https://github.com/RyanShechtman/snake-reinforcement-learning/releases/latest/download/replay.html) and open the HTML file locally. All six modes work offline.

## What improved?

A win requires eating 222 apples from a three-cell start. A game times out after 225 consecutive moves without food. Both frozen policies played the same two sets of 3,000 seeds.

| 15×15 simulator | Full boards | Win rate | Losses at 219–221 | Moves per win |
|:--|--:|--:|--:|--:|
| Previous policy | 5,393 | 89.88% | 281 | 5,814.9 |
| Current policy | **5,457** | **90.95%** | **199** | 5,822.8 |

The new policy recovered 196 losses and gave up 132 wins. It cut losses in the final three apples by **29.2%**. On games both agents won, the new one took 5.6 more moves on average. Of its 543 losses, 540 were timeouts.

The [paired analysis](runs_window/RESULTS.md#combined-evidence-for-the-deployed-model) gives a 95% Wilson interval of 90.20–91.65% across game seeds. Three [endgame training runs](runs_prevent/RESULTS.md) shared the same early policy. A separate [12,000-game experiment](runs_window/RESULTS.md) found inconclusive evidence for starting the endgame network earlier by itself.

## What transferred?

<p align="center">
  <a href="https://github.com/RyanShechtman/snake-reinforcement-learning/releases/latest/download/google-snake.mp4"><img src="viewer/chrome.gif" width="390" alt="Chrome recording of the frozen policy steering a long blue snake through Google Snake"></a>
</p>

The GIF shows nine seconds from a [75-apple run](transfer/runs/recording.json) recorded in Chrome. The controller locates the eyes and apple, reconstructs the snake from its movement, then sends keyboard events. It uses no private game state. The [separate 200-apple run](transfer/runs/live19.json) stopped at its preset target after 5,252 moves. Its observation log lets you replay every decision.

| Environment | Adaptation | Evidence |
|:--|:--|:--|
| [Google Snake](transfer/README.md) | Smooth animation and different tail rules | 200 apples in one live run |
| [JavaScript and WebAssembly games](transfer/PIXELS.md) | Canvas and screen capture, different input delays | 10 apples each in [168](transfer/runs/tiles05.json) and [200](transfer/runs/screen08.json) moves |
| [Functional Snake](transfer/CROSS_PLAY.md) | Wraparound edges | 119 full boards in 200 starts |
| [Snake Game Engine](transfer/CROSS_PLAY.md) | Growth one tick after eating | 141 apple targets in 179 valid starts, 21 invalid resets |

Across the two local engines, the agent reached 100 apples in **375 of 379 valid starts** on 15×15 and 16×12 boards. The 400 scheduled trials include every invalid reset.

**Where transfer breaks.** The same weights work across games with adapters for the rules and controls. [Automatic setup on unfamiliar sites](transfer/AUTO.md) remains unreliable. Of 20 first attempts, 17 failed during setup and none reached ten apples. A full live Google Snake win remains open.

## How it learned

1. **Learn from game returns.** After a [coursework DQN baseline](DQN_BASELINE.md), a separate population-based optimizer fit an action scorer using game returns. Its inputs include food position, body order and static flood-fill connectivity.
2. **Learn from alternative moves.** During training, [offline rollouts](final_rollouts.py) compare different moves from the same position. A [PyTorch model](train_final.py) learns which choices can rescue a game. Repeated food draws help filter lucky outcomes.
3. **Specialize for crowded boards.** With twelve cells free, the [deployed policy](survival_policy.py) uses [vacancy features](endgame.py) to rank moves. The policy never simulates future turns during inference. A separate [geometry-assisted comparison](evidence/README.md) uses a predefined cell order.

## Run it

From the repository root, use **Python 3.12**. The first command needs only the standard library. The desktop demo needs the four packages in the second command.

```sh
python review.py
python -m pip install -r requirements-demo.txt
python demo.py --seed 1650387
```

Omit the seed for a random game. Try `--size 12` for a smaller board or `--forage` for the geometry-assisted comparison. Space pauses, ↑ and ↓ change speed, and Esc exits.

For the **live browser demo**, install Chrome and Node.js 24. Use `npm.cmd` in Windows PowerShell if script execution is disabled. Each log needs a new filename.

```sh
npm ci --ignore-scripts
python google_snake.py --target 15 --out my-run.json
python google_snake.py --verify my-run.json
```

To verify the historical browser run offline, use `python google_snake.py --verify transfer/runs/live19.json`. See the [experiment guide](EXPERIMENTS.md) for the full training environment, other games and independent checks.

## Project credits

Ryan Shechtman directed this extension of a reinforcement learning course project. He set the goals for independent play, challenged the repetitive route-following demo, prioritized efficiency and pushed for transfer to games outside the simulator.

OpenAI Codex provided substantial assistance with research design, implementation, running and analyzing experiments, tests, capture tooling and documentation. The screenshot and video above are direct captures of the replay and live browser. Other study graphics visualize logged data. No generative imagery was used.
