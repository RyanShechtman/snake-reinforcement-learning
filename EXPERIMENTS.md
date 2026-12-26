# Experiments and reproduction

[Project overview](README.md) | [Interactive replay download](https://github.com/RyanShechtman/snake-reinforcement-learning/releases/latest/download/replay.html)

Run commands from the repository root. For the interactive examples, open the downloaded HTML locally in a browser. The replay works offline.

## Try it on another game

With Chrome, Python 3.12+ and Node 24 installed, run these commands here. In Windows PowerShell use `npm.cmd` if script execution is disabled.

```sh
npm ci --ignore-scripts
python snake_player.py --demo tiles --target 10
python snake_player.py --demo wasm --target 10
```

Each command opens a fresh browser and stops after ten observed apples or a tracking failure. See [how to calibrate a new game, use a Python environment and verify results](transfer/PIXELS.md). The two examples use different settings with the same vision and policy code. Google Snake retains its specialized tracker for smooth animation.

### Can the agent set itself up?

Try the experimental automatic mode on a previously tested game. It needs only a URL.

```sh
python snake_player.py --auto --url https://stinos3.github.io/game.html --target 10
python auto_study.py
```

The [automatic calibration study](transfer/AUTO.md) found a large gap between clean game images and real websites. On a fresh set of rendered trials, **144/160** reached ten apples without a supplied grid, color or heading. Across four rounds of first attempts on **20 public URLs**, 17 failed during setup and none reached ten apples. Two sites later reached the target after changes to the player. The second command checks the archived browser results offline.

## One checkpoint across five external games

| Environment | What changed | Result |
|---|---|---|
| Google Snake, live in Chrome | Canvas vision and arrow keys | 200 apples in one recorded run |
| [JavaScript Snake](https://sivarampg.github.io/JS_Snake_Game/) | Automatic 34×22 grid detection and multi-tick growth | [10 apples in 168 moves](transfer/runs/tiles05.json) |
| [WebAssembly Snake](https://gnikoloff.github.io/wasm-snake/) | 32×16 screen capture and one queued movement | [10 apples in 200 moves](transfer/runs/screen08.json) |
| Functional Snake | Crossing an edge takes the snake to the other side | 119 full boards in 200 games |
| Snake Game Engine | The body grows one tick after eating | 141 apple targets reached in 179 valid starts, plus 21 invalid spawns |

[![Two independent engines at move 1,206. The wraparound snake crossed the left edge and reappeared on the right.](viewer/engines.png)](replay.html#engines)

Open [the offline replay](replay.html#engines) locally and select **One model · two engines**. **Next wrap** jumps to a border crossing. **Next meal** pauses when the snake on the right eats. Step once to see its tail stay put. Both games use seed 2100000, but their food generators differ.

The [400-game benchmark](transfer/CROSS_PLAY.md) covers 15×15 and 16×12. Run `python cross_play.py` to inspect the logs. After `npm ci --ignore-scripts`, run `python cross_play.py --verify` to repeat every game, or `python cross_play.py --engine functional --seed 2100000 --watch` to watch a fresh run in a terminal.

## From pixels to arrow keys

In Chrome, the controller measures the eyes and food in the canvas, reconstructs the body and sends arrow keys.

The agent reached **200 apples in 5,252 moves** on the [live Google Snake board](https://www.google.com/fbx?fbx=snake_arcade). It played for about 11 minutes 49 seconds in Chrome and made 1,599 turns. The controller stopped at the preset target. The [observation log](transfer/runs/live19.json) demonstrates one long run. A full browser win remains open.

![From 195 to 200 apples. Blue dots track measured eye positions. The green snake is reconstructed from the recorded movements.](viewer/long.gif)

Download [the replay](replay.html) using **Download raw file**, open it locally and choose **Google Snake · long run**. Try **Next change** to inspect the 90 positions where the earlier tail inputs give a different action. The yellow ring marks the last vacated cell. The viewer recomputes every model choice from the observations. [Still frame](viewer/long.png)

### Why one cell matters

The training environment allows entry into the departing tail. The 17×15 transfer simulation blocks that move. Remembering the last cell the tail vacated lets the original network see when the current tail will become safe.

![Games reaching 248 apples in the 17×15 simulation increased from 325 to 538 on the same 600 seeds.](viewer/survival.png)

On [600 fresh paired seeds](transfer/SURVIVAL.md), this change increased full boards from **53 to 92**. It cost about 66 extra moves to reach 248 apples on games where both methods got that far. These are local simulations with no camera latency.

In a [separate 600-game comparison](transfer/SURVIVAL.md#would-waiting-longer-help), delaying the switch back to the original inputs saved eight moves on average to reach 249 on shared successes. It did not improve the full-board result. The original switch point remains in use. Run `python late_study.py` to inspect the results.

**When a win is misleading** · Run `python finish_study.py --explain 1950523` to replay a [held-out example](transfer/ENDGAME.md). A new student beats the original on that seed. Vary the final apples and the original wins twice as often. On 600 fresh games the student won 54 and the original won 56, so the original remains in use.

Run `python survival_study.py` to check the transfer results or `python finish_study.py --quick` to train a small challenger. The [one-in-three bound](transfer/ENDGAME.md) applies to the local blocked-tail rules with uniformly random food.

### Run the browser demo

With Chrome, Python 3.12+ and Node.js 24 installed, run these commands from this directory. Use `npm.cmd` in Windows PowerShell if script execution is disabled.

```sh
npm ci --ignore-scripts
python google_snake.py --target 15 --out my-run.json
python google_snake.py --verify my-run.json
```

The live demo needs internet access and the default game settings. For a longer attempt use `python google_snake.py --target 200 --out long-run.json`. To check the saved run offline, use `python google_snake.py --verify transfer/runs/live19.json`. Verification needs only Python and Node.

## Simulator results

**5,457 wins in 6,000 games (90.95%)** on a 15×15 board. The current policy averaged **5,823 moves per win** and 26.2 moves per apple in wins. These results combine [two disjoint evaluations](runs_window/RESULTS.md#combined-evidence-for-the-deployed-model) of the same frozen checkpoints.

On move 4,693, the apple is directly ahead. One neural policy eats it and eventually times out at 220. The other turns left and fills the board in 4,966 moves. Both start from the same game seed.

![Seed 1650387. The previous policy eats immediately and times out at 220. The current policy turns left and reaches 222.](viewer/comparison.gif)

Choose **Previous vs current** in the replay. Step back once to inspect the shared position. **Finish** shows the outcomes. Try **Lost win** for a game where the previous policy wins, or use the dice to sample a new seed. The featured examples were selected to show the tradeoff. [Still frame](viewer/policies.png)

| Frozen neural policy | Wins / 6,000 | Losses at 210–218 | Losses at 219–221 | Moves per win |
|---|---:|---:|---:|---:|
| Previous | 5,393 | 120 | 281 | 5,815 |
| Current | **5,457** | 138 | **199** | 5,823 |

The current model recovered 196 losses and gave up 132 wins. It reduced losses in the final three apples by **29.2%**. Both models lost the same 206 games before score 210.

**Did starting earlier help?** The study crossed two frozen networks with two activation points in [12,000 full games](runs_window/RESULTS.md). With the current weights fixed, activating four apples earlier gained 18 wins on 3,000 seeds. That result was inconclusive (paired p = 0.123). Select **Same model · different starts** in the replay to isolate this change.

Run `python review.py` to verify checkpoint hashes and recompute the headline results with standard Python. Run `python demo.py --neural --seed 1650387` in the project environment to watch the featured game.

## What changed

The original [DQN experiment](DQN_BASELINE.md) used experience replay, a target network and 17 observations. It reached a best score of 221 in its historical 100-game evaluation. The current neural policy follows a separate training path.

1. **Learn a base policy.** Population-based optimization uses game returns to fit a shared neural action scorer. It sees current food position, body order, local openings and static connectivity measured by flood fill.
2. **Learn from mistakes.** At a decision with several legal moves, try each one offline and let the parent policy continue. A PyTorch network learns when an alternative can recover a failed apple attempt. Training retains moves that lead to delayed collisions.
3. **Train for the finish.** With eight empty cells left, a second network compares candidate actions using features such as the color and isolation of each vacancy. Training uses 208,976 decisions labeled by the full game outcome. Changing a move several apples earlier can prevent a trap at 220.
4. **Test earlier intervention.** The current policy starts endgame scoring with twelve empty cells. During training, two additional food sequences check whether an apparent recovery holds up. Three fits used disjoint sets of starting games. Seed 17 led validation and won 39 additional games in the 3,000-game confirmation.

At inference the policy scores straight, left and right. It has no predefined cell order, action override, legal-action mask, future rollout or route planner. The geometry-assisted comparison uses a predefined ordering. Both agents play under the same rules.

<details>
<summary>Earlier experiment comparing four policies on 1,000 separate seeds</summary>

Each frozen checkpoint played the same 1,000 game seeds from a three-cell start. A win requires 222 apples. A game times out after 225 consecutive moves without food.

| Policy | Wins | Losses at 219–221 | Mean moves per win |
|---|---:|---:|---:|
| [Base neural policy](evidence/vision/games.jsonl) | 797 | 82 | 5,799 |
| [Previous policy](evidence/previous/games.jsonl) | 873 | 87 | 5,805 |
| [Endgame policy](evidence/endgame/games.jsonl) | **901** | **59** | **5,810** |
| [Geometry-assisted comparison](evidence/geometry/games.jsonl) | 1,000 | 0 | 7,442 |

The endgame network recovered 38 losses and gave up 10 wins relative to its frozen parent. On the 901 games both the neural and geometry-assisted policies won, the neural policy used **1,627 fewer moves on average**. The geometry-assisted policy won another 99 games.

[Study design and uncertainty](evidence/README.md) · [Machine-readable report](evidence/report.json) · [Training details](evidence/README.md#refit-the-endgame-layer)

</details>

## Run it

From this directory, with Python 3.12 and Node.js 24 installed, the following checks need no Python packages.

```sh
python review.py
python -m unittest -q test_study test_review test_transfer
```

For the Pygame demo and training, use a Python 3.12 virtual environment.

```sh
python -m pip install -r requirements.txt
python demo.py --neural --seed 1650387
python demo.py --neural --size 12
python demo.py --dqn
python demo.py --forage
```

Plain `python demo.py` runs the learned endgame policy. Use `--forage` for the geometry-assisted agent. In Pygame, Space pauses, Up and Down change speed, and Esc exits.

## Reproduce the study

```sh
python study.py --verify
python study.py --reproduce repeat-study
python build_replay.py
```

These commands cover the earlier study. The first replays all 4,000 saved games in JavaScript and checks six metrics against the Python logs. The second runs the checkpoints in the Numba simulator and verifies sample games step by step in Gymnasium. Use a fresh directory. The last command rebuilds the standalone replay from the checkpoint files and viewer source.

For the current policy see [training and confirmation](runs_prevent/RESULTS.md#reproduce) and [the controlled activation experiment](runs_window/RESULTS.md#reproduce). Run `python window_study.py --verify 25` to repeat the 100-game JavaScript cross-check.

## Limits

The current policy lost 543 games, including 540 timeouts. The 95% Wilson interval for its win rate is 90.20–91.65%. Three endgame fits won 89.3–92.2% on a separate 1,000-game comparison. They share a pretrained early policy. Independent training from scratch and consistent wins across board sizes remain open goals.

## Code map

The live Chrome recording and replay screenshot in the main README are direct captures. The diagrams, comparison GIFs and other illustrations in this guide are visualizations of recorded traces and game logs. With Pillow 13 installed, run `python build_preview.py --long` for the long run and cover. Run `python build_preview.py --stills` and `python build_preview.py` for the other assets. The renderer uses Segoe UI and Consolas when available and falls back to DejaVu.

| Question | Start here |
|---|---|
| How does the environment work? | [Gymnasium environment](snake_env.py) and [Numba simulator](fast_snake.py) |
| How does the policy pick a move? | [Neural scorer](survival_policy.py) and [vacancy features](endgame.py) |
| How are decisions labeled? | [Terminal rollouts](final_rollouts.py), [repeated comparisons](train_prevent.py) and [PyTorch training](train_final.py) |
| How do I audit a claim? | [Paired analysis](study.py) and [JavaScript evaluator](portable_game.js) |
| How does the replay work? | [Trace player](viewer/player.js) and [offline bundler](build_replay.py) |
