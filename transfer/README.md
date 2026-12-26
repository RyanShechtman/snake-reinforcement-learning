# From the simulator to Google Snake

The [shared controller](adapter.cjs) also drives [two independent Snake engines](CROSS_PLAY.md). After moving Google Snake to that interface, a [live check](runs/shared-controller.json) reached 10 apples in 110 moves. The longer recording below predates the refactor. All 5,252 decisions still match.

The same [checkpoint](../runs_prevent/17/fit/best.npz) used by the neural demo reached **200 apples in 5,252 moves** on the live [Google Snake page](https://www.google.com/fbx?fbx=snake_arcade). The controller stopped at a preset target. The 90.95% win rate in the main README applies only to the 15×15 simulator.

![Positions reconstructed offline from the observation log for apples 195 to 200](../viewer/long.gif)

The animation above is a reconstruction. The [full Chrome video](https://github.com/RyanShechtman/snake-reinforcement-learning/releases/latest/download/google-snake.mp4) shows a separate run with a target of 75. Its [log](runs/recording.json) records 1,247 moves and 350 turns. A [short check](runs/showcase.json) reached ten apples in 118 moves. Both used the same weights as the 200-apple run.

## The 200-apple run

Open [the replay](../replay.html#long) locally and select **Google Snake · long run**. The viewer starts at 195 apples. The left side shows measured eye positions. A hollow square denotes an observation confirmed by a blue patch without a reliable eye position. The right side reconstructs the ordered body. [Final frame](../viewer/long.png)

| Apple | Move | Moves in this group of 50 |
|---:|---:|---:|
| 50 | 744 | 744 |
| 100 | 1,695 | 951 |
| 150 | 3,478 | 1,783 |
| 200 | 5,252 | 1,774 |

The [log](runs/live19.json) contains 1,599 turns, 5,088 eye measurements and 164 patch confirmations. The final decision came at 708.8 seconds. Use `python google_snake.py --verify transfer/runs/live19.json` to recompute every action with the frozen weights and compare the final score with the recorded scoreboard.

**Next change** visits the 90 decisions where the older strict-tail inputs would have produced a different action in the same observed position. The ring marks the last vacated cell. Before move 13, the old input favors left and the live input favors straight. The comparison holds the observed history fixed. It does not predict what score the alternative would have earned.

## Earlier 100-apple run

![Last ten apples from the 100-apple run. The left plot follows the eyes and the right reconstructs the body.](../viewer/transfer.gif)

Download [replay.html](../replay.html) and open it locally. Choose **Google Snake · recorded run**. All the data and weights are embedded in the file. This is a reconstruction of the [logged run](runs/live03.json), drawn in the project's own viewer.

The blue dots trace the last 96 observed eye positions. The red point marks the apple. The green line shows the ordered body inferred from movement and growth. The viewer recomputes each model action before displaying the run. The clock shows the original decision times even when playback is accelerated.

Try **Next tail choice**, then step forward. A yellow ring marks the tail. At the first example, just before move 1,165, the usual simulator inputs make the network turn left into the tail. The live adapter marks that cell as dangerous and the network continues straight. The browser replay lets you inspect all six such decisions. **Next apple** jumps to the next score change. **Finish** shows where the test stopped.

## Run it live

Use desktop Chrome, Python 3.12+ and Node.js 24. Run from the project directory. On Windows PowerShell use `npm.cmd` if script execution is disabled.

```powershell
npm.cmd ci --ignore-scripts
python google_snake.py --target 15 --out my-run.json
python google_snake.py --verify my-run.json
```

The first command installs the pinned Playwright dependency. The live runner launches a fresh Chrome session, clicks **Play** and sends arrow keys. Keep the tab visible and leave the default colors, speed and board unchanged. Close the window or press Ctrl+C to interrupt. Omit `--target` to continue until a stop condition. Use `--headless` for an isolated background run. Each log needs a new filename.

The default uses [adjusted tail observations](SURVIVAL.md). Add `--legacy` to compare the previous strict-tail inputs on the current rendering clock. The recorded 100-apple replay uses the earlier inputs. The verifier reads each log's original observation settings.

```sh
python google_snake.py --headless --target 100 --out trial.json
python google_snake.py --verify transfer/runs/live03.json
python -m unittest -q test_transfer
```

The last two commands run offline with just standard Python and Node. The live demo needs internet access. It can fail if the site changes, Chrome throttles a tab, a consent dialog appears or the browser drops frames. No login, browser extension or personal browser profile is required.

### Capture a live run

The recorder saves the rendered Chrome tab as JPEG frames alongside `timestamps.json` in a new folder. It records the whole game tab, including the scoreboard. Check the frames before sharing them. Recording adds overhead and can affect timing.

```sh
python google_snake.py --headless --target 75 --out my-run-75.json --record my-recording
python google_snake.py --verify my-run-75.json
```

The release MP4 crops the white margins and resamples the timestamps at 15 frames per second. The README GIF uses seconds 151–160. The controller stops at the target, so a recording does not establish an average score or a full-board win.

## What transferred

1. **Pixels to cells.** The [vision code](vision.cjs) locates the visible green playfield, measures the white eye pixels and counts red pixels per cell. It expects the default 17-column, 15-row mode with a single apple. It knows the initial length and orientation. It tracks confirmed motion and growth to maintain the ordered body. It does not read private game variables.
2. **Cells to actions.** The [JavaScript evaluator](../portable_game.js) uses the original weights. Width and height set board edges and neighbors. The square root of the area normalizes distances. Static flood-fill observations and body order remain available. The controller evaluates straight, left and right. There is no route planner, action mask or forced turn.
3. **Rules.** A separate movement probe exposed a collision when entering the tail. The original adapter marked that cell as dangerous, changing six choices on the recorded 2,097 states. The current adapter also adjusts when the network expects the cell to open. All three actions still compete.
4. **Actions to keys.** [Playwright](google.cjs) launches Chrome and starts the game. From run 14 the neural model runs in an isolated JavaScript context in the tab. It samples on animation frames near each expected move and dispatches keydown and keyup events on the first move and on turns. A late eye measurement can reset the timing estimate. Blue silhouette evidence is accepted only within a narrow window and cannot overrule a clearly inconsistent eye position.
5. **Evidence.** The runner reads the displayed score after stopping. [Offline verification](verify.cjs) checks checkpoint identity, the action sequence, relative turns, visual measurements, food transitions and the reported score. Logs store measurements and decisions, without screenshots. The verifier checks internal consistency. It cannot authenticate a recording or recreate Google's random apple placements from a seed.

## Development runs

These are consecutive instrumented attempts while debugging different controller versions. None of the controller changes retrained the network. The game does not expose a matched reset seed here, so the scores do not establish a causal improvement or a live win rate.

| Log | Target | Displayed apples | Confirmed moves | Stop or finding |
|---|---:|---:|---:|---|
| [01](runs/live01.json) | 100 | 34 | 351 | Two readings arrived 60 ms apart. Added timing checks. |
| [02](runs/live02.json) | 100 | 41 | 480 | Lost tracking on a move into the tail. Tested the collision rule separately. |
| [03](runs/live03.json) | 100 | 100 | 2,097 | Reached the test target with 472 turns. |
| [04](runs/live04.json) | None | 107 | 1,846 | Lost tracking. No white eye pixels in the last sample. |
| [05](runs/live05.json) | 100 | 6 | — | A delayed frame left the tracker at five apples. Verification rejects this log. |
| [06](runs/live06.json) | 100 | 29 | 383 | A timing cutoff rejected a late frame despite visual agreement. |
| [07](runs/live07.json) | 100 | 15 | 134 | The reconstructed body predicted a collision on decision 135. |
| [08](runs/live08.json) | 25 | 19 | 211 | Lost tracking during an upward move. |
| [09](runs/live09.json) | 15 | 15 | 168 | Reached the short demo target. Five moves used the blue patch. |
| [10](runs/live10.json) | 25 | 3 | 33 | Adjusted inputs and Node polling during a CPU-heavy benchmark. Missed a turn. |
| [11](runs/live11.json) | 25 | 1 | 9 | Tracking lost after the first apple. |
| [12](runs/live12.json) | 25 | 0 | 1 | Tracking lost during the opening straight. |
| [13](runs/live13.json) | 25 | 1 | 9 | Tracking lost after the first apple. |
| [14](runs/live14.json) | 25 | 25 | 287 | First in-browser loop. Recovered one late eye reading. |
| [15](runs/live15.json) | 25 | 25 | 259 | Reached target. |
| [16](runs/live16.json) | 25 | 25 | 258 | Reached target. |
| [17](runs/live17.json) | 25 | 25 | 264 | Reached target. |
| [18](runs/live18.json) | 50 | 50 | 671 | Reached the longer target with 114 turns. |
| [19](runs/live19.json) | 200 | 200 | 5,252 | Reached the target with 1,599 turns and a matching scoreboard. |

The initial smoke test also reached its 15-apple target in 162 moves before observation logging was added. A stop for tracking loss means the controller could no longer confirm movement. It does not necessarily mean the snake died. The local stall limit is 255 moves without food.

Runs 10–13 and 14–17 used the same weights and observation change. Moving the loop into Chrome removed a round trip to Node for each sample. The four subsequent 25-apple runs produced 1,068 confirmed moves. Machine load and apple sequences were uncontrolled, so this is a small operational check. New logs include timing error in milliseconds and the number of samples per accepted move. The scoreboard is read independently at the end. Run `python google_snake.py --verify transfer/runs/live18.json` to reproduce the longer test's 671 decisions offline.

## Does the rule change matter?

The original simulator lets the head enter the tail cell as the tail moves away. What happens when the environment blocks that cell? I tested the frozen checkpoint with three input encodings in a [local 17×15 simulator](benchmark.cjs). Every game used the same collision rule, starting position, first apple and 255-move stall limit. Each of the 300 seeds from 1,920,000 through 1,920,299 supplied the same sequence of free-cell ranks to all three methods. Once the paths diverge, the same rank can put the apple in different cells.

| Input encoding | Mean apples | Median | Reached 100 | Filled board (252) | Tail collisions |
|---|---:|---:|---:|---:|---:|
| Original simulator inputs | 48.10 | 43 | 21/300 | 0 | 300 |
| Mark tail as dangerous (original adapter) | 191.69 | 250.5 | 250/300 | 24 | 23 |
| Also retain the last vacated cell unless it holds food | 191.89 | 250 | 250/300 | 24 | 2 |

Correction for reproducibility. The original timeout logger counted the body between removing the tail and adding the new head. Replaying the 900 games increased 25 timeout scores by one. Every other score, step count, stop reason and last-cell observation was unchanged.

Marking the tail as dangerous preserved all 21 successes at 100 apples and added 229. Keeping an extra cell of history reduced tail collisions further, but other collisions increased from 241 to 261. At 100 apples the history variant gained 41 seeds and lost 41. I kept the simpler input for live play.

Only 8% of games with the original adapter filled this simulated board. This experiment isolates the input change. It excludes camera errors, browser latency and Google's food generator. The [current method](SURVIVAL.md) pairs the extra cell with the training collision convention and switches back at 241.

### Why 126 games ended one apple short

Of the 150 games that reached 251 apples with the original adapter, **24 had the last apple next to the head and all 24 won**. In the other 126 games, the apple was farther away. With 254 occupied cells and a blocked tail, every possible move in those positions hit the body or a wall. The [follow-up study](ENDGAME.md) explains why some losses are inevitable, trains a challenger and compares the two models on 600 fresh seeds.

The [last moves](last_cell.jsonl) record the head, food and chosen destination after inference. Cells are numbered 0 through 254 in row order. Cell 255 denotes a wall. The Python audit checks each outcome and computes adjacency independently of the JavaScript neighbor table.

Run `python transfer_study.py` from the project directory to replay the 900 local games and compare every outcome with the [game logs](games.jsonl) and [summary](results.json). The faster `python -m unittest -q test_transfer` checks the saved results and paired counts offline.

## Regression tests

The [offline tests](test.cjs) compare **26,091 decisions** from six complete square-board games against the original simulator, check all four edges on the rectangular grid, use synthetic pixel patches for vision tests and reject modified actions and a mismatched score. CI uses saved observations so it never needs to contact Google.
