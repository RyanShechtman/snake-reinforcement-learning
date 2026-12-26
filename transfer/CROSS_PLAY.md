# Transferring one policy across Snake engines

[Watch two games](../replay.html#engines) · [400 trials](cross_play.json) · [Adapters](engines.cjs) · [Google Snake](README.md)

The [Gymnasium checkpoint](../runs_prevent/17/fit/best.npz) stayed frozen. Its SHA-256 digest matches the [200-apple Google recording](runs/live19.json). In a [new Chrome run](runs/shared-controller.json), the shared controller reached its 10-apple target in 110 moves. The external engine benchmark below runs locally using two unmodified npm packages. Neither package uses the project's simulator.

![One model at move 1,206 in games with wraparound and delayed growth](../viewer/engines.png)

## Results

Each row includes 100 consecutive seeds from 2100000 to 2100099. An experiment ends after one board area of consecutive moves without an apple, a collision, or the endpoint below. Time to 100 averages only games that got there.

| Engine | Board | Valid starts | Reached 100 | Moves to 100 | Endpoint reached | Stalls | Collisions |
|---|---|---:|---:|---:|---:|---:|---:|
| Functional Snake | 15×15 | 100 | 100 | 1,174.3 | 59 full | 41 | 0 |
| Functional Snake | 16×12 | 100 | 100 | 1,174.7 | 60 full | 39 | 1 |
| Snake Game Engine | 15×15 | 90 | 89 | 1,815.1 | 70 targets | 8 | 12 |
| Snake Game Engine | 16×12 | 89 | 86 | 1,741.1 | 71 targets | 9 | 9 |

Both games start at length one. The endpoint is 224 apples on the square and 191 on the rectangle. Functional Snake fills the last cell immediately. Snake Game Engine delays growth until the following tick. With one remaining vacancy, its next growth would leave no cell for its food sampler. I stop at the apple target and count that outcome separately from a filled board.

Snake Game Engine samples starting coordinates with inclusive upper bounds. Ten square and eleven rectangular resets started outside the board. All 21 remain in the logs as `invalid_reset` with zero actions. The policy reached 100 apples in **175/200 scheduled trials** there, or **175/179 valid starts**. The same numeric seed produces different starting positions and food sequences across engines. These are separate descriptive evaluations. The difference in speed cannot be attributed solely to wrapping.

## What the model sees

The [shared controller](adapter.cjs) receives cells ordered from tail to head, one food cell, heading and moves since the last meal. It can also receive a blocked-tail indicator or the Google-specific tail history. It returns a relative neural choice and a compass direction. No seed, future food, legal-action mask or engine object is passed to the model. Static flood fills still supply connectivity features. No new training, weight edits, search or action overrides were used.

- **[Functional Snake 0.14.0](https://github.com/pedro-l9/functional-snake)** exposes head-first points. The adapter uses the package's initialization, input queue and transition functions. The model starts facing east when the engine starts stationary. Neighbors, distances, projections and sight lines account for wrapping. The two board sizes produced 55,670 actual edge crossings. A [regression test](test_engines.cjs) checks 4,472 frames against the public `startGame` API, including its one-tick queue.
- **[Snake Game Engine 1.2.0](https://github.com/lucabro81/snake-game-engine)** supplies render and score callbacks. The adapter tracks the body from those events, signals the blocked tail for one move after scoring and passes direction vectors to the engine. A manual clock advances the native update method. A seeded Mulberry32 stream temporarily supplies the package's random draws during synchronous initialization and updates. The harness restores the original random source after each call.
- **[Google Snake](README.md)** supplies visual observations in Chrome. The existing adapter uses the previous tail cell before apple 241 and sends keyboard events. The two local engines receive structured observations and use their own controls. A [separate visual experiment](PIXELS.md) tests the same weights with a configurable pixel tracker on two more websites.

## Reproduce

Run from the project directory with Python 3.12+ and Node 24. Use `npm.cmd` in Windows PowerShell if needed.

```sh
python cross_play.py
npm ci --ignore-scripts
python cross_play.py --verify
python -m unittest -q test_cross_play
python google_snake.py --verify transfer/runs/shared-controller.json transfer/runs/live19.json
```

The first command audits the saved trial structure and summarizes results with standard Python. Verification reruns both packages and checks each outcome and SHA-256 digest of ordered body cells, food, score and chosen direction over the episode. The [viewer](../replay.html#engines) uses [recorded frames](engine_frames.json) from the first square seed, reconstructs body order and recomputes all 9,410 decisions. The frame test compares that recording with fresh engine output.

```sh
python cross_play.py --engine functional --seed 2100000 --watch --fps 60
python cross_play.py --engine delayed --width 16 --height 12 --seed 2100000 --target 100 --watch
python cross_play.py --save repeat.json
python cross_play.py --record repeat-frames.json
```

Use a fresh filename for each export. The terminal demo draws the live engine observations using ANSI colors. The Google run requires Chrome and internet access. The new engines run offline after installation.
