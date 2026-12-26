# Can one Snake policy calibrate itself?

**The main failure was getting into the game.** In four batches of five previously untested URLs, 17 of 20 attempts stopped before the first policy decision. Two games reached the ten-apple target on subsequent development runs. The [checkpoint](../runs_prevent/17/fit/best.npz) stayed frozen throughout.

## Try a familiar game

With Chrome, Python 3.12+ and Node 24, run these from the project directory. Each log needs a fresh filename.

```powershell
npm.cmd ci --ignore-scripts
python snake_player.py --auto --url https://stinos3.github.io/game.html --target 10 --out my-check.json
python snake_player.py --verify my-check.json
```

The player opens an isolated Chrome session. Use trusted game pages. Automatic mode can click a visible speed or start button and try Space on an unreadable canvas. It never signs in. Add `--headless` for the benchmark configuration. The [manual controls](PIXELS.md) remain available when the player cannot identify the opening.

## What changed

The [browser runner](browser_player.cjs) looks for a visible canvas or a rectangular arrangement of HTML tiles. It tries bitmap sampling and can fall back to screen capture. The [calibration code](calibrate.cjs) measures repeated borders and color runs, including rounded pixel spacing, and tests proposed crops against a sparse opening.

For ambiguous positions, the tracker compares consecutive images. A disappearing tail and an entering head give a heading. An edge crossing by a one-cell snake can reveal wrapping. If both objects stay still, the tracker may use a distinctive red apple or a central spawn as a heuristic. It logs the chosen method and can abstain. A static image cannot uniquely identify arbitrary food colors, rules or heading.

The [tracker](pixels.cjs) checks each movement against the measured footprint. It can recognize a committed straight move before a turn, adjust the input queue and suppress faint glow. The model still decides every steering command. When movement starts before calibration, those opening ticks are outside agent control. No URL-specific action rules, route planner or retraining were added.

## First attempts on public URLs

Each batch used a fixed player revision, the same weights, a ten-apple target, a 500-move cap and one headless attempt per URL. The sites came from public search results. There was no preflight requirement for a working game. The sample includes a missing page, project pages and incompatible layouts. The player changed between batches, so these numbers describe the research history and cannot estimate the current player's success rate on all playable games.

| Batch | Initialized | Confirmed at least one move | Ate at least once | Reached 10 |
|---|---:|---:|---:|---:|
| [First](first_attempts/protocol.json) | 0/5 | 0/5 | 0/5 | 0/5 |
| [Second](fresh/protocol.json) | 2/5 | 1/5 | 0/5 | 0/5 |
| [Third](final_sites/protocol.json) | 0/5 | 0/5 | 0/5 | 0/5 |
| [Fourth](extra/protocol.json) | 1/5 | 1/5 | 1/5 | 0/5 |
| **Overall** | **15%** | **10%** | **5%** | **0%** |

The longest first attempt [reached five apples in 81 confirmed moves](extra/0.json). `tracking_lost` means the next expected position could not be confirmed. It does not establish a collision. Browser scores count confirmed meals and have no independent scoreboard check.

### Development retests

- [HTML5 Snake](https://catmiddlefinger.github.io/snake/) has a large gray score behind the board. Isolating saturated sprites let the player reach ten apples in [165 moves](recheck/2.json) and [257 moves](revised/2.json). Each result belongs to a full five-site retest with one success.
- [Stijn Geerts' Snake](https://stinos3.github.io/game.html) used a start button with a play icon. After updating button recognition, the agent reached [ten apples in 150 moves](runs/auto-button.json). Other targeted checks lost tracking on a [countdown](runs/auto-countdown.json) and [particle effects](runs/auto-glow.json), or failed setup on [layered canvases](runs/auto-layers.json) and a [custom layout](runs/auto-tiles-dom.json).
- Two games used during development were excluded from the URL batches. [JavaScript Snake](runs/auto-tiles-1.json) reached ten apples with the URL alone. [WebAssembly Snake](runs/auto-wasm-1.json) reached five using one speed key. The tracker detected the 32×16 crop, heading and queued input automatically.

## Controlled experiment

The [test harness](blind.cjs) renders two previously integrated, independent npm engines into RGBA arrays using four new shapes (11×8, 12×13, 19×16, 23×17), four tile sizes, varying hues and optional margins. Each engine and shape shares the same 20 seed numbers per batch. The harness advances a single eastward tick before handoff to provide two images. It supplies no grid, food color, heading or wrapping setting to the detector. It compares ordered body, food and score to the engine after every confirmed step. These are synthetic renderings of known engines, with no browser latency or menus.

| Stage | Scheduled | Invalid spawns | Opening collisions | Ambiguous | Reached 10 | Confirmed moves |
|---|---:|---:|---:|---:|---:|---:|
| [Without edge inference](blind.json) | 160 | 13 | 0 | 6 | 141 | 15,686 |
| [Same starts with edge inference](after_wrap.json) | 160 | 13 | 0 | 0 | 147 | 16,129 |
| [Fresh seeds](confirm_wrap.json) | 160 | 12 | 2 | 2 | 144 | 15,343 |

All six recovered starts crossed an edge during the opening tick. Confirmation reached **90% of scheduled trials** or **97.3% of valid spawns**. The second figure includes two collisions before handoff. No state mismatch was recorded. Each run stops at ten apples, far short of a full board.

## Reproduce

```powershell
python auto_study.py
python -m unittest -v test_auto
python auto_study.py --group extra --live my-new-batch
```

The first command checks archived protocols and recomputes neural decisions for runs with observations. The tests also regenerate all 480 controlled trials. The last command contacts five public sites with the current player and writes a new folder. Other groups are `first`, `second` and `final`. Live runs depend on page availability and unseeded food. Archived protocols record source hashes. Historical browser revisions and raw pixels are not embedded. Offline verification checks consistency, without independently verifying what appeared on screen.

The next experiment should distinguish a working game page from a landing page before calibration, record exactly which setup step failed, and test the frozen player on accessible games with independent score checks. Keep the all-URL denominator to measure how often the complete workflow succeeds.
