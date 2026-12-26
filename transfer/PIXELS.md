# Play an unfamiliar Snake game

[Player](../snake_player.py) · [Pixel tracker](pixels.cjs) · [Browser controls](browser_player.cjs) · [Offline test](test_pixels.cjs)

The network accepts a rectangular grid, an ordered snake, a heading, one food cell and the number of moves since eating. The same [frozen checkpoint](../runs_prevent/17/fit/best.npz) runs on each game. The visual player reconstructs those inputs using rendered pixels. It has no access to future food or game objects. These examples use game-specific calibration settings, with no retraining.

## Quick test

Open PowerShell in the project folder. Install Chrome, Python 3.12+ and Node.js 24. No Python packages are needed for these commands.

```powershell
npm.cmd ci --ignore-scripts
python -m unittest -v test_pixels
python snake_player.py --demo tiles --target 10 --out my-tiles.json
python snake_player.py --verify my-tiles.json
python snake_player.py --demo wasm --target 10
```

Leave the Chrome tab visible. The controller opens its own session and closes it automatically. Use a new output name on each run. A successful test prints `target` and the number of confirmed moves. `tracking_lost` means the controller could not confirm the next frame. A collision, changed rendering, wrong calibration or missed input can all cause this. Ctrl+C stops a run. Add `--headless` to use the background configuration tested here.

For the Google game use `python google_snake.py --target 10`. Its continuously animated head and changing eye position use a separate [vision pipeline](README.md).

## Bring your own URL or HTML file

Use [automatic calibration](AUTO.md) first on a trusted game page. For example, `python snake_player.py --auto --url https://stinos3.github.io/game.html --target 10` tries the start controls, estimates the board geometry and watches for movement. The automatic player may press Space or click a visible start or speed button. Omit `--auto` to control setup explicitly.

Start with a sparse board. The snake must form an unambiguous chain, with the food visible. Try these commands with your URL in place of the example.

```powershell
$game = 'https://sivarampg.github.io/JS_Snake_Game/'
python snake_player.py --url $game --click "Start Game" --inspect
python snake_player.py --url $game --click "Start Game" --food ff0f00 --target 5
```

1. **Locate the board.** By default the player reads the first canvas. Use `--selector "#board"` for a CSS selector. Use `--html .\my-game.html` instead of `--url` for a local file. Use `--screen` to read a visible HTML or WebGL surface from Chrome screenshots. It captures only the selected rectangle, which must fit inside the browser viewport.
2. **Start the game.** Omit `--click` if the game is already visible. Use `--start-key Space` if it needs a key. The optional click and start key also run in inspection mode. The default wait before calibration is 300 ms. Change it with `--wait 800`.
3. **Calibrate.** Inspection prints the estimated grid and foreground cell colors without steering. If the dimensions are wrong, supply `--grid 20x15` for 20 columns and 15 rows. Exclude a scoreboard or border with `--crop X Y WIDTH HEIGHT`, relative to the selected element. Use native bitmap pixels for a canvas and CSS pixels in screen mode.
4. **Resolve ambiguity.** If the opening has two identical-size objects, set `--food` to the apple's six-digit color from inspection. Use `--heading right` if the head looks like the tail. A one-cell start defaults to east. Use `--tolerance 10` if the food blends into the background. The default is 18 per channel.
5. **Match the rules.** Use `--wrap` for connected edges, `--strict-tail` for a blocked departing tail, `--keys wasd` for alternate controls, or `--every-key` for games requiring repeated input. Use `--delay` only when a direction is already committed for one tick. These rules cannot reliably be inferred from a still image.
6. **Test a short run.** Remove `--inspect`, add `--target 3`, then increase the target. `--max-moves 100` caps a trial. `--debug` shows the foreground readings and `--timeout 2000` allows two seconds for a slow move. Use `--target 0` to play until a full board, stall, move limit or lost tracking.

For a second example, the WebAssembly preset expands to this command.

```powershell
python snake_player.py --url https://gnikoloff.github.io/wasm-snake/ --screen --crop 0 48 768 384 --grid 32x16 --heading right --start-key 3 --delay --target 10
```

## Python or Gymnasium environment

If you have direct access to board observations, use this API without Chrome or visual calibration. Only Python and Node are needed. Keep one instance open for each set of board dimensions.

```python
from snake_player import SnakePolicy

with SnakePolicy(12, 9, wrap=True) as agent:
    direction = agent.act([(0, 4), (0, 5)], (11, 4), "up")
    print(direction)  # left, across the wrapped edge
```

Provide head-first (column, row) pairs with a top-left origin, then food and heading. Pass `stall=` for the number of moves since eating and `tail_blocked=True` when entering the current tail is illegal. Map the returned `up`, `right`, `down` or `left` to the environment's action space. Never call the model after termination.

## Evidence and limits

| Public browser run | Inputs | Observed result |
|---|---|---|
| [JavaScript Snake](https://sivarampg.github.io/JS_Snake_Game/) | Canvas, estimated 34×22, supplied food color | [10 apples in 168 moves](runs/tiles05.json) |
| [WebAssembly Snake](https://gnikoloff.github.io/wasm-snake/) | Screenshot, supplied crop, 32×16, heading, speed and queue delay | [10 apples in 200 moves](runs/screen08.json) |

These are individual runs with a preset stop. Apple counts come from confirmed food transitions. Unlike the Google adapter, this player does not read the site's score. Earlier trials included [a five-apple success](runs/screen06.json) and [lost tracking after four apples](runs/screen07.json). In the latter, the controller requested west as the queued move reached an apple on the west wall. Reusing the pre-meal frame caused it to miss the turn. The updated controller accounts for the already committed move and uses zero food displacement until the next apple is visible. A regression test checks that the same network now turns at that position. There is no rollout over alternative actions.

The tracker estimates tile spacing from repeated color runs, samples a 3×3 patch per cell and learns a flat or two-tone background. It checks the entire visible footprint and food position after every move. Multi-tick growth is measured from changes in body length. The policy still uses static connectivity features. No route planner or forced directional action is added.

```powershell
python snake_player.py --verify transfer/runs/tiles05.json
python snake_player.py --verify transfer/runs/screen08.json
python -m unittest -v test_pixels
```

The verifier checks checkpoint identity, decisions, measured cell transitions and scores. It reconstructs occupancy from compact logs, which cannot independently authenticate the original pixels. The offline fixture renders two independent npm engines into RGBA arrays on six board shapes, ranging from 9×9 to 21×15, with four tile sizes and varying colors. It supplies the food color and wrapping rule. Of 96 starts, 15 were invalid upstream spawns. All 81 valid games reached ten apples, with the reconstructed body, food and score matching engine state on all 6,288 moves. This controlled test excludes browser timing and does not estimate a win rate on new websites.

**Scope.** The player targets classic single-snake grids with 6–64 cells per side and one visible apple. There is no guarantee of a win or successful transfer. Smooth motion, occlusion, a visually unchanged move into the tail, animated overlays, scrolling, embedded frames, patterned backgrounds and very fast ticks can break tracking. Internal walls, portals, multiple foods, opponents and 3D rules require new observation or policy support. The browser runner does not control native desktop games.
