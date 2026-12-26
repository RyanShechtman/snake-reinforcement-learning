# Does training for the finish help?

The endgame policy won 901 of 1,000 games. Its parent won 873 on the same seeds. The new policy made the largest difference on boards with three or fewer vacancies.

## What the experiment isolates

The [previous checkpoint](../runs_choices/traps/123/best.npz) is the frozen prefix of the [endgame checkpoint](../runs_final/fit/42/best.npz). The only new scoring stage activates at eight vacancies. No checkpoint was fitted or selected on this comparison. Each game started from the regular three-cell reset on a 15×15 board. Seeds ran from 1500000 through 1500999. The policies share random draw indices. After the agents diverge, the same draw can place an apple in different cells.

| Previous policy | Endgame won | Endgame lost |
|---|---:|---:|
| Won | 863 | 10 |
| Lost | 38 | 89 |

The net increase was 2.8 percentage points. The exact two-sided McNemar test on 48 discordant pairs gives p = 0.0000617, conditional on the frozen checkpoints and assuming independent game seeds. This measures uncertainty over games. It does not measure variation from retraining. Both policies reached score 219 in 960 of their games, though the games and positions could differ. Losses at 219–221 fell from 87 to 59. The new scorer saved 3.1 moves on average in the 863 games both policies won.

The base policy and geometry-assisted reference provide context. They differ in more than one respect from the endgame model. The geometry-assisted agent won every game in this sample. Its average on the 901 shared wins was 7,436.4 moves, versus 5,809.6 for the neural policy. This comparison excludes 99 games where only the geometry-assisted agent won.

## Inspect the behavior

Choose **Original study** in the [offline replay](../replay.html). Enter one of the seeds below, select **First split**, then step through the different moves. Select **Finish** to see both outcomes.

| Seed | Previous policy | Endgame policy |
|---:|---|---|
| 1500106 | Timeout at 219 | Won in 4,996 moves |
| 1500617 | Timeout at 220 | Won in 5,428 moves |
| 1500191 | Won in 5,796 moves | Timeout at 219 |

## Verification

The [Python runner](../benchmark_research.py) wrote the exact checkpoint and evaluator hashes in each folder's `config.json`. It checked the first two games per policy against Gymnasium on every step. A [second implementation](../portable_game.js) independently replayed all 4,000 games and reproduced scores, moves, outcomes, longest stalls, apples reached at the Manhattan distance bound, and moves to apple 50.

From the project directory run `python study.py` to recompute [report.json](report.json) and check checkpoint hashes, pairing and counts. Add `--verify` to run the JavaScript replay, or use `--reproduce fresh-results` to repeat the full Python benchmark in a new directory. Node.js is needed for JavaScript verification. Only the Python benchmark needs the project training environment.

## Refit the endgame layer

The endgame layer uses the frozen previous policy, 982 training boards and 243 validation boards. Five food sequences per training board generated 208,976 decision records. A separate pair of sequences per validation board supported checkpoint selection. Refit from the parent with the following commands in a fresh output directory.

```sh
python collect_final.py --out repeat/boards.npz
python final_rollouts.py --bank repeat/boards.npz --out repeat/labels
python train_final.py --bank repeat/boards.npz --data repeat/labels --out repeat/fit
python demo.py --neural repeat/fit/42/best.npz --seed 1240438
```

Use new game seeds for model changes. The published seeds are now evaluation examples. All three fits share training data and a parent, so they test sensitivity to fine-tuning seeds only.
