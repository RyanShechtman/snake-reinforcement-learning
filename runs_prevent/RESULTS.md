# Can earlier decisions prevent late timeouts?

**Seed 17 won 2,732 of 3,000 confirmation games (91.1%)**, up 1.3 percentage points from the eight-apple policy. It now runs with `python demo.py --neural`. The other fits were less reliable. All three share a frozen early policy.

## Confirmation on 3,000 new games

Both checkpoints played seeds 1700000–1702999 from reset after the 1,000-game comparison below. No weights or thresholds changed between evaluations.

| Policy | Wins | Losses before 210 | Losses at 210–218 | Losses at 219–221 | Moves per win |
|---|---:|---:|---:|---:|---:|
| [Eight apples](confirm/parent/games.jsonl) | 2,693 | 93 | 57 | 157 | 5,812 |
| [Twelve apples, seed 17](confirm/17/games.jsonl) | **2,732** | 93 | 73 | **102** | 5,819 |

The new policy recovered 100 losses and gave up 61 wins. The [paired comparison](confirm/report.json) gives a two-sided exact McNemar p-value of 0.0026. Both policies had two collisions. On their 2,632 shared wins, seed 17 took 5.5 more moves on average. Its overall average was 26.21 moves per apple on wins. The 95% Wilson interval for its win rate was 89.99–92.04%. These statistics measure variation over games for fixed weights.

The largest gain came with three apples left or fewer, where losses fell by 35%. Losses at 210–218 increased by 16. A useful next experiment would train on those earlier failures and track whether recoveries there preserve the gains at 219–221.

## Why start at 210?

In the [original study](../evidence/report.json), the neural demo lost 59 games at scores 219 and 220. In an [offline replay](diagnosis/trials.jsonl), I tried changing a single action, then returned control to the same policy. I started with the last attempt to reach food and worked back up to three more apples, stopping at the first win.

| Score | Last attempt saved it | Earlier attempt saved it | Unresolved |
|---|---:|---:|---:|
| 219 | 7 | 14 | 14 |
| 220 | 0 | 9 | 15 |

The 23 earlier recoveries motivated a test of earlier intervention. This diagnostic cannot establish that score 210 is optimal or that unresolved games were unwinnable. Moving differently can also change which free cell a later draw selects.

## Training and selection

All runs share the [frozen parent](../runs_choices/traps/123/best.npz). Each run trains a new 32-unit ReLU network that compares the parent's preferred action with each alternative. Its inputs describe the current board, including the color and isolation of empty cells. Inference scores all three moves without a legal-action mask, search or forced actions.

The snapshot bank contains 2,706 of 2,816 games that reached score 210. Each fit used its own block of 768 reset seeds starting at 1600000, 1600768 or 1601536. The 512 remaining seeds supplied 495 common validation boards. The fits vary the data, future food sequences, initialization and shuffle order. The early policy stays fixed, so these runs measure the stability of endgame training only.

The [trainer](../train_prevent.py) generated four continuations per training board. It retained all decisions with multiple legal actions on losing trajectories and sampled 25% of those decisions on wins. When a legal alternative changed the outcome, it compared both actions on two additional food sequences. The target favors a switch when it wins more of the three comparisons. Ties favor the parent. The net win count controls the training weight, with extra penalties for regressions and collisions. This sampling favors informative failures and does not estimate an unbiased win probability.

Across the three datasets, 20,173 alternatives won the first comparison when the parent lost. After the two extra food sequences, 1,842 tied the parent and 263 lost more often. The extra check removed **10.4%** of initially promising switches. This measures changes to training targets. It does not isolate the effect of those changes on the trained networks.

Each checkpoint was scored on two continuations per validation board at epochs 6, 12 and 18 with four biases favoring the parent. Selection maximized wins minus twice the collision count minus mean winning moves after 210 divided by 40. The [selection record](selection.json) includes checkpoint hashes. The eight-apple column below changes only when each frozen network starts scoring moves.

| Network | Training boards | Decisions | Wins with 8 left | Wins with 12 left |
|---|---:|---:|---:|---:|
| Existing demo | Earlier study | 208,976 | 923 | 923 |
| [17](17/result.json) | 729 | 69,076 | 928 | **935** |
| [73](73/result.json) | 741 | 72,129 | 915 | 915 |
| [311](311/result.json) | 741 | 75,538 | 915 | 928 |

Each column uses the same 990 continuations. Offline validation skips forced stretches. These continuations share boards and were used for selection. Only the full games below measure performance from reset.

## Matched games from reset

Seed 17 was the primary candidate based on validation. All four checkpoints played seeds 1650000–1650999. Every network lost the same 37 games before reaching score 210. The full simulator ran the network on every turn.

| Checkpoint | Wins / 1,000 | Losses at 210–218 | Losses at 219–221 | Collisions overall | Moves per win |
|---|---:|---:|---:|---:|---:|
| [Eight apples](test/parent/games.jsonl) | 912 | 16 | 35 | 1 | 5,800 |
| [17](test/17/games.jsonl) | **922** | 15 | 26 | 1 | 5,794 |
| [73](test/73/games.jsonl) | 893 | 46 | 24 | 1 | 5,818 |
| [311](test/311/games.jsonl) | 911 | 18 | 34 | 1 | 5,797 |

Seed 17 recovered 29 losses and gave up 19 wins. It saved 7.7 moves on average in the 893 games both policies won. The [paired result](report.json) was inconclusive (two-sided exact McNemar p = 0.193). Looking only at the last three apples would favor seed 73, which lost more games before reaching that stage. Earlier activation and the new training process together had inconsistent results across fits.

The [independent JavaScript simulator](independent/games.jsonl) matched Python on score, moves, outcome, longest stall, direct apples and moves to 50 apples for the first 100 games per checkpoint. The Python benchmark also checked the first two games per checkpoint against SnakeEnv step by step.

In a [transfer check](transfer/summary.json) on 25 games per size, the existing policy and seed 17 won 140 and 139 of 150 games. They tied on 8×8, 10×10 and 16×16. Seed 17 gained one win on 11×11 and lost one each on 12×12 and 20×20. The samples are too small to rank the models across board sizes.

### Watch a recovery and a regression

On seed 1650387 the original demo timed out at 220 and seed 17 won in 4,966 moves. On seed 1650086 the original won and seed 17 timed out at 220. Run both commands with either seed.

```powershell
python demo.py --neural runs_final/fit/42/best.npz --seed 1650387
python demo.py --neural runs_prevent/17/fit/best.npz --seed 1650387
```

## Reproduce

Run in the project environment from the repository root with a new output directory. The repository omits training caches. The commands regenerate them.

```powershell
python diagnose_choices.py --model runs_final/fit/42/best.npz --games evidence/endgame/games.jsonl --out repeat/diagnosis
python collect_final.py --start 210 --first 1600000 --games 2816 --out repeat/bank.npz
foreach ($seed in 17,73,311) {
    python train_prevent.py --seed $seed --bank repeat/bank.npz --out repeat
}
python select_prevent.py repeat
python benchmark_research.py runs_final/fit/42/best.npz --first 1650000 --games 1000 --verify 2 --out repeat/test/parent
foreach ($seed in 17,73,311) {
    python benchmark_research.py repeat/$seed/fit/best.npz --first 1650000 --games 1000 --verify 2 --out repeat/test/$seed
}
python analyze_prevent.py repeat
python benchmark_research.py runs_final/fit/42/best.npz --first 1700000 --games 3000 --verify 2 --out repeat/confirm/parent
python benchmark_research.py repeat/17/fit/best.npz --first 1700000 --games 3000 --verify 2 --out repeat/confirm/17
python analyze_prevent.py repeat --confirm
python portable_benchmark.py --models runs_final/fit/42/best.npz repeat/17/fit/best.npz repeat/73/fit/best.npz repeat/311/fit/best.npz --first 1650000 --games 100 --sizes 15 --out repeat/independent
python portable_benchmark.py --models runs_final/fit/42/best.npz repeat/17/fit/best.npz --first 1660000 --games 25 --sizes 8 10 11 12 16 20 --out repeat/transfer
```
