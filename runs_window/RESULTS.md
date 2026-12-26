# Does earlier endgame scoring help?

Starting four apples earlier gave the current network **18 additional wins in 3,000 games**. The result is inconclusive. It rescued 70 games and lost 52 games that the later start won. A two-sided exact McNemar test on those 122 games gives p = 0.123.

## Why test this?

The [previous experiment](../runs_prevent/RESULTS.md) changed both the endgame network and its activation point. Here each frozen network plays with two start scores. At score 210 there are 12 vacant cells. At 214 there are eight. Within a row pair, the only change is the number of vacant cells that activates endgame scoring. The scorer can still choose any of three actions.

| Network | Starts at | Wins / 3,000 | Losses at 210–218 | Losses at 219–221 | Moves per win |
|---|---:|---:|---:|---:|---:|
| [Previous](old8/games.jsonl) | 214 | 2,700 | 63 | 124 | 5,818 |
| [Previous](old12/games.jsonl) | 210 | 2,713 | 66 | 108 | 5,816 |
| [Current](new8/games.jsonl) | 214 | 2,707 | 66 | 114 | 5,821 |
| [Current](new12/games.jsonl) | 210 | **2,725** | 65 | 97 | 5,826 |

All four runs lost the same 113 games before 210. The primary comparison held the current weights fixed. On the 2,655 shared wins, starting earlier cost 3.15 moves on average. The previous network also gained wins with an earlier start (+13). The [report](report.json) includes all five paired contrasts. Treat the additional contrasts as exploratory. The two networks differ in training data, labeling, calibration and initialization, so comparing them cannot isolate a single training technique.

### Inspect a decision

In the [offline replay](../replay.html), select **Same model · different starts**. **Recovered win** shows seed 1800038. Starting at 210 leads to a win in 5,350 moves while starting at 214 leads to a timeout at 219. **Lost win** shows seed 1800031, where the earlier start times out at 212. Use **First split** and the arrow keys to see the move that separates each pair. These examples illustrate outcomes and were selected after evaluation.

## Combined evidence for the deployed model

The same two deployed checkpoints played two disjoint sets of 3,000 reset seeds. The table pools those sets after evaluation. It excludes the earlier 1,000-game comparison of the three fits. The 12,000 runs above represent 3,000 different seeds. Only the two deployed configurations contribute to this summary.

| Evaluation | Previous at 214 | Current at 210 | Difference |
|---|---:|---:|---:|
| [1700000–1702999](../runs_prevent/confirm/report.json) | 2,693 | 2,732 | +39 |
| [1800000–1802999](report.json) | 2,700 | 2,725 | +25 |
| **Total** | **5,393** | **5,457** | **+64** |

The current model won 90.95% (95% Wilson interval 90.20–91.65%). It recovered 196 losses and gave up 132 wins. The combined two-sided exact McNemar p-value is 0.00049. This pooled comparison is descriptive because the first study was already known. It measures variation across games for fixed weights. Both checkpoints share their early policy.

Final-three losses fell from 281 to 199, a 29.2% reduction. Losses at 210–218 rose from 120 to 138. On the 5,261 shared wins, the current policy took 5.6 more moves on average. Of its 543 losses, 540 were timeouts. The 206 losses before score 210 are a good target for training the earlier policy.

## Reproduce

From the project root, the first two commands require only Python's standard library. The third uses Node.js to independently replay the first 25 games per configuration. The final command needs the project Python environment and a new output directory.

```sh
python review.py
python window_study.py
python window_study.py --verify 25
python window_study.py --reproduce repeat-window --jobs 4 --verify 25
```

Each run starts from the standard three-cell reset, uses the same random free-cell ranks per seed and times out after 225 moves without food. After a different action, identical ranks can select different cells. The [runner](../window_study.py) checks checkpoint hashes, identical weights within each pair, complete seed order and matching early losses. The Python simulator verified two games per configuration against Gymnasium at every step. All 100 independent JavaScript replays matched on score, moves, outcome, longest stall, direct apples and moves to 50 apples.
