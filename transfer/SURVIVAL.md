# When does the tail become safe?

On **600 new 17×15 simulator games**, changing the way the frozen network observes the tail raised the share reaching 248 apples from **54.2% to 89.7%**. The number of full boards increased from **53 to 92**. The browser controller now uses the same [observation adapter](adapter.cjs). [Live results](README.md#development-runs) are measured separately.

![Number of games that reached each score up to 248 under the two observation encodings](../viewer/survival.png)

## The clue

The earlier [endgame study](ENDGAME.md) found that 308 of 600 games stopped before score 248. Of 294 collisions before that point, 267 occurred at odd scores. At an odd score the snake has even length, so its head and tail lie on opposite checkerboard colors and can be neighbors. At an even score they cannot. That observation suggested checking what the model thinks is about to open up.

In training, the head can enter the tail on the same tick the tail departs. The rectangular stress test blocks that move. The original transfer adapter marked entry into the current tail as dangerous, but the other inputs still reflected a model trained with a different release schedule.

## A one-cell change to the observation

Suppose the snake has just moved from **A B C** to **B C D**, ordered from tail to head. The adapter passes **A B C D** to the original network. Under its training rules, A can be entered immediately and B still counts as occupied. The actual body remains **B C D**. This also changes length, connectivity and body-order features, so the experiment measures the combined effect.

The adapter remembers the last cell released, including across growth. If there is no usable history or food appears on that cell, it falls back to the original strict-tail observation. At 241 apples it switches back to that original representation for the finish. Every decision still comes from the same neural checkpoint. All three actions compete, including dangerous ones. Only real cells determine collisions, growth and score.

## Selection and confirmation

The [pilot](survival-pilot.jsonl) used 100 seeds starting at 1,960,000. The score for switching back was varied with the goal of reaching 248. The original inputs reached that mark 57 times. Switching at 145, 220 and 241 yielded 78, 92 and 94 respectively. Keeping the extra cell to the end also yielded 94. I chose 241 to limit changes during the final apples. The 220 setting had more pilot wins, 15 versus 11 for 241. This study does not identify an optimal cutoff.

The [confirmation](survival-confirmation.jsonl) uses seeds 1,970,000–1,970,599. Every game starts from reset. Each pair shares a stream of free-cell ranks. The apple coordinates can differ once the paths separate. At each milestone, gains and losses count the seeds on which only one method reached that score.

| Apples | Original | Adjusted | Gained | Lost | Extra moves on shared successes |
|---:|---:|---:|---:|---:|---:|
| 100 | 510 | 598 | 89 | 1 | +23.6 |
| 150 | 400 | 593 | 197 | 4 | +39.9 |
| 200 | 368 | 590 | 229 | 7 | +63.6 |
| 241 | 342 | 569 | 242 | 15 | +84.6 |
| **248** | **325** | **538** | **243** | **30** | **+65.5** |
| 252 | 53 | 92 | 82 | 43 | +43.8 |

The primary outcome was reaching 248 (paired two-sided p < 0.001). Full boards were a secondary outcome (paired p = 0.00062). These figures describe one frozen network over game seeds. The estimate of moves per win on matched wins uses only ten pairs. At score 248, the 295 pairs that reached it with both methods averaged 7,075 and 7,140 moves respectively.

**What still fails?** Before 248, collisions dropped from 258 to 31 and timeouts increased from 17 to 31. Of the 538 adjusted games that reached 248, 402 ended at 251. The [last-three-draw bound](ENDGAME.md) explains why some are unwinnable. The previous optimal-play diagnosis used different openings, so it cannot establish optimality on these new trajectories.

## Would waiting longer help?

On the original confirmation set, 18 of the 31 collisions before 248 occurred between scores 241 and 247. To isolate the timing of the change, I saved the exact state when each game reached 241, including the previous tail cell and elapsed moves. Each variant resumes from that state. Games ending earlier count as losses for all variants. Every fiftieth seed also runs from reset to check the resumed results.

I tested seven switch points on [160 development seeds](late-pilot.jsonl) starting at 1,980,000. The selection metric was the total number of wins after varying the final three food draws. Scores 241, 242, 244, 246, 248, 249 and 252 produced 138, 140, 146, 144, 149, 150 and 150 wins out of 960 possible branches. I selected 249 as the earliest tied maximum.

In the [new holdout](late.jsonl), 565 of 600 games starting at seed 1,990,000 reached the common opening at 241. Both settings kept the same neural weights.

| Metric | Switch at 241 | Switch at 249 |
|---|---:|---:|
| Reached 248 | 535 | 546 |
| Reached 249 | 530 | 534 |
| Full boards on seeded draws | 101 | 88 |
| Full boards across final draws | 520 / 3,600 | 517 / 3,600 |

The later switch saved 8.05 moves on the 519 pairs that both reached 249. But the primary outcome improved on 39 openings and declined on 41 (paired p = 0.826). The seeded comparison gained 27 wins and lost 40 (p = 0.142). The paired sign test treats all six branches of an opening as one observation. As in the [endgame study](ENDGAME.md), openings that stop before the final draws contribute zero wins. There is no clear evidence of a win-rate advantage, so the live default stays at 241.

## Can the network reach food faster?

I also screened [20 single-weight changes](pace.jsonl) in the early-game scorer on 96 development seeds starting at 1,980,200. These change coefficients for food direction, distance, straight-line visibility, turning, local crowding and wall geometry in the [portable evaluator](../portable_game.js). The objective was fewer moves to 150 apples without sacrificing survival. The log retains each run's step count or a null for a missed milestone.

The original reached 150 on 95 seeds in 3,560.54 moves on average among successes. The fastest variant reached it on 95 seeds in 3,557.45 moves. That three-move difference is under 0.1% on the same data used to select the variant. Adding 2.5 to the immediate progress coefficient was counterproductive, averaging 4,017.73 moves with 90 successes. These exploratory results did not justify a weight change. The deployed checkpoint remains frozen.

## Reproduce

With Python 3.12+ and Node 24, run `python survival_study.py` from the project directory to verify the checkpoint identity and compute the comparisons. Add `--replay` to regenerate all 1,700 games and compare every milestone, score, stop reason and move count with the logs. The [runner](survival.cjs) uses the same [game rules](benchmark.cjs) for both methods. No Chrome session or training dependencies are required.

Run `python late_study.py` for the follow-up experiments. Add `--replay` to regenerate the [switch-point and speed trials](late.cjs) and compare each result to the archive.
