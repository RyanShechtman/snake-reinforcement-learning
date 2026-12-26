# Can the last apple always be reached?

**On an odd rectangle with a blocked tail and uniformly random food, at most one in three games can be won in expectation.** This is a bound for the local [17×15 transfer test](README.md). The [15×15 training environment](../snake_env.py) lets the head enter a departing tail. The web game's food distribution has not been established. The bound does not establish a win rate for either of those games.

## Check the result

Run these commands from the project directory with Python 3.12+ and Node 24. The checks work offline and need no third-party packages.

| Command | What runs |
|---|---|
| `python transfer/ceiling.py` | Independently enumerate all three-vacancy positions on two small boards. |
| `python finish_study.py --quick` | Collect examples, train trees and play a small sample. This is a smoke test. |
| `python finish_study.py --audit` | Recompute the paired results from the [frozen tree and game log](finish.json). |
| `python finish_study.py --explain 1950523` | Recompute the first differing move and every final food placement. Cells are numbered 0–254 in row order. |
| `python finish_study.py` | Refit the student and check its tree, selected depth, results and diagnostics against the archive. |

## Why the last three draws matter

Assume one apple at a time. Each new draw is uniform over the vacant cells conditional on the current board. The controller cannot see future draws. Each move enters an orthogonal neighbor. Growth leaves the tail in place, and entering any occupied cell loses.

Color the grid like a checkerboard with black corners. There is one more black cell than white. Consecutive body cells alternate colors.

1. **One vacancy.** The even-length body covers equal numbers of both colors. The last cell must be black. The head must be next to it because no other move is legal. The previous apple therefore had to be white.
2. **Two vacancies.** After eating a white apple to reach this point, the odd-length body covers one more white cell than black. Both vacancies would be black, making the required white apple impossible. Consequently, the third-to-last apple had to be black. After eating it, the vacancies are one white and one black, with probability 1/2 of drawing white.
3. **Three vacancies.** The even-length body leaves two black cells and one white. The chance of a black apple is 2/3. A win requires both color events, so its probability is at most **(2/3) × (1/2) = 1/3**. Positioning, collisions and timeouts can reduce it further.

This bound applies before drawing the last three apples. A particular position after an apple is revealed can have a higher conditional win probability. A finite set of seeds can also exceed its expectation.

[Independent enumeration](ceiling.py) uses the original movement and growth rules, tries all legal moves, and sums over every subsequent placement. It never inspects square color. It starts from all ordered, contiguous, non-overlapping bodies with three cells empty, including bodies that may be unreachable from a particular reset.

| Board | Positions | 0 winning sequences | 1 of 6 | 2 of 6 | More than 2 |
|---|---:|---:|---:|---:|---:|
| 3×3 | 128 | 48 | 40 | 40 | 0 |
| 5×3 | 2,104 | 1,604 | 344 | 156 | 0 |

## Can a learned student recover more games?

I tested whether a small action scorer could improve the position **before** the final three draws. The student is active only at 248 apples. Its [decision tree](student.cjs) scores alternatives relative to the frozen neural policy using current food, occupancy, body order, vacancy geometry, checkerboard color and time since the last apple. Search is confined to [offline training and diagnosis](teacher.cjs). No future food, seed, search or legal-action mask is available to the student during play.

- **Training** used 600 games starting at seed 1,930,000. Of these, 315 reached 248. Trying four placements per position gave 1,260 roots. A search budget of 10,000 nodes left 316 roots unresolved. Only resolved comparisons inside the trees supplied labels. The teacher maximizes expected wins over future placements and supplies up to 80 distinct decisions per root. The fit used 40,502 action comparisons, including unsafe actions.
- **Development** used 180 games starting at 1,940,000. Early exploratory fits informed the features. Depths 3, 5, 7 and 9 yielded 85, 88, 87 and 88 wins across the final draws. Depth 5 won the shallower-model tiebreaker. The original also won 88.
- **Testing** used 600 additional games starting at 1,950,000. Both methods use the same neural checkpoint through score 247. [The runner](experiment.cjs) shares the opening, counts early losses and checks a sample of resumed runs from reset. It measures ordinary seeded games and separately evaluates all six possibilities for the last three draws.

| Test metric | Neural parent | With student |
|---|---:|---:|
| Seeded wins | 56/600 | 54/600 |
| Games reaching 249 | 289 | 283 |
| Games ending one short | 216 | 219 |
| Wins across final draws | 286/3,600 | 283/3,600 |

**Decision — keep the original.** The student gained one seeded win and gave up three. Across the final draws, two openings improved and four regressed. The paired, two-sided sign randomization test gives p = 0.531 for the latter comparison. It flips the entire difference for each seed as a unit. The six branches share an opening, so treating them as independent games would exaggerate the evidence.

For example, on seed 1,950,523 the first difference occurs at 248 apples. The head is on cell 63 and food is on 46. The student turns left and fills the board. The parent goes straight and loses at 251. Across all final placements, the student won once and the parent twice. The turns change the available cells, so the two policies see different food locations. A single replay would have favored the weaker choice on that opening.

## How late can the policy still change the outcome?

After testing, I held each parent opening fixed and gave an offline solver control at two different scores. It maximizes expected wins with no access to future draws. At each decision it compares all legal moves. After eating it branches over the possible food positions. With three vacancies, the color argument rules out white food. Eating black can yield one winning draw exactly when the remaining white cell is adjacent to both the new head and the other black cell.

| Takeover point | Wins across 3,600 final draws | Unresolved openings |
|---|---:|---:|
| Original policy throughout | 286 | — |
| Optimal play starting at 249 | 286 | 0 |
| Optimal play starting at 248 | 316–351 | 42 |

The ranges reflect the 50,000-node diagnostic budget. For an unresolved opening, the better observed policy gives a lower bound and the color argument gives an upper bound of two. These bounds describe these openings only.

**The original policy already matched optimal expected play from 249 on this test.** From 248 there is room to gain 30–65 winning branches, or 0.83–1.81 percentage points across these openings. The student failed to capture that gain. Of 600 games, 308 ended before 248. Earlier survival and the arrangement of vacancies heading into the last four apples are the larger research questions. The rule change alone makes perfect play over arbitrary draws an unsuitable objective for this transfer test.

These are post-hoc diagnostics. Future training should use different evaluation seeds. No browser measurements or live reliability claims are derived from these simulated games.
