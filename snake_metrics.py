"""Metrics shared between fast and independent benchmark runners."""
import math
import statistics


def interval(w, n):
    z = 1.95996398454
    p = w/n
    radius = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(p+z*z/(2*n)+sign*radius)/(1+z*z/n) for sign in (-1,1)]


def summarize(rows):
    games = len(rows)
    wins = [r for r in rows if r["outcome"] == "win"]
    apples = sum(r["score"] for r in rows)
    steps = [r["steps"] for r in wins]
    goal = rows[0]["size"]**2-3
    mean = statistics.mean(steps) if steps else None
    return dict(games=games, wins=len(wins), win_rate=len(wins)/games,
                wilson95=interval(len(wins),games), mean_score=apples/games,
                collisions=sum(r["outcome"]=="collision" for r in rows),
                timeouts=sum(r["outcome"]=="timeout" for r in rows),
                max_stall=max(r["max_stall"] for r in rows),
                moves_per_win=mean, moves_per_apple_wins=mean/goal if mean else None,
                moves_per_apple_all=sum(r["steps"] for r in rows)/apples if apples else None,
                direct_fraction=sum(r["direct"] for r in rows)/apples if apples else None,
                verified=sum(r["verified"] for r in rows),
                first_failure=next((r["seed"] for r in rows if r["outcome"]!="win"),None))


def compare(a,b):
    if [(r["size"],r["seed"]) for r in a] != [(r["size"],r["seed"]) for r in b]:
        raise ValueError("Unpaired seeds")
    gains = losses = 0
    diffs = []
    for left,right in zip(a,b):
        win1,win2 = left["outcome"]=="win",right["outcome"]=="win"
        gains += win2 and not win1
        losses += win1 and not win2
        if win1 and win2:
            diffs.append(right["steps"]-left["steps"])
    return dict(gained=gains,lost=losses,both_won=len(diffs),
                mean_step_change=statistics.mean(diffs) if diffs else None)
