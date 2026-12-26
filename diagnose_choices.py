"""Offline, paired intervention study. Never imported by the deployed agent."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from numba import njit
from fast_snake import game_draws, play
from local_policy import neighbors
from survival_policy import load, survival_move


@njit
def intervene(w,n,nb,change,body,first,length,head,tail,food,stall,direction,x):
    if first+length-4 == change[0]:
        return change[1]
    return survival_move(w,n,nb,change,body,first,length,head,tail,food,stall,direction,x)


@njit
def diagnose(w,nb,draws,score,steps,trace):
    """Try changing one decision, keeping RNG and all later decisions on policy."""
    empty = np.empty((0,4),np.int64)
    change = np.array([-1,0])
    result = play(intervene,w,15,nb,change,draws,trace)
    assert result[0]==score and result[1]==steps
    # Trace records heads just before a move. Build the true ordered body at
    # the beginning of each leg. Snapshots are always just after a meal.
    path = np.empty(steps+2,np.int64)
    path[0],path[1] = 108,109
    path[2:] = trace[:steps,0]
    first_food = steps-1
    tests = np.zeros((4,5),np.int64)
    for lag in range(4):
        end = first_food+1
        while first_food>0 and trace[first_food-1,2]==trace[first_food,2]:
            first_food -= 1
        start = first_food
        length = score-lag+3
        first = start+4-length
        state = np.zeros(459,np.int64)
        direction = (trace[start,0]-path[start+1])
        direction = 2 if direction==1 else 6 if direction==-1 else 0 if direction==-15 else 4
        state[:5] = (start,first,length,direction,trace[start,0])
        for j in range(length):
            q = path[first-1+j]
            state[8+(first-1+j)%225] = q
            state[233+q] = first+j
        change[0] = -1
        check = play(intervene,w,15,nb,change,draws,empty,0,state)
        assert check[:3]==result[:3]
        # Test declined meals first, then other changes from latest to earliest.
        for phase in range(2):
            for t in range(end-1,start-1,-1):
                h = trace[t,0]
                for a in range(3):
                    if a==trace[t,3]:
                        continue
                    delta = h-path[t+1]
                    d = 2 if delta==1 else 6 if delta==-1 else 0 if delta==-15 else 4
                    p = nb[h,(d+(0,-2,2)[a])%8]
                    if p==225 or (p==trace[t,2])!=(phase==0):
                        continue
                    blocked = False
                    for u in range(t+4-length,t+3):
                        if path[u]==p:
                            blocked = True
                            break
                    if blocked:
                        continue
                    change[0],change[1] = t,a
                    alt = play(intervene,w,15,nb,change,draws,empty,0,state)
                    tests[lag,0] += 1
                    if phase==0:
                        tests[lag,1] += 1
                        tests[lag,2] += int(alt[2]==1 and alt[1]==t+2)
                    if alt[0]>score:
                        tests[lag,3] = 1
                    if alt[0]==222:
                        tests[lag,4] = 1+phase
                        return tests
        if start==0:
            break
        first_food = start-1
    return tests


def audit(args):
    w = load(args.model)
    trace = np.empty((225*222,4),np.int64)
    results = Counter()
    args.out.mkdir(parents=True)
    with (args.out/"trials.jsonl").open("x") as log:
        for line in args.games.read_text().splitlines():
            r = json.loads(line)
            if r["model"].replace(chr(92),"/")!=args.model.as_posix() or r["outcome"]=="win":
                continue
            trials = diagnose(w,neighbors(15),game_draws(15,r["seed"]),r["score"],r["steps"],trace)
            solved = np.flatnonzero(trials[:,4])
            label = "unresolved" if not len(solved) else f"lag_{solved[0]}_choice_{trials[solved[0],4]}"
            results[label] += 1
            print(json.dumps(dict(seed=r["seed"],score=r["score"],outcome=r["outcome"],
                                  label=label,trials=trials.tolist())),file=log,flush=True)
            if sum(results.values())%50==0:
                print(results,flush=True)
    print(results)
    (args.out/"summary.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=Path("runs_pockets/vision/42/best.npz"))
    p.add_argument("--games",type=Path,default=Path("runs_pockets/test/games.jsonl"))
    p.add_argument("--out",type=Path,required=True)
    audit(p.parse_args())
