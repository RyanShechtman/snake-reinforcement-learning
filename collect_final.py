"""Build a bank of naturally reached near-full boards, one per game seed."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from fast_snake import game_draws, play
from local_policy import neighbors
from survival_policy import load, survival_move


def collect(a):
    if a.out.exists() or a.games<1 or not 1<=a.start<222:
        raise ValueError("Use a new output file and a valid nonterminal score")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    w = load(a.parent)
    states = np.zeros((a.games,459),np.int64)
    seeds = np.arange(a.first,a.first+a.games)
    empty = np.empty(0,np.int64)
    trace = np.empty((0,4),np.int64)
    for i,s in enumerate(seeds):
        play(survival_move,w,15,neighbors(15),empty,game_draws(15,int(s)),trace,a.start,states[i])
        if (i+1)%256==0:
            print("Games",i+1,flush=True)
    kept = states[:,0]>0
    print("Reached",a.start,kept.sum(),"of",a.games)
    np.savez_compressed(a.out,states=states[kept],seeds=seeds[kept],start=a.start,
                        first=a.first,games=a.games,parent=str(a.parent),
                        sha256=hashlib.sha256(a.parent.read_bytes()).hexdigest())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,default=Path("runs_choices/traps/123/best.npz"))
    p.add_argument("--start",type=int,default=214)
    p.add_argument("--games",type=int,default=1280)
    p.add_argument("--first",type=int,default=1200000)
    p.add_argument("--out",type=Path,required=True)
    collect(p.parse_args())
