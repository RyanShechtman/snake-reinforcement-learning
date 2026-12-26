"""Offline one-apple counterfactual data. No oracle calls during deployment."""
import argparse
from pathlib import Path
import numpy as np
from numba import njit
from fast_snake import game_draws, play
from survival_policy import survival_move, load, component_features, D
from local_policy import neighbors


@njit
def try_move(w,nb,body0,ring0,length,head,food,stall,direction,move):
    """Moves until a meal, or -1 collision, -2 timeout, -3 no static tail access."""
    body = body0.copy()
    ring = ring0.copy()
    current = 1
    spare = np.empty(0,np.int64)
    x = np.empty(D+9)
    for t in range(225-stall):
        if t:
            move = survival_move(w,15,nb,spare,body,current,length,head,ring[t%225],food,
                                 stall+t,direction,x)
        d = (direction+(0,-2,2)[move])%8
        p = nb[head,d]
        if p==225 or body[p]>current:
            return -1
        if p==food:
            component_features(15,nb,body,current,head,food,direction,x)
            if x[D+3+move] or length==224:
                return t+1
            return -3
        body[p] = current+length
        ring[(t+length)%225] = p
        head,direction = p,d
        current += 1
    return -2


@njit
def sample(w,nb,draw,trace,records):
    score,steps,_,_,_,_ = play(survival_move,w,15,nb,np.empty(0,np.int64),draw,trace)
    stall = used = 0
    length = 3
    direction = 2
    for t in range(steps):
        h,tail,food,move = trace[t]
        # Thinning keeps long stalls from dominating the dataset. No inputs
        # depend on the outcome of the game or future apple locations.
        if length>=135 and (stall>=12 or length>=205):
            body = np.zeros(226,np.int64)
            ring = np.empty(225,np.int64)
            for j in range(length):
                q = trace[t-length+1+j,0]
                body[q] = j+1
                ring[j] = q
            count = 0
            adjacent = False
            for a in range(3):
                q = nb[h,(direction+(0,-2,2)[a])%8]
                count += int(q!=225 and body[q]<=1)
                adjacent |= q==food
            if count>=2 and (adjacent or length>=211 or stall>=95 or stall%4==0):
                row = records[used]
                row[:6] = (length,h,food,stall,direction,move)
                row[9:] = body
                for a in range(3):
                    row[6+a] = try_move(w,nb,body,ring,length,h,food,stall,direction,a)
                used += 1
                if used==len(records):
                    raise ValueError("Increase row capacity")
        direction = (direction+(0,-2,2)[move])%8
        if nb[h,direction]==food:
            length += 1
            stall = 0
        else:
            stall += 1
    return used,score


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,default=Path("runs_pockets/vision/42/best.npz"))
    p.add_argument("--first",type=int,required=True)
    p.add_argument("--games",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True)
    nb = neighbors(15)
    w = load(a.parent)
    tr = np.empty((225*222,4),np.int64)
    buf = np.empty((225*90,235),np.int16)
    batch = []
    for j in range(a.games):
        seed = a.first+j
        count,score = sample(w,nb,game_draws(15,seed),tr,buf)
        batch.append(buf[:count].copy())
        if len(batch)==64 or j==a.games-1:
            rows = np.vstack(batch)
            np.savez_compressed(a.out/f"{seed}.npz",records=rows,first=seed+1-len(batch),
                                last=seed,parent=str(a.parent),counts=list(map(len,batch)))
            print(seed,len(rows),(rows[:,6:9]>0).any(1).mean(),flush=True)
            batch = []
