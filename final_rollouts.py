"""Offline rollout targets for decisions in the last eight apples of 15x15."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from numba import njit
from local_policy import neighbors
from survival_policy import load, survival_move


@njit
def continuation(w,nb,ring,body,first,length,head,direction,food,stall,draw,initial,records):
    """Record parent choices or replay a proposed first action to termination.

    Compress forced stretches during offline labeling. The deployed scorer
    always evaluates all actions, including those that would be collisions.
    """
    empty = np.empty(0,np.int64)
    used = 0
    if not 0 < 225-length <= len(draw):
        raise ValueError("Missing future food draws")
    for t in range(225*len(draw)):
        if food<0:
            index = int(draw[len(draw)+length-225]*(225-length))
            for q in range(225):
                if body[q]<first:
                    if index==0:
                        food = q
                        break
                    index -= 1
        legal = 0
        move = -1
        for a in range(3):
            q = nb[head,(direction+(0,-2,2)[a])%8]
            if q!=225 and body[q]<=first:
                legal += 1
                move = a
        if legal==0:
            return -1,used
        if t==0 and initial>=0:
            move = initial
        elif legal>1:
            tail = ring[(first-1)%225]
            move = survival_move(w,15,nb,empty,body,first,length,head,tail,food,stall,direction,empty)
            if len(records):
                row = records[used]
                row[:6] = length,head,food,stall,direction,move
                for q in range(226):
                    row[9+q] = max(0,body[q]-first+1)
                used += 1
        direction = (direction+(0,-2,2)[move])%8
        head = nb[head,direction]
        if head==225 or body[head]>first:
            return -1,used
        ring[(first+length-1)%225] = head
        body[head] = first+length
        if head==food:
            length += 1
            if length==225:
                return t+1,used
            stall,food = 0,-1
        else:
            first += 1
            stall += 1
            if stall==225:
                return -2,used
    raise ValueError("Exceeded remaining game duration")


@njit
def label(w,nb,state,draw,records):
    _,first,length,direction,head = state[:5]
    _,count = continuation(w,nb,state[8:233].copy(),state[233:].copy(),first,length,
                           head,direction,-1,0,draw,-1,records)
    for row in records[:count]:
        length,head,food,stall,direction,original = row[:6].astype(np.int64)
        body = row[9:].astype(np.int64)
        ring = np.empty(225,np.int64)
        for q in range(225):
            if body[q]:
                ring[body[q]-1] = q
        for a in range(3):
            result,_ = continuation(w,nb,ring.copy(),body.copy(),1,length,head,direction,
                                    food,stall,draw,a,records[:0])
            row[6+a] = result
    return count


def bank(path,start=214):
    with np.load(path,allow_pickle=False) as data:
        parent = Path(str(data["parent"]).replace(chr(92),"/"))
        if int(data["start"])!=start or hashlib.sha256(parent.read_bytes()).hexdigest()!=str(data["sha256"]):
            raise ValueError(f"Expected score {start} and unchanged parent")
        # All continuations from a single starting board stay together.
        return load(parent), data["states"],data["seeds"],int(data["first"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--repeats",type=int,default=5)
    a = p.parse_args()
    w,states,seeds,first = bank(a.bank)
    a.out.mkdir(parents=True)
    rng = np.random.default_rng(62431)
    buf = np.empty((1800,235),np.int16)
    for j in range(a.repeats):
        parts,ids = [],[]
        for state,seed in zip(states,seeds):
            if seed>=first+1024:
                continue
            count = label(w,neighbors(15),state,rng.random(8),buf)
            parts.append(buf[:count].copy())
            ids.extend([seed]*count)
        rows = np.vstack(parts)
        np.savez_compressed(a.out/f"batch{j}.npz",records=rows,seeds=ids)
        print(j,len(rows),"recoverable",np.sum((rows[np.arange(len(rows)),6+rows[:,5]]<0)
                                               &(rows[:,6:9]>0).any(1)),flush=True)
