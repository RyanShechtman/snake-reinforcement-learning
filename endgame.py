"""Static vacancy and body-order measurements for a learned endgame scorer."""
import numpy as np
from numba import njit
import choice_features as cf
from local_policy import manhattan


NAMES = ("two_left","three_left","four_left","five_left","six_left","head_color",
         "food_color","candidate_color","global_pair","global_fragile","food_fragile",
         "food_double","tail_fragile","nearby_fragile","tail_pair","two_apart",
         "pair_0","pair_1","multiple_0","multiple_1","alone_0","alone_1",
         "fragile_0","fragile_1","edge_0","edge_1","leaf_0","leaf_1",
         "close_0","close_1","early_0","early_1","late_0","late_1","exit_0","exit_1")
FEATURES = cf.FEATURES+len(NAMES)
HIDDEN = 32
COUNT = HIDDEN*(2*FEATURES+2)+2


@njit
def color(p,n):
    return (p//n+p%n)%2


@njit
def describe(f,n,nb,body,first,length,head,tail,food,p):
    """Count openings of each checkerboard color after occupying a candidate.

    Two adjacent body segments around a bend can release neighbors of an
    isolated cell two moves apart. Count those pairs and when they occur.
    """
    v = f[cf.FEATURES:FEATURES]
    v[:] = 0.
    size = n*n
    free = size-length
    for k in range(5):
        v[k] = (free==k+2)
    v[5],v[6],v[7] = color(head,n),color(food,n),color(p,n)
    cut = first+int(p!=food)
    for q in range(size):
        if q==p or body[q]>=cut:
            continue
        c = color(q,n)
        edge = touch = False
        exits = pairs = 0
        earliest = size
        for j in range(0,8,2):
            r = nb[q,j]
            if r==size:
                edge = True
                continue
            touch |= r==p
            stamp = first+length if r==p else body[r]
            if stamp<cut:
                exits += 1
                continue
            for k in range(j+2,8,2):
                s = nb[q,k]
                other = first+length if s==p else body[s]
                if other>=cut and abs(stamp-other)==2:
                    pairs += 1
                    earliest = min(earliest,min(stamp,other)-cut)
        fragile = exits==0 and pairs==0
        v[8] += pairs>0
        v[9] += fragile
        v[10] += q==food and fragile
        v[11] += q==food and pairs>1
        v[12] += q==tail and fragile
        v[13] += touch and fragile
        v[14] += q==tail and pairs>0
        v[15] += manhattan(q,food,n)==2
        v[16+c] += pairs>0
        v[18+c] += pairs>1
        v[20+c] += exits==0
        v[22+c] += fragile
        v[24+c] += edge and fragile
        v[26+c] += exits==1
        v[28+c] += touch
        v[30+c] += earliest<=free
        v[32+c] += earliest<size and earliest>size//2
        v[34+c] += touch and exits>0


@njit
def value(w,start,f,preferred):
    total = 0.
    for j in range(HIDDEN):
        i = start+j*(2*FEATURES+2)
        z = w[i+2*FEATURES]
        for k in range(FEATURES):
            z += f[k]*w[i+k]
            z += (f[k]-preferred[k])*w[i+FEATURES+k]
        total += max(0.,z)*w[i+2*FEATURES+1]
    return total
