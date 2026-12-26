"""Current-board features and learned action score for the choice experiment."""
from numba import njit
from local_policy import D, manhattan


CONTEXT = (
    "prior","access","visible","area","relative_area","tiny","pair","small",
    "empty_fraction","parity","tail_touch","tail_next","tail_soon","food_wall",
    "food_turn","food_near_turn","food_gap","food_earliest","food_later",
    "food_free","food_imminent","late_release","touch_food","near_food",
    "degree","lonely","old_contact","tail_links","tail_space","seals_food",
    "bypass","open_food","food_approach","wall_turn","slack","late_stall",
)
FEATURES = D+len(CONTEXT)
HIDDEN = 32
COUNT = HIDDEN*(FEATURES+2)+1
PAIR_HIDDEN = 48
PAIR_COUNT = PAIR_HIDDEN*(2*FEATURES+2)+2


@njit
def describe(f,z,x,n,nb,body,first,length,p,tail,food,stall,soon,access,visible,space,relative):
    # Time until occupied neighbors around the apple are vacated by the tail.
    # These are current body ages, without simulating future actions.
    size = n*n
    free = size-length
    cutoff = first+int(p!=food)
    gap = earliest = size
    near = empty = late = edge = 0
    for j in range(0,8,2):
        q = nb[food,j]
        if q==size:
            edge = 1
        elif body[q]<first:
            empty += 1
        else:
            delay = body[q]-first
            earliest = min(earliest,delay)
            near += int(delay<=free)
            late += int(delay+stall>=size)
            for k in range(j+2,8,2):
                other = body[nb[food,k]]
                if other>=first:
                    gap = min(gap,abs(body[q]-other))
    degree = lonely = close = links = tail_space = seals = 0
    for j in range(0,8,2):
        t = nb[tail,j]
        tail_space += int(t!=size and body[t]<first and t!=p)
        q = nb[p,j]
        if q==size:
            continue
        if body[q]>=cutoff:
            close += int(body[q]-cutoff<free)
            continue
        degree += 1
        neighbors = 0
        for k in range(0,8,2):
            r = nb[q,k]
            if r!=size and r!=p:
                neighbors += int(body[r]<cutoff)
                links += int(body[r]==cutoff)
        lonely += int(neighbors==0)
        seals += int(q==food and neighbors==0)
    distance = manhattan(p,food,n)
    extras = (
        max(-2.,min(2.,z/10)),access,visible,space/(free+1),relative,
        1.*(space==1),1.*(space==2),1.*(space<=4),1./free,1.*(length%2),
        1.*(soon==0),1.*(soon==1),1.*(soon==2),1.*edge,1.*(gap==2),1.*(gap<=4),
        min(gap,12)/12.,earliest/size,1.*(earliest>free),empty/2.,near/2.,late/2.,
        1.*(distance==1),1.*(distance<=2),degree/2.,1.*lonely,close/2.,1.*links,
        tail_space/2.,1.*seals,x[22]*visible,x[1]*access,x[2]*visible,x[5]*x[4],
        min(1.,(size-stall)/max(1,earliest)),min(1.,stall/50.))
    for i in range(D):
        f[i] = x[i]
    for i in range(len(CONTEXT)):
        f[D+i] = extras[i]


@njit
def predict(w,start,f):
    value = 0.
    for j in range(HIDDEN):
        i = start+j*(FEATURES+2)
        activation = w[i+FEATURES]
        for k in range(FEATURES):
            activation += f[k]*w[i+k]
        value += max(0.,activation)*w[i+FEATURES+1]
    return value*w[start+COUNT-1]


@njit
def contrast(w,start,f,preferred):
    """Logit for a candidate compared with the parent network's favorite."""
    value = 0.
    for j in range(PAIR_HIDDEN):
        i = start+j*(2*FEATURES+2)
        activation = w[i+2*FEATURES]
        for k in range(FEATURES):
            activation += f[k]*w[i+k]
            activation += (f[k]-preferred[k])*w[i+FEATURES+k]
        value += max(0.,activation)*w[i+2*FEATURES+1]
    return value
