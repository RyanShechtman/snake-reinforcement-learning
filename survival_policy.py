"""Learned residual on the connected ReLU network. No route or search."""
import numpy as np
from numba import njit

from connected_policy import WIDTH, EXTRA, component_features
from local_policy import INPUTS, D, PARAMS, neighbors, observe, score
import choice_features as cf
import endgame


RESIDUAL = (
    "distance_open", "distance_full", "align_open", "distance_stalled",
    "straight_open", "straight_full", "exits_open", "tail_step_full",
    "space", "space_full", "tail_access", "danger", "tail_only",
    "growth_no_tail", "growth_trapped", "growth_dead_end", "growth_last",
    "free_pair", "side_contact", "split", "wall_full", "growth_full",
    "tail_stalled", "food_component", "food_component_full", "distance_visible",
    "distance_hidden", "tail_is_exit", "release_one", "release_two",
)
NAMES = INPUTS + EXTRA + RESIDUAL
SIZE = WIDTH + len(RESIDUAL)
SPATIAL = (
    "along", "along_visible", "aligned", "toward", "toward_visible", "turn",
    "local_cut", "split_left_right", "hug", "wall", "diagonal", "straight_clear",
    "food_in_sight", "body_contact", "tail_step", "tail_delay", "tail_access",
    "exit_count", "food_side", "axis", "neighbor_wall", "open_area",
    "narrow", "adjacent_gap", "side_order", "bias_right",
)
EXTENDED = SIZE+len(SPATIAL)
LATE = ("closer","turn","hug","cut","access","gap","wall","food","space",
        "space_pair","direct_tail","touch_tail","tuck","release","food_area",
        "tail_when_stalled","tail_near_full","tiny_component","food_pressure",
        "odd_length","tail_visible","side","align","oldest","along_tail")
FULL = EXTENDED+len(LATE)
SHAPES = {SIZE: NAMES, EXTENDED: NAMES+SPATIAL, FULL: NAMES+SPATIAL+LATE}
VISION = ("ray_length","ray_toward","ray_coverage","ray_food","ray_near","axis_clear",
          "first_block","ray_blocked","open_straight","open_closer","open_align",
          "open_turn","open_contact","open_split","open_close_fill","open_edges",
          "open_access","open_diagonal","open_food_region","open_side")
TOTAL = FULL+len(VISION)
SHAPES[TOTAL] = SHAPES[FULL]+VISION
MIDDLE = TOTAL+len(LATE)
SHAPES[MIDDLE] = SHAPES[TOTAL]+tuple("mid_"+key for key in LATE)
POCKET = ("adjacent_tail","empty_exit","split","dead_neighbors","tail_neighbors",
          "choke","touch_food","food_only_exit","tail_food","food_cut","tailslide",
          "lone_hole","neck","connected","eat_safe","eat_late","even_slide",
          "odd_exit","pressure","tail_space","join","tail_degree","tail_release",
          "loop","visible","close","turn","delay","corner","area","growth")
END = MIDDLE+len(POCKET)
SHAPES[END] = SHAPES[MIDDLE]+POCKET
TIMING = ("turn_pair","near_pair","isolated","neighbor_turn","tip","sparse",
          "few_slide","slide","crowded_exit","pinned_food","no_flex","safe_eat",
          "tail_access","tail_contact","near_tail","contact_food","toward","turn",
          "corner","odd_exit","oldest","slide_open","wall","space","eat","access_area")
TIMED = END+len(TIMING)
SHAPES[TIMED] = SHAPES[END]+TIMING
ESCAPE = TIMED+len(POCKET)
SHAPES[ESCAPE] = SHAPES[TIMED]+tuple("earlier_"+k for k in POCKET)
HOLES = ("isolated","unpaired","narrow","turn_hole","food_pocket","food_pair",
         "cut_off","missing_pair","tip_contact","boundary","two_links","tail_hole",
         "tail_unpaired","exposed","slide","local_space","odd_slide","safety",
         "safe_food","pressure","forward","near_food","end","turn","visible","open_tail")
FINISH = ESCAPE+len(HOLES)
SHAPES[FINISH] = SHAPES[ESCAPE]+HOLES
CHOICE = ESCAPE+cf.COUNT
SHAPES[CHOICE] = SHAPES[ESCAPE]+cf.CONTEXT+("choice_relu32",)
STALLED = CHOICE+2
SHAPES[STALLED] = SHAPES[CHOICE]+("stall_fraction","period")
PAIRED = ESCAPE+cf.PAIR_COUNT
SHAPES[PAIRED] = SHAPES[ESCAPE]+cf.CONTEXT+("contrast_relu48","bias","prior_scale")
FINAL = PAIRED+endgame.COUNT
SHAPES[FINAL] = SHAPES[PAIRED]+endgame.NAMES+("endgame_relu32","bias_final","parent_scale")
WINDOW = FINAL+1
SHAPES[WINDOW] = SHAPES[FINAL]+("endgame_free_cells",)


@njit
def holes(w,n,nb,body,first,length,tail,food,p,space,access,visible,pressure,x):
    """Static neighborhood statistics of the remaining vacancies."""
    if p==n*n or body[p]>first:
        return 0.
    cutoff = first+int(p!=food)
    isolated = unpaired = narrow = turn = food_pocket = food_pair = 0.
    cut = missing = contact = boundary = two = lone_tail = bad_tail = exposed = 0.
    for q in range(n*n):
        if body[q]>=cutoff or q==p:
            continue
        links = 0
        touching = near_tail = edge = False
        gap = length
        for j in range(0,8,2):
            r = nb[q,j]
            if r==n*n:
                edge = True
                continue
            touching |= r==p
            stamp = first+length if r==p else body[r]
            near_tail |= stamp==cutoff
            if stamp<cutoff:
                links += 1
                continue
            for k in range(j+2,8,2):
                s = nb[q,k]
                other = first+length if s==p else body[s]
                if other>=cutoff:
                    gap = min(gap,abs(stamp-other))
        alone = links==0
        fragile = alone and gap>2
        isolated += int(alone)
        unpaired += int(fragile)
        narrow += int(links==1)
        turn += int(gap==2)
        food_pocket += int(q==food and fragile)
        food_pair += int(q==food and gap==2)
        cut += int(alone and not touching)
        missing += int(fragile and not touching)
        contact += int(alone and touching)
        boundary += int(edge and alone)
        two += int(links>=2)
        lone_tail += int(q==tail and alone)
        bad_tail += int(q==tail and fragile)
        exposed += int(near_tail and fragile)
    f = (isolated,unpaired,narrow,turn,food_pocket,food_pair,cut,missing,contact,
         boundary,two,lone_tail,bad_tail,exposed,x[22],space,(length%2)*x[22],
         access,x[1]*access,pressure*x[22],x[2],x[3],x[1],x[4],visible,x[22]*visible)
    value = 0.
    for k in range(len(HOLES)):
        value += w[ESCAPE+k]*f[k]
    return value


@njit
def separation(n,nb,body,cut,p):
    # Timestamp difference between occupied neighbors of a gap.
    gap = n*n
    for j in range(0,6,2):
        i = body[nb[p,j]]
        if i<cut:
            continue
        for k in range(j+2,8,2):
            t = body[nb[p,k]]
            if t>=cut:
                gap = min(gap,abs(t-i))
    return gap


@njit
def timing(w,n,nb,body,first,tail,food,p,length,space,access,visible,soon,x):
    if p==n*n or body[p]>first:
        return 0.
    eat = p==food
    cutoff = first+int(not eat)
    pair = separation(n,nb,body,cutoff,p)
    weak = strong = pinned = 0.
    for j in range(0,8,2):
        q = nb[p,j]
        if q==n*n or body[q]>=cutoff:
            continue
        gap = separation(n,nb,body,cutoff,q)
        strong += int(gap==2)
        weak += int(gap>4)
        pinned += int(q==food and gap>2)
    slide = x[22]
    free = n*n-length
    f = (1.*(pair==2),1.*(pair<=4),1.*(space==1),strong,weak,x[7],
         slide/(free+1),slide,1.*(space==2),pinned,slide*access,access*eat,
         access,1.*(soon==0),1.*(soon==1),visible,x[2],x[4],x[10],
         x[6]*(length%2),x[12],slide*visible,x[5],space/(free+1),eat*1.,access*space/10)
    value = 0.
    for k in range(len(TIMING)):
        value += w[END+k]*f[k]
    return value


@njit
def pocket(w,offset,n,nb,body,first,head,tail,food,p,length,pressure,space,access,visible,soon,x):
    # Local contact geometry only. Occupying a bridge can seal a pocket.
    if p==n*n or body[p]>first:
        return 0.
    eat = p==food
    cutoff = first+int(not eat)
    dead = choke = touch = release = degree = tail_links = food_cut = 0.
    tail_degree = 0.
    for j in range(0,8,2):
        t = nb[tail,j]
        if t!=n*n and t!=p and body[t]<first:
            tail_degree += 1.
        q = nb[p,j]
        if q==n*n or body[q]>=cutoff:
            continue
        degree += 1.
        count = 0
        lag = n*n
        for k in range(0,8,2):
            r = nb[q,k]
            if r!=p and r!=n*n:
                if body[r]<cutoff:
                    count += 1
                else:
                    lag = min(lag,body[r]-cutoff)
        dead += int(count==0 and lag>0)
        choke += int(count==1)
        tail_links += int(lag==0)
        release += int(lag==1)
        if q==food:
            touch = 1.
            food_cut = 1.*(count==0 and lag>0)
    slide = x[22]
    contact = 1.*(soon==0)
    tail_food = 1.*(abs(food//n-tail//n)+abs(food%n-tail%n)==1)
    f = (contact,degree,x[9]+x[10],dead,tail_links,choke,touch,touch*(degree==1),
         slide*tail_food,food_cut,slide,1.*(space==1),1.*(space==2),access,
         access*eat,pressure*eat,slide*(length%2==0),degree*(length%2),pressure*slide,
         slide*visible,1.*(degree>=2),slide*tail_degree,release,contact*visible,visible,
         x[2],x[4],soon/4.,x[5],space/(n*n-length+1),eat*1.)
    value = 0.
    for k in range(len(POCKET)):
        value += w[offset+k]*f[k]
    return value


@njit
def vision(w,n,nb,body,first,p,food,d,x,access,visible):
    if p==n*n:
        return 0.
    span = toward = covered = sight = near = clear = age = blocked = straight = 0.
    # Four static range sensors at the landing square. No simulated actions.
    for j in range(0,8,2):
        gap = food//n-p//n if j%4==0 else food%n-p%n
        along = gap*(1 if j==2 or j==4 else -1)
        q = nb[p,j]
        dist = 0
        while q!=n*n and body[q]<=first:
            dist += 1
            sight += int(q==food)
            q = nb[q,j]
        span += dist
        if j==d:
            straight = dist/n
        if along>0:
            toward += dist
            covered += min(dist,along)
            near += int(dist>0)
            clear += int(dist>=along)
            if dist<along:
                blocked += 1/(1+dist)
                age += (body[q]-first)/(n*n)
    feats = (span/n,toward/n,covered/n,sight,near,clear,age,blocked,straight,
             x[2],x[3],x[4],x[13],x[9]+x[10],x[2]*x[16],x[5],
             access,x[14],visible,x[21])
    z = 0.
    for k in range(len(VISION)):
        z += w[FULL+k]*feats[k]
    return z


@njit
def spatial(w,n,nb,body,first,head,food,d,x,access,visible,fraction):
    # Axial sight, local shape and body age. No expansion of future boards.
    p = nb[head,d]
    if p==n*n:
        return 0.
    gap = food//n-head//n if d%4==0 else food%n-head%n
    along = gap * (1 if d==2 or d==4 else -1)
    ray = 0
    sight = 0.
    q = p
    while q!=n*n and body[q]<=first:
        ray += 1
        if q==food:
            sight = 1.
        q = nb[q,d]
    narrow = openings = edges = side = 0.
    for j in range(-2,3,2):
        q = nb[p,(d+j)%8]
        if q==n*n:
            edges += 1
        elif body[q]<=first:
            degree = 0
            for k in range(0,8,2):
                r = nb[q,k]
                degree += int(r!=p and r!=n*n and body[r]<=first)
            narrow += int(degree==0)
            openings += int(degree==1)
        else:
            side += j/2.
    feats = (along/n,along*visible/n,x[3],x[2],x[2]*visible,x[4],
             x[10],x[9],x[13]+edges/2,x[5],x[14],ray/n,sight,x[13],
             x[22],x[12],access,x[6],1.*(along==0),1.*(d%4==0),
             edges,fraction,narrow,openings,side,x[21])
    z = 0.
    for k in range(len(SPATIAL)):
        z += w[SIZE+k]*feats[k]
    return z


@njit
def decide(w,n,nb,body,first,length,head,tail,food,stall,direction,x,examples=None):
    high, best = -np.inf, 0
    free = n*n-length
    fill = length/(n*n)
    pressure = stall/(n*n)
    most = max(1.,x[D],x[D+1],x[D+2])
    rank = len(w)==CHOICE and fill>=.6 and (stall>=12 or free<=20)
    paired = len(w)>=PAIRED and fill>=.6 and (stall>=12 or free<=20)
    final = (len(w)==FINAL and free<=8) or (len(w)==WINDOW and free<=w[FINAL])
    if paired:
        pairs = np.empty((3,cf.FEATURES+1))
    if len(w)==STALLED:
        rank = fill>=.6 and pressure>=w[-2] and stall%int(w[-1])==0
    for a in range(3):
        d = (direction+(0,-2,2)[a])%8
        observe(x,n,nb,body,first,length,head,tail,food,stall,a,d)
        base = score(w,x)
        access = x[D+3+a]
        space = x[D+a]
        fraction = space/(free+1)
        relative = space/most
        z = (base + w[PARAMS]*access*4 + w[PARAMS+1]*fraction*2
             + w[PARAMS+2]*relative*3 + w[PARAMS+3]*(relative<.5)*3
             + w[PARAMS+4]*(fraction>=.98) + w[PARAMS+5]*x[1]*access
             + w[PARAMS+6]*x[1]*fill + w[PARAMS+7]*pressure*x[2]
             + w[PARAMS+8]*x[1]*x[7] + w[PARAMS+9]*(most-space)/(n*n))
        p = nb[head,d]
        eat = p == food
        visible = x[D+6+a]
        soon = 4
        for j in range(0,8,2):
            q = nb[p,j]
            delay = body[q]-first-int(not eat)
            if delay >= 0:
                soon = min(soon,delay)
        features = (
            x[2]*(1-fill), x[2]*fill, x[3]*(1-fill), x[2]*pressure,
            x[4]*(1-fill), x[4]*fill, x[6]*(1-fill), x[22]*fill,
            fraction, fraction*fill, access, x[0], 1.*(space==1 and access>0),
            eat*(1-access), eat*(1-access)*(space<=2), eat*x[7], 1.*(eat and free==1),
            1.*(space==2), x[13], x[9]+x[10], x[5]*fill, eat*fill,
            x[22]*pressure, visible, visible*fill, x[2]*visible,
            x[2]*(1-visible), 1.*(soon==0), 1.*(soon==1), 1.*(soon==2),
        )
        for k in range(len(RESIDUAL)):
            z += w[WIDTH+k]*features[k]
        if len(w)>=EXTENDED:
            gate = min(1.,max(0.,(0.80-fill)*10))
            if gate>0:
                z += gate*spatial(w,n,nb,body,first,head,food,d,x,access,visible,fraction)
        if len(w)>=TOTAL and fill<.6:
            z += vision(w,n,nb,body,first,p,food,d,x,access,visible)
        if len(w)>=FULL and fill>=.6:
            # A second set of interactions for crowded positions.
            tail_step = x[22]
            late = (x[2],x[4],x[13],x[10]+x[9],access,x[7],x[5],x[1],
                    fraction,1.*(space==2),tail_step,1.*(soon==0),x[14],
                    1.*(soon==1),visible,pressure*tail_step,tail_step/(free+1),
                    1.*(space<=3),visible*pressure,(length%2)*x[2],tail_step*visible,
                    x[21],x[3],x[12],x[19])
            for k in range(len(LATE)):
                z += w[EXTENDED+k]*late[k]
            if len(w)>=MIDDLE and fill<.9:
                for k in range(len(LATE)):
                    z += w[TOTAL+k]*late[k]
            if len(w)>=END and fill>=.9:
                z += pocket(w,MIDDLE,n,nb,body,first,head,tail,food,p,length,
                            pressure,space,access,visible,soon,x)
            if len(w)>=TIMED and free<=12:
                z += timing(w,n,nb,body,first,tail,food,p,length,space,access,visible,soon,x)
            if len(w)>=ESCAPE and fill<.9:
                z += pocket(w,TIMED,n,nb,body,first,head,tail,food,p,length,
                            pressure,space,access,visible,soon,x)
            if len(w)==FINISH and free<=8:
                z += holes(w,n,nb,body,first,length,tail,food,p,space,access,visible,pressure,x)
        if examples is not None or rank or paired:
            f = np.empty(cf.FEATURES)
            cf.describe(f,z,x,n,nb,body,first,length,p,tail,food,stall,soon,access,visible,space,relative)
            if examples is not None:
                examples[a,:cf.FEATURES] = f
                examples[a,cf.FEATURES] = z
            if rank:
                z += cf.predict(w,ESCAPE,f)
            if paired:
                pairs[a,:cf.FEATURES] = f
                pairs[a,cf.FEATURES] = z
        if z > high:
            high, best = z, a
    if paired:
        favorite = best
        high = -np.inf
        for a in range(3):
            logit = w[PAIRED-2] if a==favorite else cf.contrast(w,ESCAPE,pairs[a],pairs[favorite])
            z = logit+w[PAIRED-1]*pairs[a,cf.FEATURES]
            if final or examples is not None:
                pairs[a,cf.FEATURES] = z
            if z>high:
                high,best = z,a
        if final or examples is not None:
            board = np.empty((3,endgame.FEATURES+1))
            for a in range(3):
                d = (direction+(0,-2,2)[a])%8
                board[a,:cf.FEATURES] = pairs[a,:cf.FEATURES]
                endgame.describe(board[a],n,nb,body,first,length,head,tail,food,nb[head,d])
                board[a,endgame.FEATURES] = pairs[a,cf.FEATURES]
            if examples is not None:
                examples[:,:] = board
            if final:
                favorite = best
                high = -np.inf
                for a in range(3):
                    z = w[FINAL-2] if a==favorite else endgame.value(w,PAIRED,board[a],board[favorite])
                    z += w[FINAL-1]*board[a,endgame.FEATURES]
                    if z>high:
                        high,best = z,a
    return best


@njit
def survival_move(w,n,nb,order,body,first,length,head,tail,food,stall,direction,scratch):
    x = np.empty(D+9)
    component_features(n,nb,body,first,head,food,direction,x)
    return decide(w,n,nb,body,first,length,head,tail,food,stall,direction,x)


def load(path):
    with np.load(path,allow_pickle=False) as f:
        w = f["weights"]
        if (w.ndim != 1 or tuple(f["inputs"]) != SHAPES.get(w.size)
                or not np.isfinite(w).all()):
            raise ValueError("Invalid survival network")
        if w.size==STALLED and not (0<=w[-2]<=1 and 1<=w[-1]<=225 and w[-1]==int(w[-1])):
            raise ValueError("Invalid stall schedule")
        if w.size==WINDOW and not (1<=w[-1]<=12 and w[-1]==int(w[-1])):
            raise ValueError("Invalid endgame window")
        return w


def action(w,env,obs):
    if env.observation_mode != "gap27":
        raise ValueError("Expected the gap27 food connectivity inputs")
    n = env.grid_size
    body = np.zeros(n*n+1,dtype=np.int64)
    for i,(r,c) in enumerate(reversed(env.snake),1):
        body[r*n+c] = i
    x = np.empty(D+9)
    x[D:D+3] = np.rint(obs[11:14]*n*n)
    x[D+3:D+6] = obs[14:17]
    x[D+6:] = obs[20:23]
    def idx(p):
        return p[0]*n+p[1]
    d = 2*((-1,0),(0,1),(1,0),(0,-1)).index(env.direction)
    return decide(w,n,neighbors(n),body,1,len(env.snake),idx(env.snake[0]),
                  idx(env.snake[-1]),idx(env.food),env.steps_without_food,d,x)
