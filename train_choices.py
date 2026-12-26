"""Fit a shared residual action scorer to paired offline outcomes on the same board."""
import argparse
import json
from pathlib import Path
import numpy as np
from numba import njit
import torch
from torch import nn

from local_policy import D, neighbors
import choice_features as cf
import survival_policy as net


@njit
def encode(w,nb,rows):
    dataset = np.empty((len(rows),3,cf.FEATURES+1),np.float32)
    x = np.empty(D+9)
    for i,row in enumerate(rows):
        # Cast to the environment's integer representation before feature extraction.
        length,head,food,stall,direction,original = row[:6].astype(np.int64)
        body = row[9:].astype(np.int64)
        tail = np.argmax(body==1)
        net.component_features(15,nb,body,1,head,food,direction,x)
        chosen = net.decide(w,15,nb,body,1,length,head,tail,food,stall,direction,x,dataset[i])
        if chosen!=original:
            raise ValueError("Replay and parent disagree")
    return dataset


def split_games(folder):
    # Keep all rows from a game together even if a collection spans a change
    # in the number of digits in the seed. Reject accidental overlap.
    batches = []
    for path in folder.glob("*.npz"):
        with np.load(path,allow_pickle=False) as part:
            first,last = int(part["first"]),int(part["last"])
            if first>last or last-first+1!=len(part["counts"]):
                raise ValueError(f"Invalid episode range in {path}")
            batches.append((first,last,path))
    batches.sort()
    if len(batches)<4:
        raise ValueError("Need at least four episode batches")
    if any(b[0]<=a[1] for a,b in zip(batches,batches[1:])):
        raise ValueError("Overlapping episode batches")
    paths = [p for _,_,p in batches]
    return paths[:-2],paths[-2:]


def delayed_collisions(rows):
    """Actions legal now that collide before the next meal under the parent."""
    h = rows[:,1:2]
    d = (rows[:,4:5]//2+np.array([0,-1,1]))%4
    r = h//15+np.array([-1,0,1,0])[d]
    c = h%15+np.array([0,1,0,-1])[d]
    inside = (r>=0)&(r<15)&(c>=0)&(c<15)
    stamp = np.take_along_axis(rows[:,9:],np.where(inside,r*15+c,225),axis=1)
    return inside&(stamp<=1)&(rows[:,6:9]==-1)


def data(parent,paths,keep_traps=False):
    rng = np.random.default_rng(18)
    selected = []
    for path in paths:
        with np.load(path,allow_pickle=False) as part:
            if Path(str(part["parent"]))!=parent:
                raise ValueError("Wrong parent")
            rows = part["records"]
            if rows.shape!=(int(part["counts"].sum()),235):
                raise ValueError(f"Incomplete decisions in {path}")
        y = rows[:,6:9]
        # Retain contrasting outcomes and a sample of ordinary decisions.
        mixed = (y>0).any(1) & ((y==-2)|(y==-3)).any(1)
        if keep_traps:
            mixed |= delayed_collisions(rows).any(1)
        selected.append(rows[mixed | (rng.random(len(rows))<.095)])
    records = np.vstack(selected)
    features = torch.from_numpy(encode(net.load(parent),neighbors(15),records))
    outcomes = torch.from_numpy(records[:,6:9].astype(np.float32))
    return features[:,:,:-1],features[:,:,-1],outcomes


def loss(residual,prior,y):
    scores = prior+residual
    better = (y>0).unsqueeze(2) & (y<0).unsqueeze(1)
    # Unsafe choices with very negative base logits already have negligible loss.
    margin = scores.unsqueeze(2)-scores.unsqueeze(1)
    error = nn.functional.softplus(-margin)*better
    # Limit drift on common states where multiple alternatives are successful.
    return error.sum()/better.sum().clamp_min(1)+.004*residual.square().mean()


def conservative_loss(residual,prior,y):
    # A change redirects the entire rollout. Teach the scorer to retain the
    # incumbent when two actions work, unless the alternative saves many steps.
    base = prior.argmax(1,keepdim=True)
    original = y.gather(1,base)
    rescue = (original<0)&(y>0)
    faster = (original>0)&(y>0)&(y+24<original)
    harmful = (original>0)&(y<0)
    scores = prior+residual
    margin = scores-scores.gather(1,base)
    keep = (~(rescue|faster))&(prior<prior.gather(1,base))
    target = torch.where(keep,margin,-margin)
    weight = 12*rescue.float()+.45*faster.float()+keep.float()+5*harmful.float()
    return (nn.functional.softplus(target)*weight).mean()+.001*residual.square().mean()


def fit(parent,seed,train,valid,folder,epochs,conservative):
    torch.manual_seed(seed)
    folder.mkdir()
    model = nn.Sequential(nn.Linear(cf.FEATURES,cf.HIDDEN),nn.ReLU(),nn.Linear(cf.HIDDEN,1,bias=False))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.007)
    best = -np.inf
    with (folder/"history.jsonl").open("x") as log:
        for epoch in range(epochs):
            for idx in torch.randperm(len(train[0])).split(512):
                f,prior,y = [t[idx] for t in train]
                objective = (conservative_loss if conservative else loss)(model(f).squeeze(-1),prior,y)
                optimizer.zero_grad()
                objective.backward()
                optimizer.step()
            with torch.no_grad():
                f,prior,y = valid
                delta = model(f).squeeze(-1)
                baseline = y.gather(1,prior.argmax(1,keepdim=True)).flatten()
                for scale in (.5,1.,1.5,2.):
                    pick = (prior+scale*delta).argmax(1,keepdim=True)
                    alt = y.gather(1,pick).flatten()
                    gain = int(((alt>0)&(baseline<0)).sum())
                    lost = int(((alt<0)&(baseline>0)).sum())
                    risk = int(((alt==-1)&(baseline!=-1)).sum())
                    value = gain-lost-2*risk
                    changed = int((pick.flatten()!=prior.argmax(1)).sum())
                    saved = int(torch.where((alt>0)&(baseline>0),baseline-alt,0.).sum())
                    if conservative:
                        value += saved/225.-.035*changed
                    info_now = dict(epoch=epoch,scale=scale,gain=gain,lost=lost,risk=risk,
                                    changed=changed,saved=saved)
                    print(json.dumps(info_now),file=log)
                    if value>best:
                        best = value
                        hidden = np.column_stack([model[0].weight.numpy(),model[0].bias.numpy(),
                                                  model[2].weight.numpy()[0]])
                        weights = np.r_[parent,hidden.ravel(),scale]
                        np.savez(folder/"best.npz",weights=weights,inputs=net.SHAPES[net.CHOICE],
                                 seed=seed,epoch=epoch,scale=scale)
                        info = info_now
            log.flush()
    print(seed,info,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,default=Path("runs_pockets/vision/42/best.npz"))
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--conservative",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+",default=[42,123,2025])
    a = p.parse_args()
    a.out.mkdir(parents=True)
    torch.set_num_threads(1)
    train_paths,valid_paths = split_games(a.data)
    (a.out/"config.json").write_text(json.dumps(dict(vars(a),train=train_paths,valid=valid_paths),
                                                 default=str,indent=2))
    train,valid = data(a.parent,train_paths),data(a.parent,valid_paths)
    print("Decisions",len(train[0]),len(valid[0]),flush=True)
    for seed in a.seeds:
        fit(net.load(a.parent),seed,train,valid,a.out/str(seed),a.epochs,a.conservative)
