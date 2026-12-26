"""Learn relative action values from complete late-game outcomes."""
import argparse
import json
from pathlib import Path
import numpy as np
from numba import njit
import torch
from torch import nn

from final_rollouts import bank, continuation
from local_policy import neighbors, D
import survival_policy as net
import endgame as eg


@njit
def encode(w,nb,rows):
    x = np.empty(D+9)
    out = np.empty((len(rows),3,eg.FEATURES+1),np.float32)
    for i,row in enumerate(rows):
        length,head,food,stall,direction,original = row[:6].astype(np.int64)
        body = row[9:].astype(np.int64)
        tail = np.argmax(body==1)
        net.component_features(15,nb,body,1,head,food,direction,x)
        chosen = net.decide(w,15,nb,body,1,length,head,tail,food,stall,direction,x,out[i])
        if chosen!=original:
            raise ValueError("Different parent action on replay")
    return out


def dataset(w,files,first):
    features,targets = [],[]
    for path in files:
        with np.load(path,allow_pickle=False) as part:
            if not np.all((part["seeds"]>=first)&(part["seeds"]<first+1024)):
                raise ValueError("Outside training partition")
            rows = part["records"]
        features.append(encode(w,neighbors(15),rows))
        targets.append(rows[:,5:9].copy())
    packed = torch.from_numpy(np.vstack(features))
    f,prior = packed[:,:,:-1],packed[:,:,-1]
    labels = torch.from_numpy(np.vstack(targets)).long()
    idx,y = labels[:,:1],labels[:,1:]
    preferred = f.gather(1,idx[:,:,None].expand(-1,-1,eg.FEATURES))
    original = y.gather(1,idx)
    margin = prior-prior.gather(1,idx)
    rescue = (original<0)&(y>0)
    harm = (original>0)&(y<0)
    # Ties are weak evidence for keeping the parent. A single continuation
    # cannot resolve differences in win probability over all future food draws.
    weight = .08+3.*rescue+1.5*harm+2.*(y==-1)
    other = torch.arange(3)!=idx
    inputs = torch.cat([f,f-preferred],dim=2)
    print("Positions",len(idx),"recoveries",rescue.sum().item(),flush=True)
    return inputs[other],margin[other],rescue[other].float(),weight[other]


@njit
def validate(w,nb,states,draws):
    wins = collisions = steps = 0
    empty = np.empty((0,235),np.int16)
    for i,draw in enumerate(draws):
        s = states[i%len(states)]
        _,first,length,direction,head = s[:5]
        result,_ = continuation(w,nb,s[8:233].copy(),s[233:].copy(),first,length,
                                head,direction,-1,0,draw,-1,empty)
        wins += result>0
        collisions += result==-1
        steps += max(0,result)
    return wins,collisions,steps/max(1,wins)


def fit(w,seed,train,valid,folder,epochs,*,window=None,biases=(.25,1.,1.75)):
    torch.manual_seed(seed)
    folder.mkdir()
    model = nn.Sequential(nn.Linear(2*eg.FEATURES,eg.HIDDEN),nn.ReLU(),nn.Linear(eg.HIDDEN,1,bias=False))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.004)
    scale = .12
    best = -np.inf
    with (folder/"history.jsonl").open("x") as log:
        for epoch in range(1,epochs+1):
            for idx in torch.randperm(len(train[0])).split(1024):
                f,margin,target,weight = [t[idx] for t in train]
                logits = model(f).squeeze(-1)+scale*margin
                loss = nn.functional.binary_cross_entropy_with_logits(logits,target,weight=weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch%6 and epoch!=epochs:
                continue
            with torch.no_grad():
                matrix = np.column_stack([model[0].weight.numpy(),model[0].bias.numpy(),
                                          model[2].weight.numpy()[0]])
                for bias in biases:
                    weights = np.r_[w,matrix.ravel(),bias,scale]
                    if window is not None:
                        weights = np.r_[weights,window]
                    wins,crash,steps = validate(weights,*valid)
                    value = wins-2*crash-steps/40
                    info = dict(epoch=epoch,bias=bias,wins=wins,collisions=crash,steps=steps)
                    print(json.dumps(info),file=log,flush=True)
                    if value>best:
                        best,selected = value,info
                        np.savez(folder/"best.npz",weights=weights,inputs=net.SHAPES[len(weights)],
                                 seed=seed,epoch=epoch)
    print(seed,selected,flush=True)
    return selected


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,default=Path("runs_final/boards.npz"))
    p.add_argument("--data",type=Path,default=Path("runs_final/labels"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batches",type=int,default=5)
    p.add_argument("--epochs",type=int,default=18)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,123,2025])
    a = p.parse_args()
    torch.set_num_threads(1)
    w,states,seeds,first = bank(a.bank)
    if len(w)!=net.PAIRED or not (seeds>=first+1024).any():
        raise ValueError("Expected paired parent and independent validation games")
    files = [a.data/f"batch{j}.npz" for j in range(a.batches)]
    if not all(f.is_file() for f in files):
        raise ValueError("Incomplete label collection")
    a.out.mkdir(parents=True)
    (a.out/"config.json").write_text(json.dumps(vars(a),default=str,indent=2))
    train = dataset(w,files,first)
    held = states[seeds>=first+1024]
    valid = neighbors(15),held,np.random.default_rng(3189).random((2*len(held),8))
    print("Validation",len(valid[-1]),"parent",validate(w,*valid),flush=True)
    for seed in a.seeds:
        fit(w,seed,train,valid,a.out/str(seed),a.epochs)
