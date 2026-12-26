"""Learn when an alternative can recover an otherwise failed apple attempt."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import choice_features as cf
import survival_policy as net
from train_choices import data, split_games


def contrasts(batch,trap_weight=0.):
    f,prior,y = batch
    idx = prior.argmax(1,keepdim=True)
    base = y.gather(1,idx)
    preferred = f.gather(1,idx.unsqueeze(-1).expand(-1,-1,cf.FEATURES))
    inputs = torch.cat([f,f-preferred],dim=2)
    margin = prior-prior.gather(1,idx)
    rescue = (base<0)&(y>0)
    worse = (base>0)&(y<0)
    weight = 1.+15.*rescue+4.*worse
    weight += trap_weight*((y==-1)&(f[:,:,0]==0))
    weight.scatter_(1,idx,0.)
    return inputs,margin,rescue.float(),weight,y,idx


def fit(parent,seed,train,valid,folder,epochs):
    torch.manual_seed(seed)
    folder.mkdir()
    model = nn.Sequential(nn.Linear(2*cf.FEATURES,cf.PAIR_HIDDEN),nn.ReLU(),
                          nn.Linear(cf.PAIR_HIDDEN,1,bias=False))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.005)
    best = -np.inf
    with (folder/"history.jsonl").open("x") as log:
        for epoch in range(epochs):
            for idx in torch.randperm(len(train[0])).split(512):
                f,margin,label,weight = [t[idx] for t in train[:4]]
                score = model(f).squeeze(-1)+.08*margin
                loss = nn.functional.binary_cross_entropy_with_logits(score,label,weight=weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                f,margin,_,_,y,idx = valid
                score = model(f).squeeze(-1)+.08*margin
                base = y.gather(1,idx)
                for bias in (.25,.75,1.25,1.75,2.25,2.75,3.25):
                    pick = score.scatter(1,idx,bias).argmax(1,keepdim=True)
                    alt = y.gather(1,pick)
                    gain = int(((alt>0)&(base<0)).sum())
                    lost = int(((alt<0)&(base>0)).sum())
                    risk = int(((alt==-1)&(base!=-1)).sum())
                    changed = int((pick!=idx).sum())
                    saved = int(torch.where((alt>0)&(base>0),base-alt,0.).sum())
                    value = gain-1.5*lost-5*risk+saved/225.-.08*changed
                    info = dict(epoch=epoch,bias=bias,gain=gain,lost=lost,risk=risk,
                                changed=changed,saved=saved,value=value)
                    print(json.dumps(info),file=log)
                    if value>best:
                        best,selected = value,info
                        rows = np.column_stack([model[0].weight.numpy(),model[0].bias.numpy(),
                                                model[2].weight.numpy()[0]])
                        weights = np.r_[parent,rows.ravel(),bias,.08]
                        np.savez(folder/"best.npz",weights=weights,inputs=net.SHAPES[net.PAIRED],
                                 seed=seed,epoch=epoch)
            log.flush()
    print(seed,selected,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,default=Path("runs_pockets/vision/42/best.npz"))
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--trap-weight",type=float,default=0.,
                   help="Retain delayed collisions and add this training weight to them")
    p.add_argument("--seeds",type=int,nargs="+",default=[42,123,2025])
    a = p.parse_args()
    a.out.mkdir(parents=True)
    torch.set_num_threads(1)
    train_paths,valid_paths = split_games(a.data)
    (a.out/"config.json").write_text(json.dumps(dict(vars(a),train=train_paths,valid=valid_paths),
                                                 default=str,indent=2))
    train = contrasts(data(a.parent,train_paths,keep_traps=a.trap_weight>0),a.trap_weight)
    valid = contrasts(data(a.parent,valid_paths,keep_traps=a.trap_weight>0))
    for seed in a.seeds:
        fit(net.load(a.parent),seed,train,valid,a.out/str(seed),a.epochs)
