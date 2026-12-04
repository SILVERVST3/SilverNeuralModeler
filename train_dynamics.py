"""Stateful CPU training with truncated backpropagation through time."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from silver_audio import Pair, fingerprint
from train_audio import cpu_tree,save_atomic,load_checkpoint
from dynamic_model import Dynamics

def detach(state):
    if isinstance(state,tuple):return tuple(x.detach() for x in state)
    return state.detach()

def evaluate(model,pair,block):
    model.eval()
    state=None;error=power=0.;count=0
    with torch.no_grad():
        for start in range(0,pair.frames,block):
            x,y=pair.read(start,min(block,pair.frames-start),context=0)
            x=torch.from_numpy(x[None]);y=torch.from_numpy(y[None])
            pred,state=model(x,state)
            error+=(pred-y).square().sum().item()
            power+=y.square().sum().item();count+=y.numel()
    if power<=1e-10 or not math.isfinite(error+power):raise ValueError('Invalid validation signal.')
    esr=error/power
    return dict(esr=esr,mse=error/count,snr_db=-10*math.log10(max(esr,1e-12)))

def train(a):
    if not (1<=a.epochs<=10000 and 1<=a.steps<=10000 and 1<=a.batch<=32
            and 128<=a.length<=4096 and 0<=a.warmup<=48000 and 1<=a.threads<=64
            and 0<a.lr<=.1 and 0<=a.seed<2**31):
        raise ValueError('Invalid training parameters.')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    ck=out/'checkpoint.pt';bestfile=out/'best.pt'
    if not a.resume and (ck.exists() or bestfile.exists()):raise FileExistsError('Choose a new run directory.')
    hashes=[fingerprint(p) for p in (a.dry,a.wet,a.val_dry,a.val_wet)]
    if len(set(hashes))!=4:raise ValueError('Use distinct dry/wet and independent validation WAV files.')
    with Pair(a.dry,a.wet,a.delay) as pair, Pair(a.val_dry,a.val_wet,a.val_delay) as val:
        # Each batch lane is a contiguous stream. Carry state across optimizer steps.
        span=a.warmup+a.steps*a.length
        if pair.frames<span or val.frames<a.length:
            raise ValueError('Training audio too short for warmup + steps*length; reduce steps/length.')
        config=dict(model=a.model,sample_rate=48000,context=0,hidden=8,
                    hashes=hashes,delay=pair.delay,val_delay=val.delay,
                    steps=a.steps,batch=a.batch,length=a.length,warmup=a.warmup,lr=a.lr,seed=a.seed)
        previous=load_checkpoint(ck) if a.resume else None
        if previous and (previous['config']!=config or not bestfile.exists()):
            raise ValueError('Resume requires identical data/settings and best.pt.')
        model=Dynamics(a.model)
        opt=torch.optim.Adam(model.parameters(),lr=a.lr,foreach=False)
        history=previous['history'] if previous else []
        epoch0=previous['epoch'] if previous else 0
        if previous:
            model.load_state_dict(previous['weights']);opt.load_state_dict(previous['optimizer'])
        baseline=previous['baseline'] if previous else evaluate(model,val,a.length)
        best=previous['best_esr'] if previous else float('inf')
        if a.epochs<=epoch0:raise ValueError('Increase total epochs.')
        for epoch in range(epoch0+1,a.epochs+1):
            rng=np.random.default_rng(a.seed+epoch)
            starts=rng.integers(0,pair.frames-span+1,size=a.batch)
            state=None;model.train()
            # Warm state on preceding contiguous audio without gradients.
            with torch.no_grad():
                for offset in range(0,a.warmup,a.length):
                    n=min(a.length,a.warmup-offset)
                    x=np.stack([pair.read(int(i)+offset,n,context=0)[0] for i in starts])
                    _,state=model(torch.from_numpy(x),state)
            losses=[]
            for step in range(a.steps):
                offset=a.warmup+step*a.length
                xy=[pair.read(int(i)+offset,a.length,context=0) for i in starts]
                x,y=(torch.from_numpy(np.stack(v)) for v in zip(*xy))
                opt.zero_grad(set_to_none=True)
                pred,state=model(x,state)
                loss=(pred-y).square().mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss.')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step();state=detach(state)
                losses.append(loss.item())
            score=evaluate(model,val,a.length)
            weights=cpu_tree(model.state_dict())
            if not all(torch.isfinite(w).all() for w in weights.values()):raise RuntimeError('Nonfinite weights.')
            row=dict(epoch=epoch,train_mse=float(np.mean(losses)),**score);history.append(row)
            if score['esr']<best:
                best=score['esr']
                save_atomic(dict(config=config,weights=weights,epoch=epoch,metrics=score),bestfile)
            save_atomic(dict(config=config,weights=weights,optimizer=cpu_tree(opt.state_dict()),
                             epoch=epoch,history=history,baseline=baseline,best_esr=best),ck)
            print(json.dumps(row,allow_nan=False),flush=True)
        selected=load_checkpoint(bestfile)
        report=dict(config=config,backend='cpu',baseline=baseline,best=selected['metrics'],
                    best_epoch=selected['epoch'],history=history)
        (out/'dynamics_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dry','wet','val_dry','val_wet'):p.add_argument(name)
    p.add_argument('--model',choices=['lstm8','gru8'],default='lstm8')
    p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--steps',type=int,default=32);p.add_argument('--batch',type=int,default=8)
    p.add_argument('--length',type=int,default=1024);p.add_argument('--warmup',type=int,default=4800)
    p.add_argument('--threads',type=int,default=6);p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--delay',type=int);p.add_argument('--val-delay',type=int)
    p.add_argument('--resume',action='store_true')
    train(p.parse_args())

if __name__=='__main__':main()
