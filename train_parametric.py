"""Train a Drive-conditioned MLP using separate WAV pairs at fixed control positions."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from silver_audio import Pair, fingerprint
from train_audio import select_device, cpu_tree, save_atomic, load_checkpoint
from parametric_model import DriveMLP


def read_manifest(path):
    path=Path(path).resolve()
    obj=json.loads(path.read_text(encoding='utf-8'))
    rows=obj['captures']
    if not isinstance(rows,list) or not 4<=len(rows)<=64:
        raise ValueError('Provide 4–64 captures.')
    result=[]
    for row in rows:
        d=float(row['drive'])
        role=row['role']
        if not math.isfinite(d) or not 0<=d<=1 or role not in ('train','validation'):
            raise ValueError('Drive must be in [0,1]; role train or validation.')
        dry=(path.parent/row['dry']).resolve()
        wet=(path.parent/row['wet']).resolve()
        if dry==wet:
            raise ValueError('Dry and wet must be separate files.')
        delay=row.get('delay')
        if delay is not None and (type(delay) is not int or abs(delay)>48000):
            raise ValueError('Invalid manual delay.')
        result.append(dict(drive=d,role=role,dry=dry,wet=wet,delay=delay))
    train={r['drive'] for r in result if r['role']=='train'}
    val={r['drive'] for r in result if r['role']=='validation'}
    if len(train)<3 or 0. not in train or 1. not in train or not val or train&val:
        raise ValueError('Train at 0, 1 and at least one intermediate setting; validate at unseen intermediate settings.')
    return result


def batch(pairs, indices, length, device, rng):
    xs,ys,ds=[],[],[]
    for i in indices:
        row,pair=pairs[int(i)]
        start=int(rng.integers(0,pair.frames-length+1))
        x,y=pair.read(start,length)
        xs.append(x);ys.append(y);ds.append([row['drive']])
    return tuple(torch.from_numpy(np.asarray(z,dtype=np.float32)).to(device) for z in (xs,ys,ds))


def evaluate(model,pairs,device,block):
    model.eval()
    rows=[]
    with torch.no_grad():
        for row,pair in pairs:
            err=power=0.
            count=0
            for start in range(0,pair.frames,block):
                x,y=pair.read(start,min(block,pair.frames-start))
                x=torch.from_numpy(x[None]).to(device)
                target=torch.from_numpy(y[None]).to(device)
                d=torch.tensor([[row['drive']]],dtype=torch.float32,device=device)
                pred=model(x,d)
                err+=(pred-target).square().sum().cpu().item()
                power+=target.square().sum().cpu().item()
                count+=target.numel()
            if power<=1e-10 or not math.isfinite(err+power):
                raise ValueError('Silent or invalid validation capture.')
            esr=err/power
            rows.append(dict(drive=row['drive'],mse=err/count,esr=esr,
                             snr_db=-10*math.log10(max(esr,1e-12))))
    return dict(esr=float(np.mean([r['esr'] for r in rows])),per_capture=rows)


def train(a):
    if not (1<=a.epochs<=10000 and 1<=a.steps<=10000 and 1<=a.batch<=64 and
            64<=a.length<=4096 and 1<=a.threads<=64 and 0<a.lr<=.1 and 0<=a.seed<2**31):
        raise ValueError('Invalid training parameters.')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    ck=out/'checkpoint.pt';bestfile=out/'best.pt'
    if not a.resume and (ck.exists() or bestfile.exists()):
        raise FileExistsError('Choose a new run directory or --resume.')
    with ExitStack() as stack:
        training=[];validation=[];metadata=[]
        for row in read_manifest(a.manifest):
            pair=stack.enter_context(Pair(row['dry'],row['wet'],row['delay']))
            if pair.frames<a.length:
                raise ValueError('Capture shorter than block.')
            metadata.append(dict(drive=row['drive'],role=row['role'],delay=pair.delay,
                                 frames=pair.frames,dry_sha256=fingerprint(row['dry']),
                                 wet_sha256=fingerprint(row['wet'])))
            (training if row['role']=='train' else validation).append((row,pair))
        train_dry={r['dry_sha256'] for r in metadata if r['role']=='train'}
        train_wet={r['wet_sha256'] for r in metadata if r['role']=='train'}
        if any(r['dry_sha256'] in train_dry or r['wet_sha256'] in train_wet for r in metadata if r['role']=='validation'):
            raise ValueError('Validation needs separate dry audio and wet captures.')
        config=dict(model='drive_mlp',sample_rate=48000,context=8,control='drive',
                    captures=metadata,seed=a.seed,batch=a.batch,length=a.length,steps=a.steps,lr=a.lr)
        previous=load_checkpoint(ck) if a.resume else None
        if previous and (previous['config']!=config or not bestfile.exists()):
            raise ValueError('Resume requires identical capture files/settings and best.pt.')
        device=select_device(a.backend,a.adapter)
        model=DriveMLP().to(device)
        opt=torch.optim.Adam(model.parameters(),lr=a.lr,foreach=False)
        if previous:
            model.load_state_dict(previous['weights']);opt.load_state_dict(previous['optimizer'])
        epoch0=previous['epoch'] if previous else 0
        history=previous['history'] if previous else []
        baseline=previous['baseline'] if previous else evaluate(model,validation,device,a.length)
        best=previous['best_esr'] if previous else float('inf')
        if a.epochs<=epoch0:
            raise ValueError('Total epochs must exceed checkpoint epoch.')
        for epoch in range(epoch0+1,a.epochs+1):
            rng=np.random.default_rng(a.seed+epoch)
            model.train();losses=[]
            for _ in range(a.steps):
                indices=rng.integers(0,len(training),size=a.batch)
                x,y,d=batch(training,indices,a.length,device,rng)
                opt.zero_grad(set_to_none=True)
                loss=(model(x,d)-y).square().mean()
                loss.backward();opt.step()
                value=loss.detach().cpu().item()
                if not math.isfinite(value):raise RuntimeError('Nonfinite loss.')
                losses.append(value)
            score=evaluate(model,validation,device,a.length)
            weights=cpu_tree(model.state_dict())
            if not all(torch.isfinite(v).all() for v in weights.values()):
                raise RuntimeError('Nonfinite weights.')
            row=dict(epoch=epoch,train_mse=float(np.mean(losses)),**score)
            history.append(row)
            if score['esr']<best:
                best=score['esr']
                save_atomic(dict(config=config,weights=weights,epoch=epoch,metrics=score),bestfile)
            save_atomic(dict(config=config,weights=weights,optimizer=cpu_tree(opt.state_dict()),
                             epoch=epoch,history=history,baseline=baseline,best_esr=best),ck)
            print(json.dumps(row,allow_nan=False),flush=True)
        chosen=load_checkpoint(bestfile)
        report=dict(config=config,backend=a.backend,baseline=baseline,best=chosen['metrics'],
                    best_epoch=chosen['epoch'],history=history)
        (out/'parametric_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest');p.add_argument('--output',required=True)
    p.add_argument('--backend',choices=['cpu','dml'],default='cpu')
    p.add_argument('--adapter',type=int);p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--steps',type=int,default=100);p.add_argument('--batch',type=int,default=16)
    p.add_argument('--length',type=int,default=1024);p.add_argument('--threads',type=int,default=6)
    p.add_argument('--lr',type=float,default=.003);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--resume',action='store_true')
    train(p.parse_args())

if __name__=='__main__':
    main()
