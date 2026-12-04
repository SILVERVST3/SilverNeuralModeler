"""Train a short-memory conditional MLP on separate native-rate WAV captures."""
import argparse
from contextlib import ExitStack
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from multiparametric_model import MultiMLP
from silver_audio import Pair, fingerprint
from train_audio import cpu_tree, save_atomic, load_checkpoint


def vector(values,n):
    if not isinstance(values,list) or len(values)!=n or any(
        isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1
        for v in values):
        raise ValueError('Expected one finite normalized number per control.')
    return tuple(float(v) for v in values)


def read_manifest(path):
    path=Path(path).resolve()
    obj=json.loads(path.read_text(encoding='utf-8'))
    names=obj['controls'];rate=obj['sample_rate'];rows=obj['captures']
    if (not isinstance(names,list) or not 2<=len(names)<=4 or
        any(not isinstance(n,str) or not n.strip() or n!=n.strip() or len(n)>64 for n in names) or
        len({n.casefold() for n in names})!=len(names)):
        raise ValueError('Provide 2–4 unique ordered control names.')
    if type(rate) is not int or rate not in (48000,96000,192000):
        raise ValueError('Unsupported native rate.')
    if not isinstance(rows,list) or not 6<=len(rows)<=128:
        raise ValueError('Provide 6–128 captures.')
    captures=[];settings={r:set() for r in ('train','validation','test')}
    for row in rows:
        c=vector(row['values'],len(names));role=row['role']
        if role not in settings:raise ValueError('Invalid capture role.')
        if role!='train' and not all(0<v<1 for v in c):
            raise ValueError('Validation/test must be interior control combinations.')
        dry=(path.parent/row['dry']).resolve()
        wet=(path.parent/row['wet']).resolve()
        delay=row.get('delay')
        if dry==wet or (delay is not None and (type(delay) is not int or abs(delay)>rate)):
            raise ValueError('Invalid capture files or delay.')
        settings[role].add(c)
        captures.append(dict(values=c,role=role,dry=dry,wet=wet,delay=delay))
    if not set(product((0.,1.),repeat=len(names)))<=settings['train']:
        raise ValueError('Training must cover every min/max corner.')
    if not settings['validation'] or not settings['test'] or any(
        settings[a]&settings[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('Use separate unseen control combinations for validation and final test.')
    return names,rate,captures


def batch(pairs,length,count,rng):
    xs,ys,cs=[],[],[]
    for i in rng.integers(0,len(pairs),size=count):
        row,pair=pairs[int(i)]
        start=int(rng.integers(0,pair.frames-length+1))
        x,y=pair.read(start,length)
        xs.append(x);ys.append(y);cs.append([row['values']])
    return tuple(torch.from_numpy(np.asarray(z,dtype=np.float32)) for z in (xs,ys,cs))


def evaluate(model,pairs,block):
    model.eval();rows=[]
    with torch.no_grad():
        for row,pair in pairs:
            err=power=0.;count=0
            c=torch.tensor([[row['values']]],dtype=torch.float32)
            for start in range(0,pair.frames,block):
                x,y=pair.read(start,min(block,pair.frames-start))
                target=torch.from_numpy(y[None])
                pred=model(torch.from_numpy(x[None]),c)
                err+=(pred-target).double().square().sum().item()
                power+=target.double().square().sum().item()
                count+=target.numel()
            if power<=1e-10 or not math.isfinite(err+power):
                raise ValueError('Silent or invalid evaluation capture.')
            esr=err/power
            rows.append(dict(values=list(row['values']),mse=err/count,esr=esr,
                             snr_db=-10*math.log10(max(esr,1e-12))))
    return dict(esr=float(np.mean([r['esr'] for r in rows])),
                worst_esr=max(r['esr'] for r in rows),per_capture=rows)


def train(a):
    if not (1<=a.epochs<=10000 and 1<=a.steps<=10000 and 1<=a.batch<=64 and
            64<=a.length<=4096 and 1<=a.threads<=64 and 0<a.lr<=.1 and 0<=a.seed<2**31):
        raise ValueError('Invalid training parameters.')
    names,rate,rows=read_manifest(a.manifest)
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    ck=out/'checkpoint.pt';bestfile=out/'best.pt'
    if not a.resume and any(p.exists() for p in (ck,bestfile,out/'multi_report.json')):
        raise FileExistsError('Use a new run directory or --resume.')
    with ExitStack() as stack:
        groups={r:[] for r in ('train','validation','test')}
        hashes={r:set() for r in groups};metadata=[]
        for row in rows:
            pair=stack.enter_context(Pair(row['dry'],row['wet'],row['delay'],
                                         max_delay=rate//10,sample_rate=rate))
            if pair.frames<a.length:raise ValueError('Capture shorter than block.')
            dh,wh=fingerprint(row['dry']),fingerprint(row['wet'])
            hashes[row['role']].update((dh,wh))
            metadata.append(dict(values=list(row['values']),role=row['role'],
                                 delay=pair.delay,frames=pair.frames,dry_sha256=dh,wet_sha256=wh))
            groups[row['role']].append((row,pair))
        if any(hashes[a]&hashes[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
            raise ValueError('Audio files must be independent between roles.')
        config=dict(model='multi_mlp',sample_rate=rate,context=8,controls=names,
                    captures=metadata,seed=a.seed,batch=a.batch,length=a.length,steps=a.steps,lr=a.lr)
        previous=load_checkpoint(ck) if a.resume else None
        if previous and (previous['config']!=config or not bestfile.exists()):
            raise ValueError('Resume requires identical capture files/settings and best.pt.')
        model=MultiMLP(len(names))
        opt=torch.optim.Adam(model.parameters(),lr=a.lr,foreach=False)
        if previous:
            model.load_state_dict(previous['weights']);opt.load_state_dict(previous['optimizer'])
        epoch0=previous['epoch'] if previous else 0
        history=previous['history'] if previous else []
        baseline=previous['baseline'] if previous else evaluate(model,groups['validation'],a.length)
        best=previous['best_esr'] if previous else float('inf')
        if a.epochs<=epoch0:raise ValueError('Total epochs must exceed checkpoint epoch.')
        for epoch in range(epoch0+1,a.epochs+1):
            if getattr(a,'stop_file',None) and Path(a.stop_file).exists():
                return None
            rng=np.random.default_rng(a.seed+epoch)
            model.train();losses=[]
            for _ in range(a.steps):
                x,y,c=batch(groups['train'],a.length,a.batch,rng)
                opt.zero_grad(set_to_none=True)
                loss=(model(x,c)-y).square().mean()
                value=loss.detach().item()
                if not math.isfinite(value):raise RuntimeError('Nonfinite loss.')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step();losses.append(value)
            score=evaluate(model,groups['validation'],a.length)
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
            if getattr(a,'stop_file',None) and Path(a.stop_file).exists():return None
        chosen=load_checkpoint(bestfile);model.load_state_dict(chosen['weights'])
        # Test set is not used to choose epochs. Reusing it to tune future runs
        # would invalidate its independence; reserve new audio for final claims.
        report=dict(config=config,backend='cpu',baseline=baseline,best=chosen['metrics'],
                    best_epoch=chosen['epoch'],history=history,
                    test=evaluate(model,groups['test'],a.length))
        (out/'multi_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        return report


def render(checkpoint,dry,output,values,block=4096,threads=6):
    state=load_checkpoint(checkpoint);config=state['config']
    if config['model']!='multi_mlp' or config['context']!=8:
        raise ValueError('Expected multi_mlp checkpoint.')
    rate=config['sample_rate'];names=config['controls']
    if rate not in (48000,96000,192000) or not 64<=block<=16384 or not 1<=threads<=64:
        raise ValueError('Invalid rate, block or threads.')
    c=torch.tensor([[vector(values,len(names))]],dtype=torch.float32)
    torch.set_num_threads(threads)
    model=MultiMLP(len(names));model.load_state_dict(state['weights']);model.eval()
    out=Path(output)
    if out.exists():raise FileExistsError('Choose a new output WAV.')
    temp=out.with_name(out.name+'.tmp')
    if temp.exists():raise FileExistsError('Temporary output already exists.')
    with sf.SoundFile(str(dry)) as src:
        if src.format not in ('WAV','WAVEX','RF64') or src.channels!=1 or src.samplerate!=rate:
            raise ValueError('Input must match native mono WAV rate.')
        try:
            with sf.SoundFile(str(temp),mode='w',samplerate=rate,channels=1,
                              format='WAV',subtype='FLOAT') as dst,torch.no_grad():
                history=np.zeros(8,dtype=np.float32)
                while True:
                    x=src.read(block,dtype='float32')
                    if not len(x):break
                    z=np.concatenate((history,x))
                    if not np.isfinite(z).all():raise ValueError('Nonfinite input.')
                    y=model(torch.from_numpy(z[None]),c).numpy()[0]
                    if not np.isfinite(y).all():raise ValueError('Nonfinite render.')
                    dst.write(y);history=z[-8:].copy()
            temp.replace(out)
        finally:
            temp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train');t.add_argument('manifest');t.add_argument('--output',required=True)
    for k,v in dict(epochs=30,steps=100,batch=16,length=1024,threads=6,seed=2026).items():
        t.add_argument('--'+k,type=int,default=v)
    t.add_argument('--lr',type=float,default=.003);t.add_argument('--resume',action='store_true')
    t.add_argument('--stop-file')
    r=sub.add_parser('render');r.add_argument('checkpoint');r.add_argument('dry');r.add_argument('output')
    r.add_argument('--values',type=float,nargs='+',required=True)
    a=p.parse_args()
    if a.command=='train':train(a)
    else:render(a.checkpoint,a.dry,a.output,a.values)


if __name__=='__main__':
    main()
