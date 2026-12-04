"""CPU TBPTT training and stateful rendering for conditioned dynamics."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from advanced_dynamics import AdvancedDynamics
from train_multi import read_manifest, vector
from train_dynamics import detach
from silver_audio import Pair, fingerprint
from train_audio import cpu_tree, save_atomic, load_checkpoint

RATE=48000
KINDS=('multi_lstm8','multi_gru8')


def evaluate(model,pairs,block):
    model.eval();rows=[]
    with torch.no_grad():
        for row,pair in pairs:
            c=torch.tensor([[row['values']]],dtype=torch.float32)
            state=None;err=power=0.;count=0
            # Measure RMS envelope error in nonoverlapping 10 ms windows,
            # independent of inference chunk size, excluding near-silence.
            pending_y=np.empty(0);pending_p=np.empty(0);db_errors=[]
            for start in range(0,pair.frames,block):
                x,y=pair.read(start,min(block,pair.frames-start),context=0)
                pred,state=model(torch.from_numpy(x[None]),c,state)
                p=pred.numpy()[0].astype(np.float64);y=y.astype(np.float64)
                err+=float(np.sum((p-y)**2));power+=float(np.sum(y*y));count+=len(y)
                yy=np.concatenate((pending_y,y));pp=np.concatenate((pending_p,p))
                n=len(yy)//480*480
                if n:
                    yr=np.sqrt(np.mean(yy[:n].reshape(-1,480)**2,axis=1))
                    pr=np.sqrt(np.mean(pp[:n].reshape(-1,480)**2,axis=1))
                    mask=yr>1e-4
                    db_errors.extend(np.abs(20*np.log10(np.maximum(pr[mask],1e-8)/yr[mask])).tolist())
                pending_y=yy[n:];pending_p=pp[n:]
            if power<=1e-10 or not math.isfinite(err+power) or not db_errors:
                raise ValueError('Silent or invalid evaluation capture.')
            esr=err/power
            rows.append(dict(values=list(row['values']),esr=esr,mse=err/count,
                             snr_db=-10*math.log10(max(esr,1e-12)),
                             envelope_mae_db=float(np.mean(db_errors)),
                             envelope_windows=len(db_errors)))
    return dict(esr=float(np.mean([r['esr'] for r in rows])),
                worst_esr=max(r['esr'] for r in rows),
                envelope_mae_db=float(np.mean([r['envelope_mae_db'] for r in rows])),
                per_capture=rows)


def train(a):
    if not (a.model in KINDS and 1<=a.epochs<=10000 and 1<=a.steps<=10000 and
            1<=a.batch<=32 and 128<=a.length<=8192 and 0<=a.warmup<=96000
            and 1<=a.threads<=64 and 0<a.lr<=.1 and 0<=a.seed<2**31):
        raise ValueError('Invalid training settings.')
    names,rate,rows=read_manifest(a.manifest)
    if rate!=RATE:raise ValueError('Advanced dynamics currently requires native 48 kHz.')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    ck=out/'checkpoint.pt';bestfile=out/'best.pt';reportfile=out/'advanced_report.json'
    if not a.resume and any(p.exists() for p in (ck,bestfile,reportfile)):
        raise FileExistsError('Use new run directory or --resume.')
    span=a.warmup+a.steps*a.length
    with ExitStack() as stack:
        groups={r:[] for r in ('train','validation','test')}
        hashes={r:set() for r in groups};metadata=[]
        for row in rows:
            pair=stack.enter_context(Pair(row['dry'],row['wet'],row['delay']))
            if pair.frames<(span if row['role']=='train' else max(a.length,480)):
                raise ValueError('Capture too short for warmup and contiguous training sequence.')
            dh,wh=fingerprint(row['dry']),fingerprint(row['wet'])
            hashes[row['role']].update((dh,wh))
            metadata.append(dict(values=list(row['values']),role=row['role'],delay=pair.delay,
                                 frames=pair.frames,dry_sha256=dh,wet_sha256=wh))
            groups[row['role']].append((row,pair))
        if any(hashes[i]&hashes[j] for i,j in [('train','validation'),('train','test'),('validation','test')]):
            raise ValueError('Independent audio required between roles.')
        config=dict(model=a.model,sample_rate=RATE,context=0,hidden=8,controls=names,
                    captures=metadata,seed=a.seed,batch=a.batch,length=a.length,
                    steps=a.steps,warmup=a.warmup,lr=a.lr)
        previous=load_checkpoint(ck) if a.resume else None
        if previous and (previous['config']!=config or not bestfile.exists()):
            raise ValueError('Resume requires identical data/settings and best.pt.')
        model=AdvancedDynamics(a.model,len(names));opt=torch.optim.Adam(model.parameters(),lr=a.lr,foreach=False)
        if previous:
            model.load_state_dict(previous['weights']);opt.load_state_dict(previous['optimizer'])
        epoch0=previous['epoch'] if previous else 0
        history=previous['history'] if previous else []
        baseline=previous['baseline'] if previous else evaluate(model,groups['validation'],a.length)
        best=previous['best_esr'] if previous else float('inf')
        if a.epochs<=epoch0:raise ValueError('Increase total epochs.')
        for epoch in range(epoch0+1,a.epochs+1):
            if getattr(a,'stop_file',None) and Path(a.stop_file).exists():return None
            rng=np.random.default_rng(a.seed+epoch)
            # Each lane keeps the same capture, controls and contiguous clock
            # for the whole epoch. Stratified shuffled cycles cover settings.
            pool=groups['train'];indices=[]
            # Across epochs, cycle through a deterministic shuffled deck.
            # No capture is omitted indefinitely when batch < number of settings.
            deck=np.random.default_rng(a.seed).permutation(len(pool))
            for k in range(a.batch):
                indices.append(deck[((epoch-1)*a.batch+k)%len(pool)])
            lanes=[pool[int(i)] for i in indices]
            starts=[int(rng.integers(0,p.frames-span+1)) for _,p in lanes]
            c=torch.tensor([[row['values']] for row,_ in lanes],dtype=torch.float32)
            def read(offset,n):
                xy=[p.read(s+offset,n,context=0) for (_,p),s in zip(lanes,starts)]
                return tuple(torch.from_numpy(np.stack(z)) for z in zip(*xy))
            state=None;model.train()
            with torch.no_grad():
                for offset in range(0,a.warmup,a.length):
                    x,_=read(offset,min(a.length,a.warmup-offset));_,state=model(x,c,state)
            losses=[]
            for step in range(a.steps):
                x,y=read(a.warmup+step*a.length,a.length)
                opt.zero_grad(set_to_none=True)
                pred,state=model(x,c,state)
                loss=(pred-y).square().mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss.')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step();state=detach(state);losses.append(loss.item())
            score=evaluate(model,groups['validation'],a.length)
            weights=cpu_tree(model.state_dict())
            if not all(torch.isfinite(w).all() for w in weights.values()):raise RuntimeError('Nonfinite weights.')
            row=dict(epoch=epoch,train_mse=float(np.mean(losses)),**score);history.append(row)
            if score['esr']<best:
                best=score['esr'];save_atomic(dict(config=config,weights=weights,epoch=epoch,metrics=score),bestfile)
            save_atomic(dict(config=config,weights=weights,optimizer=cpu_tree(opt.state_dict()),
                             epoch=epoch,history=history,baseline=baseline,best_esr=best),ck)
            print(json.dumps(row,allow_nan=False),flush=True)
            if getattr(a,'stop_file',None) and Path(a.stop_file).exists():return None
        chosen=load_checkpoint(bestfile);model.load_state_dict(chosen['weights'])
        report=dict(config=config,backend='cpu',baseline=baseline,best=chosen['metrics'],
                    best_epoch=chosen['epoch'],history=history,test=evaluate(model,groups['test'],a.length))
        reportfile.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        return report


def render(checkpoint,dry,output,values,block=4096,threads=6):
    state=load_checkpoint(checkpoint);c=state['config']
    if c['model'] not in KINDS or c['sample_rate']!=RATE or c['context']!=0 or c['hidden']!=8:
        raise ValueError('Invalid advanced dynamics checkpoint.')
    if not 128<=block<=16384 or not 1<=threads<=64:raise ValueError('Invalid block/threads.')
    control=torch.tensor([[vector(values,len(c['controls']))]],dtype=torch.float32)
    torch.set_num_threads(threads)
    model=AdvancedDynamics(c['model'],len(c['controls']));model.load_state_dict(state['weights']);model.eval()
    out=Path(output);temp=out.with_name(out.name+'.tmp')
    if out.exists() or temp.exists():raise FileExistsError('Choose new output.')
    with sf.SoundFile(str(dry)) as src:
        if src.format not in ('WAV','WAVEX','RF64') or src.channels!=1 or src.samplerate!=RATE:
            raise ValueError('Expected mono WAV 48 kHz.')
        try:
            with sf.SoundFile(str(temp),mode='w',samplerate=RATE,channels=1,format='WAV',subtype='FLOAT') as dst,torch.no_grad():
                hidden=None
                while True:
                    x=src.read(block,dtype='float32')
                    if not len(x):break
                    if not np.isfinite(x).all():raise ValueError('Nonfinite input.')
                    y,hidden=model(torch.from_numpy(x[None]),control,hidden)
                    p=y.numpy()[0]
                    if not np.isfinite(p).all():raise ValueError('Nonfinite output.')
                    dst.write(p)
            temp.replace(out)
        finally:temp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train');t.add_argument('manifest');t.add_argument('--output',required=True)
    t.add_argument('--model',choices=KINDS,default='multi_gru8')
    for k,v in dict(epochs=30,steps=32,batch=8,length=2048,warmup=24000,threads=6,seed=2026).items():
        t.add_argument('--'+k,type=int,default=v)
    t.add_argument('--lr',type=float,default=.003);t.add_argument('--resume',action='store_true');t.add_argument('--stop-file')
    r=sub.add_parser('render');r.add_argument('checkpoint');r.add_argument('dry');r.add_argument('output')
    r.add_argument('--values',type=float,nargs='+',required=True)
    a=p.parse_args()
    if a.command=='train':train(a)
    else:render(a.checkpoint,a.dry,a.output,a.values)


if __name__=='__main__':main()
