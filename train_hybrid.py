"""Calibrate a causal FIR, train a neural residual, and evaluate held-out audio."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import lfilter
import torch
from hybrid_model import HybridResidual,fit_fir,filter_audio
from silver_audio import Pair,fingerprint
from train_audio import cpu_tree,save_atomic,load_checkpoint

RATE=48000
ROLES=('calibration','train','validation','test')
MAX_FRAMES=60*RATE


def load_manifest(path):
    path=Path(path).resolve();obj=json.loads(path.read_text(encoding='utf-8'))
    if obj['sample_rate']!=RATE:raise ValueError('Hybrid prototype requires 48 kHz.')
    rows=obj['captures']
    if not isinstance(rows,list) or len(rows)!=4 or {r['role'] for r in rows}!=set(ROLES):
        raise ValueError('Provide one capture for each calibration/train/validation/test role.')
    data={};meta=[];hashes=set()
    for row in rows:
        dry=(path.parent/row['dry']).resolve();wet=(path.parent/row['wet']).resolve()
        delay=row.get('delay')
        if type(delay) is not int or abs(delay)>RATE:
            raise ValueError('Explicit verified transport delay in samples required.')
        dh,wh=fingerprint(dry),fingerprint(wet)
        if dh==wh or dh in hashes or wh in hashes:raise ValueError('Independent audio files required.')
        hashes.update((dh,wh))
        with Pair(dry,wet,delay) as pair:
            if pair.frames>MAX_FRAMES:raise ValueError('Maximum 60 seconds per capture in offline prototype.')
            data[row['role']]=pair.read(0,pair.frames,context=0)
            meta.append(dict(role=row['role'],delay=delay,frames=pair.frames,dry_sha256=dh,wet_sha256=wh))
    x,y=data['calibration']
    # Conservative headroom for this prototype. This does not prove linearity.
    if np.max(np.abs(x))>.05:raise ValueError('Use low-level broadband calibration (peak <= 0.05).')
    return data,sorted(meta,key=lambda r:r['role'])


def prepare(x,y,h):
    z=filter_audio(x,h)
    if not np.isfinite(z).all():raise ValueError('Nonfinite filtered signal.')
    return np.pad(z,(8,0)),y


def metrics(pred,y):
    p=np.asarray(pred,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    power=float(np.sum(y*y));err=float(np.sum((p-y)**2))
    if power<=1e-10 or not math.isfinite(power+err):raise ValueError('Invalid evaluation audio.')
    esr=err/power
    return dict(esr=esr,mse=err/len(y),snr_db=-10*math.log10(max(esr,1e-12)))


def evaluate(model,pair,block):
    z,y=pair;model.eval();p=[]
    with torch.no_grad():
        for i in range(0,len(y),block):
            n=min(block,len(y)-i)
            p.append(model(torch.from_numpy(z[i:i+n+8][None])).numpy()[0])
    return metrics(np.concatenate(p),y)


def train(a):
    if not (2<=a.taps<=257 and 0<a.ridge<=.1 and 1<=a.epochs<=10000 and
            1<=a.steps<=10000 and 1<=a.batch<=64 and 64<=a.length<=4096 and
            1<=a.threads<=64 and 0<a.lr<=.1 and 0<=a.seed<2**31):
        raise ValueError('Invalid hybrid training settings.')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    data,meta=load_manifest(a.manifest)
    h=fit_fir(*data['calibration'],a.taps,a.ridge)
    cal=metrics(filter_audio(data['calibration'][0],h),data['calibration'][1])
    # Reject clearly unsuitable calibration; do not train a residual over a
    # failed linear model. User can choose another capture or tap count.
    if cal['esr']>.05:raise ValueError('Poor linear calibration (ESR > 0.05).')
    pairs={k:prepare(*data[k],h) for k in ('train','validation','test')}
    if any(len(y)<a.length for _,y in pairs.values()):raise ValueError('Audio shorter than block.')
    config=dict(model='hybrid_fir_mlp',sample_rate=RATE,context=8,fir=h.tolist(),
                taps=a.taps,ridge=a.ridge,captures=meta,seed=a.seed,length=a.length,
                batch=a.batch,steps=a.steps,lr=a.lr)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    ck=out/'checkpoint.pt';bestfile=out/'best.pt';reportfile=out/'hybrid_report.json'
    if not a.resume and any(p.exists() for p in (ck,bestfile,reportfile)):
        raise FileExistsError('Choose new run directory or --resume.')
    previous=load_checkpoint(ck) if a.resume else None
    if previous:
        old=dict(previous['config']);oldh=old.pop('fir',[])
        current=dict(config);current.pop('fir')
        if old!=current or len(oldh)!=len(h) or not np.allclose(oldh,h,rtol=1e-5,atol=1e-7) or not bestfile.exists():
            raise ValueError('Resume requires same data, settings and FIR.')
        # Preserve exact filter used by saved weights.
        config=previous['config'];h=np.asarray(oldh,dtype=np.float32)
        pairs={k:prepare(*data[k],h) for k in pairs}
    model=HybridResidual();opt=torch.optim.Adam(model.parameters(),lr=a.lr,foreach=False)
    if previous:
        model.load_state_dict(previous['weights']);opt.load_state_dict(previous['optimizer'])
    start=previous['epoch'] if previous else 0
    history=previous['history'] if previous else []
    if a.epochs<=start:raise ValueError('Increase total epochs.')
    baseline=metrics(pairs['validation'][0][8:],pairs['validation'][1])
    best=previous['best_esr'] if previous else float('inf')
    z,y=pairs['train']
    for epoch in range(start+1,a.epochs+1):
        if getattr(a,'stop_file',None) and Path(a.stop_file).exists():return None
        rng=np.random.default_rng(a.seed+epoch);model.train();losses=[]
        for _ in range(a.steps):
            starts=rng.integers(0,len(y)-a.length+1,size=a.batch)
            xb=torch.from_numpy(np.stack([z[i:i+a.length+8] for i in starts]))
            yb=torch.from_numpy(np.stack([y[i:i+a.length] for i in starts]))
            opt.zero_grad(set_to_none=True)
            loss=(model(xb)-yb).square().mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss.')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();losses.append(loss.item())
        score=evaluate(model,pairs['validation'],a.length)
        weights=cpu_tree(model.state_dict())
        if not all(torch.isfinite(w).all() for w in weights.values()):raise RuntimeError('Nonfinite weights.')
        row=dict(epoch=epoch,train_mse=float(np.mean(losses)),**score);history.append(row)
        if score['esr']<best:
            best=score['esr'];save_atomic(dict(config=config,weights=weights,epoch=epoch,metrics=score),bestfile)
        save_atomic(dict(config=config,weights=weights,optimizer=cpu_tree(opt.state_dict()),
                         epoch=epoch,history=history,best_esr=best),ck)
        print(json.dumps(row,allow_nan=False),flush=True)
        if getattr(a,'stop_file',None) and Path(a.stop_file).exists():return None
    chosen=load_checkpoint(bestfile);model.load_state_dict(chosen['weights'])
    test=pairs['test']
    report=dict(config=config,calibration=cal,baseline=baseline,best=chosen['metrics'],
                best_epoch=chosen['epoch'],history=history,
                test=dict(dsp_only=metrics(test[0][8:],test[1]),hybrid=evaluate(model,test,a.length)))
    reportfile.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report


def render(checkpoint,dry,output,block=4096,threads=6):
    state=load_checkpoint(checkpoint);c=state['config']
    if c['model']!='hybrid_fir_mlp' or c['sample_rate']!=RATE or c['context']!=8:
        raise ValueError('Expected hybrid checkpoint.')
    h=np.asarray(c['fir'],dtype=np.float64)
    if h.ndim!=1 or not 2<=len(h)<=257 or not np.isfinite(h).all() or np.sum(np.abs(h))>32:
        raise ValueError('Invalid FIR.')
    if not 64<=block<=16384 or not 1<=threads<=64:raise ValueError('Invalid block/threads.')
    torch.set_num_threads(threads);model=HybridResidual();model.load_state_dict(state['weights']);model.eval()
    out=Path(output);temp=out.with_name(out.name+'.tmp')
    if out.exists() or temp.exists():raise FileExistsError('Choose new output.')
    with sf.SoundFile(str(dry)) as src:
        if src.samplerate!=RATE or src.channels!=1 or src.format not in ('WAV','WAVEX','RF64'):
            raise ValueError('Expected mono WAV 48 kHz.')
        try:
            with sf.SoundFile(str(temp),mode='w',samplerate=RATE,channels=1,format='WAV',subtype='FLOAT') as dst,torch.no_grad():
                zi=np.zeros(len(h)-1);history=np.zeros(8,dtype=np.float32)
                while True:
                    x=src.read(block,dtype='float32')
                    if not len(x):break
                    if not np.isfinite(x).all():raise ValueError('Nonfinite audio.')
                    z,zi=lfilter(h,[1.],x,zi=zi);z=np.concatenate((history,z.astype(np.float32)))
                    y=model(torch.from_numpy(z[None])).numpy()[0]
                    if not np.isfinite(y).all():raise ValueError('Nonfinite render.')
                    dst.write(y);history=z[-8:].copy()
            temp.replace(out)
        finally:temp.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('train');t.add_argument('manifest');t.add_argument('--output',required=True)
    for k,v in dict(taps=129,epochs=30,steps=100,batch=16,length=1024,threads=6,seed=2026).items():
        t.add_argument('--'+k,type=int,default=v)
    t.add_argument('--ridge',type=float,default=1e-6);t.add_argument('--lr',type=float,default=.003)
    t.add_argument('--resume',action='store_true');t.add_argument('--stop-file')
    r=sub.add_parser('render');r.add_argument('checkpoint');r.add_argument('dry');r.add_argument('output')
    a=p.parse_args()
    if a.command=='train':train(a)
    else:render(a.checkpoint,a.dry,a.output)


if __name__=='__main__':main()
