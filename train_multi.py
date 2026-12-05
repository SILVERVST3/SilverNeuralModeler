"""Train a compact MLP conditioned on two fixed continuous controls."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import struct
import numpy as np
import soundfile as sf
import torch
from torch import nn
from capture_audio import RATE,write_report
from silver_audio import Pair,fingerprint
from multi_capture import TRAIN,VALIDATION

class DualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(11,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,x,controls):
        windows=x.unfold(-1,9,1)
        return self.net(torch.cat((windows,controls[:,None,:].expand(-1,windows.shape[1],-1)),dim=-1)).squeeze(-1)

def read_manifest(root):
    manifest=root/'multi_captures.json'
    obj=json.loads(manifest.read_text(encoding='utf-8'))
    parameters=obj['parameters']
    if obj.get('schema')!=1 or len(parameters)!=2 or len({p['index'] for p in parameters})!=2:
        raise ValueError('Invalid dual-control manifest.')
    rows=[];seen=set()
    for r in obj['captures']:
        key=tuple(float(v) for v in r['controls'])
        role=r['role']
        if role not in ('train','validation') or key not in (TRAIN if role=='train' else VALIDATION) or key in seen:
            raise ValueError('Invalid or duplicate grid position.')
        seen.add(key)
        dry=(root/r['dry']).resolve();wet=(root/r['wet']).resolve()
        if dry==wet or root not in dry.parents or root not in wet.parents:raise ValueError('Capture paths must be distinct and inside capture folder.')
        delay=r['delay']
        if type(delay) is not int or not 0<=delay<=RATE:raise ValueError('Require verified nonnegative latency.')
        rows.append(dict(controls=key,role=role,dry=dry,wet=wet,delay=delay))
    if seen!=set(TRAIN)|set(VALIDATION):raise ValueError('Incomplete dual-control grid.')
    hashes={str(p):fingerprint(p) for p in {manifest,*[p for r in rows for p in (r['dry'],r['wet'])]}}
    a={hashes[str(r['dry'])] for r in rows if r['role']=='train'}
    b={hashes[str(r['wet'])] for r in rows if r['role']=='train'}
    if any(hashes[str(r['dry'])] in a or hashes[str(r['wet'])] in b for r in rows if r['role']=='validation'):
        raise ValueError('Validation audio must be independent of training.')
    return parameters,rows,hashes

def evaluate(model,pairs,output=None):
    result=[]
    model.eval()
    with torch.no_grad():
        for i,(row,pair) in enumerate(pairs):
            e=p=0.;frames=0
            with ExitStack() as stack:
                if output is not None:
                    d=output/f'validation_{i}';d.mkdir()
                    ref=stack.enter_context(sf.SoundFile(str(d/'reference.wav'),'w',RATE,1,format='WAV',subtype='FLOAT'))
                    pred=stack.enter_context(sf.SoundFile(str(d/'model.wav'),'w',RATE,1,format='WAV',subtype='FLOAT'))
                for start in range(0,pair.frames,4096):
                    x,y=pair.read(start,min(4096,pair.frames-start))
                    z=model(torch.from_numpy(x[None]),torch.tensor([row['controls']],dtype=torch.float32)).numpy()[0]
                    err=z.astype('float64')-y
                    e+=float(np.sum(err**2));p+=float(np.sum(y.astype('float64')**2));frames+=len(y)
                    if output is not None:ref.write(y);pred.write(z)
            if p<1e-10 or not math.isfinite(e+p):raise ValueError('Invalid validation signal.')
            result.append(dict(controls=list(row['controls']),esr=e/p,snr_db=-10*math.log10(max(e/p,1e-12)),frames=frames))
    return dict(worst=max(r['esr'] for r in result),mean=float(np.mean([r['esr'] for r in result])),per_capture=result)

def export(model):
    values=np.concatenate([t.detach().cpu().numpy().ravel() for t in model.state_dict().values()]).astype('<f4')
    if values.shape!=(417,) or not np.isfinite(values).all() or np.max(np.abs(values))>1000:raise ValueError('Invalid dual model.')
    return struct.pack('<8sIII',b'SILVERN1',9,RATE,417)+values.tobytes()

def train(capture,output,epochs=20,steps=32,batch=8,length=1024,threads=6,lr=.003,seed=2026,target_esr=.01,alignment_confirmed=False):
    if not alignment_confirmed:raise ValueError('Confirm authorization and verified alignment.')
    if not (1<=epochs<=200 and 1<=steps<=200 and 1<=batch<=16 and 128<=length<=4096 and 1<=threads<=16 and 0<lr<=.1 and 0<=seed<2**31 and 0<target_esr<=1):
        raise ValueError('Invalid training settings.')
    root=Path(capture).resolve();out=Path(output).resolve()
    params,rows,hashes=read_manifest(root)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(threads);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=DualMLP();opt=torch.optim.Adam(model.parameters(),lr=lr,foreach=False)
    history=[];best=None;weights=None
    with ExitStack() as stack:
        training=[];validation=[]
        for r in rows:
            pair=stack.enter_context(Pair(r['dry'],r['wet'],r['delay']))
            if pair.x0!=0 or pair.frames!=len(pair.x) or pair.frames<length:raise ValueError('Incomplete aligned capture.')
            (training if r['role']=='train' else validation).append((r,pair))
        for epoch in range(1,epochs+1):
            model.train()
            for _ in range(steps):
                xs=[];ys=[];cs=[]
                for i in rng.integers(len(training),size=batch):
                    r,pair=training[int(i)]
                    x,y=pair.read(int(rng.integers(0,pair.frames-length+1)),length)
                    xs.append(x);ys.append(y);cs.append(r['controls'])
                pred=model(torch.from_numpy(np.asarray(xs,dtype=np.float32)),torch.tensor(cs,dtype=torch.float32))
                loss=(pred-torch.from_numpy(np.asarray(ys,dtype=np.float32))).square().mean()
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss.')
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            metrics=evaluate(model,validation);history.append(dict(epoch=epoch,**metrics))
            if best is None or (metrics['worst'],metrics['mean'])<(best['worst'],best['mean']):
                best=dict(epoch=epoch,**metrics);weights={k:v.detach().clone() for k,v in model.state_dict().items()}
            print(json.dumps(history[-1],allow_nan=False),flush=True)
        model.load_state_dict(weights)
        metrics=evaluate(model,validation,out)
    if any(fingerprint(p)!=v for p,v in hashes.items()):raise RuntimeError('Capture changed during training.')
    accepted=metrics['worst']<=target_esr
    name='model.snm' if accepted else 'candidate_unvalidated.snm'
    with (out/name).open('xb') as f:f.write(export(model))
    report=dict(schema=1,classification='two_controls',selected_model='dual_mlp',selected_round=1,
        selected_epoch=best['epoch'],parameters=params,worst_validation_esr=metrics['worst'],
        mean_validation_esr=metrics['mean'],target_esr=target_esr,quality_target_met=accepted,
        exported_model=name,model_sha256=fingerprint(out/name),capture_fingerprints=hashes,
        history=history,validation=metrics,stop_reason='epoch_limit',
        limitations=['Fixed-setting grid only; time-varying controls not trained.',
                     'Mono 48 kHz short-memory MLP; no linked stereo or dynamics guarantee.',
                     'Selection on four held-out positions is not a final blind test.'])
    write_report(out/'refinement_report.json',report)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture');p.add_argument('output')
    for key,default in [('epochs',20),('steps',32),('batch',8),('length',1024),('threads',6),('seed',2026)]:p.add_argument('--'+key,type=int,default=default)
    p.add_argument('--lr',type=float,default=.003);p.add_argument('--target-esr',type=float,default=.01);p.add_argument('--alignment-confirmed',action='store_true')
    print(json.dumps(train(**vars(p.parse_args())),indent=2,allow_nan=False),flush=True)

if __name__=='__main__':main()
