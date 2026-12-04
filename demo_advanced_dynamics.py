"""Synthetic four-control envelope compressor. Not a captured commercial device."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
import soundfile as sf

RATE=48000
NAMES=['Threshold','Ratio','Attack','Release']


def settings(c):
    t,r,a,b=c
    return -30+18*t,2+8*r,.001*20**a,.03*10**b


def compressor(x,c):
    threshold,ratio,attack,release=settings(c)
    aa=np.exp(-1/(attack*RATE)); ar=np.exp(-1/(release*RATE))
    level=0.;y=np.empty_like(x)
    threshold_amp=10**(threshold/20)
    for i,s in enumerate(x):
        v=abs(float(s));k=aa if v>level else ar
        level=k*level+(1-k)*v
        gain=min(1.,(threshold_amp/max(level,1e-12))**(1-1/ratio))
        y[i]=s*gain
    return y


def generate(folder,seconds=4):
    if type(seconds) is not int or not 2<=seconds<=60:raise ValueError('Duration 2–60 seconds.')
    out=Path(folder);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Use empty folder.')
    rows=[(v,'train') for v in product((0.,1.),repeat=4)]
    rows += [((.5,.5,.5,.5),'train'),((.25,.75,.25,.75),'validation'),
             ((.75,.25,.75,.25),'validation'),((.375,.625,.625,.375),'test')]
    captures=[]
    for i,(v,role) in enumerate(rows):
        rng=np.random.default_rng(2026+i)
        n=seconds*RATE;t=np.arange(n)/RATE
        # Alternating loud/quiet segments and silence exercise release and attack.
        amplitudes=np.array([.08,.8,.12,.65,0.,.4,.09,.9])
        env=amplitudes[(np.arange(n)//(RATE//4)+i)%len(amplitudes)]
        x=(env*(.65*np.sin(2*np.pi*(173+i*7)*t)+.35*rng.uniform(-1,1,n))).astype('float32')
        y=compressor(x,v)
        dry=f'dry_{i}.wav';wet=f'wet_{i}.wav'
        sf.write(out/dry,x,RATE,subtype='FLOAT');sf.write(out/wet,y,RATE,subtype='FLOAT')
        captures.append(dict(values=list(v),role=role,dry=dry,wet=wet,delay=0))
    p=out/'captures.json'
    p.write_text(json.dumps(dict(controls=NAMES,sample_rate=RATE,captures=captures),indent=2),encoding='utf-8')
    return p


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder');p.add_argument('--seconds',type=int,default=4)
    a=p.parse_args();print(generate(a.folder,a.seconds))
