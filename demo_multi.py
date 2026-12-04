"""Independent synthetic Drive/Output capture pairs; not a commercial plugin."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
import soundfile as sf


def generate(folder,seconds=2,rate=48000):
    if not 1<=seconds<=30 or rate not in (48000,96000,192000):
        raise ValueError('Invalid demo duration or rate.')
    out=Path(folder);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Use empty folder.')
    settings=[(c,'train') for c in product((0.,.5,1.),repeat=2)]
    settings += [((.25,.75),'validation'),((.75,.25),'validation'),((.375,.625),'test')]
    rows=[]
    for i,((drive,level),role) in enumerate(settings):
        rng=np.random.default_rng(2026+i)
        t=np.arange(seconds*rate)/rate
        x=np.clip((rng.normal(0,.24,len(t))+.14*np.sin(2*np.pi*(123+7*i)*t))
                  *(.65+.35*np.sin(2*np.pi*.4*t)**2),-.95,.95).astype('float32')
        y=((.35+.6*level)*np.tanh((1+3*drive)*x+.10*np.r_[0,x[:-1]])).astype('float32')
        dry=f'dry_{i}.wav';wet=f'wet_{i}.wav'
        sf.write(out/dry,x,rate,subtype='FLOAT');sf.write(out/wet,y,rate,subtype='FLOAT')
        rows.append(dict(values=[drive,level],role=role,dry=dry,wet=wet,delay=0))
    p=out/'captures.json'
    p.write_text(json.dumps(dict(controls=['Drive','Output'],sample_rate=rate,captures=rows),indent=2),encoding='utf-8')
    return p


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder')
    p.add_argument('--seconds',type=int,default=2)
    p.add_argument('--sample-rate',type=int,default=48000)
    a=p.parse_args();print(generate(a.folder,a.seconds,a.sample_rate))
