"""Generate a synthetic parametric saturation dataset with independent validation audio."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import lfilter

def generate(folder,seconds=4):
    if not 1<=seconds<=60:raise ValueError('Duration must be 1–60 seconds.')
    out=Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Use an empty folder.')
    rows=[]
    for i,d in enumerate((0.,.25,.5,.75,1.,.375,.875)):
        rng=np.random.default_rng(2026+i)
        n=seconds*48000
        x=lfilter([.6,.2],[1,-.2],rng.normal(0,.35,n))
        t=np.arange(n)/48000
        x=np.clip((x+.12*np.sin(2*np.pi*(173+i*7)*t))*(.5+.5*np.sin(2*np.pi*.4*t)**2),-.95,.95).astype('float32')
        y=(.7*np.tanh((1+4*d)*x+.18*np.r_[0,x[:-1]])).astype('float32')
        dry=f'dry_{i}.wav';wet=f'wet_{i}.wav'
        sf.write(out/dry,x,48000,subtype='FLOAT')
        sf.write(out/wet,y,48000,subtype='FLOAT')
        rows.append(dict(drive=d,role='train' if i<5 else 'validation',dry=dry,wet=wet,delay=0))
    manifest=out/'captures.json'
    manifest.write_text(json.dumps(dict(captures=rows),indent=2),encoding='utf-8')
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder');p.add_argument('--seconds',type=int,default=4)
    a=p.parse_args();print(generate(a.folder,a.seconds))
