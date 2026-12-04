"""Synthetic causal FIR + saturation calibration and independent audio."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import firwin,lfilter

RATE=48000


def generate(folder,seconds=2):
    if type(seconds) is not int or not 1<=seconds<=30:
        raise ValueError('Duration 1–30 seconds.')
    out=Path(folder);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Use empty folder.')
    # A causal band-shaping FIR with instantaneous path, followed by soft clipping.
    h=.65*firwin(65,.22);h[0]+=.5
    obj=dict(sample_rate=RATE,captures=[])
    for i,role in enumerate(('calibration','train','validation','test')):
        rng=np.random.default_rng(2026+i)
        t=np.arange(seconds*RATE)/RATE
        if role=='calibration':
            x=rng.uniform(-.008,.008,len(t))
        else:
            x=np.clip(.65*np.sin(2*np.pi*(193+i*47)*t)+.35*rng.normal(size=len(t)),-1,1)
            x*=.55+.45*np.sin(2*np.pi*.7*t)**2
        x=x.astype(np.float32)
        z=lfilter(h,[1.],x)
        y=(np.tanh(2*z)/2).astype(np.float32)
        dry=role+'_dry.wav';wet=role+'_wet.wav'
        sf.write(out/dry,x,RATE,subtype='FLOAT');sf.write(out/wet,y,RATE,subtype='FLOAT')
        obj['captures'].append(dict(role=role,dry=dry,wet=wet,delay=0))
    p=out/'captures.json';p.write_text(json.dumps(obj,indent=2),encoding='utf-8')
    return p


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder');p.add_argument('--seconds',type=int,default=2)
    a=p.parse_args();print(generate(a.folder,a.seconds))
