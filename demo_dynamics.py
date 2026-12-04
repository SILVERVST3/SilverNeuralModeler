"""Generate independent synthetic envelope-compressor captures (not hardware)."""
import argparse
from pathlib import Path
import numpy as np
import soundfile as sf

def generate(folder,seconds=10):
    if not 2<=seconds<=60:raise ValueError('Duration 2–60 seconds.')
    out=Path(folder);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Use an empty folder.')
    rate=48000
    for tag,seed in [('train',42),('validation',97)]:
        rng=np.random.default_rng(seed)
        n=seconds*rate;t=np.arange(n)/rate
        envelope=np.repeat(rng.uniform(.05,.9,size=(n+2399)//2400),2400)[:n]
        x=(envelope*(.6*np.sin(2*np.pi*(173+seed)*t)+.4*rng.uniform(-1,1,n))).astype('float32')
        y=np.empty_like(x);level=0.
        attack=np.exp(-1/(.005*rate));release=np.exp(-1/(.06*rate))
        for i,s in enumerate(x):
            a=attack if abs(s)>level else release
            level=a*level+(1-a)*abs(s)
            gain=min(1.,(.18/max(level,1e-8))**.65)
            y[i]=s*gain
        sf.write(out/(tag+'_dry.wav'),x,rate,subtype='FLOAT')
        sf.write(out/(tag+'_wet.wav'),y,rate,subtype='FLOAT')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder')
    p.add_argument('--seconds',type=int,default=10);a=p.parse_args();print(generate(a.folder,a.seconds))
