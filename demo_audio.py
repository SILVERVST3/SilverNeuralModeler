"""Generate reproducible broadband test audio and a delayed synthetic saturation target."""
import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import lfilter


def generate(folder, seconds=10, delay=137):
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    n = int(seconds*48000)
    t = np.arange(n)/48000
    x = lfilter([.4,.15], [1,-.35], rng.normal(0,.35,n))
    x += .15*np.sin(2*np.pi*137*t) + .08*np.sin(2*np.pi*997*t)
    x *= .55+.45*np.sin(2*np.pi*.37*t)**2
    x = np.clip(x,-.95,.95).astype('float32')
    y = (.7*np.tanh(2*x+.35*np.r_[0,x[:-1]])).astype('float32')
    y = np.r_[np.zeros(delay,dtype='float32'),y]
    sf.write(out/'input.wav',x,48000,subtype='FLOAT')
    sf.write(out/'target.wav',y,48000,subtype='FLOAT')
    return out/'input.wav',out/'target.wav'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='demo')
    args=p.parse_args()
    generate(args.output)
    print('Demo generated:',args.output)
