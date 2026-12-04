"""Compare aligned validation WAVs by error, level and averaged power spectrum."""
import argparse
import json
import math
import numpy as np
import soundfile as sf


def compare(target, prediction, block=4096):
    with sf.SoundFile(str(target)) as a, sf.SoundFile(str(prediction)) as b:
        if a.channels!=1 or b.channels!=1 or a.samplerate!=b.samplerate or len(a)!=len(b) or len(a)<block:
            raise ValueError('Equal-length mono files with equal sample rates required; at least one full block.')
        rate=a.samplerate
        window=np.hanning(block)
        sa=np.zeros(block//2+1)
        sb=np.zeros_like(sa)
        aa=bb=ee=0.
        count=0
        while True:
            x=a.read(block,dtype='float64')
            y=b.read(block,dtype='float64')
            if not len(x):
                break
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError('Nonfinite audio')
            aa+=float(x@x); bb+=float(y@y); ee+=float((x-y)@(x-y)); count+=len(x)
            if len(x)==block:
                sa+=np.abs(np.fft.rfft(x*window))**2
                sb+=np.abs(np.fft.rfft(y*window))**2
        if aa<=1e-12:
            raise ValueError('Silent reference')
        freq=np.fft.rfftfreq(block,1/rate)
        bands={}
        for lo,hi in [(20,60),(60,250),(250,500),(500,2000),(2000,5000),(5000,10000),(10000,20000)]:
            mask=(freq>=lo)&(freq<hi)
            p=float(sa[mask].sum()); q=float(sb[mask].sum())
            bands[f'{lo}-{hi} Hz']=10*math.log10(max(q,1e-20)/p) if p>1e-12 else None
        return dict(frames=count,esr=ee/aa,snr_db=-10*math.log10(max(ee/aa,1e-12)),
                    target_rms_dbfs=10*math.log10(aa/count),
                    model_rms_dbfs=10*math.log10(max(bb/count,1e-20)),band_delta_db=bands)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('target'); p.add_argument('prediction'); p.add_argument('--output',default='comparison.json')
    a=p.parse_args()
    report=compare(a.target,a.prediction)
    with open(a.output,'w',encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))
