"""Create an RMS-matched copy for listening comparisons; preserve raw metrics."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf

def match(reference, prediction, output, block=65536):
    paths=[Path(p).resolve() for p in (reference,prediction,output)]
    if len(set(paths))!=3 or paths[2].exists():
        raise FileExistsError('Choose a new output path distinct from both inputs.')
    if not 1<=block<=1048576:raise ValueError('Invalid block size.')
    a2=b2=cross=peak=0.;count=0
    with sf.SoundFile(str(paths[0])) as a, sf.SoundFile(str(paths[1])) as b:
        if a.channels!=b.channels or a.channels not in (1,2) or a.samplerate!=b.samplerate or len(a)!=len(b) or not len(a):
            raise ValueError('Aligned mono/stereo files with equal length and sample rate required.')
        while True:
            x=a.read(block,dtype='float64',always_2d=True)
            y=b.read(block,dtype='float64',always_2d=True)
            if not len(x):break
            if not (np.isfinite(x).all() and np.isfinite(y).all()):raise ValueError('Nonfinite audio.')
            a2+=float(np.sum(x*x));b2+=float(np.sum(y*y));cross+=float(np.sum(x*y))
            peak=max(peak,float(np.max(np.abs(y))));count+=x.size
        if min(a2,b2)/count<=1e-10:raise ValueError('Reference or model is too quiet to match.')
        requested=math.sqrt(a2/b2)
        gain=float(np.clip(requested,10**(-12/20),10**(12/20)))
        b.seek(0)
        # Exclusive file creation; retain float headroom and never clip the original.
        with paths[2].open('xb') as raw:
            try:
                with sf.SoundFile(raw,mode='w',samplerate=b.samplerate,channels=b.channels,format='WAV',subtype='FLOAT') as dst:
                    while True:
                        y=b.read(block,dtype='float64',always_2d=True)
                        if not len(y):break
                        dst.write(y*gain)
            except Exception:
                raw.close();paths[2].unlink(missing_ok=True);raise
    return dict(gain_db=20*math.log10(gain),requested_gain_db=20*math.log10(requested),
                bounded=bool(gain!=requested),reference_rms_dbfs=10*math.log10(a2/count),
                original_rms_dbfs=10*math.log10(b2/count),
                matched_rms_dbfs=10*math.log10(b2*gain*gain/count),
                raw_esr=max(0.,(a2+b2-2*cross)/a2),
                matched_esr=max(0.,(a2+gain*gain*b2-2*gain*cross)/a2),
                matched_peak_dbfs=20*math.log10(max(peak*gain,1e-20)),
                exceeds_full_scale=bool(peak*gain>1.))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference');p.add_argument('prediction');p.add_argument('output')
    a=p.parse_args()
    print(json.dumps(match(a.reference,a.prediction,a.output),indent=2,allow_nan=False),flush=True)

if __name__=='__main__':main()
