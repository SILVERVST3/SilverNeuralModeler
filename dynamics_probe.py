"""Offline dynamics measurements on aligned WAVs using a stepped magnitude probe.

Times are 63.2% of measured gain excursion in dB, not detector time constants.
No numerical alignment or normalization is performed: use identical probe and
verified latency-compensated captures. A square-polarity carrier is deliberate
for constant absolute magnitude, not a music fidelity or aliasing test.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from train_advanced_dynamics import render
from demo_advanced_dynamics import compressor

RATE=48000
LEVELS=(-36,-30,-24,-18,-12,-6)
HOLD=2*RATE
LOW=-36
HIGH=-6


def signal():
    levels=list(LEVELS)+[LOW,HIGH,LOW]
    amp=np.repeat(10**(np.asarray(levels,dtype=np.float64)/20),HOLD)
    polarity=np.where(np.arange(len(amp))%48<24,1.,-1.)
    return (amp*polarity).astype(np.float32)


def read(path):
    with sf.SoundFile(str(path)) as f:
        if f.samplerate!=RATE or f.channels!=1 or f.format not in ('WAV','WAVEX','RF64'):
            raise ValueError('Expected mono WAV 48 kHz.')
        if len(f)!=len(LEVELS)*HOLD+3*HOLD:raise ValueError('Unexpected probe length.')
        x=f.read(dtype='float32')
    if not np.isfinite(x).all():raise ValueError('Nonfinite probe audio.')
    return x


def crossing(gain,start,before,after):
    # First crossing of smoothed gain through 63.2% of measured excursion.
    # A nearly flat or absent crossing cannot support a time estimate.
    delta=after-before
    if abs(delta)<.5:return None
    target=before+.6321205588*delta
    hit=np.flatnonzero((gain[start:start+HOLD]-target)*np.sign(delta)>=0)
    return float(1000*hit[0]/RATE) if len(hit) else None


def measure(y):
    x=signal();y=np.asarray(y,dtype=np.float64)
    if y.shape!=x.shape or not np.isfinite(y).all():raise ValueError('Invalid aligned output.')
    # 1 ms causal mean magnitude ratio; floor for silent outputs.
    ratio=np.abs(y)/np.abs(x)
    width=48
    sums=np.concatenate(([0.],np.cumsum(ratio,dtype=np.float64)))
    avg=(sums[width:]-sums[:-width])/width
    gain=20*np.log10(np.maximum(np.r_[np.full(width-1,avg[0]),avg],1e-8))
    steady=[float(np.median(gain[(i+1)*HOLD-RATE//4:(i+1)*HOLD]))
            for i in range(len(LEVELS)+3)]
    a=len(LEVELS)+1;r=a+1
    return dict(curve=[dict(input_dbfs_peak=l,gain_db=g,output_dbfs_peak=l+g)
                       for l,g in zip(LEVELS,steady)],
                attack_ms=crossing(gain,a*HOLD,steady[a-1],steady[a]),
                release_ms=crossing(gain,r*HOLD,steady[r-1],steady[r]),
                attack_excursion_db=steady[a]-steady[a-1],
                release_excursion_db=steady[r]-steady[r-1],
                window_ms=1,criterion='first 63.2% crossing of measured dB gain excursion')


def compare(reference,prediction):
    a=measure(reference);b=measure(prediction)
    def diff(key):
        return None if a[key] is None or b[key] is None else b[key]-a[key]
    errors=[q['gain_db']-p['gain_db'] for p,q in zip(a['curve'],b['curve'])]
    return dict(reference=a,model=b,curve_mae_db=float(np.mean(np.abs(errors))),
                curve_max_error_db=float(np.max(np.abs(errors))),
                attack_error_ms=diff('attack_ms'),release_error_ms=diff('release_ms'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    g=sub.add_parser('generate');g.add_argument('output')
    c=sub.add_parser('compare');c.add_argument('reference');c.add_argument('prediction');c.add_argument('--output',required=True)
    d=sub.add_parser('demo');d.add_argument('checkpoint');d.add_argument('folder');d.add_argument('--values',type=float,nargs=4,required=True)
    a=p.parse_args()
    if a.command=='generate':
        if Path(a.output).exists():raise FileExistsError('Choose new output.')
        sf.write(a.output,signal(),RATE,subtype='FLOAT')
        return
    if a.command=='compare':
        report=compare(read(a.reference),read(a.prediction));out=Path(a.output)
    else:
        from train_multi import vector
        v=vector(a.values,4)
        folder=Path(a.folder);folder.mkdir(parents=True,exist_ok=True)
        if any(folder.iterdir()):raise FileExistsError('Choose empty folder.')
        x=signal();ref=compressor(x,v)
        dry=folder/'probe.wav';sf.write(dry,x,RATE,subtype='FLOAT')
        sf.write(folder/'reference.wav',ref,RATE,subtype='FLOAT')
        pred=folder/'prediction.wav';render(a.checkpoint,dry,pred,list(v))
        report=compare(ref,read(pred));out=folder/'probe_report.json'
        report['reference_type']='synthetic compressor, controls ordered Threshold Ratio Attack Release'
    with out.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
