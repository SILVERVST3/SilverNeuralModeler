"""Identify a fixed causal FIR from an authorized linear capture, validate and export."""
import argparse
import json
import math
from pathlib import Path
import struct
import numpy as np
import soundfile as sf
from scipy.linalg import solve_toeplitz
from scipy.signal import correlate, fftconvolve, freqz
from capture_audio import RATE, measure, compare_reports, write_report
from auto_train import fixed_inputs, score, aligned_target
from silver_audio import Pair, fingerprint
from compare_audio import compare

TAPS=1024
ORDERS=(128,512,1024)

def fit(x,y,length=TAPS,ridge=1e-7):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if x.ndim!=1 or y.shape!=x.shape or len(x)<length*4 or length not in ORDERS or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid aligned FIR training data.')
    if not math.isfinite(ridge) or not 1e-10<=ridge<=.1:raise ValueError('Invalid regularization.')
    n=len(x)
    r=correlate(x,x,method='fft')[n-1:n-1+length].copy()
    q=correlate(y,x,method='fft')[n-1:n-1+length]
    if r[0]/n<1e-10:raise ValueError('Silent training source.')
    regularization=r[0]*ridge
    r[0]+=regularization
    h=solve_toeplitz((r,r),q,check_finite=True)
    # Finite-record normal matrix differs from the Toeplitz approximation
    # near the end of the recording. Refine with the exact residual gradient.
    for _ in range(2):
        residual=y-fftconvolve(x,h)[:n]
        gradient=correlate(residual,x,method='fft')[n-1:n-1+length]-regularization*h
        candidate=h+solve_toeplitz((r,r),gradient,check_finite=True)
        old=np.dot(residual,residual)+regularization*np.dot(h,h)
        error=y-fftconvolve(x,candidate)[:n]
        new=np.dot(error,error)+regularization*np.dot(candidate,candidate)
        if not np.isfinite(new) or new>=old:break
        h=candidate
    if not np.isfinite(h).all() or np.max(np.abs(h))>1000 or np.sum(np.abs(h))>256:
        raise ValueError('Unstable or excessively large FIR coefficients.')
    return np.pad(h,(0,TAPS-length)).astype('<f4')

def pair_audio(dry,wet,delay):
    with Pair(dry,wet,delay) as pair:
        if pair.x0!=0 or pair.frames!=len(pair.x) or pair.frames>180*RATE:
            raise ValueError('Incomplete or oversized aligned FIR capture.')
        return pair.read(0,pair.frames,context=0)

def fit_capture(capture,output,target_esr=.01,alignment_confirmed=False):
    if not alignment_confirmed:raise ValueError('Confirm authorization and reviewed alignment.')
    if not math.isfinite(target_esr) or not 0<target_esr<=1:raise ValueError('Invalid ESR target.')
    root=Path(capture).resolve();out=Path(output).resolve()
    if (root/'captures.json').exists():raise ValueError('FIR identification supports fixed settings only.')
    dry,wet,vd,vw,delay,val_delay,classification,ref=fixed_inputs(root)
    if classification not in ('linear_flat','linear_colored'):
        raise ValueError('Requires a linear classification from Auto Analyzer.')
    paths=[dry,wet,vd,vw,root/'capture_run.json',root/'capture_manifest.json',root/'measurement_report.json',root/'analysis'/'analyzer_report.json']
    hashes={str(p):fingerprint(p) for p in paths}
    if hashes[str(dry)]==hashes[str(vd)]:raise ValueError('Training and validation inputs must differ.')
    x,y=pair_audio(dry,wet,delay)
    v,_=pair_audio(vd,vw,val_delay)
    out.mkdir(parents=True,exist_ok=False)
    aligned_target(vd,vw,val_delay,out/'reference.wav')
    candidates=[];best=None;chosen=None
    for length in ORDERS:
        print(f'FIR candidate: {length} taps',flush=True)
        h=fit(x,y,length)
        folder=out/f'fir_{length}';folder.mkdir()
        pred=fftconvolve(v.astype('float64'),h.astype('float64'))[:len(v)]
        if not np.isfinite(pred).all():raise ValueError('Invalid FIR render.')
        sf.write(folder/'model.wav',pred,RATE,subtype='FLOAT')
        metrics=score(vd,vw,folder/'model.wav',val_delay)
        mr=measure(vd,folder/'model.wav',root/'capture_manifest.json',delay=0)
        write_report(folder/'measurement_comparison.json',compare_reports(ref,mr))
        write_report(folder/'spectral_report.json',compare(out/'reference.wav',folder/'model.wav'))
        # Complex response preserves estimated phase, not just magnitude.
        hz,response=freqz(h,worN=np.geomspace(20,20000,180),fs=RATE)
        write_report(folder/'response.json',[dict(hz=float(f),gain_db=float(20*np.log10(max(abs(z),1e-12))),phase_rad=float(p))
            for f,z,p in zip(hz,response,np.unwrap(np.angle(response)))])
        row=dict(taps=length,esr=metrics['esr'],snr_db=metrics['snr_db'],rms_delta_db=metrics['rms_delta_db'])
        candidates.append(row)
        if best is None or (row['esr'],length)<(best['esr'],best['taps']):best=row;chosen=h
    if any(fingerprint(p)!=digest for p,digest in hashes.items()):
        raise RuntimeError('Capture changed during FIR fit.')
    accepted=best['esr']<=target_esr
    name='model.snm' if accepted else 'candidate_unvalidated.snm'
    with (out/name).open('xb') as f:
        f.write(struct.pack('<8sIII',b'SILVERN1',6,RATE,TAPS)+chosen.tobytes())
    coeff=out/'fir_coefficients.json'
    write_report(coeff,dict(sample_rate=RATE,active_taps=best['taps'],coefficients=chosen.tolist()))
    result=dict(schema=1,classification=classification,selected_model='fir1024',selected_round=1,
        worst_validation_esr=best['esr'],mean_validation_esr=best['esr'],target_esr=target_esr,
        quality_target_met=accepted,exported_model=name,model_sha256=fingerprint(out/name),
        capture_fingerprints=hashes,selected_taps=best['taps'],candidates=candidates,
        coefficients=coeff.name,stop_reason='target_met' if accepted else 'fir_order_limit',
        limitations=['Causal fixed FIR at 48 kHz, up to 1024 taps; not an IIR reconstruction.',
                     'Only one fixed setting, no nonlinear/dynamic/stereo interaction.',
                     'Declared latency removed from target, not reproduced as additional delay.',
                     'Selection on measurement WAV, independent final test still required.',
                     'Phase estimate is derived from the fitted impulse response, not guaranteed exact.'])
    write_report(out/'refinement_report.json',result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture');p.add_argument('output')
    p.add_argument('--target-esr',type=float,default=.01)
    p.add_argument('--alignment-confirmed',action='store_true')
    print(json.dumps(fit_capture(**vars(p.parse_args())),indent=2,allow_nan=False),flush=True)

if __name__=='__main__':main()
