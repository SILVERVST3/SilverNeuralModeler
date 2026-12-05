"""Stable low-order IIR identification from fixed aligned linear captures."""
import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import numpy as np
import soundfile as sf
from scipy.signal import tf2sos, sosfilt, sosfreqz
from capture_audio import RATE, measure, compare_reports, write_report
from auto_train import fixed_inputs, score, aligned_target
from fir_fit import pair_audio, fit_capture as fit_fir
from silver_audio import fingerprint
from compare_audio import compare

ORDERS=(1,2,4,6)
SECTIONS=3
POLE_LIMIT=.9999

def validate_coefficients(weights):
    w=np.asarray(weights,dtype=np.float64).reshape(SECTIONS,5)
    if not np.isfinite(w).all() or np.max(np.abs(w))>1000:
        raise ValueError('Invalid IIR coefficients.')
    # Jury criterion after scaling poles by POLE_LIMIT, matching C++ decoder.
    a=w[:,3]/POLE_LIMIT;b=w[:,4]/POLE_LIMIT**2
    if np.any(np.abs(b)>=1) or np.any(1+a+b<=0) or np.any(1-a+b<=0):
        raise ValueError('IIR poles outside stability margin.')
    return np.column_stack((w[:,:3],np.ones(SECTIONS),w[:,3:]))

def fit(x,y,order):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if order not in ORDERS or x.ndim!=1 or x.shape!=y.shape or len(x)<4096 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid IIR training pair.')
    if np.mean(x*x)<1e-10:raise ValueError('Silent training signal.')
    # Equation-error identification on deterministic, bounded samples.
    # Final selection uses free-running output error, never teacher-forced error.
    n=np.linspace(order,len(x)-1,min(100000,len(x)-order),dtype=np.int64)
    A=np.column_stack([x[n-k] for k in range(order+1)]+[-y[n-k] for k in range(1,order+1)])
    scale=np.linalg.norm(A,axis=0)
    scale=np.maximum(scale,1e-12)
    coeff=np.linalg.lstsq(A/scale,y[n],rcond=1e-8)[0]/scale
    a=np.r_[1.,coeff[order+1:]]
    b=coeff[:order+1]
    if not np.isfinite(coeff).all() or np.max(np.abs(np.roots(a)))>=POLE_LIMIT:
        raise ValueError('Estimated denominator is not stable.')
    # Use ZPK conversion with the same numerator/denominator polynomial lengths;
    # leading numerator zeros need explicit delay, which is outside this model.
    if abs(b[0])<1e-9:raise ValueError('Leading numerator near zero; use FIR.')
    sos=tf2sos(b,a,pairing='nearest')
    weights=np.tile(np.array([1,0,0,0,0],dtype='<f4'),(SECTIONS,1))
    weights[:len(sos)]=sos[:,[0,1,2,4,5]]
    sos=validate_coefficients(weights)
    _,response=sosfreqz(sos,worN=16384)
    if not np.isfinite(response).all() or np.max(np.abs(response))>256:
        raise ValueError('Excessive estimated response gain.')
    return weights.ravel()

def fit_capture(capture,output,target_esr=.01,alignment_confirmed=False):
    if not alignment_confirmed:raise ValueError('Confirm authorization and reviewed alignment.')
    if not math.isfinite(target_esr) or not 0<target_esr<=1:raise ValueError('Invalid ESR target.')
    root=Path(capture).resolve();out=Path(output).resolve()
    if (root/'captures.json').exists():raise ValueError('IIR identification requires fixed settings.')
    dry,wet,vd,vw,delay,val_delay,classification,ref=fixed_inputs(root)
    if classification not in ('linear_flat','linear_colored'):raise ValueError('Requires a linear Auto Analyzer classification.')
    paths=[dry,wet,vd,vw,root/'capture_run.json',root/'capture_manifest.json',root/'measurement_report.json',root/'analysis'/'analyzer_report.json']
    hashes={str(p):fingerprint(p) for p in paths}
    if hashes[str(dry)]==hashes[str(vd)]:raise ValueError('Training and validation inputs must differ.')
    x,y=pair_audio(dry,wet,delay);v,_=pair_audio(vd,vw,val_delay)
    out.mkdir(parents=True,exist_ok=False)
    aligned_target(vd,vw,val_delay,out/'reference.wav')
    rows=[];best=None;chosen=None
    for order in ORDERS:
        print(f'IIR candidate: order {order}',flush=True)
        try:
            weights=fit(x,y,order)
            sos=validate_coefficients(weights)
            pred=sosfilt(sos,v.astype('float64'))
            if not np.isfinite(pred).all() or np.max(np.abs(pred))>1024:raise ValueError('Invalid IIR render.')
        except (ValueError,np.linalg.LinAlgError) as e:
            rows.append(dict(order=order,rejected=str(e)));continue
        folder=out/f'iir_{order}';folder.mkdir()
        sf.write(folder/'model.wav',pred,RATE,subtype='FLOAT')
        metrics=score(vd,vw,folder/'model.wav',val_delay)
        mr=measure(vd,folder/'model.wav',root/'capture_manifest.json',delay=0)
        write_report(folder/'measurement_comparison.json',compare_reports(ref,mr))
        write_report(folder/'spectral_report.json',compare(out/'reference.wav',folder/'model.wav'))
        hz,response=sosfreqz(sos,worN=np.geomspace(20,20000,180),fs=RATE)
        write_report(folder/'response.json',[dict(hz=float(f),gain_db=float(20*np.log10(max(abs(z),1e-12))),phase_rad=float(p))
            for f,z,p in zip(hz,response,np.unwrap(np.angle(response)))])
        row=dict(order=order,esr=metrics['esr'],snr_db=metrics['snr_db'])
        rows.append(row)
        if best is None or (row['esr'],order)<(best['esr'],best['order']):best=row;chosen=weights
    fallback=None
    if best is None or best['esr']>target_esr:
        print('IIR target not met; testing FIR fallback.',flush=True)
        try:
            fallback=fit_fir(root,out/'fir_fallback',target_esr,True)
        except (ValueError,np.linalg.LinAlgError) as e:
            if best is None:raise RuntimeError('No usable IIR or FIR candidate.') from e
            rows.append(dict(fir_fallback_rejected=str(e)))
    if any(fingerprint(p)!=h for p,h in hashes.items()):raise RuntimeError('Capture changed during IIR identification.')
    if fallback is not None and (best is None or fallback['worst_validation_esr']<best['esr']):
        result=dict(fallback)
        name=result['exported_model']
        with (out/'fir_fallback'/name).open('rb') as src,(out/name).open('xb') as dst:shutil.copyfileobj(src,dst)
        result['coefficients']='fir_fallback/'+result['coefficients']
        result['iir_candidates']=rows
        result['selected_family']='fir_fallback'
        result['fallback_report']='fir_fallback/refinement_report.json'
    else:
        if best is None:raise RuntimeError('No stable IIR candidate.')
        accepted=best['esr']<=target_esr
        name='model.snm' if accepted else 'candidate_unvalidated.snm'
        with (out/name).open('xb') as f:f.write(struct.pack('<8sIII',b'SILVERN1',7,RATE,15)+chosen.tobytes())
        write_report(out/'iir_coefficients.json',dict(sample_rate=RATE,order=best['order'],sections=validate_coefficients(chosen).tolist()))
        result=dict(schema=1,classification=classification,selected_model='iir6',selected_round=1,
            selected_family='iir',selected_order=best['order'],worst_validation_esr=best['esr'],
            mean_validation_esr=best['esr'],target_esr=target_esr,quality_target_met=accepted,
            exported_model=name,model_sha256=fingerprint(out/name),capture_fingerprints=hashes,
            coefficients='iir_coefficients.json',iir_candidates=rows,
            stop_reason='target_met' if accepted else 'iir_order_limit',
            limitations=['Fixed causal IIR, maximum order six, 48 kHz model.',
                         'Equation-error fitting is heuristic and can be biased by noise.',
                         'Free-running validation is for selection, not independent final certification.',
                         'No learned delay, dynamic, nonlinear or linked stereo modeling.'])
        if fallback is not None:result['fallback_report']='fir_fallback/refinement_report.json'
    write_report(out/'refinement_report.json',result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture');p.add_argument('output');p.add_argument('--target-esr',type=float,default=.01)
    p.add_argument('--alignment-confirmed',action='store_true')
    print(json.dumps(fit_capture(**vars(p.parse_args())),indent=2,allow_nan=False),flush=True)

if __name__=='__main__':main()
