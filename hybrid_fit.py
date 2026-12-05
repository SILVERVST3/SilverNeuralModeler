"""Fixed MLP + causal post-FIR correction, selected against neural-only baseline."""
import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve
from capture_audio import RATE, render_model, measure, compare_reports, write_report
from auto_train import fixed_inputs, score, aligned_target
from fir_fit import fit, pair_audio, ORDERS
from project_generator import parse_model
from silver_audio import fingerprint
from compare_audio import compare

def combine(model,coefficients):
    h=np.asarray(coefficients,dtype='<f4')
    if len(model)!=1432 or struct.unpack_from('<8sIII',model)!=(b'SILVERN1',1,RATE,353):
        raise ValueError('Hybrid requires MLP model.')
    if h.shape!=(1024,) or not np.isfinite(h).all() or np.max(np.abs(h))>1000 or np.sum(np.abs(h))>256:
        raise ValueError('Invalid post-FIR correction.')
    return struct.pack('<8sIII',b'SILVERN1',8,RATE,1377)+model[20:]+h.tobytes()

def refine_hybrid(capture,output,epochs=20,steps=32,batch=8,length=1024,threads=6,
                  lr=.003,seed=2026,target_esr=.01,alignment_confirmed=False,
                  rounds=3,min_improvement=.02):
    from auto_refine import refine,snapshot
    from export_model import export_model
    if not alignment_confirmed:raise ValueError('Confirm authorization and reviewed alignment.')
    if not math.isfinite(target_esr) or not 0<target_esr<=1:raise ValueError('Invalid ESR target.')
    root=Path(capture).resolve();out=Path(output).resolve()
    if (root/'captures.json').exists():raise ValueError('Hybrid supports fixed settings only.')
    dry,wet,vd,vw,delay,val_delay,classification,ref=fixed_inputs(root)
    if classification not in ('nonlinear','nonlinear_colored'):
        raise ValueError('Hybrid requires a nonlinear fixed capture.')
    hashes=snapshot(root)
    out.mkdir(parents=True,exist_ok=False)
    base=out/'neural_baseline'
    baseline=refine(root,base,epochs=epochs,steps=steps,batch=batch,length=length,
                    threads=threads,lr=lr,seed=seed,target_esr=target_esr,
                    alignment_confirmed=True,rounds=rounds,min_improvement=min_improvement)
    # MLP is trained in every nonlinear round even when TCN wins.
    round_dir=base/f"round_{baseline['selected_round']}"
    checkpoint=round_dir/'mlp'/'best.pt'
    export_model(checkpoint,out/'base_mlp.snm')
    model,arch=parse_model(out/'base_mlp.snm')
    if arch!=1:raise ValueError('Expected MLP base.')
    render_model(checkpoint,dry,out/'training_mlp.wav',threads=threads)
    # Fit correction solely on training audio, never on the measurement WAV.
    _,y=pair_audio(dry,wet,delay)
    z,sr=sf.read(out/'training_mlp.wav',dtype='float32')
    if sr!=RATE or z.shape!=y.shape:raise ValueError('Invalid training prediction.')
    validation=round_dir/'mlp'/'measurement_model.wav'
    v,sr=sf.read(validation,dtype='float32')
    if sr!=RATE or v.ndim!=1:raise ValueError('Invalid measurement prediction.')
    aligned_target(vd,vw,val_delay,out/'reference.wav')
    best=float(baseline['worst_validation_esr'])
    selected=None;rows=[]
    for taps in ORDERS:
        print(f'Hybrid MLP + FIR {taps}',flush=True)
        try:
            h=fit(z,y,taps)
            pred=fftconvolve(v.astype('float64'),h.astype('float64'))[:len(v)]
            if not np.isfinite(pred).all() or np.max(np.abs(pred))>1024:raise ValueError('Invalid hybrid render.')
        except (ValueError,np.linalg.LinAlgError) as e:
            rows.append(dict(taps=taps,rejected=str(e)));continue
        folder=out/f'hybrid_{taps}';folder.mkdir()
        sf.write(folder/'model.wav',pred,RATE,subtype='FLOAT')
        metrics=score(vd,vw,folder/'model.wav',val_delay)
        mr=measure(vd,folder/'model.wav',root/'capture_manifest.json',delay=0)
        write_report(folder/'measurement_comparison.json',compare_reports(ref,mr))
        write_report(folder/'spectral_report.json',compare(out/'reference.wav',folder/'model.wav'))
        write_report(folder/'coefficients.json',h.tolist())
        row=dict(taps=taps,esr=metrics['esr'],snr_db=metrics['snr_db'])
        rows.append(row)
        if row['esr']<best:
            best=row['esr'];selected=(row,h)
    if snapshot(root)!=hashes:raise RuntimeError('Capture changed during hybrid fitting.')
    accepted=best<=target_esr
    name='model.snm' if accepted else 'candidate_unvalidated.snm'
    if selected:
        row,h=selected
        with (out/name).open('xb') as f:f.write(combine(model,h))
        result=dict(schema=1,classification=classification,selected_model='mlp_fir',selected_round=baseline['selected_round'],
                    selected_taps=row['taps'],worst_validation_esr=best,mean_validation_esr=best,
                    target_esr=target_esr,quality_target_met=accepted,exported_model=name,
                    capture_fingerprints=hashes,stop_reason='hybrid_selected')
    else:
        with (base/baseline['exported_model']).open('rb') as src,(out/name).open('xb') as dst:shutil.copyfileobj(src,dst)
        result=dict(baseline)
        for key in ('selected_checkpoint','selected_training_report'):
            if key in result:result[key]='neural_baseline/'+result[key]
        for row in result.get('history',[]):
            for key in ('report','spectral_report'):
                if key in row:row[key]='neural_baseline/'+row[key]
        result['stop_reason']='neural_baseline_retained'
    result.update(model_sha256=fingerprint(out/name),hybrid_candidates=rows,
                  baseline_esr=baseline['worst_validation_esr'],baseline_report='neural_baseline/refinement_report.json',
                  limitations=['Fixed 48 kHz mono MLP followed by causal FIR; no pre-EQ or recurrent hybrid yet.',
                               'Correction fitted on training predictions only; same selection audio used to rank candidates.',
                               'No guarantee of improved perceptual fidelity; independent final validation required.'])
    write_report(out/'refinement_report.json',result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture');p.add_argument('output')
    for key,default in [('epochs',20),('steps',32),('batch',8),('length',1024),('threads',6),('seed',2026),('rounds',3)]:
        p.add_argument('--'+key,type=int,default=default)
    p.add_argument('--lr',type=float,default=.003);p.add_argument('--target-esr',type=float,default=.01)
    p.add_argument('--min-improvement',type=float,default=.02)
    p.add_argument('--alignment-confirmed',action='store_true')
    print(json.dumps(refine_hybrid(**vars(p.parse_args())),indent=2,allow_nan=False),flush=True)

if __name__=='__main__':main()
