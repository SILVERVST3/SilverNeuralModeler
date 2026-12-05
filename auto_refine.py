"""Bounded automatic retraining, spectral diagnostics and best-round preservation."""
import argparse
import json
import math
from pathlib import Path
import shutil
from capture_audio import write_report
from compare_audio import compare
from silver_audio import fingerprint
from auto_train import run as train, fixed_inputs
from train_parametric import read_manifest

def snapshot(root):
    if (root/'captures.json').is_file():
        manifest=root/'captures.json'
        rows=read_manifest(manifest)
        paths={manifest,*[p for row in rows for p in (row['dry'],row['wet'])]}
    else:
        dry,wet,vd,vw,*_=fixed_inputs(root)
        paths={dry,wet,vd,vw,root/'capture_manifest.json',root/'capture_run.json',root/'measurement_report.json'}
        analyzer=root/'analysis'/'analyzer_report.json'
        if analyzer.is_file():paths.add(analyzer)
    return {str(p):fingerprint(p) for p in sorted(paths)}

def diagnostics(folder,report):
    if report['classification']=='single_control':
        pairs=[(p/'reference.wav',p/'model.wav',p.name) for p in sorted(folder.glob('validation_*')) if p.is_dir()]
    else:
        pairs=[(folder/'reference.wav',folder/report['selected']['model']/'measurement_model.wav','measurement')]
    if not pairs:raise ValueError('Missing validation audio.')
    rows=[]
    for a,b,label in pairs:
        result=compare(a,b)
        result['capture']=label
        rows.append(result)
    return rows

def rank(report):
    worst=float(report['worst_validation_esr'])
    mean=float(report['selected']['validation']['esr'])
    if not all(math.isfinite(x) and x>=0 for x in (worst,mean)):
        raise ValueError('Invalid validation score.')
    return worst,mean

def refine(capture,output,epochs=20,steps=32,batch=8,length=1024,threads=6,
           lr=.003,seed=2026,target_esr=.01,alignment_confirmed=False,
           rounds=3,min_improvement=.02,prefer_fir=False,prefer_linear_dsp=False,prefer_hybrid=False):
    if not alignment_confirmed:raise ValueError('Confirm authorization and alignment before refinement.')
    if not (1<=rounds<=3 and 1<=epochs<=200 and 1<=steps<=200 and 1<=batch<=16
            and 128<=length<=4096 and 1<=threads<=16 and 0<lr<=.1
            and 0<=seed<=2**31-3 and math.isfinite(target_esr) and 0<target_esr<=1
            and math.isfinite(min_improvement) and 0<=min_improvement<=.5):
        raise ValueError('Invalid refinement settings.')
    root=Path(capture).resolve();out=Path(output).resolve()
    if not root.is_dir():raise ValueError('Select a completed capture folder.')
    if (root/'multi_captures.json').is_file():
        from train_multi import train as train_dual
        return train_dual(root,out,epochs,steps,batch,length,threads,lr,seed,target_esr,alignment_confirmed)
    if prefer_linear_dsp and not (root/'captures.json').is_file():
        if fixed_inputs(root)[6] in ('linear_flat','linear_colored'):
            from iir_fit import fit_capture
            return fit_capture(root,out,target_esr,alignment_confirmed)
    if prefer_fir and not (root/'captures.json').is_file():
        if fixed_inputs(root)[6] in ('linear_flat','linear_colored'):
            from fir_fit import fit_capture
            return fit_capture(root,out,target_esr,alignment_confirmed)
    if prefer_hybrid and not (root/'captures.json').is_file():
        if fixed_inputs(root)[6] in ('nonlinear','nonlinear_colored'):
            from hybrid_fit import refine_hybrid
            return refine_hybrid(root,out,epochs,steps,batch,length,threads,lr,seed,target_esr,alignment_confirmed,rounds,min_improvement)
    original=snapshot(root)
    out.mkdir(parents=True,exist_ok=False)
    history=[];best=None;best_folder=None;best_report=None;stagnant=0;reason='round_limit'
    # Fresh independent training runs, not resume. Keep identical validation data.
    for i in range(rounds):
        if snapshot(root)!=original:raise RuntimeError('Capture changed during refinement.')
        folder=out/f'round_{i+1}'
        config=dict(epochs=min(200,epochs*(i+1)),steps=steps,batch=batch,
                    length=length,threads=threads,lr=lr*(.5**i),seed=seed+i,
                    target_esr=target_esr,alignment_confirmed=True)
        print(f'REFINEMENT {i+1}/{rounds}: epochs={config["epochs"]}, lr={config["lr"]}',flush=True)
        report=train(root,folder,**config)
        if snapshot(root)!=original:raise RuntimeError('Capture changed during refinement.')
        value=rank(report)
        spectral=diagnostics(folder,report)
        write_report(folder/'spectral_report.json',spectral)
        old=best
        if best is None or value<best:
            best=value;best_folder=folder;best_report=report
        improvement=None if old is None else (old[0]-best[0])/max(old[0],1e-12)
        history.append(dict(round=i+1,settings=config,model=report['selected']['model'],
            worst_esr=value[0],mean_esr=value[1],relative_best_improvement=improvement,
            spectral_report=(folder/'spectral_report.json').relative_to(out).as_posix(),
            selected=(best_folder==folder),report=(folder/'auto_train_report.json').relative_to(out).as_posix()))
        print(json.dumps(history[-1],allow_nan=False),flush=True)
        if best[0]<=target_esr:
            reason='target_met';break
        if improvement is not None:
            stagnant=stagnant+1 if improvement<min_improvement else 0
            if stagnant>=2:
                reason='plateau';break
    if snapshot(root)!=original:raise RuntimeError('Capture changed during refinement.')
    accepted=best[0]<=target_esr
    source=best_folder/best_report['exported_model']
    name='model.snm' if accepted else 'candidate_unvalidated.snm'
    dest=out/name
    with source.open('rb') as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst)
    digest=fingerprint(dest)
    if digest!=fingerprint(source):raise RuntimeError('Model copy failed integrity check.')
    chosen_round=int(best_folder.name.split('_')[-1])
    for row in history:row['selected']=row['round']==chosen_round
    result=dict(schema=1,classification=best_report['classification'],selected_round=chosen_round,
        selected_model=best_report['selected']['model'],worst_validation_esr=best[0],
        mean_validation_esr=best[1],target_esr=target_esr,quality_target_met=accepted,
        stop_reason=reason,history=history,exported_model=name,model_sha256=digest,
        selected_checkpoint=(best_folder/best_report['selected']['checkpoint']).relative_to(out).as_posix(),
        selected_training_report=(best_folder/'auto_train_report.json').relative_to(out).as_posix(),
        capture_fingerprints=original,
        limitations=['Repeated selection on the same validation recordings is not a blind final test.',
                     'Spectral band differences are diagnostics, not EQ corrections or acceptance criteria.',
                     'Only compact 48 kHz mono architectures; no new DSP filter fitting.',
                     'Fresh training rounds change seed, epoch budget and learning rate; improvements are not guaranteed.'])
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
    p.add_argument('--prefer-fir',action='store_true')
    p.add_argument('--prefer-linear-dsp',action='store_true')
    p.add_argument('--prefer-hybrid',action='store_true')
    print(json.dumps(refine(**vars(p.parse_args())),indent=2,allow_nan=False),flush=True)

if __name__=='__main__':main()
