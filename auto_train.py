"""Select and export compact neural candidates from a completed local capture."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import soundfile as sf
from capture_audio import render_model, write_report, measure, compare_reports
from silver_audio import Pair, fingerprint
from export_model import export_model
import train_audio
import train_dynamics
import train_parametric

CANDIDATES={'linear_flat':('mlp','tcn'),'linear_colored':('tcn','mlp'),
            'nonlinear':('mlp','tcn'),'nonlinear_colored':('tcn','mlp'),
            'dynamic_or_memory':('lstm8','gru8')}

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def score(dry,wet,prediction,delay):
    # Compare the entire independent dry timeline, with target latency removed.
    with Pair(dry,wet,delay) as pair, sf.SoundFile(str(prediction)) as p:
        if pair.x0!=0 or pair.frames!=len(pair.x) or len(p)!=pair.frames or p.channels!=1 or p.samplerate!=48000:
            raise ValueError('Incomplete aligned validation timeline.')
        err=power=pred_power=0.;count=0
        for start in range(0,pair.frames,4096):
            n=min(4096,pair.frames-start)
            _,y=pair.read(start,n,context=0)
            z=p.read(n,dtype='float64')
            if len(z)!=n or not np.isfinite(z).all():raise ValueError('Invalid prediction.')
            y=y.astype('float64')
            err+=float(np.sum((z-y)**2));power+=float(np.sum(y*y))
            pred_power+=float(np.sum(z*z));count+=n
        if power<=1e-10 or not math.isfinite(err+power+pred_power):
            raise ValueError('Silent or invalid reference.')
        esr=err/power
        return dict(esr=esr,mse=err/count,snr_db=-10*math.log10(max(esr,1e-12)),
                    rms_delta_db=10*math.log10(max(pred_power,1e-20)/power),frames=count)

def aligned_target(dry,wet,delay,output):
    with Pair(dry,wet,delay) as pair:
        if pair.x0!=0 or pair.frames!=len(pair.x):
            raise ValueError('Incomplete aligned capture.')
        with sf.SoundFile(str(output),mode='w',samplerate=48000,channels=1,format='WAV',subtype='FLOAT') as f:
            for start in range(0,pair.frames,4096):
                _,y=pair.read(start,min(4096,pair.frames-start),context=0)
                f.write(y)

def fixed_inputs(root):
    run=read_json(root/'capture_run.json')
    manifest=read_json(root/'capture_manifest.json')
    ref=read_json(root/'measurement_report.json')
    if run['sample_rate']!=48000:raise ValueError('Only 48 kHz captures supported.')
    dry,wet,vd,vw=[root/n for n in ('training.wav','training_wet.wav','measurement.wav','measurement_wet.wav')]
    for p,key in ((dry,'training_sha256'),(vd,'measurement_sha256')):
        if fingerprint(p)!=manifest[key]:raise ValueError('Source WAV differs from capture manifest.')
    if ref['measurement_sha256']!=manifest['measurement_sha256']:
        raise ValueError('Measurement report does not match source.')
    delay=run['declared_latency_samples']['training']
    val_delay=run['declared_latency_samples']['measurement']
    if any(type(d) is not int or not 0<=d<=48000 for d in (delay,val_delay)):
        raise ValueError('Invalid capture latency.')
    if ref['delay_samples']!=val_delay:raise ValueError('Measurement latency mismatch.')
    a=root/'analysis'/'analyzer_report.json'
    classification='unclassified'
    if a.is_file():
        analysis=read_json(a)
        if analysis['plugin_identifier']!=run['plugin']['identifier'] or analysis['measurement_sha256']!=manifest['measurement_sha256']:
            raise ValueError('Analyzer report differs from capture.')
        classification=analysis['classification']
    if classification=='inconclusive':raise ValueError('Analyzer inconclusive; repeat or review capture before training.')
    return dry,wet,vd,vw,delay,val_delay,classification,ref

def run(capture,output,epochs=20,steps=32,batch=8,length=1024,threads=6,
        lr=.003,seed=2026,target_esr=.01,alignment_confirmed=False):
    if not alignment_confirmed:raise ValueError('Verify capture alignment and confirm authorization before training.')
    if not (1<=epochs<=200 and 1<=steps<=200 and 1<=batch<=16 and 128<=length<=4096
            and 1<=threads<=16 and 0<lr<=.1 and 0<=seed<2**31
            and math.isfinite(target_esr) and 0<target_esr<=1):
        raise ValueError('Invalid bounded training settings.')
    root=Path(capture).resolve();out=Path(output).resolve()
    if not root.is_dir():raise ValueError('Select a capture folder.')
    param=(root/'captures.json').is_file()
    if param:
        manifest=root/'captures.json'
        rows=train_parametric.read_manifest(manifest)
        if any(type(r['delay']) is not int or not 0<=r['delay']<=48000 for r in rows):
            raise ValueError('Auto Trainer requires explicitly verified nonnegative capture delays.')
        # The existing Drive trainer checks disjoint validation hashes and positions.
        candidates=('drive_mlp',);classification='single_control'
    else:
        dry,wet,vd,vw,delay,val_delay,classification,ref=fixed_inputs(root)
        candidates=CANDIDATES.get(classification,('mlp','tcn'))
    out.mkdir(parents=True,exist_ok=False)
    settings=dict(epochs=epochs,steps=steps,batch=batch,length=length,threads=threads,
                  lr=lr,seed=seed,resume=False,backend='cpu',adapter=None)
    results=[]
    for kind in candidates:
        print('CANDIDATE '+kind,flush=True)
        folder=out/kind
        a=SimpleNamespace(**settings,model=kind,output=str(folder))
        if param:
            a.manifest=str(manifest)
            r=train_parametric.train(a)
            metrics=r['best']
        else:
            a.dry=str(dry);a.wet=str(wet);a.delay=delay;a.max_delay=48000
            if kind in ('lstm8','gru8'):
                a.val_dry=str(vd);a.val_wet=str(vw);a.val_delay=val_delay;a.warmup=4800
                with Pair(dry,wet,delay) as p:
                    a.steps=min(steps,(p.frames-a.warmup)//length)
                if a.steps<1:raise ValueError('Capture too short for recurrent warmup.')
                r=train_dynamics.train(a)
            else:
                r=train_audio.train(a)
            prediction=folder/'measurement_model.wav'
            render_model(folder/'best.pt',vd,prediction,threads=threads)
            metrics=score(vd,vw,prediction,val_delay)
            mr=measure(vd,prediction,root/'capture_manifest.json',delay=0)
            write_report(folder/'measurement_model.json',mr)
            write_report(folder/'measurement_comparison.json',compare_reports(ref,mr))
        esr=float(metrics['esr'])
        if not math.isfinite(esr) or esr<0:raise ValueError('Invalid candidate score.')
        results.append(dict(model=kind,epoch=r['best_epoch'],validation=metrics,
                            checkpoint=(folder/'best.pt').relative_to(out).as_posix()))
    chosen=min(results,key=lambda x:x['validation']['esr'])
    ck=out/chosen['checkpoint']
    if param:
        # Mean ESR alone can hide a failed knob position.
        per=chosen['validation']['per_capture']
        worst=max(float(x['esr']) for x in per)
        for i,row in enumerate(r for r in rows if r['role']=='validation'):
            dest=out/f'validation_{i}'
            dest.mkdir()
            render_model(ck,row['dry'],dest/'model.wav',threads=threads,drive=row['drive'])
            aligned_target(row['dry'],row['wet'],row['delay'],dest/'reference.wav')
            write_report(dest/'comparison.json',score(row['dry'],row['wet'],dest/'model.wav',
                         row['delay']))
    else:
        worst=chosen['validation']['esr']
        aligned_target(vd,vw,val_delay,out/'reference.wav')
    accepted=worst<=target_esr
    # Keep a candidate even if it misses the engineering target, but never label it accepted.
    name='model.snm' if accepted else 'candidate_unvalidated.snm'
    count=export_model(ck,out/name)
    report=dict(schema=1,classification=classification,candidates=results,selected=chosen,
                target_esr=target_esr,worst_validation_esr=worst,quality_target_met=accepted,
                exported_model=name,weights=count,backend='cpu',
                validation_scope='held-out control positions' if param else 'independent measurement WAV',
                limitations=['Selection validation is not a final blind test.',
                             'ESR threshold is an engineering target, not perceptual certification.',
                             'No automatic FIR/IIR fit or generated standalone VST3 in this version.',
                             '48 kHz mono model; linked stereo and fast control automation not validated.'])
    write_report(out/'auto_train_report.json',report)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture');p.add_argument('output')
    for key,default in [('epochs',20),('steps',32),('batch',8),('length',1024),('threads',6),('seed',2026)]:
        p.add_argument('--'+key,type=int,default=default)
    p.add_argument('--lr',type=float,default=.003);p.add_argument('--target-esr',type=float,default=.01)
    p.add_argument('--alignment-confirmed',action='store_true')
    a=p.parse_args();print(json.dumps(run(**vars(a)),indent=2,allow_nan=False),flush=True)

if __name__=='__main__':main()
