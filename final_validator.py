"""Compare a compiled authorized effect to an original on fresh, local audio."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from capture_audio import RATE, write_report
from silver_audio import fingerprint
from compare_audio import compare
from host_capture import call, setting

def check_settings(params):
    params=list(params)
    if len(params)>256 or len({k for k,v in params})!=len(params) or any(k<0 or not math.isfinite(v) or not 0<=v<=1 for k,v in params):
        raise ValueError('Invalid normalized settings.')
    return params

def validate(host,original,generated,dry,output,original_index=0,generated_index=0,
             original_param=(),generated_param=(),timeout=300,target_esr=.01,
             authorized=False,alignment_confirmed=False,training_run=None):
    if not authorized or not alignment_confirmed:
        raise ValueError('Confirm permission and review latency/alignment before validation.')
    host,original,generated,dry,out=[Path(p).resolve() for p in (host,original,generated,dry,output)]
    if not host.is_file() or original==generated or any(not p.exists() or p.suffix.lower()!='.vst3' for p in (original,generated)):
        raise ValueError('Select host and two distinct VST3 effects.')
    if not (0<=original_index<=1024 and 0<=generated_index<=1024 and 5<=timeout<=3600 and math.isfinite(target_esr) and 0<target_esr<=1):
        raise ValueError('Invalid validation settings.')
    original_param=check_settings(original_param);generated_param=check_settings(generated_param)
    digest=fingerprint(dry)
    checked=False
    if training_run:
        r=json.loads((Path(training_run)/'refinement_report.json').read_text(encoding='utf-8'))
        hashes=r.get('capture_fingerprints')
        if not isinstance(hashes,dict) or not hashes:raise ValueError('Missing training input fingerprints.')
        if digest in hashes.values():raise ValueError('Use fresh audio not present in the training or selection dataset.')
        checked=True
    with sf.SoundFile(str(dry)) as f:
        if f.format not in ('WAV','WAVEX','RF64') or f.channels!=1 or f.samplerate!=RATE or not RATE<=len(f)<=RATE*177:
            raise ValueError('Use mono 48 kHz WAV, 1–177 seconds.')
        x=f.read(dtype='float32')
    if not np.isfinite(x).all() or float(np.mean(x.astype('float64')**2))<1e-10:
        raise ValueError('Invalid or silent test input.')
    out.mkdir(parents=True,exist_ok=False)
    data={}
    for label,bundle,index,params in (('original',original,original_index,original_param),('generated',generated,generated_index,generated_param)):
        report=out/(label+'_host.json');wet=out/(label+'_raw.wav')
        args=[str(v) for pair in params for v in pair]
        r=call(host,['render',bundle,report,index,dry,wet,*args],report,out/(label+'.log'),timeout)
        actual={int(p['index']):float(p['normalized']) for p in r['parameters']}
        if any(k not in actual or not math.isfinite(actual[k]) or abs(actual[k]-v)>1e-4 for k,v in params):
            raise RuntimeError('Requested settings not retained by '+label)
        delay=r['latency_samples']
        y,sr=sf.read(wet,dtype='float32')
        if type(delay) is not int or not 0<=delay<=RATE or sr!=RATE or y.ndim!=1 or len(y)<len(x)+delay or not np.isfinite(y).all():
            raise ValueError('Invalid render from '+label)
        sf.write(out/(label+'_aligned.wav'),y[delay:delay+len(x)],RATE,subtype='FLOAT')
        data[label]=dict(plugin=r['plugin'],latency_samples=delay,requested_settings=params,
                         raw_sha256=fingerprint(wet),peak=float(np.max(np.abs(y))))
    if fingerprint(dry)!=digest:raise RuntimeError('Validation input changed during render.')
    metrics=compare(out/'original_aligned.wav',out/'generated_aligned.wav')
    result=dict(schema=1,input_sha256=digest,training_hash_exclusion_checked=checked,
                sample_rate=RATE,plugins=data,metrics=metrics,target_esr=target_esr,
                quality_target_met=metrics['esr']<=target_esr,
                limitations=['Single user-supplied recording and fixed settings, not proof of general fidelity.',
                             'SHA-256 exclusion detects exact file reuse only, not transformed or overlapping recordings.',
                             'Declared latency compensation only; no inferred phase or delay correction.',
                             'No gain matching in the acceptance metric; tail beyond input length excluded.'])
    write_report(out/'final_validation.json',result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('host','original','generated','dry','output'):p.add_argument(name)
    p.add_argument('--original-index',type=int,default=0);p.add_argument('--generated-index',type=int,default=0)
    p.add_argument('--original-param',action='append',type=setting,default=[])
    p.add_argument('--generated-param',action='append',type=setting,default=[])
    p.add_argument('--timeout',type=int,default=300);p.add_argument('--target-esr',type=float,default=.01)
    p.add_argument('--training-run');p.add_argument('--authorized',action='store_true')
    p.add_argument('--alignment-confirmed',action='store_true')
    print(json.dumps(validate(**vars(p.parse_args())),indent=2,allow_nan=False),flush=True)

if __name__=='__main__':main()
