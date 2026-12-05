"""Two-control fixed grid capture with independent holdout positions and audio."""
import math
from pathlib import Path
from itertools import product
import numpy as np
import soundfile as sf
from capture_audio import generate, RATE, write_report
from silver_audio import fingerprint
from adaptive_capture import verify_settings

TRAIN=tuple(product((0.,.5,1.),repeat=2))
VALIDATION=tuple(product((.25,.75),repeat=2))

def sweep_two(exe,bundle,folder,index,controls,params=(),seconds=15,timeout=300,authorized=False):
    from host_capture import call
    if not authorized:raise ValueError('Confirm authorization to capture this plugin.')
    exe,bundle,folder=[Path(x).expanduser().resolve() for x in (exe,bundle,folder)]
    if not exe.is_file() or not bundle.exists() or bundle.suffix.lower()!='.vst3':
        raise ValueError('Select existing host EXE and VST3 bundle.')
    controls=tuple(controls)
    if len(controls)!=2 or len(set(controls))!=2 or any(type(k) is not int or k<0 for k in controls):
        raise ValueError('Select two distinct continuous controls.')
    if not 0<=index<=1024 or not 10<=seconds<=177 or not 5<=timeout<=3600:
        raise ValueError('Invalid sweep configuration.')
    params=list(params)
    if len({k for k,v in params})!=len(params) or any(k<0 or k in controls or not math.isfinite(v) or not 0<=v<=1 for k,v in params):
        raise ValueError('Fixed controls must be unique, normalized and exclude the sweep control.')
    folder.mkdir(parents=True,exist_ok=False)
    info=folder/'classes.json'
    classes=call(exe,['inspect',bundle,info],info,folder/'inspect.log',timeout)['classes']
    if index>=len(classes) or classes[index]['instrument']:raise ValueError('Select an effect class.')
    identifier=classes[index]['identifier']
    pfile=folder/'parameters.json'
    initial=call(exe,['parameters',bundle,pfile,index],pfile,folder/'parameters.log',timeout)
    available=verify_settings(initial,identifier,[])
    selected=[available.get(k) for k in controls]
    if any(not p or not p['automatable'] or p['discrete'] for p in selected):
        raise ValueError('Sweep requires two automatable continuous controls.')
    for k,v in params:
        if k not in available or not available[k]['automatable']:
            raise ValueError('Fixed parameter is not automatable.')
    # Pin other continuous automatable controls to their initial reported values;
    # leave discrete and read-only controls unchanged unless explicitly selected.
    fixed=dict((k,float(p['normalized'])) for k,p in available.items()
               if k not in controls and p['automatable'] and not p['discrete'])
    fixed.update(params)
    if len(fixed)>256:raise ValueError('Too many fixed controls for this preview; use a simpler effect.')
    if any(not math.isfinite(v) or not 0<=v<=1 for v in fixed.values()):
        raise ValueError('Invalid initial control value.')
    generate(folder/'train_source',seed=2026,training_seconds=seconds)
    generate(folder/'validation_source',seed=8091,training_seconds=seconds)
    train=folder/'train_source'/'training.wav'
    val=folder/'validation_source'/'training.wav'
    sources={}
    for p in (train,val):
        x,sr=sf.read(p,dtype='float32')
        if sr!=RATE or x.ndim!=1:raise ValueError('Invalid generated source.')
        sources[p]=x
    rows=[];records=[];baseline=None
    def render(d,role,source):
        nonlocal baseline
        tag=role+'_'+'_'.join(f'{int(round(v*10000)):05d}' for v in d)
        wet=folder/(tag+'_wet.wav');report=folder/(tag+'_host.json')
        requested=sorted(fixed.items())+list(zip(controls,d))
        pairs=[str(v) for pair in requested for v in pair]
        print('Capture '+tag,flush=True)
        r=call(exe,['render',bundle,report,index,source,wet,*pairs],report,folder/(tag+'.log'),timeout)
        actual=verify_settings(r,identifier,requested)
        if any(k not in actual or actual[k]['discrete'] or not actual[k]['automatable'] for k in controls):
            raise RuntimeError('Sweep control capabilities changed.')
        # Detect changed automatable settings, including discrete modes not explicitly fixed.
        state={k:float(p['normalized']) for k,p in actual.items() if k not in controls and p['automatable']}
        if any(not math.isfinite(v) or not 0<=v<=1 for v in state.values()):
            raise ValueError('Invalid reported setting.')
        if baseline is None:baseline=state
        elif state.keys()!=baseline.keys() or any(abs(v-baseline[k])>1e-4 for k,v in state.items()):
            raise RuntimeError('Other automatable controls changed during sweep.')
        delay=int(r['latency_samples'])
        y,sr=sf.read(wet,dtype='float32')
        x=sources[source]
        if not 0<=delay<=RATE or sr!=RATE or y.ndim!=1 or len(y)<len(x)+delay or not np.isfinite(y).all():
            raise ValueError('Invalid sweep output or latency.')
        aligned=y[delay:delay+len(x)]
        # Compare a marker after declared latency; low correlation is a warning, not an inferred delay.
        a=x[RATE//2:3*RATE//2].astype('float64');b=aligned[RATE//2:3*RATE//2].astype('float64')
        a-=a.mean();b-=b.mean()
        den=float(np.linalg.norm(a)*np.linalg.norm(b))
        corr=float(np.dot(a,b)/den) if den>1e-12 else None
        row=dict(controls=list(d),role=role,
                 dry=source.relative_to(folder).as_posix(),wet=wet.name,delay=delay)
        rec=dict(**row,stage=role,marker_correlation=corr,
                 alignment_warning=corr is None or abs(corr)<.3,
                 dry_sha256=fingerprint(source),wet_sha256=fingerprint(wet),
                 included=True,output_rms=float(np.sqrt(np.mean(aligned.astype('float64')**2))))
        records.append(rec)
        rows.append(row)
    for d in TRAIN:render(d,'train',train)
    for d in VALIDATION:render(d,'validation',val)
    warnings=sum(r['alignment_warning'] for r in records)
    parameters=[dict(index=k,name=p['name'],normalized_range=[0,1]) for k,p in zip(controls,selected)]
    metadata=dict(schema=1,plugin=classes[index],parameters=parameters,
        fixed_settings=[dict(index=k,value=v) for k,v in sorted(fixed.items())],
        sample_rate=RATE,captures=records,training_count=len(TRAIN),validation_count=len(VALIDATION),
        alignment_warnings=warnings,validation_seed=8091,training_seed=2026,
        note='Two fixed continuous controls; separate validation source and unseen positions. No time-varying automation.')
    write_report(folder/'multi_sweep_report.json',metadata)
    write_report(folder/'multi_captures.json',dict(schema=1,parameters=parameters,captures=rows))
    return metadata
