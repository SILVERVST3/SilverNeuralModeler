"""Bounded adaptive capture for one continuous normalized VST3 control."""
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from capture_audio import generate, RATE, write_report
from silver_audio import fingerprint

TRAIN=(0.,.25,.5,.75,1.)
VALIDATION=(.375,.875)
CANDIDATES=((.125,0.,.25),(.625,.5,.75))

def interpolation_error(mid,left,right):
    ref=np.asarray(mid,dtype=np.float64)
    error=ref-(np.asarray(left,dtype=np.float64)+np.asarray(right,dtype=np.float64))*.5
    power=float(np.mean(ref**2))
    return None if power<1e-12 else float(np.sqrt(np.mean(error**2)/power))

def verify_settings(report,identifier,requested):
    if report['plugin']['identifier']!=identifier:
        raise RuntimeError('Plugin class changed during sweep.')
    rows={int(p['index']):p for p in report['parameters']}
    for k,v in requested:
        actual=float(rows[k]['normalized'])
        if not math.isfinite(actual) or abs(actual-v)>1e-4:
            raise RuntimeError('Plugin did not retain requested normalized parameter '+str(k))
    return rows

def sweep(exe,bundle,folder,index,control,params=(),seconds=30,timeout=300,
          authorized=False,threshold=.03,max_extra=2):
    from host_capture import call
    if not authorized:raise ValueError('Confirm authorization to capture this plugin.')
    exe,bundle,folder=[Path(x).expanduser().resolve() for x in (exe,bundle,folder)]
    if not exe.is_file() or not bundle.exists() or bundle.suffix.lower()!='.vst3':
        raise ValueError('Select existing host EXE and VST3 bundle.')
    if not 0<=index<=1024 or control<0 or not 10<=seconds<=177 or not 5<=timeout<=3600:
        raise ValueError('Invalid sweep configuration.')
    if not math.isfinite(threshold) or not .001<=threshold<=1 or max_extra not in (0,1,2):
        raise ValueError('Invalid refinement configuration.')
    params=list(params)
    if len({k for k,v in params})!=len(params) or any(k<0 or k==control or not math.isfinite(v) or not 0<=v<=1 for k,v in params):
        raise ValueError('Fixed controls must be unique, normalized and exclude the sweep control.')
    folder.mkdir(parents=True,exist_ok=False)
    info=folder/'classes.json'
    classes=call(exe,['inspect',bundle,info],info,folder/'inspect.log',timeout)['classes']
    if index>=len(classes) or classes[index]['instrument']:raise ValueError('Select an effect class.')
    identifier=classes[index]['identifier']
    pfile=folder/'parameters.json'
    initial=call(exe,['parameters',bundle,pfile,index],pfile,folder/'parameters.log',timeout)
    available=verify_settings(initial,identifier,[])
    selected=available.get(control)
    if not selected or not selected['automatable'] or selected['discrete']:
        raise ValueError('Sweep requires an automatable continuous control.')
    for k,v in params:
        if k not in available or not available[k]['automatable']:
            raise ValueError('Fixed parameter is not automatable.')
    # Pin other continuous automatable controls to their initial reported values;
    # leave discrete and read-only controls unchanged unless explicitly selected.
    fixed=dict((k,float(p['normalized'])) for k,p in available.items()
               if k!=control and p['automatable'] and not p['discrete'])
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
    rows=[];records=[];curves={};baseline=None
    def render(d,role,source,include=True):
        nonlocal baseline
        tag=f'{role}_{int(round(d*10000)):05d}'
        wet=folder/(tag+'_wet.wav');report=folder/(tag+'_host.json')
        requested=sorted(fixed.items())+[(control,d)]
        pairs=[str(v) for pair in requested for v in pair]
        print('Capture '+tag,flush=True)
        r=call(exe,['render',bundle,report,index,source,wet,*pairs],report,folder/(tag+'.log'),timeout)
        actual=verify_settings(r,identifier,requested)
        if control not in actual or actual[control]['discrete'] or not actual[control]['automatable']:
            raise RuntimeError('Sweep control capabilities changed.')
        # Detect changed automatable settings, including discrete modes not explicitly fixed.
        state={k:float(p['normalized']) for k,p in actual.items() if k!=control and p['automatable']}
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
        row=dict(drive=d,role='validation' if role=='validation' else 'train',
                 dry=source.relative_to(folder).as_posix(),wet=wet.name,delay=delay)
        rec=dict(**row,stage=role,marker_correlation=corr,
                 alignment_warning=corr is None or abs(corr)<.3,
                 dry_sha256=fingerprint(source),wet_sha256=fingerprint(wet),
                 included=include,output_rms=float(np.sqrt(np.mean(aligned.astype('float64')**2))))
        records.append(rec)
        if include:rows.append(row)
        # Restrict refinement to a shared 10-second region, excluding the marker.
        return aligned[2*RATE:12*RATE].copy(),row,rec
    for d in TRAIN:curves[d]=render(d,'train',train)[0]
    proposals=[]
    if max_extra:
        for d,lo,hi in CANDIDATES:
            y,row,rec=render(d,'probe',train,False)
            err=interpolation_error(y,curves[lo],curves[hi])
            proposals.append((err,d,row,rec))
        eligible=sorted([p for p in proposals if p[0] is not None and p[0]>=threshold],key=lambda p:(-p[0],p[1]))
        chosen={p[1] for p in eligible[:max_extra]}
        for err,d,row,rec in proposals:
            rec['interpolation_relative_rms']=err
            if d in chosen:rows.append(row);rec['included']=True
    for d in VALIDATION:render(d,'validation',val)
    rows.sort(key=lambda r:(r['role']!='train',r['drive']))
    warnings=sum(r['alignment_warning'] for r in records if r['included'])
    metadata=dict(schema=1,plugin=classes[index],parameter=dict(index=control,name=selected['name'],
        normalized_range=[0,1],player_mapping='Neural Drive 0–100%'),
        fixed_settings=[dict(index=k,value=v) for k,v in sorted(fixed.items())],
        sample_rate=RATE,threshold=threshold,max_extra=max_extra,captures=records,
        training_count=sum(r['role']=='train' for r in rows),validation_count=2,
        alignment_warnings=warnings,validation_seed=8091,training_seed=2026,
        note='Single control, fixed others. Validation is for model selection; reserve another independent test for final fidelity. Verify alignment and suitability for short-memory Drive MLP.')
    # Final manifest only after all captures succeeded; partial files remain diagnostic.
    write_report(folder/'sweep_report.json',metadata)
    write_report(folder/'captures.json',dict(captures=rows,parameter=metadata['parameter']))
    return metadata
