"""Behavioral DSP probes and conservative architecture recommendations, mono 48 kHz."""
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from capture_audio import RATE, fade, tone, write_report
from silver_audio import fingerprint

def probes():
    t=np.arange(3*RATE)/RATE
    a=fade(.13*np.sin(2*np.pi*317*t)+.07*np.sin(2*np.pi*2111*t))
    b=fade(.12*np.sin(2*np.pi*719*t)+.06*np.sin(2*np.pi*5003*t))
    low=tone(1000,-30);high=tone(1000,-6)
    return {k:np.asarray(v,dtype='float32') for k,v in {
        'zero':np.zeros_like(a),'a':a,'b':b,'sum':a+b,'half':(a+b)*.5,
        'repeat':a+b,'dynamic':np.concatenate([np.zeros(RATE),low,high,low,np.zeros(RATE)])
    }.items()}

def rms(x):
    return float(np.sqrt(np.mean(np.square(x,dtype=np.float64))))

def relative(error,reference):
    denominator=rms(reference)
    return None if denominator<1e-6 else rms(error)/denominator

def db_ratio(a,b):
    if min(a,b)<1e-6:return None
    return 20*math.log10(a/b)

def evaluate(outputs,measurement):
    expected=probes()
    if set(outputs)!=set(expected):raise ValueError('Missing behavioral probe.')
    y={}
    for k,x in outputs.items():
        x=np.asarray(x,dtype=np.float64)
        if x.shape!=expected[k].shape or not np.isfinite(x).all():
            raise ValueError('Invalid aligned probe '+k)
        y[k]=x
    # Exclude startup and end transients from the steady-state linearity score.
    s=slice(RATE//2,5*RATE//2)
    z=y['zero'][s];full=y['sum'][s]-z
    add=relative(y['sum'][s]-y['a'][s]-y['b'][s]+z,full)
    hom=relative((y['half'][s]-z)*2-full,full)
    repeat=relative(y['repeat'][s]-y['sum'][s],full)
    noise=rms(z)
    dyn=y['dynamic']
    def segment(second,start,end):
        return rms(dyn[int((second+start)*RATE):int((second+end)*RATE)])
    early=segment(3,.02,.07);late=segment(3,.6,.9)
    before=segment(1,.6,.9)
    release=db_ratio(late,early)
    history=db_ratio(late,before)
    response=[r for r in measurement['rows'] if r['kind']=='response']
    levels=[r for r in measurement['rows'] if r['kind']=='level']
    def valid_values(rows,key):
        return [float(r[key]) for r in rows if r.get(key) is not None and math.isfinite(float(r[key]))]
    gain=valid_values(response,'gain_db')
    level_gain=valid_values(levels,'gain_db')
    thd=valid_values(levels,'thd_percent')
    span=max(gain)-min(gain) if gain else None
    level_span=max(level_gain)-min(level_gain) if level_gain else None
    max_thd=max(thd) if thd else None
    noisy=repeat is None or repeat>.01 or noise>max(rms(full)*.01,1e-5)
    missing=any(v is None for v in (add,hom,release,history,span,level_span,max_thd))
    temporal=any(abs(v)>1.0 for v in (release,history) if v is not None)
    nonlinear=any(v>.01 for v in (add,hom) if v is not None) or (max_thd is not None and max_thd>.5) or (level_span is not None and level_span>1.)
    colored=span is not None and span>1.
    if noisy or missing:
        label='inconclusive';recommendations=['Repeat capture; inspect silence, alignment and output.']
    elif temporal:
        label='dynamic_or_memory';recommendations=['lstm8','gru8','DSP envelope + filters']
    elif nonlinear:
        label='nonlinear_colored' if colored else 'nonlinear'
        recommendations=['tcn','mlp'] if colored else ['mlp','tcn']
    else:
        label='linear_colored' if colored else 'linear_flat'
        recommendations=['fir1024','IIR fit (future)'] if colored else ['fir1024','gain/delay fit (future)']
    return dict(schema=1,classification=label,recommended_candidates=recommendations,
                metrics=dict(additivity_relative_rms=add,homogeneity_relative_rms=hom,
                    repeat_relative_rms=repeat,silence_rms_dbfs=20*math.log10(max(noise,1e-12)),
                    frequency_gain_span_db=span,level_gain_span_db=level_span,max_thd_percent=max_thd,
                    recovery_late_vs_early_db=release,post_loud_vs_pre_loud_db=history),
                thresholds=dict(linearity_relative_rms=.01,repeat_relative_rms=.01,
                                thd_percent=.5,gain_span_db=1.,recovery_db=1.),
                limitations=['Heuristic classification at one fixed configuration, mono 48 kHz.',
                    'Temporal evidence can also reflect filters, delays or modulation; not proof of compression.',
                    'Linear classification does not prove time invariance or identify phase response.',
                    'Architecture suggestions must be verified by independent validation audio.'])

def run_probes(exe,bundle,index,params,folder,measurement,timeout,identifier):
    from host_capture import call
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    outputs={};metadata={}
    pairs=[str(v) for pair in params for v in pair]
    for name,x in probes().items():
        dry=folder/(name+'_dry.wav');wet=folder/(name+'_wet.wav');report=folder/(name+'_host.json')
        sf.write(dry,x,RATE,subtype='FLOAT')
        r=call(exe,['render',bundle,report,index,dry,wet,*pairs],report,folder/(name+'.log'),timeout)
        if r['plugin']['identifier']!=identifier:raise RuntimeError('Plugin class changed during probes.')
        delay=int(r['latency_samples'])
        if not 0<=delay<=RATE:raise ValueError('Invalid declared latency.')
        audio,sr=sf.read(wet,dtype='float64')
        if sr!=RATE or audio.ndim!=1 or len(audio)<delay+len(x):raise ValueError('Invalid probe output.')
        outputs[name]=audio[delay:delay+len(x)]
        metadata[name]=dict(latency_samples=delay,dry_sha256=fingerprint(dry),wet_sha256=fingerprint(wet))
    result=evaluate(outputs,measurement)
    result['probes']=metadata
    result['measurement_sha256']=measurement['measurement_sha256']
    result['plugin_identifier']=identifier
    write_report(folder/'analyzer_report.json',result)
    return result
