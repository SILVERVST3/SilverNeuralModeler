"""Supervise isolated offline VST3 capture workers. Only use authorized plugins."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from capture_audio import generate, measure, write_report

def discover(roots):
    found=set()
    for root in roots:
        root=Path(root).expanduser()
        if root.suffix.lower()=='.vst3' and root.exists():
            found.add(str(root.resolve()));continue
        if not root.is_dir():continue
        for folder,dirs,files in os.walk(root,followlinks=False):
            for d in dirs[:]:
                p=Path(folder)/d
                if p.suffix.lower()=='.vst3':
                    found.add(str(p.resolve()));dirs.remove(d)
                elif p.is_symlink():dirs.remove(d)
            for f in files:
                if f.lower().endswith('.vst3'):found.add(str((Path(folder)/f).resolve()))
    return sorted(found,key=str.casefold)

def defaults():
    return [Path(os.environ[k])/'VST3' for k in ('CommonProgramFiles','CommonProgramW6432') if os.environ.get(k)]

def call(exe,args,report,log,timeout):
    # One worker process per command. A native plugin is not a security sandbox.
    with Path(log).open('xb') as f:
        try:
            r=subprocess.run([str(exe),*map(str,args)],stdout=f,stderr=subprocess.STDOUT,
                             timeout=timeout,check=False)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError('VST3 worker timed out; see '+str(log)) from e
    if r.returncode!=0:raise RuntimeError('VST3 worker failed; see '+str(log))
    return json.loads(Path(report).read_text(encoding='utf-8-sig'))

def capture(exe,bundle,folder,index=0,params=(),seconds=60,timeout=300,authorized=False,analyze=False):
    if not authorized:raise ValueError('Confirm authorization to capture this plugin.')
    exe,bundle,folder=[Path(x).expanduser().resolve() for x in (exe,bundle,folder)]
    if not exe.is_file() or not bundle.exists() or bundle.suffix.lower()!='.vst3':
        raise ValueError('Select existing host EXE and VST3 bundle.')
    if not 0<=index<=1024 or not 5<=timeout<=3600:raise ValueError('Invalid class/timeout.')
    if not 10<=seconds<=177:raise ValueError('Capture training duration must be 10–177 seconds.')
    pairs=[];used=set()
    for k,v in params:
        if k<0 or k in used or not math.isfinite(v) or not 0<=v<=1:raise ValueError('Invalid parameter.')
        used.add(k);pairs.extend((str(k),str(v)))
    folder.mkdir(parents=True,exist_ok=False)
    info=folder/'plugin_classes.json'
    classes=call(exe,['inspect',bundle,info],info,folder/'inspect.log',timeout)['classes']
    if index>=len(classes) or classes[index]['instrument']:raise ValueError('Select an effect class.')
    manifest=generate(folder,training_seconds=seconds)
    results={}
    for stem in ('measurement','training'):
        raw=folder/(stem+'_wet.wav');report=folder/(stem+'_host.json')
        result=call(exe,['render',bundle,report,index,folder/(stem+'.wav'),raw,*pairs],
                    report,folder/(stem+'.log'),timeout)
        if result['plugin']['identifier']!=classes[index]['identifier']:raise RuntimeError('Plugin class changed.')
        results[stem]=result
    measurement=measure(folder/'measurement.wav',folder/'measurement_wet.wav',
                        folder/'capture_manifest.json',delay=results['measurement']['latency_samples'])
    write_report(folder/'measurement_report.json',measurement)
    summary=dict(schema=1,plugin=classes[index],settings=[dict(index=k,value=v) for k,v in params],
                 sample_rate=48000,training_sha256=manifest['training_sha256'],
                 declared_latency_samples={k:v['latency_samples'] for k,v in results.items()},
                 note='Declared plugin latency used for measurement; verify alignment before training.')
    write_report(folder/'capture_run.json',summary)
    if analyze:
        from auto_analyzer import run_probes
        print('Executing seven behavioral probes...',flush=True)
        result=run_probes(exe,bundle,index,params,folder/'analysis',measurement,timeout,classes[index]['identifier'])
        summary['analyzer']=result
    return summary

def setting(value):
    try:
        k,v=value.split('=',1);return int(k),float(v)
    except ValueError as e:raise argparse.ArgumentTypeError('Expected INDEX=VALUE') from e

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    s=sub.add_parser('scan');s.add_argument('roots',nargs='*')
    c=sub.add_parser('capture');c.add_argument('host');c.add_argument('bundle');c.add_argument('folder')
    c.add_argument('--class-index',type=int,default=0);c.add_argument('--param',action='append',type=setting,default=[])
    c.add_argument('--seconds',type=int,default=60);c.add_argument('--timeout',type=int,default=300)
    c.add_argument('--authorized',action='store_true');c.add_argument('--analyze',action='store_true')
    w=sub.add_parser('sweep');w.add_argument('host');w.add_argument('bundle');w.add_argument('folder')
    w.add_argument('--class-index',type=int,default=0);w.add_argument('--control',type=int,required=True)
    w.add_argument('--param',action='append',type=setting,default=[])
    w.add_argument('--seconds',type=int,default=30);w.add_argument('--timeout',type=int,default=300)
    w.add_argument('--threshold',type=float,default=.03);w.add_argument('--max-extra',type=int,choices=[0,1,2],default=2)
    w.add_argument('--authorized',action='store_true')
    m=sub.add_parser('sweep-two');m.add_argument('host');m.add_argument('bundle');m.add_argument('folder')
    m.add_argument('--class-index',type=int,default=0);m.add_argument('--controls',type=int,nargs=2,required=True)
    m.add_argument('--param',action='append',type=setting,default=[]);m.add_argument('--seconds',type=int,default=15)
    m.add_argument('--timeout',type=int,default=300);m.add_argument('--authorized',action='store_true')
    a=p.parse_args()
    if a.mode=='scan':result=discover(a.roots or defaults())
    elif a.mode=='capture':result=capture(a.host,a.bundle,a.folder,a.class_index,a.param,a.seconds,a.timeout,a.authorized,a.analyze)
    elif a.mode=='sweep-two':
        from multi_capture import sweep_two
        result=sweep_two(a.host,a.bundle,a.folder,a.class_index,a.controls,a.param,a.seconds,a.timeout,a.authorized)
    else:
        from adaptive_capture import sweep
        result=sweep(a.host,a.bundle,a.folder,a.class_index,a.control,a.param,a.seconds,a.timeout,
                     a.authorized,a.threshold,a.max_extra)
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))

if __name__=='__main__':main()
