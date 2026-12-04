"""Generate calibrated digital capture signals and measure aligned device/model outputs."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import chirp, sosfilt, butter
from silver_audio import estimate_delay, fingerprint

RATE = 48000
VERSION = 1
FREQS = [20, 31, 50, 80, 125, 200, 315, 500, 800, 1000, 1250, 2000, 3150, 5000, 8000, 12500, 16000, 20000]
LEVELS = [-42, -36, -30, -24, -18, -12, -9, -6, -3]


def amp(db):
    return 10**(db/20)


def db(value):
    return 20*math.log10(max(float(value),1e-12))


def tone(freq, level, seconds=1):
    t=np.arange(round(RATE*seconds))/RATE
    return amp(level)*np.sin(2*np.pi*freq*t)


def fade(x, ms=10):
    x=np.array(x,copy=True)
    n=min(round(RATE*ms/1000),len(x)//2)
    if n:
        w=np.linspace(0,1,n)
        x[:n]*=w
        x[-n:]*=w[::-1]
    return x


def generate(folder, seed=2026, training_seconds=60):
    if not 10 <= training_seconds <= 300:
        raise ValueError('Training duration must be 10–300 seconds.')
    out=Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    names=['measurement.wav','training.wav','capture_manifest.json']
    if any((out/n).exists() for n in names):
        raise FileExistsError('Capture folder already contains files; use a new folder.')
    rng=np.random.default_rng(seed)
    marker=fade(rng.uniform(-1,1,RATE)*amp(-18))
    silence=np.zeros(RATE//2)
    parts=[silence,marker,silence]
    cursor=sum(map(len,parts))
    segments=[]
    def add(kind,freq,level,x):
        nonlocal cursor
        segments.append(dict(kind=kind,frequency_hz=freq,level_dbfs_peak=level,start=cursor,
                             frames=len(x),measure_start=cursor+RATE//4,
                             measure_frames=RATE//2))
        parts.extend([fade(x),silence])
        cursor+=len(x)+len(silence)
    for f in FREQS:
        add('response',f,-24,tone(f,-24))
    for level in LEVELS:
        add('level',1000,level,tone(1000,level))
    t=np.arange(4*RATE)/RATE
    sweep=fade(amp(-18)*chirp(t,20,t[-1],20000,method='logarithmic'))
    sweep_start=cursor
    parts.extend([sweep,silence])
    measurement=np.concatenate(parts).astype('float32')
    sf.write(out/'measurement.wav',measurement,RATE,subtype='FLOAT')
    # A separate, varied broadband file, not the measurement tones used for evaluation.
    n=training_seconds*RATE
    training=np.zeros(n,dtype='float32')
    sos=butter(2, [40,16000], btype='bandpass',fs=RATE,output='sos')
    for start in range(0,n,RATE):
        length=min(RATE,n-start)
        t=np.arange(length)/RATE
        x=sosfilt(sos,rng.standard_normal(length))
        x+=sum(np.sin(2*np.pi*f*t+p) for f,p in zip(rng.uniform(40,9000,4),rng.uniform(0,2*np.pi,4)))*.35
        x*=.25+.75*np.sin(np.pi*t)**2
        level=LEVELS[(start//RATE)%len(LEVELS)]
        x*=amp(level)/max(np.max(np.abs(x)),1e-12)
        training[start:start+length]=fade(x)
    # Prefix an independent alignment marker to the training file.
    sf.write(out/'training.wav',np.concatenate([silence,marker,silence,training]),RATE,subtype='FLOAT')
    manifest=dict(version=VERSION,sample_rate=RATE,measurement_frames=len(measurement),
                  measurement_sha256=fingerprint(out/'measurement.wav'),
                  training_sha256=fingerprint(out/'training.wav'),
                  marker_start=RATE//2,marker_frames=RATE,segments=segments,
                  sweep=dict(start=sweep_start,frames=len(sweep),start_hz=20,end_hz=20000))
    (out/'capture_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest


def load_manifest(path, dry):
    m=json.loads(Path(path).read_text(encoding='utf-8'))
    if m.get('version')!=VERSION or m.get('sample_rate')!=RATE:
        raise ValueError('Unsupported manifest.')
    if m.get('measurement_sha256')!=fingerprint(dry):
        raise ValueError('Measurement source differs from the manifest; use original unmodified WAV.')
    if len(m.get('segments',[]))!=len(FREQS)+len(LEVELS):
        raise ValueError('Invalid measurement segment count.')
    expected=[('response',f,-24) for f in FREQS]+[('level',1000,l) for l in LEVELS]
    for i,(s,e) in enumerate(zip(m['segments'],expected)):
        start=2*RATE+i*(RATE+RATE//2)
        if (s['kind'],s['frequency_hz'],s['level_dbfs_peak'])!=e or (
            s['start'],s['frames'],s['measure_start'],s['measure_frames'])!=(
                start,RATE,start+RATE//4,RATE//2):
            raise ValueError('Invalid segment metadata.')
    return m


def read_mono(path):
    with sf.SoundFile(str(path)) as f:
        if f.format not in ('WAV','WAVEX','RF64') or f.channels!=1 or f.samplerate!=RATE:
            raise ValueError('Expected mono WAV 48 kHz.')
        if not 1<=len(f)<=RATE*180:
            raise ValueError('Measurement audio must be 1 sample to 180 seconds.')
        x=f.read(dtype='float64')
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite WAV samples.')
    return x


def harmonic_metrics(x, freq, order=10):
    """Coherent sinusoidal least-squares coefficients; DC removed; THD excludes noise."""
    t=np.arange(len(x))/RATE
    orders=[k for k in range(1,order+1) if k*freq<RATE/2]
    basis=np.column_stack([np.ones(len(x))]+[
        fun(2*np.pi*k*freq*t) for k in orders for fun in (np.sin,np.cos)])
    coeff=np.linalg.lstsq(basis,x,rcond=None)[0]
    peaks=np.hypot(coeff[1::2],coeff[2::2])
    if peaks[0]<1e-8:
        return dict(fundamental_peak=float(peaks[0]),thd_percent=None,thdn_percent=None,
                    harmonic_dbc={},harmonic_orders=orders,dc=float(coeff[0]))
    residual=x-basis[:,:3]@coeff[:3]
    fund_rms=peaks[0]/math.sqrt(2)
    return dict(fundamental_peak=float(peaks[0]),
                thd_percent=float(100*np.linalg.norm(peaks[1:])/peaks[0]) if len(orders)>1 else None,
                thdn_percent=float(100*np.sqrt(np.mean(residual**2))/fund_rms),
                harmonic_dbc={str(k):db(p/peaks[0]) for k,p in zip(orders[1:],peaks[1:])},
                harmonic_orders=orders,dc=float(coeff[0]))


def measure(dry, output, manifest, delay=None, max_delay=4800):
    m=load_manifest(manifest,dry)
    x,y=read_mono(dry),read_mono(output)
    if len(x)!=m['measurement_frames']:
        raise ValueError('Unexpected source length.')
    if not 0<=max_delay<=24000:
        raise ValueError('max_delay must be 0–24000 samples.')
    if delay is None:
        n=min(2*RATE,len(x),len(y))
        delay,corr=estimate_delay(x[:n],y[:n],max_delay)
    else:
        delay=int(delay); corr=None
    rows=[]
    for s in m['segments']:
        start=s['measure_start']; end=start+s['measure_frames']
        if start+delay<0 or end+delay>len(y):
            raise ValueError('Output is missing measurement segments after alignment.')
        a=x[start:end]; b=y[start+delay:end+delay]
        source=harmonic_metrics(a,s['frequency_hz'])
        target=harmonic_metrics(b,s['frequency_hz'])
        peak=target['fundamental_peak']
        rows.append(dict(kind=s['kind'],frequency_hz=s['frequency_hz'],
                         level_dbfs_peak=s['level_dbfs_peak'],
                         gain_db=db(peak/source['fundamental_peak']),
                         output_fundamental_dbfs_peak=db(peak),
                         output_peak_dbfs=db(np.max(np.abs(b))),
                         near_full_scale_samples=int(np.count_nonzero(np.abs(b)>=.999)),
                         **target))
    return dict(version=VERSION,sample_rate=RATE,delay_samples=delay,
                delay_ms=1000*delay/RATE,alignment_correlation=corr,
                measurement_sha256=m['measurement_sha256'],rows=rows)


def compare_reports(reference,model):
    if reference.get('measurement_sha256') != model.get('measurement_sha256') or not reference.get('measurement_sha256'):
        raise ValueError('Reports must refer to the same measurement source.')
    if len(reference['rows'])!=len(model['rows']):
        raise ValueError('Incompatible measurement reports.')
    rows=[]
    for a,b in zip(reference['rows'],model['rows']):
        keys=('kind','frequency_hz','level_dbfs_peak')
        if any(a[k]!=b[k] for k in keys):
            raise ValueError('Incompatible measurement segments.')
        rows.append(dict(**{k:a[k] for k in keys},reference_gain_db=a['gain_db'],
                         model_gain_db=b['gain_db'],gain_error_db=b['gain_db']-a['gain_db'],
                         reference_thd_percent=a['thd_percent'],model_thd_percent=b['thd_percent'],
                         thd_error_percentage_points=None if a['thd_percent'] is None or b['thd_percent'] is None
                         else b['thd_percent']-a['thd_percent']))
    return dict(measurement_sha256=reference['measurement_sha256'],rows=rows,mean_absolute_gain_error_db=float(np.mean([abs(r['gain_error_db']) for r in rows])))


def render_model(model_path, dry, output, threads=6, block=4096, drive=.5):
    import torch
    from benchmark import MODELS
    from train_audio import load_checkpoint
    if not 1<=threads<=64 or not 64<=block<=16384:
        raise ValueError('Invalid threads/block.')
    if Path(dry).resolve()==Path(output).resolve() or Path(output).exists():
        raise FileExistsError('Choose a new output WAV.')
    torch.set_num_threads(threads)
    checkpoint=load_checkpoint(model_path)
    config=checkpoint['config']
    recurrent=config['model'] in ('lstm8','gru8')
    rate=config['sample_rate']
    if rate not in (48000,96000,192000) or (rate!=RATE and config['model'] not in MODELS) or config['context']!=(0 if recurrent else 8) or (recurrent and config.get('hidden')!=8):
        raise ValueError('Unsupported model configuration.')
    if not math.isfinite(drive) or not 0<=drive<=1:
        raise ValueError('Drive must be between 0 and 1.')
    parametric=config['model']=='drive_mlp'
    if recurrent:
        from dynamic_model import Dynamics
        model=Dynamics(config['model'])
    elif parametric:
        from parametric_model import DriveMLP
        if config.get('control')!='drive':raise ValueError('Invalid control metadata.')
        model=DriveMLP()
    else:
        model=MODELS[config['model']]()
    model.load_state_dict(checkpoint['weights'])
    model.eval()
    with sf.SoundFile(str(dry)) as src:
        if src.format not in ('WAV','WAVEX','RF64') or src.channels!=1 or src.samplerate!=rate:
            raise ValueError(f'Expected mono WAV at {rate} Hz.')
        out=Path(output)
        temp=out.with_name(out.name+'.tmp')
        try:
            with sf.SoundFile(str(temp),mode='w',samplerate=rate,channels=1,format='WAV',subtype='FLOAT') as dst, torch.no_grad():
                history=np.zeros(8,dtype='float32')
                state=None
                while True:
                    x=src.read(block,dtype='float32')
                    if not len(x): break
                    if recurrent:
                        pred,state=model(torch.from_numpy(x[None]),state)
                        p=pred.numpy()[0]
                    else:
                        z=np.concatenate([history,x])
                        samples=torch.from_numpy(z[None])
                        p=(model(samples,torch.tensor([[drive]],dtype=torch.float32)) if parametric else model(samples)).numpy()[0]
                        history=z[-8:].copy()
                    if not np.isfinite(p).all():
                        raise ValueError('Nonfinite model output.')
                    dst.write(p)
            temp.replace(out)
        finally:
            temp.unlink(missing_ok=True)


def write_report(path,obj):
    payload=json.dumps(obj,indent=2,allow_nan=False)
    with Path(path).open('x',encoding='utf-8') as f:
        f.write(payload)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    g=sub.add_parser('generate');g.add_argument('folder');g.add_argument('--seconds',type=int,default=60)
    m=sub.add_parser('measure');m.add_argument('dry');m.add_argument('wet');m.add_argument('manifest')
    m.add_argument('--delay',type=int);m.add_argument('--output',required=True)
    r=sub.add_parser('render');r.add_argument('model');r.add_argument('dry');r.add_argument('output');r.add_argument('--drive',type=float,default=.5)
    c=sub.add_parser('compare');c.add_argument('reference');c.add_argument('model');c.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='generate':
        generate(a.folder,training_seconds=a.seconds)
        print('Capture files generated:',a.folder)
    elif a.command=='measure':
        write_report(a.output,measure(a.dry,a.wet,a.manifest,a.delay))
        print('Report:',a.output)
    elif a.command=='render':
        render_model(a.model,a.dry,a.output,drive=a.drive)
        print('Model WAV:',a.output)
    else:
        write_report(a.output,compare_reports(json.loads(Path(a.reference).read_text(encoding='utf-8')),
                                             json.loads(Path(a.model).read_text(encoding='utf-8'))))
        print('Comparison:',a.output)


if __name__=='__main__':
    main()
