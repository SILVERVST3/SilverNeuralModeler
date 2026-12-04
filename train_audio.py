"""Silver Neural Modeler v0.2.0: train compact models on aligned WAV pairs."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from benchmark import MODELS, step
from silver_audio import Pair, fingerprint


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k,v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def save_atomic(value, path):
    temp = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, temp)
    temp.replace(path)


def load_checkpoint(path):
    # Never enable arbitrary pickle execution for imported models.
    return torch.load(path, map_location='cpu', weights_only=True)


def batch(pair, starts, length, device):
    xy = [pair.read(int(i), length) for i in starts]
    return tuple(torch.from_numpy(np.stack(a)).to(device) for a in zip(*xy))


def select_device(backend, adapter):
    if backend == 'cpu':
        return torch.device('cpu')
    import torch_directml as dml
    names = [dml.device_name(i).rstrip(chr(0)) for i in range(dml.device_count())]
    if adapter is None:
        matches = [i for i,n in enumerate(names) if 'radeon' in n.lower() and '580' in n]
        if len(matches)==1:
            adapter = matches[0]
        elif len(names)==1:
            adapter = 0
        else:
            raise ValueError(f'Select --adapter: {names}')
    if not 0 <= adapter < len(names):
        raise ValueError(f'Invalid adapter: {names}')
    print('DirectML:', names[adapter], flush=True)
    return dml.device(adapter)


def choose_backend(args, pair, initial, start, length):
    if args.backend != 'auto':
        return args.backend
    timings = {}
    for name in ('cpu','dml'):
        try:
            device = select_device(name, args.adapter)
            model = MODELS[args.model]().to(device)
            model.load_state_dict(initial)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=False)
            x,y = batch(pair, start, length, device)
            for _ in range(2):
                step(model,opt,x,y)
            t = time.perf_counter()
            for _ in range(10):
                step(model,opt,x,y)
            timings[name] = time.perf_counter()-t
        except Exception as e:
            print(f'Probe {name} unavailable: {e}', flush=True)
    if not timings:
        raise RuntimeError('No working backend.')
    print('Backend probe seconds:', timings, flush=True)
    return min(timings, key=timings.get)


def evaluate(model, pair, start, end, device, length):
    model.eval()
    err = power = 0.
    count = 0
    with torch.no_grad():
        for i in range(start,end,length):
            x,y = batch(pair,[i],min(length,end-i),device)
            p = model(x)
            err += (p-y).square().sum().cpu().item()
            power += y.square().sum().cpu().item()
            count += y.numel()
    if power <= 1e-10 or not math.isfinite(err+power):
        raise ValueError('Silent or invalid validation audio.')
    esr = err/power
    return {'mse':err/count,'esr':esr,'snr_db':-10*math.log10(max(esr,1e-12))}


def render(model, pair, start, end, device, output, block=4096):
    model.eval()
    with sf.SoundFile(str(output), mode='w', samplerate=pair.sample_rate, channels=1,
                      format='WAV', subtype='FLOAT') as f, torch.no_grad():
        for i in range(start,end,block):
            x,_ = pair.read(i,min(block,end-i))
            pred = model(torch.from_numpy(x[None]).to(device)).cpu().numpy()[0]
            if not np.isfinite(pred).all():
                raise RuntimeError('Nonfinite render.')
            f.write(pred)


def train(args):
    rate = getattr(args, 'sample_rate', 48000)
    if rate not in (48000, 96000, 192000):
        raise ValueError('Unsupported sample rate.')
    if not (1 <= args.epochs <= 10000 and 1 <= args.steps <= 10000 and
            1 <= args.batch <= 64 and 64 <= args.length <= 4096 and
            1 <= args.threads <= 64 and 0 < args.lr <= .1 and 0 <= args.max_delay <= rate
            and 0 <= args.seed < 2**31):
        raise ValueError('Invalid training parameters.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    checkpoint = out/'checkpoint.pt'
    best_path = out/'best.pt'
    if not args.resume and (checkpoint.exists() or best_path.exists()):
        raise ValueError('Output already contains a model. Use --resume or a new directory.')
    with Pair(args.dry,args.wet,args.delay,args.max_delay,sample_rate=rate) as pair:
        # Disjoint contiguous validation region, with 8-sample guard to prevent shared context.
        split = int(pair.frames*.8)
        val_start = split+8
        if split < args.length or pair.frames-val_start < args.length:
            raise ValueError('Not enough aligned samples for training/validation blocks.')
        config = dict(version='0.2.0', model=args.model, sample_rate=rate, context=8,
                      delay=pair.delay, dry_sha256=fingerprint(args.dry), wet_sha256=fingerprint(args.wet),
                      frames=pair.frames, split=split, length=args.length, batch=args.batch,
                      steps=args.steps, seed=args.seed, lr=args.lr)
        state = load_checkpoint(checkpoint) if args.resume else None
        if state and state['config'] != config:
            raise ValueError('Resume requires identical WAVs and training settings (epochs/backend may change).')
        if state and not best_path.exists():
            raise ValueError('Resume requires best.pt in the same directory.')
        base = MODELS[args.model]()
        initial = copy.deepcopy(state['weights'] if state else base.state_dict())
        probe_starts = np.random.default_rng(args.seed).integers(0,split-args.length+1,size=args.batch)
        backend = choose_backend(args,pair,initial,probe_starts,args.length)
        device = select_device(backend,args.adapter)
        model = base.to(device)
        model.load_state_dict(initial)
        opt = torch.optim.Adam(model.parameters(),lr=args.lr,foreach=False)
        epoch0 = state['epoch'] if state else 0
        history = state['history'] if state else []
        if state:
            opt.load_state_dict(state['optimizer'])
        baseline = state['baseline'] if state else evaluate(model,pair,val_start,pair.frames,device,args.length)
        best = state['best_esr'] if state else float('inf')
        if args.epochs <= epoch0:
            raise ValueError('--epochs must exceed the completed epoch count.')
        print(f'Backend={backend}; delay={pair.delay}; frames={pair.frames}; validation={baseline}',flush=True)
        for row in history:
            print(json.dumps(row),flush=True)
        for epoch in range(epoch0+1,args.epochs+1):
            if getattr(args,'stop_file',None) and Path(args.stop_file).exists():
                print('STOPPED_AT_CHECKPOINT',flush=True)
                return None
            rng = np.random.default_rng(args.seed+epoch)
            model.train()
            losses = []
            for _ in range(args.steps):
                starts = rng.integers(0,split-args.length+1,size=args.batch)
                x,y = batch(pair,starts,args.length,device)
                losses.append(step(model,opt,x,y))
            scores = evaluate(model,pair,val_start,pair.frames,device,args.length)
            weights = cpu_tree(model.state_dict())
            if not all(torch.isfinite(v).all() for v in weights.values()):
                raise RuntimeError('Nonfinite weights.')
            row = dict(epoch=epoch,train_mse=float(np.mean(losses)),**scores)
            history.append(row)
            if scores['esr'] < best:
                best = scores['esr']
                save_atomic(dict(config=config,weights=weights,epoch=epoch,metrics=scores),best_path)
            save_atomic(dict(config=config,weights=weights,optimizer=cpu_tree(opt.state_dict()),
                             epoch=epoch,history=history,baseline=baseline,best_esr=best),checkpoint)
            print(json.dumps(row),flush=True)
            if getattr(args,'stop_file',None) and Path(args.stop_file).exists():
                print('STOPPED_AT_CHECKPOINT',flush=True)
                return None
        best_state = load_checkpoint(best_path)
        model.load_state_dict(best_state['weights'])
        render(model,pair,val_start,pair.frames,device,out/'validation_model.wav')
        with sf.SoundFile(str(out/'validation_target.wav'),mode='w',samplerate=rate,channels=1,
                          format='WAV',subtype='FLOAT') as f:
            for i in range(val_start,pair.frames,4096):
                _,y = pair.read(i,min(4096,pair.frames-i))
                f.write(y)
        report = dict(config=config,backend=backend,alignment_correlation=pair.correlation,
                      baseline=baseline,best=best_state['metrics'],best_epoch=best_state['epoch'],history=history)
        (out/'training_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dry'); p.add_argument('wet')
    p.add_argument('--output',default='runs/first')
    p.add_argument('--model',choices=MODELS,default='mlp')
    p.add_argument('--backend',choices=['cpu','dml','auto'],default='cpu')
    p.add_argument('--adapter',type=int)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--length',type=int,default=1024)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--sample-rate',type=int,choices=[48000,96000,192000],default=48000,
                   help='Native capture rate; 96/192 kHz are offline experiments only.')
    p.add_argument('--delay',type=int,help='Alignment delay in samples at the selected rate.')
    p.add_argument('--max-delay',type=int,default=4800)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-file',help='Stop between epochs when this file exists.')
    train(p.parse_args())


if __name__=='__main__':
    main()
