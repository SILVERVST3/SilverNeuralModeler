"""Silver Neural Modeler phase 1: reproducible synthetic audio training benchmark."""
import argparse
import copy
import json
import math
import platform
import statistics
import time
import traceback
import warnings
from pathlib import Path

import torch
from torch import nn


class AudioMLP(nn.Module):
    """Causal nonlinear FIR-style model, one prediction per audio sample."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x.unfold(-1, 9, 1)).squeeze(-1)


class AudioTCN(nn.Module):
    """Causal 9-sample receptive field without backend-specific padding."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(1, 16, 5), nn.Tanh(),
                                 nn.Conv1d(16, 16, 5), nn.Tanh(), nn.Conv1d(16, 1, 1))

    def forward(self, x):
        return self.net(x.unsqueeze(1)).squeeze(1)


MODELS = {'mlp': AudioMLP, 'tcn': AudioTCN}


def data(batch, length, seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(length + 8, dtype=torch.float32) / 48000
    freqs = torch.rand(batch, 3, 1, generator=g) * 5000 + 40
    phases = torch.rand(batch, 3, 1, generator=g) * (2 * math.pi)
    x = torch.sin(2 * math.pi * freqs * t + phases).mean(1)
    x = (x * (torch.rand(batch, 1, generator=g) * .9 + .1)
         + .035 * torch.randn(batch, length + 8, generator=g)).clamp(-1, 1)
    y = torch.tanh(2 * x[:, 8:] + .35 * x[:, 7:-1] - .15 * x[:, :-8]) * .7
    return x.contiguous(), y.contiguous()


def metrics(model, dataset, device):
    model.eval()
    with torch.no_grad():
        x, y = dataset
        p = model(x.to(device)).cpu()
        mse = (p-y).square().mean().item()
        esr = mse / max(y.square().mean().item(), 1e-12)
        if not math.isfinite(esr):
            raise RuntimeError('Nonfinite validation metric')
        return {'mse': mse, 'esr': esr, 'snr_db': -10*math.log10(max(esr, 1e-12))}, p


def step(model, optimizer, x, y):
    optimizer.zero_grad(set_to_none=True)
    loss = (model(x)-y).square().mean()
    loss.backward()
    optimizer.step()
    # Reading a weight after the update waits for queued work, including optimizer.
    first = next(model.parameters()).detach().reshape(-1)[0].cpu().item()
    value = loss.detach().cpu().item()
    if not (math.isfinite(first) and math.isfinite(value)):
        raise RuntimeError('Nonfinite training value')
    return value


def run(name, device, args):
    torch.manual_seed(args.seed)
    base = MODELS[name]()
    initial = copy.deepcopy(base.state_dict())
    batches = [data(args.batch, args.length, args.seed+i+1) for i in range(8)]
    validation = data(args.batch, args.length, args.seed+10000)
    batches = [(x.to(device), y.to(device)) for x, y in batches]
    model = MODELS[name]().to(device)
    model.load_state_dict(initial)
    opt = torch.optim.Adam(model.parameters(), lr=.003, foreach=False)
    model.train()
    for i in range(args.warmup):
        step(model, opt, *batches[i % len(batches)])
    # Reset weights and optimizer; identical training for both devices.
    model.load_state_dict(initial)
    opt = torch.optim.Adam(model.parameters(), lr=.003, foreach=False)
    before, _ = metrics(model, validation, device)
    model.train()
    times, losses = [], []
    for i in range(args.steps):
        start = time.perf_counter()
        loss = step(model, opt, *batches[i % len(batches)])
        times.append(time.perf_counter()-start)
        losses.append(loss)
    after, pred = metrics(model, validation, device)
    # Validate all final weights, not only the sampled synchronization scalar.
    if not all(torch.isfinite(p.detach().cpu()).all().item() for p in model.parameters()):
        raise RuntimeError('Nonfinite model weights')
    elapsed = sum(times)
    return {'status': 'ok', 'parameters': sum(p.numel() for p in model.parameters()),
            'seconds': elapsed, 'median_step_ms': statistics.median(times)*1000,
            'samples_per_second': args.steps*args.batch*args.length/elapsed,
            'initial_validation': before, 'final_validation': after,
            'loss_first': losses[0], 'loss_last': losses[-1],
            'improved': after['mse'] < before['mse']}, pred


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['both', 'cpu', 'dml'], default='both')
    p.add_argument('--model', choices=['all', *MODELS], default='all')
    p.add_argument('--adapter', type=int, default=None, help='DirectML adapter index; auto-select RX 580 by default')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--length', type=int, default=1024)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--output', default='benchmark_result.json')
    args = p.parse_args()
    if not (1 <= args.batch <= 64 and 64 <= args.length <= 4096 and 1 <= args.steps <= 10000
            and 0 <= args.warmup <= 100 and 1 <= args.threads <= 64 and 0 <= args.seed < 2**31):
        p.error('Invalid benchmark parameters; see README for supported ranges.')
    torch.set_num_threads(args.threads)
    report = {'version': '0.1.0', 'system': platform.platform(), 'processor': platform.processor(),
              'python': platform.python_version(), 'torch': str(torch.__version__),
              'settings': vars(args), 'sample_rate': 48000, 'devices': {}, 'results': {}, 'comparisons': {}}
    devices = {}
    if args.backend in ('both', 'cpu'):
        devices['cpu'] = torch.device('cpu')
        report['devices']['cpu'] = {'status': 'ok', 'threads': args.threads}
    if args.backend in ('both', 'dml'):
        try:
            import torch_directml as dml
            names = [dml.device_name(i) for i in range(dml.device_count())]
            idx = args.adapter
            if idx is None:
                matches = [i for i, n in enumerate(names) if '580' in n and 'radeon' in n.lower()]
                if len(matches) == 1:
                    idx = matches[0]
                elif len(names) == 1:
                    idx = 0
                else:
                    raise RuntimeError(f'Select --adapter explicitly: {names}')
            if not 0 <= idx < len(names):
                raise RuntimeError(f'Invalid adapter index: {idx}; available: {names}')
            device = dml.device(idx)
            a = torch.tensor([2.0], device=device)
            if (a*a).cpu().item() != 4:
                raise RuntimeError('DirectML smoke test failed')
            devices['dml'] = device
            report['devices']['dml'] = {'status': 'ok', 'adapter': idx, 'name': names[idx], 'all_adapters': names}
            print('DirectML:', names[idx], flush=True)
        except Exception as exc:
            report['devices']['dml'] = {'status': 'error', 'error': str(exc), 'traceback': traceback.format_exc()}
            print('DirectML unavailable:', exc, flush=True)
    models = list(MODELS) if args.model == 'all' else [args.model]
    for name in models:
        report['results'][name] = {}
        preds = {}
        for backend, device in devices.items():
            print(f'Training {name} on {backend}...', flush=True)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always')
                try:
                    result, preds[backend] = run(name, device, args)
                except Exception as exc:
                    result = {'status': 'error', 'error': str(exc), 'traceback': traceback.format_exc()}
                result['warnings'] = list(dict.fromkeys(str(w.message) for w in captured))
            report['results'][name][backend] = result
            print(json.dumps({k: v for k,v in result.items() if k != 'traceback'}, ensure_ascii=False), flush=True)
        if 'cpu' in preds and 'dml' in preds:
            c, d = report['results'][name]['cpu'], report['results'][name]['dml']
            report['comparisons'][name] = {'dml_speedup': c['seconds']/d['seconds'],
                    'prediction_rmse': (preds['cpu']-preds['dml']).square().mean().sqrt().item(),
                    'both_improved': c['improved'] and d['improved']}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print('Report:', output.resolve(), flush=True)
    return 0 if all(v['status']=='ok' for v in report['devices'].values()) and all(
        r['status']=='ok' for group in report['results'].values() for r in group.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
