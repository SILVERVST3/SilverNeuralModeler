"""Offline aliasing benchmark: coherent 7 kHz tone, analytic saturation reference.

This tests sample-rate conversion and a known nonlinear system, not a trained model.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import firwin, resample_poly

BASE = 48000
TONE = 7000
SECONDS = 3
DRIVE = 3.0


def decimate(x, factor):
    if factor == 1:
        return np.asarray(x, dtype=np.float64)
    if factor not in (2, 4, 16):
        raise ValueError('Unsupported factor.')
    # Fixed 21.6 kHz cutoff, long Kaiser FIR; offline zero-phase only.
    taps = firwin(256*factor+1, .90/factor, window=('kaiser', 10.0))
    return resample_poly(x, 1, factor, window=taps)


def nonlinear(factor):
    rate = BASE*factor
    t = np.arange(SECONDS*rate, dtype=np.float64)/rate
    return decimate(np.tanh(DRIVE*np.sin(2*np.pi*TONE*t)), factor)[BASE:2*BASE]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def dbc(a, b):
    return 20*math.log10(max(a, 1e-15)/max(b, 1e-15))


def benchmark():
    ref = nonlinear(16)
    rows = []
    for factor in (1, 2, 4):
        y = nonlinear(factor)
        # With this coherent stimulus, only fundamental and 3rd harmonic
        # belong in band for ideal odd saturation. Remaining bins include aliases.
        spectrum = np.fft.rfft(y)/len(y)
        fundamental = abs(spectrum[TONE])*math.sqrt(2)
        harmonic = abs(spectrum[3*TONE])*math.sqrt(2)
        # Discard DC and the two legitimate harmonics; Nyquist is single-sided.
        residual = spectrum.copy()
        residual[[0,TONE,3*TONE]] = 0
        spur = float(np.sqrt(2*np.sum(np.abs(residual[1:-1])**2)+abs(residual[-1])**2))
        rows.append(dict(factor=factor, model_rate_hz=BASE*factor,
                         spur_dbc=dbc(spur,fundamental),
                         error_vs_reference_db=dbc(rms(y-ref),rms(ref)),
                         third_harmonic_dbc=dbc(harmonic,fundamental)))
    return dict(stimulus_hz=TONE,drive=DRIVE,reference_rate_hz=BASE*16,
                reference_note='Finite high-rate analytic tanh, not a neural or VST3 test',
                rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    report = benchmark()
    with Path(a.output).open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
