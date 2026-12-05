import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from scipy.signal import butter,sosfilt
from auto_analyzer import probes,evaluate
from capture_audio import RATE

def report(colored=False,nonlinear=False):
    return {'rows':[{'kind':'response','gain_db':-12 if colored else 0},
                    {'kind':'response','gain_db':0},
                    {'kind':'level','gain_db':0,'thd_percent':.01},
                    {'kind':'level','gain_db':-3 if nonlinear else 0,
                     'thd_percent':3 if nonlinear else .01}]}

def test_unity():
    result=evaluate(probes(),report())
    assert result['classification']=='linear_flat'
    assert result['metrics']['additivity_relative_rms']<1e-6

def test_linear_filter():
    sos=butter(2,2000,fs=RATE,output='sos')
    result=evaluate({k:sosfilt(sos,x) for k,x in probes().items()},report(colored=True))
    assert result['classification']=='linear_colored'
    assert result['metrics']['homogeneity_relative_rms']<1e-6

def test_saturation():
    result=evaluate({k:.6*np.tanh(8*x) for k,x in probes().items()},report(nonlinear=True))
    assert result['classification']=='nonlinear'
    assert result['metrics']['additivity_relative_rms']>.01

def test_dynamic_recovery():
    # Peak-envelope gain state with a 250 ms release.
    def compressor(x):
        state=0.
        y=np.empty_like(x)
        decay=np.exp(-1/(.25*RATE))
        for i,s in enumerate(x):
            state=max(abs(float(s)),state*decay)
            y[i]=s*min(1.,.08/max(state,1e-8))
        return y
    result=evaluate({k:compressor(x) for k,x in probes().items()},report(nonlinear=True))
    assert result['classification']=='dynamic_or_memory'
    assert result['metrics']['recovery_late_vs_early_db']>1.

def test_unrepeatable_and_silent():
    y=probes()
    y['repeat']=y['repeat']+.03*np.random.default_rng(42).standard_normal(len(y['repeat']))
    assert evaluate(y,report())['classification']=='inconclusive'
    assert evaluate({k:np.zeros_like(x) for k,x in probes().items()},report())['classification']=='inconclusive'
    y['a'][0]=np.nan
    with pytest.raises(ValueError,match='Invalid aligned'):
        evaluate(y,report())
