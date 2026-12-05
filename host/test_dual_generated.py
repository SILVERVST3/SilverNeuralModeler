"""Native integration: both generated controls affect the compiled output."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
from host_capture import call

def main():
    exe,bundle,folder=map(lambda p:Path(p).resolve(),sys.argv[1:])
    report=folder/'dual_parameters.json'
    r=call(exe,['parameters',bundle,report,0],report,folder/'dual_parameters.log',60)
    parameters={p['name']:p['index'] for p in r['parameters']}
    a,b=parameters['Model Control'],parameters['Model Control B']
    x,sr=sf.read(folder/'input.wav')
    for i,(u,v) in enumerate(((.25,.5),(.5,.75),(.75,.25))):
        report=folder/f'dual_{i}.json';wet=folder/f'dual_{i}.wav'
        r=call(exe,['render',bundle,report,0,folder/'input.wav',wet,a,u,b,v],report,folder/f'dual_{i}.log',60)
        assert r['latency_samples']==0
        actual={p['index']:p['normalized'] for p in r['parameters']}
        assert abs(actual[a]-u)<1e-4 and abs(actual[b]-v)<1e-4
        y,rate=sf.read(wet)
        expected=.8*np.tanh(2*np.r_[x,np.zeros(48000)]+u-v)
        assert rate==sr==48000 and y.shape==expected.shape
        assert np.max(np.abs(y-expected))<2e-6
    print('Native dual-control VST3 verified at three nondefault settings.')

if __name__=='__main__':main()
