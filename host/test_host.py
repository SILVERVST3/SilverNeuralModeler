"""Integration smoke test using the suite's own Player without a neural model."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
from host_capture import capture,call
from adaptive_capture import sweep

def main():
    exe,bundle,folder=map(Path,sys.argv[1:])
    summary=capture(exe,bundle,folder,seconds=10,authorized=True,analyze=True)
    for name in ('measurement','training'):
        dry,sr=sf.read(folder/(name+'.wav'),dtype='float32')
        wet,sr2=sf.read(folder/(name+'_wet.wav'),dtype='float32')
        assert sr==sr2==48000 and len(wet)==len(dry)+48000
        assert np.max(np.abs(wet[:len(dry)]-dry))<1e-6
        assert np.max(np.abs(wet[len(dry):]))<1e-6
    report=json.loads((folder/'measurement_report.json').read_text())
    assert len(report['rows'])==27
    assert max(abs(r['gain_db']) for r in report['rows'])<.001
    assert summary['declared_latency_samples']=={'measurement':0,'training':0}
    assert summary['analyzer']['classification']=='linear_flat'
    assert summary['analyzer']['metrics']['additivity_relative_rms']<1e-5
    pfile=folder/'native_parameters.json'
    params=call(exe.resolve(),['parameters',bundle.resolve(),pfile.resolve(),0],
                pfile,folder/'native_parameters.log',60)['parameters']
    control=next(p['index'] for p in params if p['automatable'] and not p['discrete'])
    result=sweep(exe,bundle,folder/'sweep',0,control,seconds=10,authorized=True)
    assert result['training_count']==5 and result['validation_count']==2
    assert result['alignment_warnings']==0
    print('Native parametric sweep passed')
    print('Auto Analyzer native unity test passed')
    print('Host integration smoke test passed: native VST3 unity, WAV capture, 27 measurements')

if __name__=='__main__':main()
