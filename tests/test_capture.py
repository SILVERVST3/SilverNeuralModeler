import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
import pytest
import torch
from capture_audio import generate, measure, compare_reports, harmonic_metrics, render_model, RATE
from benchmark import MODELS


def test_known_harmonics():
    t=np.arange(RATE//2)/RATE
    x=.5*np.sin(2*np.pi*1000*t)+.05*np.sin(2*np.pi*3000*t)
    r=harmonic_metrics(x,1000)
    assert r['thd_percent']==pytest.approx(10,abs=1e-8)
    assert r['thdn_percent']==pytest.approx(10,abs=1e-8)
    assert r['harmonic_dbc']['3']==pytest.approx(-20,abs=1e-8)
    assert harmonic_metrics(np.zeros_like(x),1000)['thd_percent'] is None


def test_calibrated_capture(tmp_path):
    generate(tmp_path,training_seconds=10)
    dry=tmp_path/'measurement.wav'
    manifest=tmp_path/'capture_manifest.json'
    x,sr=sf.read(dry,dtype='float32')
    wet=tmp_path/'wet.wav'
    sf.write(wet,np.r_[np.zeros(137),x*.5],sr,subtype='FLOAT')
    r=measure(dry,wet,manifest)
    assert r['delay_samples']==137
    assert len(r['rows'])==27
    for row in r['rows']:
        assert row['gain_db']==pytest.approx(-6.0206,abs=1e-3)
        if row['thd_percent'] is not None:
            assert row['thd_percent']<.001
    assert compare_reports(r,r)['mean_absolute_gain_error_db']==0
    with pytest.raises(FileExistsError):
        generate(tmp_path,training_seconds=10)
    x[0]=.1
    sf.write(dry,x,sr,subtype='FLOAT')
    with pytest.raises(ValueError,match='manifest'):
        measure(dry,wet,manifest)


def test_render_stream_continuity(tmp_path):
    torch.manual_seed(123)
    model=MODELS['mlp']()
    ck=tmp_path/'best.pt'
    torch.save(dict(config=dict(model='mlp',sample_rate=48000,context=8),weights=model.state_dict()),ck)
    x=np.random.default_rng(1).normal(0,.1,12345).astype('float32')
    dry=tmp_path/'dry.wav'
    sf.write(dry,x,RATE,subtype='FLOAT')
    out=tmp_path/'model.wav'
    render_model(ck,dry,out,threads=2,block=1024)
    y,_=sf.read(out,dtype='float32')
    with torch.no_grad():
        expected=model(torch.from_numpy(np.pad(x,(8,0))[None])).numpy()[0]
    assert np.allclose(y,expected,atol=1e-6)
    with pytest.raises(FileExistsError):
        render_model(ck,dry,out)
