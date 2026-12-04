import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import soundfile as sf
from scipy.signal import lfilter
from capture_audio import generate,measure,write_report
from fir_fit import fit,fit_capture
from auto_refine import refine
from project_generator import generate as project,parse_model

def test_fit_known_impulse_response():
    rng=np.random.default_rng(123)
    x=rng.normal(0,.1,48000)
    h=np.zeros(128);h[0]=.7;h[17]=-.2;h[100]=.05
    y=lfilter(h,[1],x)
    found=fit(x,y,128)
    assert len(found)==1024
    assert np.max(np.abs(found[:128]-h))<.001
    assert np.count_nonzero(found[128:])==0
    with pytest.raises(ValueError):fit(x*0,y,128)

def test_fir_capture_to_project(tmp_path):
    root=tmp_path/'capture';manifest=generate(root,training_seconds=10)
    h=np.zeros(128);h[0]=.8;h[21]=-.15;h[71]=.08
    for stem in ('training','measurement'):
        x,sr=sf.read(root/(stem+'.wav'),dtype='float32')
        y=lfilter(h,[1.],x).astype('float32')
        sf.write(root/(stem+'_wet.wav'),np.r_[np.zeros(37,dtype='float32'),y,np.zeros(48000-37,dtype='float32')],sr,subtype='FLOAT')
    write_report(root/'capture_run.json',dict(sample_rate=48000,plugin={'identifier':'synthetic'},declared_latency_samples={'training':37,'measurement':37}))
    write_report(root/'measurement_report.json',measure(root/'measurement.wav',root/'measurement_wet.wav',root/'capture_manifest.json',delay=37))
    (root/'analysis').mkdir()
    write_report(root/'analysis'/'analyzer_report.json',dict(classification='linear_colored',plugin_identifier='synthetic',measurement_sha256=manifest['measurement_sha256']))
    out=tmp_path/'fit'
    r=refine(root,out,epochs=1,rounds=1,prefer_fir=True,alignment_confirmed=True)
    assert r['selected_model']=='fir1024'
    assert r['quality_target_met'] and r['worst_validation_esr']<1e-4
    assert len(r['candidates'])==3
    b,arch=parse_model(out/r['exported_model'])
    assert arch==6 and len(b)==4116
    assert (out/f"fir_{r['selected_taps']}"/'response.json').is_file()
    p=project(out,tmp_path/'generated','Silver FIR Test','Gfi1',authorized=True)
    assert p['architecture']=='fir1024'
    with pytest.raises(FileExistsError):fit_capture(root,out,alignment_confirmed=True)

def test_requires_authorization(tmp_path):
    with pytest.raises(ValueError,match='Confirm'):fit_capture(tmp_path,tmp_path/'out')
