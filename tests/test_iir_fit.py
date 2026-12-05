import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt, lfilter
from capture_audio import generate, measure, write_report
from iir_fit import fit, validate_coefficients, fit_capture
from auto_refine import refine
from project_generator import generate as project, parse_model
import iir_fit

def test_identify_low_frequency_filter():
    x=np.random.default_rng(43).normal(0,.1,96000)
    target=butter(2,60,fs=48000,output='sos')
    y=sosfilt(target,x)
    weights=fit(x,y,2)
    pred=sosfilt(validate_coefficients(weights),x)
    assert np.mean((pred-y)**2)/np.mean(y*y)<1e-6
    invalid=weights.copy();invalid[4]=1.
    with pytest.raises(ValueError,match='stability'):validate_coefficients(invalid)

def make_capture(root,processor):
    manifest=generate(root,training_seconds=10)
    for stem in ('training','measurement'):
        x,sr=sf.read(root/(stem+'.wav'),dtype='float32')
        y=processor(x).astype('float32')
        sf.write(root/(stem+'_wet.wav'),np.r_[np.zeros(23,dtype='float32'),y,np.zeros(48000-23,dtype='float32')],sr,subtype='FLOAT')
    write_report(root/'capture_run.json',dict(sample_rate=48000,plugin={'identifier':'synthetic'},declared_latency_samples={'training':23,'measurement':23}))
    write_report(root/'measurement_report.json',measure(root/'measurement.wav',root/'measurement_wet.wav',root/'capture_manifest.json',delay=23))
    (root/'analysis').mkdir()
    write_report(root/'analysis'/'analyzer_report.json',dict(classification='linear_colored',plugin_identifier='synthetic',measurement_sha256=manifest['measurement_sha256']))

def test_iir_capture_to_project(tmp_path):
    root=tmp_path/'capture'
    sos=butter(2,200,fs=48000,output='sos')
    make_capture(root,lambda x:sosfilt(sos,x))
    out=tmp_path/'fit'
    r=refine(root,out,epochs=1,rounds=1,prefer_linear_dsp=True,alignment_confirmed=True)
    assert r['selected_model']=='iir6'
    assert r['quality_target_met'] and r['worst_validation_esr']<1e-4
    assert r['selected_order'] in (1,2,4,6)
    b,arch=parse_model(out/r['exported_model'])
    assert arch==7 and len(b)==80
    assert (out/f"iir_{r['selected_order']}"/'response.json').is_file()
    p=project(out,tmp_path/'generated','Silver IIR Test','Gii1',authorized=True)
    assert p['architecture']=='iir6'
    with pytest.raises(FileExistsError):fit_capture(root,out,alignment_confirmed=True)

def test_fir_fallback(tmp_path,monkeypatch):
    root=tmp_path/'capture'
    h=np.zeros(128);h[0]=.8;h[21]=-.15;h[71]=.08
    make_capture(root,lambda x:lfilter(h,[1.],x))
    def reject(*args):raise ValueError('unstable test candidate')
    monkeypatch.setattr(iir_fit,'fit',reject)
    out=tmp_path/'fit'
    r=fit_capture(root,out,alignment_confirmed=True)
    assert r['selected_family']=='fir_fallback'
    assert r['selected_model']=='fir1024'
    assert r['quality_target_met']
    assert len(r['iir_candidates'])==4
    assert parse_model(out/r['exported_model'])[1]==6

def test_requires_authorization(tmp_path):
    with pytest.raises(ValueError,match='Confirm'):fit_capture(tmp_path,tmp_path/'out')
