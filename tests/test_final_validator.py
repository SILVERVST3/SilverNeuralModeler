import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
import pytest
import final_validator as fv
from silver_audio import fingerprint

def fixture(tmp_path,monkeypatch):
    host=tmp_path/'host.exe';host.touch()
    original=tmp_path/'original.vst3';original.mkdir()
    generated=tmp_path/'generated.vst3';generated.mkdir()
    dry=tmp_path/'new.wav'
    x=(.2*np.sin(2*np.pi*997*np.arange(48000)/48000)).astype('float32')
    sf.write(dry,x,48000,subtype='FLOAT')
    def fake_call(exe,args,report,log,timeout):
        bundle=Path(args[1])
        delay=13 if bundle==original else 137
        gain=1. if bundle==original else .5
        values=[dict(index=int(k),normalized=float(v)) for k,v in zip(args[6::2],args[7::2])]
        sf.write(args[5],np.r_[np.zeros(delay,dtype='float32'),gain*x,np.zeros(48000-delay,dtype='float32')],48000,subtype='FLOAT')
        return dict(plugin={'identifier':bundle.stem},parameters=values,latency_samples=delay)
    monkeypatch.setattr(fv,'call',fake_call)
    return host,original,generated,dry

def test_latency_aligned_comparison(tmp_path,monkeypatch):
    paths=fixture(tmp_path,monkeypatch)
    out=tmp_path/'results'
    run=tmp_path/'run';run.mkdir()
    (run/'refinement_report.json').write_text(json.dumps({'capture_fingerprints':{'training.wav':'unrelated'}}))
    r=fv.validate(*paths,out,original_param=[(0,.5)],training_run=run,authorized=True,alignment_confirmed=True)
    assert r['training_hash_exclusion_checked']
    assert r['metrics']['esr']==pytest.approx(.25)
    assert r['metrics']['snr_db']==pytest.approx(6.0205999)
    assert not r['quality_target_met']
    assert (out/'final_validation.json').is_file()
    assert len(sf.read(out/'generated_aligned.wav')[0])==48000
    with pytest.raises(FileExistsError):fv.validate(*paths,out,authorized=True,alignment_confirmed=True)

def test_reused_audio_and_confirmation(tmp_path,monkeypatch):
    paths=fixture(tmp_path,monkeypatch);out=tmp_path/'results'
    run=tmp_path/'run';run.mkdir()
    (run/'refinement_report.json').write_text(json.dumps({'capture_fingerprints':{'training.wav':fingerprint(paths[-1])}}))
    with pytest.raises(ValueError,match='fresh audio'):
        fv.validate(*paths,out,training_run=run,authorized=True,alignment_confirmed=True)
    with pytest.raises(ValueError,match='Confirm'):
        fv.validate(*paths,out)
    assert not out.exists()
