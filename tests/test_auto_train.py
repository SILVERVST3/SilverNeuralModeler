import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import soundfile as sf
import pytest
from capture_audio import generate, measure, write_report
from demo_parametric import generate as param_demo
from auto_train import run, score
from silver_audio import fingerprint

def test_score_latency_and_gain(tmp_path):
    x=np.linspace(-.2,.2,48000,dtype='float32')
    a,b,c=[tmp_path/n for n in ('dry.wav','wet.wav','pred.wav')]
    sf.write(a,x,48000,subtype='FLOAT')
    sf.write(b,np.r_[np.zeros(137,dtype='float32'),x,np.zeros(100,dtype='float32')],48000,subtype='FLOAT')
    sf.write(c,x*.5,48000,subtype='FLOAT')
    r=score(a,b,c,137)
    assert r['esr']==pytest.approx(.25)
    assert r['rms_delta_db']==pytest.approx(-6.0205999)
    assert r['frames']==48000

def test_parametric_automatic_export(tmp_path):
    root=tmp_path/'capture';param_demo(root,seconds=1)
    out=tmp_path/'result'
    r=run(root,out,epochs=1,steps=4,batch=2,length=256,threads=2,target_esr=1e-12,alignment_confirmed=True)
    assert r['selected']['model']=='drive_mlp'
    assert not r['quality_target_met']
    assert r['exported_model']=='candidate_unvalidated.snm'
    assert (out/r['exported_model']).stat().st_size==1560
    assert (out/'validation_0'/'reference.wav').is_file()
    assert (out/'validation_1'/'comparison.json').is_file()
    assert r['worst_validation_esr']>=r['selected']['validation']['esr']
    assert json.loads((out/'auto_train_report.json').read_text())==r
    with pytest.raises(FileExistsError):run(root,out,epochs=1,steps=1,batch=2,length=256,threads=2,alignment_confirmed=True)

def test_fixed_candidates_and_independent_measurement(tmp_path):
    root=tmp_path/'capture'
    manifest=generate(root,training_seconds=10)
    for tag in ('training','measurement'):
        x,sr=sf.read(root/(tag+'.wav'),dtype='float32')
        sf.write(root/(tag+'_wet.wav'),np.r_[.8*x,np.zeros(48000,dtype='float32')],sr,subtype='FLOAT')
    write_report(root/'capture_run.json',dict(sample_rate=48000,plugin={'identifier':'test'},declared_latency_samples={'training':0,'measurement':0}))
    write_report(root/'measurement_report.json',measure(root/'measurement.wav',root/'measurement_wet.wav',root/'capture_manifest.json',delay=0))
    (root/'analysis').mkdir()
    write_report(root/'analysis'/'analyzer_report.json',dict(classification='linear_flat',plugin_identifier='test',measurement_sha256=manifest['measurement_sha256']))
    out=tmp_path/'result'
    r=run(root,out,epochs=1,steps=2,batch=2,length=1024,threads=2,target_esr=1e-12,alignment_confirmed=True)
    assert {x['model'] for x in r['candidates']}=={'mlp','tcn'}
    assert r['selected']['validation']['esr']==min(x['validation']['esr'] for x in r['candidates'])
    assert (out/'reference.wav').is_file()
    assert (out/'mlp'/'measurement_comparison.json').is_file()
    assert (out/r['exported_model']).is_file()

def test_alignment_confirmation(tmp_path):
    with pytest.raises(ValueError,match='confirm'):
        run(tmp_path,tmp_path/'out')
    assert not (tmp_path/'out').exists()
