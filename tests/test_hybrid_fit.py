import json
import struct
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import soundfile as sf
from scipy.signal import lfilter
from capture_audio import generate,measure,write_report
from hybrid_fit import combine,refine_hybrid
from project_generator import parse_model,generate as project

def test_hybrid_binary(tmp_path):
    model=struct.pack('<8sIII',b'SILVERN1',1,48000,353)+struct.pack('<353f',*([0.]*353))
    h=np.zeros(1024,dtype='float32');h[0]=1;h[21]=.25
    data=combine(model,h)
    path=tmp_path/'hybrid.snm';path.write_bytes(data)
    assert parse_model(path)==(data,8)
    assert len(data)==5528
    assert data[20:1432]==model[20:]
    assert np.array_equal(np.frombuffer(data[1432:],dtype='<f4'),h)
    with pytest.raises(ValueError):combine(model,h*1000)
    with pytest.raises(ValueError):combine(b'bad',h)

def test_hybrid_end_to_end(tmp_path):
    root=tmp_path/'capture';manifest=generate(root,training_seconds=10)
    for stem in ('training','measurement'):
        x,sr=sf.read(root/(stem+'.wav'),dtype='float32')
        y=lfilter([.8]+[0.]*19+[.15],[1.],np.tanh(3*x)).astype('float32')
        sf.write(root/(stem+'_wet.wav'),np.r_[y,np.zeros(48000,dtype='float32')],sr,subtype='FLOAT')
    write_report(root/'capture_run.json',dict(sample_rate=48000,plugin={'identifier':'synthetic'},declared_latency_samples={'training':0,'measurement':0}))
    write_report(root/'measurement_report.json',measure(root/'measurement.wav',root/'measurement_wet.wav',root/'capture_manifest.json',delay=0))
    (root/'analysis').mkdir()
    write_report(root/'analysis'/'analyzer_report.json',dict(classification='nonlinear_colored',plugin_identifier='synthetic',measurement_sha256=manifest['measurement_sha256']))
    out=tmp_path/'fit'
    r=refine_hybrid(root,out,epochs=1,steps=2,batch=2,length=256,threads=2,rounds=1,alignment_confirmed=True)
    assert r['worst_validation_esr']<=r['baseline_esr']
    scores=[row['esr'] for row in r['hybrid_candidates'] if 'esr' in row]
    assert r['worst_validation_esr']==min([r['baseline_esr'],*scores])
    assert len(r['hybrid_candidates'])==3
    data,arch=parse_model(out/r['exported_model'])
    assert arch in (1,2,8)
    if r['selected_model']=='mlp_fir':assert arch==8 and r['worst_validation_esr']<r['baseline_esr']
    p=project(out,tmp_path/'generated','Silver Hybrid Test','Ghy1',authorized=True,experimental=True)
    assert p['architecture']==r['selected_model']
    with pytest.raises(FileExistsError):refine_hybrid(root,out,epochs=1,rounds=1,alignment_confirmed=True)

def test_requires_authorization(tmp_path):
    with pytest.raises(ValueError,match='Confirm'):refine_hybrid(tmp_path,tmp_path/'out')


def test_training_only_correction_improves_new_signal():
    from fir_fit import fit
    rng=np.random.default_rng(2026)
    x=rng.normal(0,.15,48000)
    z=.8*np.tanh(2*x)
    h=np.zeros(128);h[0]=.7;h[23]=-.2;h[75]=.1
    y=lfilter(h,[1.],z)
    found=fit(z,y,128)
    v=.8*np.tanh(2*rng.normal(0,.25,24000))
    reference=lfilter(h,[1.],v)
    corrected=lfilter(found,[1.],v)
    assert np.mean((corrected-reference)**2)<1e-6*np.mean((v-reference)**2)
