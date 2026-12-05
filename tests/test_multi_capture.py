import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pytest
import soundfile as sf
import multi_capture as mc
import host_capture
from train_multi import train,read_manifest
from project_generator import generate as project,parse_model
from capture_audio import RATE

def test_dual_capture_and_training(tmp_path,monkeypatch):
    exe=tmp_path/'host.exe';exe.touch()
    bundle=tmp_path/'effect.vst3';bundle.mkdir()
    plugin=dict(index=0,identifier='test-dual',name='Synthetic',instrument=False)
    def param(k,v):
        return dict(index=k,name=['Drive','Tone','Gain'][k],normalized=v,automatable=True,discrete=False)
    def fake_generate(folder,seed,training_seconds):
        folder.mkdir()
        x=np.random.default_rng(seed).uniform(-.4,.4,RATE*2).astype('float32')
        sf.write(folder/'training.wav',x,RATE,subtype='FLOAT')
    def fake_call(exe,args,report,log,timeout):
        if args[0]=='inspect':return {'classes':[plugin]}
        if args[0]=='parameters':return {'plugin':plugin,'parameters':[param(0,.5),param(1,.5),param(2,.5)]}
        v={int(k):float(a) for k,a in zip(args[6::2],args[7::2])}
        x,sr=sf.read(args[4],dtype='float32')
        y=(.5+.4*v[1])*np.tanh((1+3*v[0])*x)*v[2]
        sf.write(args[5],np.r_[np.zeros(13,dtype='float32'),y,np.zeros(RATE-13,dtype='float32')],sr,subtype='FLOAT')
        return dict(plugin=plugin,parameters=[param(k,v[k]) for k in range(3)],latency_samples=13)
    monkeypatch.setattr(mc,'generate',fake_generate)
    monkeypatch.setattr(host_capture,'call',fake_call)
    root=tmp_path/'capture'
    r=mc.sweep_two(exe,bundle,root,0,[0,1],params=[(2,.75)],seconds=10,authorized=True)
    assert r['training_count']==9 and r['validation_count']==4
    assert r['alignment_warnings']==0
    params,rows,hashes=read_manifest(root)
    assert [p['index'] for p in params]==[0,1]
    assert {r['controls'] for r in rows if r['role']=='train'}==set(mc.TRAIN)
    assert {r['controls'] for r in rows if r['role']=='validation'}==set(mc.VALIDATION)
    out=tmp_path/'fit'
    report=train(root,out,epochs=1,steps=4,batch=2,length=256,threads=2,target_esr=1e-12,alignment_confirmed=True)
    assert report['selected_model']=='dual_mlp'
    assert report['worst_validation_esr']==max(r['esr'] for r in report['validation']['per_capture'])
    assert len(report['validation']['per_capture'])==4
    assert parse_model(out/report['exported_model'])[1]==9
    assert (out/'validation_3'/'model.wav').is_file()
    p=project(out,tmp_path/'project','Silver Dual Test','Gdu1',authorized=True,experimental=True)
    assert p['architecture']=='dual_mlp'
    manifest=root/'multi_captures.json';obj=json.loads(manifest.read_text())
    val=next(r for r in obj['captures'] if r['role']=='validation')
    val['dry']=obj['captures'][0]['dry']
    manifest.write_text(json.dumps(obj))
    with pytest.raises(ValueError,match='independent'):read_manifest(root)

def test_distinct_controls_required(tmp_path):
    exe=tmp_path/'host.exe';exe.touch()
    bundle=tmp_path/'effect.vst3';bundle.mkdir()
    with pytest.raises(ValueError,match='distinct'):mc.sweep_two(exe,bundle,tmp_path/'out',0,[1,1],authorized=True)
    with pytest.raises(ValueError,match='authorization'):mc.sweep_two(exe,bundle,tmp_path/'out',0,[0,1])
