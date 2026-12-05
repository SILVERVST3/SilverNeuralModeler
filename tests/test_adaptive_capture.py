import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import soundfile as sf
import adaptive_capture as ac
import host_capture
from capture_audio import RATE

def test_interpolation():
    x=np.array([.1,-.2,.3])
    assert ac.interpolation_error(2*x,x,3*x)<1e-12
    assert ac.interpolation_error(x,x*0,x*0)==pytest.approx(1)
    assert ac.interpolation_error(x*0,x,x) is None

def test_sweep_end_to_end(tmp_path,monkeypatch):
    exe=tmp_path/'host.exe';exe.touch()
    bundle=tmp_path/'target.vst3';bundle.mkdir()
    plugin={'index':0,'identifier':'test-effect','name':'Synthetic','instrument':False}
    def param(k,v,discrete=False):
        return dict(index=k,name=['Drive','Gain','Mode'][k],normalized=v,automatable=True,discrete=discrete)
    def fake_generate(folder,seed,training_seconds):
        folder.mkdir()
        rng=np.random.default_rng(seed)
        x=rng.uniform(-.4,.4,(training_seconds+2)*RATE).astype('float32')
        sf.write(folder/'training.wav',x,RATE,subtype='FLOAT')
    def fake_call(exe,args,report,log,timeout):
        mode=args[0]
        if mode=='inspect':return {'classes':[plugin]}
        if mode=='parameters':return {'plugin':plugin,'parameters':[param(0,.5),param(1,.5),param(2,0,True)]}
        values={int(k):float(v) for k,v in zip(args[6::2],args[7::2])}
        d=values[0];g=values[1]
        x,sr=sf.read(args[4],dtype='float32')
        y=np.tanh((1+20*d*d)*x)*g
        sf.write(args[5],np.r_[np.zeros(13,dtype='float32'),y,np.zeros(RATE-13,dtype='float32')],sr,subtype='FLOAT')
        return {'plugin':plugin,'parameters':[param(0,d),param(1,g),param(2,0,True)],'latency_samples':13}
    monkeypatch.setattr(ac,'generate',fake_generate);monkeypatch.setattr(host_capture,'call',fake_call)
    out=tmp_path/'capture'
    result=ac.sweep(exe,bundle,out,0,0,[(1,.4)],seconds=10,authorized=True,threshold=.001,max_extra=1)
    manifest=json.loads((out/'captures.json').read_text())
    train=[r for r in manifest['captures'] if r['role']=='train']
    val=[r for r in manifest['captures'] if r['role']=='validation']
    assert len(train)==6 and len(val)==2
    assert {r['drive'] for r in train}.issuperset(ac.TRAIN)
    assert {r['drive'] for r in val}==set(ac.VALIDATION)
    assert not {r['drive'] for r in train}&{r['drive'] for r in val}
    assert train[0]['dry']!=val[0]['dry']
    assert all(r['delay']==13 for r in train+val)
    assert result['training_count']==6 and result['alignment_warnings']==0
    assert all((out/r['dry']).is_file() and (out/r['wet']).is_file() for r in train+val)
    assert len([r for r in result['captures'] if r['stage']=='probe' and r['included']])==1
    with pytest.raises(FileExistsError):
        ac.sweep(exe,bundle,out,0,0,authorized=True)

def test_rejects_invalid_settings(tmp_path):
    with pytest.raises(RuntimeError,match='retain'):
        ac.verify_settings({'plugin':{'identifier':'x'},'parameters':[{'index':0,'normalized':.1}]},'x',[(0,.9)])
    with pytest.raises(ValueError,match='authorization'):
        ac.sweep('host.exe','x.vst3',tmp_path/'out',0,0)
