import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from argparse import Namespace
import json
import numpy as np
import pytest
import soundfile as sf
import torch
from demo_multi import generate
from multiparametric_model import MultiMLP
from train_multi import read_manifest,train,render
from export_model import export_model


@pytest.mark.parametrize('n',[2,3,4])
def test_control_tensor(n):
    torch.manual_seed(9)
    m=MultiMLP(n);x=torch.randn(2,72)
    lo=torch.zeros(2,1,n)
    for i in range(n):
        hi=lo.clone();hi[:,:,i]=1
        assert not torch.allclose(m(x,lo),m(x,hi))
    y=m(x,torch.rand(2,64,n));assert y.shape==(2,64)
    y.mean().backward()
    assert all(p.grad is not None for p in m.parameters())
    with pytest.raises(ValueError):m(x,torch.zeros(2,1,n+1))


def test_train_resume_render(tmp_path):
    manifest=generate(tmp_path/'captures',seconds=1)
    out=tmp_path/'run'
    a=Namespace(manifest=manifest,output=out,epochs=2,steps=32,batch=8,length=256,
                threads=2,lr=.003,seed=2026,resume=False)
    r=train(a)
    assert r['best']['esr']<r['baseline']['esr']
    assert len(r['best']['per_capture'])==2 and len(r['test']['per_capture'])==1
    assert r['test']['per_capture'][0]['values']==[.375,.625]
    a.resume=True;a.epochs=3
    assert len(train(a)['history'])==3
    dry=manifest.parent/'dry_11.wav'
    render(out/'best.pt',dry,out/'a.wav',[0.,.5],block=256,threads=2)
    render(out/'best.pt',dry,out/'b.wav',[1.,.5],block=1024,threads=2)
    render(out/'best.pt',dry,out/'c.wav',[0.,.5],block=1024,threads=2)
    render(out/'best.pt',dry,out/'d.wav',[0.,1.],block=1024,threads=2)
    x,sr=sf.read(out/'a.wav');y,_=sf.read(out/'b.wav');z,_=sf.read(out/'c.wav');w,_=sf.read(out/'d.wav')
    assert sr==48000 and len(x)==48000 and np.isfinite(x).all()
    assert np.allclose(x,z,atol=2e-6) and not np.allclose(x,y) and not np.allclose(x,w)
    import struct
    snm=out/'multi.snm'
    assert export_model(out/'best.pt',snm)==417
    data=snm.read_bytes()
    assert struct.unpack('<8sIIII',data[:24])==(b'SILVERN2',6,48000,417,2)
    assert data[24:29]==b'Drive' and data[281:287]==b'Output'
    assert len(data)==24+4*257+417*4
    a.epochs=4;a.lr=.01
    with pytest.raises(ValueError,match='Resume'):train(a)


def test_manifest_rejects_leakage_and_missing_corners(tmp_path):
    p=generate(tmp_path/'captures',seconds=1)
    data=json.loads(p.read_text())
    bad=json.loads(p.read_text());bad['captures'].pop(0)
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='corner'):read_manifest(p)
    bad=json.loads(json.dumps(data));bad['captures'][-1]['values']=bad['captures'][-2]['values']
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='separate'):read_manifest(p)
    data['captures'][-1]['dry']=data['captures'][0]['dry']
    p.write_text(json.dumps(data))
    a=Namespace(manifest=p,output=tmp_path/'run',epochs=1,steps=1,batch=2,length=64,
                threads=2,lr=.003,seed=2026,resume=False)
    with pytest.raises(ValueError,match='independent'):train(a)
