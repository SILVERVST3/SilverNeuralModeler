from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from argparse import Namespace
import numpy as np
import pytest
import torch
import soundfile as sf
from advanced_dynamics import AdvancedDynamics
from demo_advanced_dynamics import generate,compressor
from train_advanced_dynamics import train,render
from export_model import export_model


@pytest.mark.parametrize('kind,count',[('multi_lstm8',521),('multi_gru8',393)])
def test_state_gain_and_controls(kind,count):
    torch.manual_seed(42);torch.set_num_threads(2)
    m=AdvancedDynamics(kind,4).eval()
    assert sum(p.numel() for p in m.parameters())==count
    x=torch.randn(2,2049)*.2;c=torch.rand(2,1,4)
    with torch.no_grad():
        y,_=m(x,c)
        a,state=m(x[:,:511],c);b,_=m(x[:,511:],c,state)
        assert torch.allclose(y,torch.cat((a,b),1),atol=2e-6)
        assert torch.all(y.abs()<=2*x.abs()+1e-7)
        z,_=m(torch.zeros_like(x),c);assert torch.count_nonzero(z)==0
        for k in range(4):
            changed=c.clone();changed[:,:,k]=1-changed[:,:,k]
            alt,_=m(x,changed)
            assert not torch.allclose(y,alt)
    with pytest.raises(ValueError):m(x,torch.zeros(2,1,3))


def test_demo_attack_release():
    x=np.r_[np.full(12000,.8),np.full(24000,.1)].astype('float32')
    fast=compressor(x,(0.,1.,0.,0.));slow=compressor(x,(0.,1.,1.,1.))
    assert fast[100]<slow[100]
    assert fast[17000]>slow[17000]


def test_train_resume_and_render(tmp_path):
    manifest=generate(tmp_path/'demo',seconds=2);out=tmp_path/'run'
    a=Namespace(manifest=manifest,output=out,model='multi_gru8',epochs=1,steps=3,
                batch=2,length=256,warmup=512,threads=2,lr=.003,seed=2026,resume=False)
    r=train(a)
    assert np.isfinite(r['best']['esr']) and np.isfinite(r['test']['envelope_mae_db'])
    assert len(r['best']['per_capture'])==2 and len(r['test']['per_capture'])==1
    a.resume=True;a.epochs=2;assert len(train(a)['history'])==2
    dry=manifest.parent/'dry_19.wav'
    v=[.375,.625,.625,.375]
    render(out/'best.pt',dry,out/'a.wav',v,block=257,threads=2)
    render(out/'best.pt',dry,out/'b.wav',v,block=1024,threads=2)
    x,sr=sf.read(out/'a.wav');y,_=sf.read(out/'b.wav')
    assert sr==48000 and len(x)==96000 and np.isfinite(x).all()
    assert np.allclose(x,y,atol=2e-6)
    import struct
    snm=out/'model.snm'
    assert export_model(out/'best.pt',snm)==393
    assert struct.unpack('<8sIIII',snm.read_bytes()[:24])==(b'SILVERN2',8,48000,393,4)
    a.epochs=3;a.warmup=1024
    with pytest.raises(ValueError,match='Resume'):train(a)


@pytest.mark.parametrize('kind,arch,gates',[('multi_lstm8',7,32),('multi_gru8',8,24)])
@pytest.mark.parametrize('n',[2,3,4])
def test_export_conditioned(tmp_path,kind,arch,gates,n):
    import struct
    m=AdvancedDynamics(kind,n)
    ck=tmp_path/'model.pt';out=tmp_path/'model.snm'
    config=dict(model=kind,sample_rate=48000,context=0,hidden=8,controls=[f'P{i+1}' for i in range(n)])
    torch.save(dict(config=config,weights=m.state_dict()),ck)
    count=export_model(ck,out)
    assert count==gates*(12+n)+9
    assert struct.unpack('<8sIIII',out.read_bytes()[:24])==(b'SILVERN2',arch,48000,count,n)
    config['sample_rate']=96000
    torch.save(dict(config=config,weights=m.state_dict()),ck)
    with pytest.raises(ValueError):export_model(ck,tmp_path/'bad.snm')
