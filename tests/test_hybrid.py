from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from argparse import Namespace
import json
import numpy as np
import pytest
import torch
import soundfile as sf
from scipy.signal import lfilter
from hybrid_model import fit_fir,HybridResidual
from demo_hybrid import generate
from train_hybrid import train,render,load_manifest
from export_model import export_model


def test_fir_exact_and_residual_identity():
    x=np.random.default_rng(1).normal(0,.01,10000)
    h=np.array([.3,-.2,.5,.1])
    y=lfilter(h,[1],x)
    assert np.allclose(fit_fir(x,y,4,1e-9),h,atol=1e-6)
    with pytest.raises(ValueError):fit_fir(np.zeros(10000),y,4)
    model=HybridResidual();z=torch.randn(2,256)
    assert torch.equal(model(z),z[:,8:])
    with torch.no_grad():model.net[2].weight.normal_()
    assert torch.count_nonzero(model(torch.zeros(1,100)))==0


def test_hybrid_train_resume_render(tmp_path):
    p=generate(tmp_path/'captures',seconds=1)
    out=tmp_path/'run'
    a=Namespace(manifest=p,output=out,taps=65,ridge=1e-6,epochs=3,steps=40,
                batch=8,length=256,threads=2,lr=.003,seed=2026,resume=False)
    r=train(a)
    assert r['calibration']['esr']<.001
    assert r['best']['esr']<r['baseline']['esr']
    assert r['test']['hybrid']['esr']<r['test']['dsp_only']['esr']
    a.resume=True;a.epochs=4
    assert len(train(a)['history'])==4
    dry=p.parent/'test_dry.wav'
    render(out/'best.pt',dry,out/'a.wav',block=257,threads=2)
    render(out/'best.pt',dry,out/'b.wav',block=1024,threads=2)
    x,sr=sf.read(out/'a.wav');y,_=sf.read(out/'b.wav')
    assert sr==48000 and len(x)==48000 and np.isfinite(x).all()
    assert np.allclose(x,y,atol=2e-6)
    with pytest.raises(ValueError):export_model(out/'best.pt',out/'unsupported.snm')
    a.epochs=5;a.lr=.01
    with pytest.raises(ValueError,match='Resume'):train(a)


def test_manifest_leakage(tmp_path):
    p=generate(tmp_path/'captures',seconds=1)
    d=json.loads(p.read_text());d['captures'][-1]['dry']=d['captures'][1]['dry']
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='Independent'):load_manifest(p)
