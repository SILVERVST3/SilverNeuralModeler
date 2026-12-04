import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from argparse import Namespace
import json
import numpy as np
import pytest
import soundfile as sf
import torch
from demo_parametric import generate
from train_parametric import train,read_manifest
from train_audio import load_checkpoint
from parametric_model import DriveMLP
from export_model import export_model
from capture_audio import render_model

def test_conditioned_model():
    torch.manual_seed(42)
    m=DriveMLP()
    x=torch.randn(2,72)
    lo=m(x,torch.zeros(2,1))
    hi=m(x,torch.ones(2,1))
    assert lo.shape==(2,64) and not torch.allclose(lo,hi)
    hi.mean().backward()
    assert all(w.grad is not None for w in m.parameters())

def test_parametric_train_resume_export(tmp_path):
    manifest=generate(tmp_path/'captures',seconds=1)
    args=Namespace(manifest=str(manifest),output=str(tmp_path/'run'),backend='cpu',
                   adapter=None,epochs=2,steps=30,batch=8,length=256,threads=2,lr=.003,
                   seed=2026,resume=False)
    r=train(args)
    assert r['best']['esr']<r['baseline']['esr']
    assert {v['drive'] for v in r['best']['per_capture']}=={.375,.875}
    args.resume=True;args.epochs=3
    r=train(args)
    assert len(r['history'])==3
    out=Path(args.output)
    assert load_checkpoint(out/'checkpoint.pt')['epoch']==3
    assert export_model(out/'best.pt',out/'drive.snm')==385
    assert (out/'drive.snm').stat().st_size==1560
    dry=manifest.parent/'dry_5.wav'
    render_model(out/'best.pt',dry,out/'lo.wav',threads=2,drive=0.)
    render_model(out/'best.pt',dry,out/'hi.wav',threads=2,drive=1.)
    lo,_=sf.read(out/'lo.wav');hi,_=sf.read(out/'hi.wav')
    assert lo.shape==hi.shape and not np.allclose(lo,hi)
    args.epochs=4;args.lr=.01
    with pytest.raises(ValueError,match='Resume'):
        train(args)

def test_manifest_requires_unseen_drive(tmp_path):
    manifest=generate(tmp_path/'captures',seconds=1)
    obj=json.loads(manifest.read_text())
    obj['captures'][-1]['drive']=.5
    manifest.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        read_manifest(manifest)
