from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from argparse import Namespace
import numpy as np
import pytest
import soundfile as sf
import torch
from silver_audio import Pair, estimate_delay
from demo_audio import generate
from train_audio import train, load_checkpoint
from compare_audio import compare


def test_alignment_both_directions():
    x=np.random.default_rng(1).normal(size=12000)
    y=np.r_[np.zeros(137),x[:-137]]
    assert estimate_delay(x,y,300)[0]==137
    assert estimate_delay(y,x,300)[0]==-137
    with pytest.raises(ValueError):
        estimate_delay(np.zeros(12000),y,300)


def test_pair_stream(tmp_path):
    dry,wet=generate(tmp_path,seconds=1)
    with Pair(dry,wet,max_delay=300) as pair:
        assert pair.delay==137
        x,y=pair.read(0,64)
        assert x.shape==(72,) and y.shape==(64,)
        assert np.all(x[:8]==0)
        x1,_=pair.read(64,64)
        assert np.array_equal(x[-8:],x1[:8])


def test_train_resume_render(tmp_path):
    dry,wet=generate(tmp_path/'demo',seconds=1)
    args=Namespace(dry=str(dry),wet=str(wet),output=str(tmp_path/'run'),model='mlp',
                   backend='cpu',adapter=None,epochs=2,steps=30,batch=8,length=256,
                   threads=2,lr=.003,seed=2026,delay=None,max_delay=300,resume=False)
    r=train(args)
    assert r['best']['esr']<r['baseline']['esr']
    args.resume=True; args.epochs=3
    r=train(args)
    assert len(r['history'])==3
    out=Path(args.output)
    assert load_checkpoint(out/'checkpoint.pt')['epoch']==3
    assert sf.info(out/'validation_model.wav').frames==sf.info(out/'validation_target.wav').frames
    assert compare(out/'validation_target.wav',out/'validation_model.wav')['esr']<r['baseline']['esr']
    args.lr=.01; args.epochs=4
    with pytest.raises(ValueError):
        train(args)

def test_cooperative_stop_preserves_checkpoint(tmp_path, monkeypatch):
    import train_audio
    dry,wet=generate(tmp_path/'demo',seconds=1)
    flag=tmp_path/'stop'
    original=train_audio.save_atomic
    def save_and_stop(value,path):
        original(value,path)
        if path.name=='checkpoint.pt':
            flag.touch()
    monkeypatch.setattr(train_audio,'save_atomic',save_and_stop)
    args=Namespace(dry=str(dry),wet=str(wet),output=str(tmp_path/'run'),model='mlp',
                   backend='cpu',adapter=None,epochs=3,steps=4,batch=4,length=256,
                   threads=2,lr=.003,seed=2026,delay=None,max_delay=300,resume=False,
                   stop_file=str(flag))
    assert train(args) is None
    assert load_checkpoint(Path(args.output)/'checkpoint.pt')['epoch']==1
    monkeypatch.setattr(train_audio,'save_atomic',original)
    flag.unlink()
    args.resume=True
    r=train(args)
    assert len(r['history'])==3
