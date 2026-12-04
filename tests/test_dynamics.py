import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from argparse import Namespace
import numpy as np
import pytest
import soundfile as sf
import torch
from dynamic_model import Dynamics
from demo_dynamics import generate
from train_dynamics import train
from train_audio import load_checkpoint
from capture_audio import render_model
from export_model import export_model

@pytest.mark.parametrize('kind,count',[('lstm8',361),('gru8',273)])
def test_stateful_export_and_render(tmp_path,kind,count):
    torch.set_num_threads(2);torch.manual_seed(42)
    model=Dynamics(kind).eval()
    assert sum(p.numel() for p in model.parameters())==count
    x=torch.randn(1,4097)*.2
    with torch.no_grad():
        full,_=model(x)
        first,state=model(x[:,:1031])
        second,_=model(x[:,1031:],state)
    assert torch.allclose(full,torch.cat((first,second),1),atol=1e-6)
    ck=tmp_path/'best.pt'
    torch.save(dict(config=dict(model=kind,sample_rate=48000,context=0,hidden=8),weights=model.state_dict()),ck)
    assert export_model(ck,tmp_path/'model.snm')==count
    assert (tmp_path/'model.snm').stat().st_size==20+4*count
    dry=tmp_path/'dry.wav';wet=tmp_path/'wet.wav'
    sf.write(dry,x.numpy()[0],48000,subtype='FLOAT')
    render_model(ck,dry,wet,threads=2,block=257)
    y,_=sf.read(wet,dtype='float32')
    assert np.allclose(y,full.numpy()[0],atol=2e-6)

def test_train_resume_independent_captures(tmp_path):
    folder=generate(tmp_path/'demo',seconds=2)
    args=Namespace(dry=str(folder/'train_dry.wav'),wet=str(folder/'train_wet.wav'),
                   val_dry=str(folder/'validation_dry.wav'),val_wet=str(folder/'validation_wet.wav'),
                   model='lstm8',output=str(tmp_path/'run'),epochs=1,steps=4,batch=2,
                   length=256,warmup=512,threads=2,lr=.003,seed=2026,delay=0,val_delay=0,resume=False)
    r=train(args)
    assert np.isfinite(r['best']['esr'])
    args.resume=True;args.epochs=2
    r=train(args)
    assert len(r['history'])==2
    assert load_checkpoint(Path(args.output)/'checkpoint.pt')['epoch']==2
    args.val_dry=args.dry
    with pytest.raises(ValueError,match='independent'):
        train(args)
