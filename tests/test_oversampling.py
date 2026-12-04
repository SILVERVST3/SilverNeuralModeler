from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from argparse import Namespace
import numpy as np
import pytest
import soundfile as sf
from aliasing_lab import benchmark
from silver_audio import Pair
from train_audio import train, load_checkpoint
from capture_audio import render_model
from export_model import export_model


def test_analytic_aliasing():
    rows = benchmark()['rows']
    assert [r['model_rate_hz'] for r in rows] == [48000,96000,192000]
    assert rows[1]['spur_dbc'] < rows[0]['spur_dbc'] - 10
    assert rows[2]['spur_dbc'] < rows[1]['spur_dbc'] - 10
    assert rows[2]['error_vs_reference_db'] < rows[0]['error_vs_reference_db'] - 10


@pytest.mark.parametrize('rate,architecture', [(96000,'mlp'),(192000,'tcn')])
def test_native_rate_train_and_render(tmp_path,rate,architecture):
    x = np.random.default_rng(31).uniform(-.8,.8,rate//5).astype('float32')
    dry,wet = tmp_path/'dry.wav',tmp_path/'wet.wav'
    sf.write(dry,x,rate,subtype='FLOAT')
    sf.write(wet,np.tanh(2*x),rate,subtype='FLOAT')
    with pytest.raises(ValueError):
        Pair(dry,wet,delay=0)
    out = tmp_path/'train'
    args=Namespace(dry=str(dry),wet=str(wet),output=str(out),model=architecture,
                   backend='cpu',adapter=None,epochs=2,steps=8,batch=4,length=128,
                   threads=2,lr=.003,seed=2026,delay=0,max_delay=4800,resume=False,
                   sample_rate=rate)
    report=train(args)
    assert report['config']['sample_rate']==rate
    assert load_checkpoint(out/'best.pt')['config']['sample_rate']==rate
    assert sf.info(out/'validation_model.wav').samplerate==rate
    assert sf.info(out/'validation_target.wav').samplerate==rate
    rendered=tmp_path/'render.wav'
    render_model(out/'best.pt',dry,rendered,threads=2)
    assert sf.info(rendered).samplerate==rate
    assert sf.info(rendered).frames==len(x)
    assert np.isfinite(sf.read(rendered)[0]).all()
    import struct
    snm=tmp_path/'model.snm'
    count=export_model(out/'best.pt',snm)
    assert struct.unpack('<8sIII',snm.read_bytes()[:20])==(b'SILVERN1',1 if architecture=='mlp' else 2,rate,count)
    args.resume=True;args.epochs=3
    assert train(args)['config']['sample_rate']==rate


def test_high_rate_recurrent_export_rejected(tmp_path):
    import torch
    from dynamic_model import Dynamics
    ck=tmp_path/'recurrent.pt'
    torch.save(dict(config=dict(model='lstm8',sample_rate=96000,context=0,hidden=8),
                    weights=Dynamics('lstm8').state_dict()),ck)
    with pytest.raises(ValueError):
        export_model(ck,tmp_path/'bad.snm')
