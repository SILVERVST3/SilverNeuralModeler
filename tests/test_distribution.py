import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import runtime_paths
from suite import worker
import pytest

def test_source_and_frozen_worker_command(monkeypatch):
    args=['C:/Program Files/Silver/train_audio.py','a.wav','b.wav']
    monkeypatch.setattr(runtime_paths,'FROZEN',False)
    program,actual=runtime_paths.worker_command(args)
    assert program==sys.executable and actual==['-u','-X','utf8',*args]
    monkeypatch.setattr(runtime_paths,'FROZEN',True)
    program,actual=runtime_paths.worker_command(args)
    assert actual==['--worker','train_audio','a.wav','b.wav']

def test_worker_rejects_unknown():
    old=sys.argv[:]
    try:
        with pytest.raises(SystemExit,match='Unknown worker'):
            worker('not_a_command',[])
    finally:
        sys.argv=old

def test_export_worker_end_to_end(tmp_path, monkeypatch):
    import torch
    from benchmark import AudioMLP
    checkpoint=tmp_path/'best.pt'
    target=tmp_path/'model.snm'
    torch.save(dict(config=dict(model='mlp',sample_rate=48000,context=8),
                    weights=AudioMLP().state_dict()),checkpoint)
    monkeypatch.setattr(sys,'argv',['suite.py'])
    assert worker('export_model',[str(checkpoint),str(target)])==0
    assert target.read_bytes()[:8]==b'SILVERN1'
    assert target.stat().st_size==1432

def test_match_worker_end_to_end(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    a,b,c=[tmp_path/name for name in ('a.wav','b.wav','c.wav')]
    x=np.linspace(-.25,.25,1000,dtype=np.float32)
    sf.write(a,x,48000,subtype='FLOAT')
    sf.write(b,x*.5,48000,subtype='FLOAT')
    monkeypatch.setattr(sys,'argv',['suite.py'])
    assert worker('match_audio',[str(a),str(b),str(c)])==0
    y,_=sf.read(c,dtype='float32')
    assert np.allclose(x,y,atol=1e-7)
