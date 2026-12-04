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
