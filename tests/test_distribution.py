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
