from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from dynamics_probe import signal,measure,compare
from demo_advanced_dynamics import compressor


def test_probe_identity_and_time_response():
    x=signal()
    neutral=measure(x)
    assert neutral['attack_ms'] is None and neutral['release_ms'] is None
    assert max(abs(r['gain_db']) for r in neutral['curve'])<1e-8
    fast=compressor(x,(0.,1.,0.,0.))
    slow=compressor(x,(0.,1.,1.,1.))
    a,b=measure(fast),measure(slow)
    assert 0<=a['attack_ms']<b['attack_ms']
    assert 0<=a['release_ms']<b['release_ms']
    assert a['attack_excursion_db']<0 and a['release_excursion_db']>0
    assert a['curve'][-1]['gain_db']<a['curve'][0]['gain_db']
    r=compare(fast,fast)
    assert r['curve_mae_db']==0 and r['attack_error_ms']==0 and r['release_error_ms']==0
