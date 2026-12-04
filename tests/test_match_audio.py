import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
import pytest
from match_audio import match

@pytest.mark.parametrize('channels',[1,2])
def test_level_match(tmp_path,channels):
    rng=np.random.default_rng(42)
    x=rng.uniform(-.5,.5,(8193,channels)).astype('float32')
    a,b,c=(tmp_path/name for name in ('a.wav','b.wav','c.wav'))
    sf.write(a,x,48000,subtype='FLOAT');sf.write(b,x*.5,48000,subtype='FLOAT')
    before=b.read_bytes()
    r=match(a,b,c,block=1024)
    y,_=sf.read(c,dtype='float32',always_2d=True)
    assert np.allclose(y,x,atol=1e-7)
    assert r['gain_db']==pytest.approx(6.0205999)
    assert r['raw_esr']==pytest.approx(.25)
    assert r['matched_esr']<1e-9 and b.read_bytes()==before
    with pytest.raises(FileExistsError):match(a,b,c)

def test_bounded_and_silence(tmp_path):
    a,b,c,d=(tmp_path/n for n in ('a.wav','b.wav','c.wav','d.wav'))
    sf.write(a,np.full(1000,.5),48000,subtype='FLOAT')
    sf.write(b,np.full(1000,.005),48000,subtype='FLOAT')
    assert match(a,b,c)['gain_db']==pytest.approx(12)
    sf.write(d,np.zeros(1000),48000,subtype='FLOAT')
    with pytest.raises(ValueError):match(a,d,tmp_path/'silent.wav')
