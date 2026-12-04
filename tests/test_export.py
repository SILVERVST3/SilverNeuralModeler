import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import struct
import numpy as np
import pytest
import torch
from benchmark import MODELS
from export_model import export_model

@pytest.mark.parametrize('name,arch,count',[('mlp',1,353),('tcn',2,1409)])
def test_export_format(tmp_path,name,arch,count):
    m=MODELS[name]()
    ck=tmp_path/'best.pt'
    out=tmp_path/'model.snm'
    torch.save(dict(config=dict(model=name,sample_rate=48000,context=8),weights=m.state_dict()),ck)
    assert export_model(ck,out)==count
    data=out.read_bytes()
    assert struct.unpack('<8sIII',data[:20])==(b'SILVERN1',arch,48000,count)
    expected=np.concatenate([v.detach().numpy().ravel() for v in m.state_dict().values()])
    assert np.array_equal(np.frombuffer(data[20:],dtype='<f4'),expected)
    with pytest.raises(FileExistsError):
        export_model(ck,out)
    state=m.state_dict()
    next(iter(state.values())).flatten()[0]=float('nan')
    torch.save(dict(config=dict(model=name,sample_rate=48000,context=8),weights=state),ck)
    with pytest.raises(ValueError):
        export_model(ck,tmp_path/'bad.snm')
