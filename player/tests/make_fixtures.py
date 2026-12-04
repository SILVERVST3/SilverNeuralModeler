"""Generate independent PyTorch predictions for C++ parity checks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
import numpy as np
from benchmark import MODELS
from export_model import export_model

out=Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
torch.manual_seed(42)
torch.set_num_threads(2)
x=torch.randn(8192)*.3
x[:16]=0
for name,cls in MODELS.items():
    m=cls().eval()
    checkpoint=out/(name+'.pt')
    torch.save(dict(config=dict(model=name,sample_rate=48000,context=8),weights=m.state_dict()),checkpoint)
    export_model(checkpoint,out/(name+'.snm'))
    with torch.no_grad():
        y=m(torch.nn.functional.pad(x,(8,0))[None])[0]
    np.savetxt(out/(name+'.txt'),torch.stack((x,y),1).numpy(),fmt='%.9g')

from parametric_model import DriveMLP
m=DriveMLP().eval()
checkpoint=out/'drive_mlp.pt'
torch.save(dict(config=dict(model='drive_mlp',sample_rate=48000,context=8,control='drive'),weights=m.state_dict()),checkpoint)
export_model(checkpoint,out/'drive_mlp.snm')
d=torch.linspace(0,1,len(x))
with torch.no_grad():
    y=m(torch.nn.functional.pad(x,(8,0))[None],d[None])[0]
np.savetxt(out/'drive_mlp.txt',torch.stack((x,y,d),1).numpy(),fmt='%.9g')

from dynamic_model import Dynamics
for name in ('lstm8','gru8'):
    m=Dynamics(name).eval()
    checkpoint=out/(name+'.pt')
    torch.save(dict(config=dict(model=name,sample_rate=48000,context=0,hidden=8),weights=m.state_dict()),checkpoint)
    export_model(checkpoint,out/(name+'.snm'))
    with torch.no_grad():
        y,_=m(x[None])
    np.savetxt(out/(name+'.txt'),torch.stack((x,y[0]),1).numpy(),fmt='%.9g')

# Native-rate metadata parity: architecture math stays identical per sample.
for name,rate in [('mlp',96000),('tcn',192000)]:
    m=MODELS[name]().eval()
    stem=f'{name}_{rate}'
    checkpoint=out/(stem+'.pt')
    torch.save(dict(config=dict(model=name,sample_rate=rate,context=8),weights=m.state_dict()),checkpoint)
    export_model(checkpoint,out/(stem+'.snm'))
    with torch.no_grad():
        y=m(torch.nn.functional.pad(x,(8,0))[None])[0]
    np.savetxt(out/(stem+'.txt'),torch.stack((x,y),1).numpy(),fmt='%.9g')

from multiparametric_model import MultiMLP
for n,rate in [(2,48000),(3,96000),(4,192000)]:
    m=MultiMLP(n).eval();stem=f'multi_{n}'
    ck=out/(stem+'.pt')
    torch.save(dict(config=dict(model='multi_mlp',sample_rate=rate,context=8,controls=[f'P{i+1}' for i in range(n)]),weights=m.state_dict()),ck)
    export_model(ck,out/(stem+'.snm'))
    c=torch.rand(1,len(x),n)
    with torch.no_grad():y=m(torch.nn.functional.pad(x,(8,0))[None],c)[0]
    np.savetxt(out/(stem+'.txt'),torch.cat((x[:,None],y[:,None],c[0]),1).numpy(),fmt='%.9g')

from advanced_dynamics import AdvancedDynamics
for kind in ('multi_lstm8','multi_gru8'):
    for n in (2,3,4):
        m=AdvancedDynamics(kind,n).eval();stem=f'{kind}_{n}'
        ck=out/(stem+'.pt')
        torch.save(dict(config=dict(model=kind,sample_rate=48000,context=0,hidden=8,controls=[f'P{i+1}' for i in range(n)]),weights=m.state_dict()),ck)
        export_model(ck,out/(stem+'.snm'))
        c=torch.rand(1,len(x),n)
        with torch.no_grad():y,_=m(x[None],c)
        np.savetxt(out/(stem+'.txt'),torch.cat((x[:,None],y[0,:,None],c[0]),1).numpy(),fmt='%.9g')
