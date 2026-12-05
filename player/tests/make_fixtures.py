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

# Independent convolution reference, including ring wrap at 1024 samples.
import struct
from scipy.signal import lfilter
h=(np.random.default_rng(123).normal(0,.005,1024)).astype('<f4')
h[0]=.75
(out/'fir1024.snm').write_bytes(struct.pack('<8sIII',b'SILVERN1',6,48000,1024)+h.tobytes())
y=lfilter(h.astype('float64'),[1.],x.numpy().astype('float64'))
np.savetxt(out/'fir1024.txt',np.column_stack((x.numpy(),y)),fmt='%.9g')

# Quantized SOS reference at low frequency with independently computed output.
from scipy.signal import butter,sosfilt
sos=butter(2,60,fs=48000,output='sos')
w=np.tile(np.array([1,0,0,0,0],dtype='<f4'),(3,1))
w[0]=sos[0,[0,1,2,4,5]]
(out/'iir6.snm').write_bytes(struct.pack('<8sIII',b'SILVERN1',7,48000,15)+w.tobytes())
q=np.column_stack((w[:,:3],np.ones(3),w[:,3:]))
y=sosfilt(q,x.numpy().astype('float64'))
np.savetxt(out/'iir6.txt',np.column_stack((x.numpy(),y)),fmt='%.9g')

# Hybrid analytic neural + FIR reference, independent of C++ sample loop.
w=np.zeros(353,dtype='<f4');w[8]=2.;w[320]=.8
h=np.zeros(1024,dtype='<f4');h[0]=.75;h[19]=-.1;h[1023]=.025
(out/'mlp_fir.snm').write_bytes(struct.pack('<8sIII',b'SILVERN1',8,48000,1377)+w.tobytes()+h.tobytes())
y=lfilter(h.astype('float64'),[1.],.8*np.tanh(2*x.numpy().astype('float64')))
np.savetxt(out/'mlp_fir.txt',np.column_stack((x.numpy(),y)),fmt='%.9g')

# Independent dual MLP reference with both controls varying between samples.
from train_multi import DualMLP,export
m=DualMLP().eval()
(out/'dual_mlp.snm').write_bytes(export(m))
a=torch.linspace(0,1,len(x));b=.5+.5*torch.sin(torch.linspace(0,30,len(x)))
with torch.no_grad():
    windows=torch.nn.functional.pad(x,(8,0)).unfold(0,9,1)
    z=m.net(torch.cat((windows,a[:,None],b[:,None]),dim=-1)).squeeze(-1)
np.savetxt(out/'dual_mlp.txt',torch.stack((x,z,a,b),1).numpy(),fmt='%.9g')
