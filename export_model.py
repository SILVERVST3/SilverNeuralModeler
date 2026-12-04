"""Export a trusted Silver checkpoint to the bounded, little-endian SNR1 format."""
import argparse
import struct
from pathlib import Path
import numpy as np
from train_audio import load_checkpoint

SPECS = {
    'drive_mlp': (3, [('net.0.weight',(32,10)),('net.0.bias',(32,)),('net.2.weight',(1,32)),('net.2.bias',(1,))]),
    'mlp': (1, [('net.0.weight',(32,9)),('net.0.bias',(32,)),('net.2.weight',(1,32)),('net.2.bias',(1,))]),
    'tcn': (2, [('net.0.weight',(16,1,5)),('net.0.bias',(16,)),('net.2.weight',(16,16,5)),
                ('net.2.bias',(16,)),('net.4.weight',(1,16,1)),('net.4.bias',(1,))])
}

def export_model(checkpoint, output):
    state=load_checkpoint(checkpoint)
    c=state['config']
    if c['sample_rate']!=48000 or c['context']!=8 or c['model'] not in SPECS:
        raise ValueError('Only Silver MLP/TCN/Drive MLP mono 48 kHz checkpoints are supported.')
    if c['model']=='drive_mlp' and c.get('control')!='drive':
        raise ValueError('Invalid parametric control metadata.')
    arch,spec=SPECS[c['model']]
    weights=state['weights']
    if set(weights)!=set(k for k,_ in spec):
        raise ValueError('Unexpected model weights.')
    arrays=[]
    for key,shape in spec:
        v=weights[key].detach().cpu().numpy()
        if v.shape!=shape or not np.isfinite(v).all() or np.max(np.abs(v))>1000:
            raise ValueError('Invalid weights: '+key)
        arrays.append(v.astype('<f4').ravel())
    flat=np.concatenate(arrays).astype('<f4')
    payload=struct.pack('<8sIII',b'SILVERN1',arch,48000,len(flat))+flat.tobytes()
    out=Path(output)
    if out.resolve()==Path(checkpoint).resolve():
        raise ValueError('Output must not overwrite checkpoint.')
    with out.open('xb') as f:
        f.write(payload)
    return len(flat)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint');p.add_argument('output')
    a=p.parse_args()
    print('Exported',export_model(a.checkpoint,a.output),'weights')
