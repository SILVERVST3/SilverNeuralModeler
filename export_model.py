"""Export a trusted Silver checkpoint to the bounded, little-endian SNR1 format."""
import argparse
import struct
from pathlib import Path
import numpy as np
from train_audio import load_checkpoint

def recurrent_spec(gates,inputs=1):
    n=8*gates
    return [('rnn.weight_ih_l0',(n,inputs)),('rnn.weight_hh_l0',(n,8)),('rnn.bias_ih_l0',(n,)),
            ('rnn.bias_hh_l0',(n,)),('head.weight',(1,8)),('head.bias',(1,))]

SPECS = {
    'lstm8': (4,recurrent_spec(4)),
    'gru8': (5,recurrent_spec(3)),
    'drive_mlp': (3, [('net.0.weight',(32,10)),('net.0.bias',(32,)),('net.2.weight',(1,32)),('net.2.bias',(1,))]),
    'mlp': (1, [('net.0.weight',(32,9)),('net.0.bias',(32,)),('net.2.weight',(1,32)),('net.2.bias',(1,))]),
    'tcn': (2, [('net.0.weight',(16,1,5)),('net.0.bias',(16,)),('net.2.weight',(16,16,5)),
                ('net.2.bias',(16,)),('net.4.weight',(1,16,1)),('net.4.bias',(1,))])
}

def export_model(checkpoint, output):
    state=load_checkpoint(checkpoint)
    c=state['config']
    if c['model'] in ('multi_mlp','multi_lstm8','multi_gru8'):
        return export_multi(state,checkpoint,output)
    recurrent=c['model'] in ('lstm8','gru8')
    rate=c['sample_rate']
    if rate not in (48000,96000,192000) or (rate!=48000 and c['model'] not in ('mlp','tcn')) or c['context']!=(0 if recurrent else 8) or c['model'] not in SPECS or (recurrent and c.get('hidden')!=8):
        raise ValueError('Unsupported Silver model configuration; expected mono 48 kHz or MLP/TCN at 96/192 kHz.')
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
    payload=struct.pack('<8sIII',b'SILVERN1',arch,rate,len(flat))+flat.tobytes()
    out=Path(output)
    if out.resolve()==Path(checkpoint).resolve():
        raise ValueError('Output must not overwrite checkpoint.')
    with out.open('xb') as f:
        f.write(payload)
    return len(flat)

def export_multi(state,checkpoint,output):
    c=state['config'];rate=c['sample_rate'];names=c['controls']
    recurrent=c['model'] in ('multi_lstm8','multi_gru8')
    if (rate not in (48000,96000,192000) or c['context']!=(0 if recurrent else 8)
            or (recurrent and (rate!=48000 or c.get('hidden')!=8))
            or not isinstance(names,list) or not 2<=len(names)<=4):
        raise ValueError('Invalid conditioned model configuration.')
    if any(not isinstance(n,str) or not n.strip() or n!=n.strip() or len(n)>64 or
           any(ord(ch)<32 or 127<=ord(ch)<160 for ch in n) for n in names):
        raise ValueError('Invalid control names.')
    if len({n.casefold() for n in names})!=len(names):
        raise ValueError('Duplicate control names.')
    n=len(names)
    arch={'multi_mlp':6,'multi_lstm8':7,'multi_gru8':8}[c['model']]
    spec=recurrent_spec(4 if arch==7 else 3,2+n) if recurrent else [('net.0.weight',(32,9+n)),('net.0.bias',(32,)),('net.2.weight',(1,32)),('net.2.bias',(1,))]
    weights=state['weights']
    if set(weights)!=set(k for k,_ in spec):raise ValueError('Unexpected MultiMLP weights.')
    arrays=[]
    for key,shape in spec:
        v=weights[key].detach().cpu().numpy()
        if v.shape!=shape or not np.isfinite(v).all() or np.max(np.abs(v))>1000:
            raise ValueError('Invalid weights: '+key)
        arrays.append(v.astype('<f4').ravel())
    flat=np.concatenate(arrays).astype('<f4')
    labels=b''.join(name.encode('utf-8').ljust(257,b'\0') for name in names)+bytes(257*(4-n))
    payload=struct.pack('<8sIIII',b'SILVERN2',arch,rate,len(flat),n)+labels+flat.tobytes()
    out=Path(output)
    if out.resolve()==Path(checkpoint).resolve():raise ValueError('Output must not overwrite checkpoint.')
    with out.open('xb') as f:f.write(payload)
    return len(flat)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint');p.add_argument('output')
    a=p.parse_args()
    print('Exported',export_model(a.checkpoint,a.output),'weights')


if __name__=='__main__':
    main()
