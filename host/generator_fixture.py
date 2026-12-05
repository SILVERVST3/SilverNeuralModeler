"""Build fixture: analytic MLP + FIR filter, purely synthetic, intentionally experimental."""
import hashlib
import json
from pathlib import Path
import struct
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from project_generator import generate
import numpy as np
import soundfile as sf

root=Path(sys.argv[1]);root.mkdir()
weights=np.zeros(353,dtype='<f4');weights[8]=2;weights[320]=.8
h=np.zeros(1024,dtype='<f4');h[0]=.75;h[19]=-.1;h[1023]=.025
model=struct.pack('<8sIII',b'SILVERN1',8,48000,1377)+weights.tobytes()+h.tobytes()
(root/'candidate_unvalidated.snm').write_bytes(model)
(root/'refinement_report.json').write_text(json.dumps(dict(schema=1,selected_model='mlp_fir',
    worst_validation_esr=.2,target_esr=.01,quality_target_met=False,exported_model='candidate_unvalidated.snm',
    model_sha256=hashlib.sha256(model).hexdigest())))
generate(root,Path(sys.argv[2]),'Silver Generated CI','Gci4',authorized=True,experimental=True)
x=(.2*np.sin(2*np.pi*997*np.arange(48000)/48000)).astype('float32')
sf.write(root/'input.wav',x,48000,subtype='FLOAT')
