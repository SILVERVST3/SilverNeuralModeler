"""Build fixture: analytic dual-control MLP, purely synthetic, intentionally experimental."""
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
weights=np.zeros(417,dtype='<f4');weights[8]=2;weights[9]=1;weights[10]=-1;weights[384]=.8
model=struct.pack('<8sIII',b'SILVERN1',9,48000,417)+weights.tobytes()
(root/'candidate_unvalidated.snm').write_bytes(model)
(root/'refinement_report.json').write_text(json.dumps(dict(schema=1,selected_model='dual_mlp',
    worst_validation_esr=.2,target_esr=.01,quality_target_met=False,exported_model='candidate_unvalidated.snm',
    model_sha256=hashlib.sha256(model).hexdigest())))
generate(root,Path(sys.argv[2]),'Silver Generated CI','Gci5',authorized=True,experimental=True)
x=(.2*np.sin(2*np.pi*997*np.arange(48000)/48000)).astype('float32')
sf.write(root/'input.wav',x,48000,subtype='FLOAT')
