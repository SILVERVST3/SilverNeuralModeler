"""Build fixture: analytic IIR filter, purely synthetic, intentionally experimental."""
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
weights=np.array([.1,.1,0,-.8,0,1,0,0,0,0,1,0,0,0,0],dtype='<f4')
model=struct.pack('<8sIII',b'SILVERN1',7,48000,15)+weights.tobytes()
(root/'candidate_unvalidated.snm').write_bytes(model)
(root/'refinement_report.json').write_text(json.dumps(dict(schema=1,selected_model='iir6',
    worst_validation_esr=.2,target_esr=.01,quality_target_met=False,exported_model='candidate_unvalidated.snm',
    model_sha256=hashlib.sha256(model).hexdigest())))
generate(root,Path(sys.argv[2]),'Silver Generated CI','Gci3',authorized=True,experimental=True)
x=(.2*np.sin(2*np.pi*997*np.arange(48000)/48000)).astype('float32')
sf.write(root/'input.wav',x,48000,subtype='FLOAT')
