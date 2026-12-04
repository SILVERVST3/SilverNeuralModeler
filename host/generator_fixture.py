"""Build fixture: analytic FIR filter, purely synthetic, intentionally experimental."""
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
weights=[0.]*1024
weights[0]=.55;weights[17]=-.15;weights[80]=.1
model=struct.pack('<8sIII',b'SILVERN1',6,48000,1024)+struct.pack('<1024f',*weights)
(root/'candidate_unvalidated.snm').write_bytes(model)
(root/'refinement_report.json').write_text(json.dumps(dict(schema=1,selected_model='fir1024',
    worst_validation_esr=.2,target_esr=.01,quality_target_met=False,exported_model='candidate_unvalidated.snm',
    model_sha256=hashlib.sha256(model).hexdigest())))
generate(root,Path(sys.argv[2]),'Silver Generated CI','Gci2',authorized=True,experimental=True)
x=(.2*np.sin(2*np.pi*997*np.arange(48000)/48000)).astype('float32')
sf.write(root/'input.wav',x,48000,subtype='FLOAT')
