"""Build fixture: constant-output MLP, purely synthetic, intentionally experimental."""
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
model=struct.pack('<8sIII',b'SILVERN1',1,48000,353)+struct.pack('<353f',*([0.]*352+[.125]))
(root/'candidate_unvalidated.snm').write_bytes(model)
(root/'refinement_report.json').write_text(json.dumps(dict(schema=1,selected_model='mlp',
    worst_validation_esr=.2,target_esr=.01,quality_target_met=False,exported_model='candidate_unvalidated.snm',
    model_sha256=hashlib.sha256(model).hexdigest())))
generate(root,Path(sys.argv[2]),'Silver Generated CI','Gci1',authorized=True,experimental=True)
sf.write(root/'input.wav',np.zeros(48000,dtype='float32'),48000,subtype='FLOAT')
