"""Export a self-contained source project for an authorized, measured neural effect."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import secrets
import shutil
import struct
import sys
import tempfile

ARCH={1:('mlp',353),2:('tcn',1409),3:('drive_mlp',385),4:('lstm8',361),5:('gru8',273),6:('fir1024',1024),7:('iir6',15),8:('mlp_fir',1377),9:('dual_mlp',417)}
ROOT=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))
ENGINE_FILES=('NeuralEngine.h','RateAdapter.h','engine/CMakeLists.txt','engine/Simd.h','engine/Simd.cpp','engine/Avx2.cpp')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def parse_model(path):
    with Path(path).open('rb') as f:data=f.read(5657)
    if len(data)<20 or len(data)>5656:raise ValueError('Invalid SNM length.')
    magic,arch,rate,count=struct.unpack_from('<8sIII',data)
    if magic!=b'SILVERN1' or rate!=48000 or arch not in ARCH or count!=ARCH[arch][1] or len(data)!=20+4*count:
        raise ValueError('Invalid SNM header.')
    if any(not math.isfinite(v) or abs(v)>1000 for v in struct.unpack_from('<'+str(count)+'f',data,20)):
        raise ValueError('Invalid SNM weights.')
    if arch==8 and sum(abs(v) for v in struct.unpack_from('<1024f',data,20+353*4))>256:
        raise ValueError('Excessive hybrid FIR gain.')
    if arch==7:
        weights=struct.unpack_from('<15f',data,20)
        for k in range(0,15,5):
            a=weights[k+3]/.9999;b=weights[k+4]/.9999**2
            if abs(b)>=1 or 1+a+b<=0 or 1-a+b<=0:raise ValueError('IIR poles outside stability margin.')
    return data,arch

def generate(run,output,name,code=None,authorized=False,experimental=False):
    if not authorized:raise ValueError('Confirm permission to export this model and its derivative project.')
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9 _-]{2,47}',name) or name!=name.strip():
        raise ValueError('Use a distinct own plugin name, 3–48 ASCII letters/digits/spaces/underscore/hyphen.')
    if code is None:code='G'+''.join(secrets.choice('abcdefghijklmnopqrstuvwxyz0123456789') for _ in range(3))
    if not re.fullmatch(r'[A-Z][a-zA-Z0-9]{3}',code) or code.lower() in ('snpl','slvr'):
        raise ValueError('Use a unique four-character plugin code, first character uppercase, not Snpl or Slvr.')
    root=Path(run).resolve();out=Path(output).resolve()
    report=json.loads((root/'refinement_report.json').read_text(encoding='utf-8'))
    if report.get('schema')!=1:raise ValueError('Unsupported refinement report.')
    esr=float(report['worst_validation_esr']);target=float(report['target_esr'])
    if not math.isfinite(esr) or esr<0 or not math.isfinite(target) or not 0<target<=1:
        raise ValueError('Invalid reported validation scores.')
    accepted=report.get('quality_target_met') is True and esr<=target
    if not accepted and not experimental:raise ValueError('Quality target not met. Experimental export requires explicit opt-in.')
    expected='model.snm' if accepted else 'candidate_unvalidated.snm'
    if report.get('exported_model')!=expected:raise ValueError('Model filename inconsistent with quality report.')
    model,arch=parse_model(root/expected)
    if report.get('model_sha256')!=digest(model) or report.get('selected_model')!=ARCH[arch][0]:
        raise ValueError('Model hash or architecture differs from refinement report.')
    if out.exists():raise FileExistsError('Choose a new project directory.')
    if root==out or root in out.parents:
        raise ValueError('Keep generated projects outside the training run.')
    out.parent.mkdir(parents=True,exist_ok=True)
    metadata=dict(schema=1,product_name=name,plugin_code=code,architecture=ARCH[arch][0],
                  model_sha256=digest(model),model_sample_rate=48000,selection_esr=esr,target_esr=target,
                  quality_target_met=accepted,experimental=not accepted,
                  independent_final_validation=False,scope='Selection validation only; not proof of perceptual fidelity.')
    with tempfile.TemporaryDirectory(prefix='.silver-project-',dir=out.parent) as temp:
        stage=Path(temp)/'project';stage.mkdir()
        for rel in ENGINE_FILES:
            dst=stage/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/'player'/rel,dst)
        templates=ROOT/'project_template'
        shutil.copyfile(templates/'Plugin.cpp',stage/'Plugin.cpp')
        cmake=(templates/'CMakeLists.txt.in').read_text(encoding='utf-8').replace('@CODE_LOWER@',code.lower()).replace('@CODE@',code).replace('@NAME@',name)
        (stage/'CMakeLists.txt').write_text(cmake,encoding='utf-8')
        (stage/'tests').mkdir()
        shutil.copyfile(templates/'embedded_test.cpp',stage/'tests'/'embedded_test.cpp')
        workflow=stage/'.github'/'workflows';workflow.mkdir(parents=True)
        shutil.copyfile(templates/'build.yml',workflow/'build.yml')
        chunks=[', '.join(str(v) for v in model[i:i+20]) for i in range(0,len(model),20)]
        header=('#pragma once\n#include <array>\n#include <cstdint>\nnamespace embedded {\n'
                f'inline constexpr unsigned architecture={arch};\n'
                f'inline constexpr bool experimental={str(not accepted).lower()};\n'
                f'inline constexpr std::array<std::uint8_t,{len(model)}> bytes={{\n'
                +' ,\n'.join(chunks)+'\n};\n}\n')
        (stage/'EmbeddedModel.h').write_text(header,encoding='utf-8')
        (stage/'ValidationReport.json').write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding='utf-8')
        (stage/'.gitignore').write_text('/build/\n/_deps/\n*.user\n',encoding='utf-8')
        (stage/'README.md').write_text(f"""# {name} — 0.1.0 preview

Independent Silver DSP/neural effect generated from a locally authorized model. Model weights are embedded; no original plugin, Python, capture files or separate SNM required at runtime.

- Architecture: {ARCH[arch][0]}, 48 kHz model domain.
- Unique identity requested: Slvr / {code}. Check for collisions with your existing plugins; retain this code on updates.
- Quality target met on selection data: {accepted}. ESR: {esr:.8g}. This is not a blind final fidelity test.
- Mono/stereo processing uses independent channel states. 44.1/48/88.2/96/192 kHz supported by existing rate adapter; unsupported rates use dry bypass.
- Input, output, mix and bypass controls; Model Control 0–100% only for Drive MLP. No automatic compensation or protection enabled.
- No source audio, original binary, proprietary UI, local paths or full capture report are included. Embedded weights are still potentially sensitive: verify rights before sharing.

Build on Windows x64 with Visual Studio 2022, Git and CMake 3.22+:
    cmake -S . -B build -A x64
    cmake --build build --config Release --target embedded_test SilverGenerated_VST3
    ctest --test-dir build -C Release --output-on-failure

Or create an authorized repository and upload this project (including hidden .github folder); Actions builds the VST3. Download the artifact, extract the VST3 bundle and install under Common Files/VST3. No automatic upload or repository creation. Test at low volume. Validate actual DAW behavior and independent sonic fidelity. Review JUCE 8.0.6 and applicable model/source redistribution licenses before distributing; no license grant or commercial approval is implied. The build uses a network download of JUCE; runtime is independent.
""",encoding='utf-8')
        if out.exists():raise FileExistsError('Project directory already exists.')
        stage.rename(out)
    return metadata

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run');p.add_argument('output');p.add_argument('--name',required=True)
    p.add_argument('--code');p.add_argument('--authorized',action='store_true')
    p.add_argument('--experimental',action='store_true')
    print(json.dumps(generate(**vars(p.parse_args())),indent=2,allow_nan=False))

if __name__=='__main__':main()
