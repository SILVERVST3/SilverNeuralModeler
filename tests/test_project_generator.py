import hashlib
import json
from pathlib import Path
import struct
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from project_generator import generate,parse_model,ARCH

def fixture(root,arch=1,accepted=True):
    root.mkdir()
    name='model.snm' if accepted else 'candidate_unvalidated.snm'
    model=struct.pack('<8sIII',b'SILVERN1',arch,48000,ARCH[arch][1])+struct.pack('<'+str(ARCH[arch][1])+'f',*([0.]*(ARCH[arch][1]-1)+[.125]))
    (root/name).write_bytes(model)
    report=dict(schema=1,selected_model=ARCH[arch][0],worst_validation_esr=.005 if accepted else .2,
        target_esr=.01,quality_target_met=accepted,exported_model=name,model_sha256=hashlib.sha256(model).hexdigest(),
        capture_fingerprints={'C:/private/recording.wav':'private'})
    (root/'refinement_report.json').write_text(json.dumps(report))
    return model

@pytest.mark.parametrize('arch',range(1,10))
def test_generated_project(tmp_path,arch):
    model=fixture(tmp_path/'run',arch)
    out=tmp_path/'project'
    r=generate(tmp_path/'run',out,'Silver Own Effect','Gte1',authorized=True)
    assert r['architecture']==ARCH[arch][0]
    assert r['independent_final_validation'] is False
    assert (out/'.github/workflows/build.yml').is_file()
    assert (out/'engine/Simd.cpp').is_file()
    assert 'PLUGIN_CODE Gte1' in (out/'CMakeLists.txt').read_text()
    text=(out/'EmbeddedModel.h').read_text().split('bytes={')[1].split('};')[0]
    assert bytes(int(x) for x in text.replace('\n','').split(',') if x.strip())==model
    assert 'private' not in (out/'ValidationReport.json').read_text()
    assert not list(out.rglob('*.wav'))
    with pytest.raises(FileExistsError):generate(tmp_path/'run',out,'Silver Own Effect','Gte1',authorized=True)

def test_quality_and_authorization(tmp_path):
    root=tmp_path/'run';fixture(root,accepted=False)
    with pytest.raises(ValueError,match='permission'):generate(root,tmp_path/'p','Silver Test')
    with pytest.raises(ValueError,match='Quality'):generate(root,tmp_path/'p','Silver Test',authorized=True)
    with pytest.raises(ValueError,match='name'):generate(root,tmp_path/'p','bad";',authorized=True,experimental=True)
    r=generate(root,tmp_path/'p','Silver Test','Gte2',authorized=True,experimental=True)
    assert r['experimental'] and not r['quality_target_met']
    assert 'experimental=true' in (tmp_path/'p'/'EmbeddedModel.h').read_text()

def test_reject_tampering(tmp_path):
    root=tmp_path/'run';fixture(root)
    with (root/'model.snm').open('ab') as f:f.write(b'X')
    with pytest.raises(ValueError):generate(root,tmp_path/'p','Silver Test',authorized=True)
    assert not (tmp_path/'p').exists()


def test_unstable_iir_rejected(tmp_path):
    model=struct.pack('<8sIII',b'SILVERN1',7,48000,15)+struct.pack('<15f',1,0,0,0,1,1,0,0,0,0,1,0,0,0,0)
    path=tmp_path/'bad.snm';path.write_bytes(model)
    with pytest.raises(ValueError,match='stability'):parse_model(path)
