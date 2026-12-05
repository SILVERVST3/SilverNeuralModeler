import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import pytest
import auto_refine as ar
from demo_parametric import generate
from silver_audio import fingerprint

def fake_rounds(monkeypatch,values):
    calls=[]
    def fake_train(root,folder,**settings):
        i=len(calls)
        calls.append(settings)
        folder.mkdir()
        (folder/'drive_mlp').mkdir()
        (folder/'drive_mlp'/'best.pt').write_bytes(b'checkpoint'+bytes([i]))
        name='model.snm' if values[i]<=settings['target_esr'] else 'candidate_unvalidated.snm'
        (folder/name).write_bytes(b'model'+bytes([i]))
        r=dict(classification='single_control',worst_validation_esr=values[i],
               selected=dict(model='drive_mlp',validation={'esr':values[i]},checkpoint='drive_mlp/best.pt'),
               exported_model=name)
        (folder/'auto_train_report.json').write_text(json.dumps(r))
        return r
    monkeypatch.setattr(ar,'train',fake_train)
    monkeypatch.setattr(ar,'diagnostics',lambda folder,report:[{'capture':'validation_0','band_delta_db':{'20-60 Hz':0.}}])
    return calls

def test_preserves_best_even_if_later_round_worsens(tmp_path,monkeypatch):
    root=tmp_path/'capture';generate(root,seconds=1)
    before=ar.snapshot(root)
    calls=fake_rounds(monkeypatch,[.05,.03,.07])
    out=tmp_path/'out'
    r=ar.refine(root,out,epochs=2,rounds=3,alignment_confirmed=True)
    assert r['selected_round']==2
    assert r['worst_validation_esr']==.03
    assert r['stop_reason']=='round_limit'
    assert not r['quality_target_met']
    assert (out/r['exported_model']).read_bytes()==b'model'+bytes([1])
    assert fingerprint(out/r['exported_model'])==r['model_sha256']
    assert [c['epochs'] for c in calls]==[2,4,6]
    assert [c['lr'] for c in calls]==[.003,.0015,.00075]
    assert sum(x['selected'] for x in r['history'])==1
    assert ar.snapshot(root)==before
    with pytest.raises(FileExistsError):ar.refine(root,out,alignment_confirmed=True)

@pytest.mark.parametrize('values,reason,count',[
    ([.005,.1,.1],'target_met',1),
    ([.1,.099,.12],'plateau',3)
])
def test_stop_conditions(tmp_path,monkeypatch,values,reason,count):
    root=tmp_path/'capture';generate(root,seconds=1)
    calls=fake_rounds(monkeypatch,values)
    r=ar.refine(root,tmp_path/'out',epochs=1,rounds=3,alignment_confirmed=True)
    assert r['stop_reason']==reason and len(calls)==count

def test_changed_capture_rejected(tmp_path,monkeypatch):
    root=tmp_path/'capture';generate(root,seconds=1)
    before=ar.snapshot(root)
    def changed(root,folder,**settings):
        with (root/'dry_0.wav').open('ab') as f:f.write(b'changed')
        return {}
    monkeypatch.setattr(ar,'train',changed)
    with pytest.raises(RuntimeError,match='Capture changed'):
        ar.refine(root,tmp_path/'out',epochs=1,alignment_confirmed=True)
    assert ar.snapshot(root)!=before
    assert not (tmp_path/'out'/'refinement_report.json').exists()

def test_real_parametric_round(tmp_path):
    root=tmp_path/'capture';generate(root,seconds=1)
    out=tmp_path/'out'
    r=ar.refine(root,out,epochs=1,steps=2,batch=2,length=256,threads=2,
                rounds=1,target_esr=1e-12,alignment_confirmed=True)
    assert r['selected_model']=='drive_mlp'
    assert (out/r['exported_model']).stat().st_size==1560
    assert (out/r['selected_checkpoint']).is_file()
    rows=json.loads((out/'round_1'/'spectral_report.json').read_text())
    assert len(rows)==2 and all('band_delta_db' in x for x in rows)
    assert json.loads((out/'refinement_report.json').read_text())==r
