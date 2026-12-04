import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from host_capture import discover,capture

def test_discover_bundles(tmp_path):
    a=tmp_path/'A.vst3';a.mkdir()
    (a/'nested.vst3').touch()
    b=tmp_path/'sub';b.mkdir();(b/'B.vst3').touch()
    (b/'not-a-plugin.dll').touch()
    assert discover([tmp_path,tmp_path])==sorted([str(a.resolve()),str((b/'B.vst3').resolve())],key=str.casefold)

def test_capture_requires_authorization(tmp_path):
    with pytest.raises(ValueError,match='authorization'):
        capture('host.exe','test.vst3',tmp_path/'new')
    assert not (tmp_path/'new').exists()
