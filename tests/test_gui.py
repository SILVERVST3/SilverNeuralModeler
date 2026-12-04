import os
import sys
from pathlib import Path
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from silver_gui import Window, parse_epoch


def test_epoch_parser():
    assert parse_epoch('{"epoch":2,"mse":0.1,"esr":0.2,"snr_db":7}')==(2,.2,7.)
    for line in ['hello','{}','null','{"epoch":0,"mse":0.1,"esr":0.2,"snr_db":7}',
                 '{"epoch":2,"mse":NaN,"esr":0.2,"snr_db":7}']:
        assert parse_epoch(line) is None


def test_gui_progress_and_pause(tmp_path):
    app=QApplication.instance() or QApplication([])
    w=Window()
    w.progress.setRange(0,20)
    w.handle_line('{"epoch":2,"mse":0.1,"esr":0.2,"snr_db":7}')
    assert w.progress.value()==2
    assert w.chart.rows[2]==(.2,7.)
    assert '7.00' in w.metrics.text()
    w.stop_file=tmp_path/'stop'
    w.request_stop()
    assert w.stop_file.exists()
    w.handle_line('STOPPED_AT_CHECKPOINT')
    assert w.paused
    w.cleanup()
    assert not (tmp_path/'stop').exists()
    w.show()
    app.processEvents()
    w.chart.grab()
    w.close()
