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

def test_capture_dialog(tmp_path):
    import json
    from capture_gui import CaptureDialog
    app=QApplication.instance() or QApplication([])
    w=CaptureDialog()
    for i in range(w.mode.count()):
        w.mode.setCurrentIndex(i)
        assert w.edits
    report=tmp_path/'report.json'
    report.write_text(json.dumps({'rows':[
        {'kind':'response','frequency_hz':20,'level_dbfs_peak':-24,'gain_db':-1},
        {'kind':'response','frequency_hz':20000,'level_dbfs_peak':-24,'gain_db':0},
        {'kind':'level','frequency_hz':1000,'level_dbfs_peak':-42,'gain_db':3}
    ]}),encoding='utf-8')
    w.load_report(report)
    assert len(w.plot.rows)==3
    w.show()
    app.processEvents()
    w.plot.grab()
    w.curve.setCurrentIndex(1)
    w.plot.grab()
    w.close()


def test_host_dialog_parameter_selection():
    from host_gui import HostDialog
    app=QApplication.instance() or QApplication([])
    w=HostDialog()
    w.load_parameters([
        {'index':2,'name':'Drive','normalized':.5,'text':'50%','automatable':True},
        {'index':7,'name':'Read-only','normalized':.2,'text':'20%','automatable':False}
    ])
    assert w.selected_settings()==[]
    assert w.sweep_control.count()==1 and w.sweep_control.currentData()==2
    w.widgets[0][0].setChecked(True);w.widgets[0][1].setValue(.75)
    w.widgets[1][0].setChecked(True)
    assert w.selected_settings()==[(2,.75)]
    w.authorized.setChecked(True);w.bundle.setText('other.vst3')
    assert not w.authorized.isChecked() and not w.parameters
    w.show();app.processEvents();w.close()
