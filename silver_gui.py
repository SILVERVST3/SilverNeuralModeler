"""Silver Neural Modeler v0.3.0 — desktop training interface."""
import json
import math
import sys
import uuid
from pathlib import Path

from PySide6.QtCore import Qt, QProcess, QUrl, QRectF, QLockFile
from PySide6.QtGui import QColor, QPainter, QPen, QDesktopServices
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QFormLayout, QGroupBox, QLabel, QLineEdit, QPushButton,
    QComboBox, QSpinBox, QDoubleSpinBox, QFileDialog, QProgressBar, QPlainTextEdit,
    QMessageBox, QSplitter, QCheckBox)
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

from runtime_paths import ROOT, DATA, FROZEN, worker_command
STYLE = """
QWidget {background:#20252b;color:#e2e6ec;font-size:13px;}
QGroupBox {border:1px solid #424b55;border-radius:7px;margin-top:12px;padding:12px 8px 8px;}
QGroupBox::title {subcontrol-origin:margin;left:12px;padding:0 5px;color:#c3cbd5;}
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,QPlainTextEdit {
 background:#151a20;border:1px solid #47515d;border-radius:4px;padding:5px;}
QPushButton {background:#353e48;border:1px solid #586471;border-radius:5px;padding:8px;}
QPushButton:hover {background:#485561;}
QPushButton:disabled {color:#79818b;background:#252b32;}
QPushButton#start {background:#c2ccd5;color:#17202a;font-weight:bold;}
QPushButton#start:disabled {background:#48515b;color:#939ca5;}
QProgressBar {border:1px solid #4b5560;border-radius:4px;text-align:center;}
QProgressBar::chunk {background:#799d9a;border-radius:3px;}
"""


def parse_epoch(line):
    try:
        obj=json.loads(line)
        epoch=obj['epoch']
        mse=float(obj['mse'])
        esr=float(obj['esr'])
        snr=float(obj['snr_db'])
        if type(epoch) is not int or epoch<1 or mse<0 or esr<0 or not all(map(math.isfinite,(mse,esr,snr))):
            return None
        return epoch,esr,snr
    except (ValueError,TypeError,KeyError,OverflowError):
        return None


class LossChart(QWidget):
    def __init__(self):
        super().__init__()
        self.rows={}
        self.setMinimumHeight(205)

    def reset(self):
        self.rows.clear()
        self.update()

    def add(self,epoch,esr,snr):
        self.rows[epoch]=(esr,snr)
        self.update()

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor('#151a20'))
        rect=QRectF(56,16,max(1,self.width()-76),max(1,self.height()-48))
        p.setPen(QColor('#aab5c0'))
        if not self.rows:
            p.drawText(rect,Qt.AlignmentFlag.AlignCenter,'Aguardando treinamento — ESR (dB)')
            return
        values=sorted((e,10*math.log10(max(v[0],1e-12))) for e,v in self.rows.items())
        low=min(v for _,v in values); high=max(v for _,v in values)
        if high-low<1:
            high=low+1
        for i in range(5):
            y=rect.top()+rect.height()*i/4
            p.setPen(QColor('#35404b'))
            p.drawLine(int(rect.left()),int(y),int(rect.right()),int(y))
            p.setPen(QColor('#aab5c0'))
            p.drawText(3,int(y+4),f'{high-(high-low)*i/4:.1f}')
        def point(e,v):
            return (rect.left()+rect.width()*(e-values[0][0])/max(1,values[-1][0]-values[0][0]),
                    rect.top()+rect.height()*(high-v)/(high-low))
        p.setPen(QPen(QColor('#91c4b8'),2))
        for a,b in zip(values,values[1:]):
            x1,y1=point(*a); x2,y2=point(*b)
            p.drawLine(int(x1),int(y1),int(x2),int(y2))
        for a in values:
            x,y=point(*a)
            p.drawEllipse(QRectF(x-2,y-2,4,4))
        p.setPen(QColor('#aab5c0'))
        p.drawText(56,self.height()-8,f'Época {values[0][0]}')
        p.drawText(max(56,self.width()-120),self.height()-8,f'Época {values[-1][0]}')


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Silver Neural Modeler | v1.0.1 preview')
        self.resize(1100,730)
        self.process=QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_process)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.buffer=''
        self.stop_file=None
        self.lock=None
        self.run_dir=None
        self.total=0
        self.paused=False
        self.media=QMediaPlayer(self)
        self.audio=QAudioOutput(self)
        self.audio.setVolume(.35)
        self.media.setAudioOutput(self.audio)
        self.media.errorOccurred.connect(lambda error,message:self.log.appendPlainText('Áudio: '+message))
        root=QWidget(); self.setCentralWidget(root)
        layout=QVBoxLayout(root)
        head=QLabel('SILVER  /  NEURAL MODELER')
        head.setStyleSheet('font-size:23px;font-weight:700;color:#d4dce6;')
        layout.addWidget(head)
        layout.addWidget(QLabel('ENGINE DE TREINAMENTO  •  MONO 48 kHz  •  FP32'))
        split=QSplitter(Qt.Orientation.Horizontal); layout.addWidget(split,1)
        left=QWidget(); ll=QVBoxLayout(left)
        split.addWidget(left)
        data=QGroupBox('01  |  Captura'); form=QFormLayout(data)
        self.dry=self.path_field(form,'Entrada seca',False)
        self.wet=self.path_field(form,'Saída processada',False)
        self.out=self.path_field(form,'Pasta do modelo',True)
        self.out.setText(str(DATA/'runs'/'first'))
        ll.addWidget(data)
        settings=QGroupBox('02  |  Configuração'); sf=QFormLayout(settings)
        self.model=QComboBox(); self.model.addItems(['mlp','tcn']); sf.addRow('Arquitetura',self.model)
        self.backend=QComboBox(); self.backend.addItems(['cpu'] if FROZEN else ['cpu','auto','dml']); sf.addRow('Dispositivo',self.backend)
        self.epochs=self.spin(sf,'Épocas totais',1,10000,20)
        self.steps=self.spin(sf,'Passos/época',1,10000,100)
        self.batch=self.spin(sf,'Batch',1,64,16)
        self.length=self.spin(sf,'Amostras/bloco',64,4096,1024)
        self.threads=self.spin(sf,'Threads CPU',1,64,6)
        self.lr=QDoubleSpinBox(); self.lr.setDecimals(6); self.lr.setRange(.000001,.1); self.lr.setValue(.003); self.lr.setSingleStep(.001); sf.addRow('Learning rate',self.lr)
        self.manual=QCheckBox('Atraso manual'); sf.addRow(self.manual)
        self.delay=self.spin(sf,'Atraso (amostras)',-48000,48000,0)
        self.delay.setEnabled(False); self.manual.toggled.connect(self.delay.setEnabled)
        self.resume=QCheckBox('Retomar checkpoint existente'); sf.addRow(self.resume)
        ll.addWidget(settings)
        self.start=QPushButton('INICIAR TREINAMENTO'); self.start.setObjectName('start'); self.start.clicked.connect(self.launch)
        self.stop=QPushButton('Pausar após a época'); self.stop.setEnabled(False); self.stop.clicked.connect(self.request_stop)
        ll.addWidget(self.start); ll.addWidget(self.stop); ll.addStretch()
        right=QWidget(); rl=QVBoxLayout(right); split.addWidget(right); split.setSizes([390,710])
        self.status=QLabel('Pronto • CPU recomendada para redes compactas')
        self.status.setWordWrap(True); rl.addWidget(self.status)
        self.progress=QProgressBar(); self.progress.setRange(0,100); rl.addWidget(self.progress)
        self.chart=LossChart(); rl.addWidget(self.chart,1)
        self.metrics=QLabel('ESR: —    SNR: —'); rl.addWidget(self.metrics)
        ab=QHBoxLayout()
        for name,file in [('A • Referência','validation_target.wav'),('B • Modelo','validation_model.wav')]:
            b=QPushButton(name); b.clicked.connect(lambda checked=False,f=file:self.play(f)); ab.addWidget(b)
        stop_audio=QPushButton('Parar áudio'); stop_audio.clicked.connect(self.media.stop); ab.addWidget(stop_audio)
        folder=QPushButton('Abrir pasta'); folder.clicked.connect(self.open_folder); ab.addWidget(folder)
        rl.addLayout(ab)
        self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(1500); rl.addWidget(self.log,1)
        self.capture_button=QPushButton('CAPTURE LAB')
        self.capture_button.clicked.connect(self.open_capture)
        ll.insertWidget(ll.count()-1,self.capture_button)
        self.host_button=QPushButton('VST3 HOST LAB')
        self.host_button.clicked.connect(self.open_host)
        ll.insertWidget(ll.count()-1,self.host_button)
        self.controls=[data,settings,self.capture_button,self.host_button]

    def open_host(self):
        from host_gui import HostDialog
        HostDialog(self).exec()

    def open_capture(self):
        from capture_gui import CaptureDialog
        self.media.stop()
        CaptureDialog(self).exec()

    def path_field(self,form,label,is_dir):
        w=QWidget(); row=QHBoxLayout(w); row.setContentsMargins(0,0,0,0)
        edit=QLineEdit(); button=QPushButton('…'); button.setMaximumWidth(38)
        def browse():
            if is_dir:
                value=QFileDialog.getExistingDirectory(self,label,edit.text())
            else:
                value,_=QFileDialog.getOpenFileName(self,label,edit.text(),'WAV (*.wav)')
            if value: edit.setText(value)
        button.clicked.connect(browse); row.addWidget(edit,1); row.addWidget(button); form.addRow(label,w)
        return edit

    def spin(self,form,label,lo,hi,value):
        w=QSpinBox(); w.setRange(lo,hi); w.setValue(value); form.addRow(label,w); return w

    def launch(self):
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            return
        if not all(e.text().strip() for e in (self.dry,self.wet,self.out)):
            QMessageBox.warning(self,'Captura','Selecione os dois WAVs e a pasta do modelo.'); return
        dry=Path(self.dry.text()).expanduser().resolve()
        wet=Path(self.wet.text()).expanduser().resolve()
        out=Path(self.out.text()).expanduser().resolve()
        if not dry.is_file() or not wet.is_file():
            QMessageBox.warning(self,'Captura','WAVs não encontrados.'); return
        if self.resume.isChecked() and not (out/'checkpoint.pt').is_file():
            QMessageBox.warning(self,'Retomada','Checkpoint não encontrado.'); return
        if not self.resume.isChecked() and any((out/f).exists() for f in ('checkpoint.pt','best.pt')):
            QMessageBox.warning(self,'Pasta ocupada','Use outra pasta ou marque Retomar.'); return
        try:
            out.mkdir(parents=True,exist_ok=True)
            lock=QLockFile(str(out/'.silver-gui.lock'))
            lock.setStaleLockTime(0)
            if not lock.tryLock(0):
                raise RuntimeError('Outra interface está utilizando esta pasta.')
            self.lock=lock
        except (OSError,RuntimeError) as exc:
            QMessageBox.warning(self,'Pasta',str(exc)); return
        self.run_dir=out
        self.stop_file=out/('.stop-'+uuid.uuid4().hex)
        self.total=self.epochs.value()
        args=[str(ROOT/'train_audio.py'),str(dry),str(wet),'--output',str(out),
              '--model',self.model.currentText(),'--backend',self.backend.currentText(),
              '--epochs',str(self.total),'--steps',str(self.steps.value()),
              '--batch',str(self.batch.value()),'--length',str(self.length.value()),
              '--threads',str(self.threads.value()),'--lr',str(self.lr.value()),
              '--stop-file',str(self.stop_file)]
        if self.manual.isChecked(): args+=['--delay',str(self.delay.value())]
        if self.resume.isChecked(): args+=['--resume']
        self.chart.reset(); self.progress.setRange(0,self.total); self.progress.setValue(0)
        self.metrics.setText('ESR: —    SNR: —')
        self.buffer=''; self.paused=False; self.log.clear(); self.media.stop()
        self.status.setText('Iniciando engine neural...')
        self.set_busy(True)
        self.process.setWorkingDirectory(str(ROOT))
        program,arguments=worker_command(args)
        self.process.start(program,arguments)

    def set_busy(self,busy):
        for w in self.controls: w.setEnabled(not busy)
        self.start.setEnabled(not busy)
        self.stop.setEnabled(busy)

    def request_stop(self):
        if self.stop_file is None: return
        try:
            self.stop_file.touch(exist_ok=True)
            self.stop.setEnabled(False)
            self.status.setText('Pausa solicitada. Aguardando checkpoint seguro...')
        except OSError as exc:
            QMessageBox.warning(self,'Pausa',str(exc))

    def read_process(self):
        self.buffer+=bytes(self.process.readAllStandardOutput()).decode('utf-8',errors='replace')
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1)
            self.handle_line(line.rstrip('\r'))

    def handle_line(self,line):
        self.log.appendPlainText(line)
        if line=='STOPPED_AT_CHECKPOINT':
            self.paused=True
        elif line.startswith('Backend='):
            self.status.setText(line.split(';')[0]+' • treinamento')
        row=parse_epoch(line)
        if row:
            epoch,esr,snr=row
            self.chart.add(epoch,esr,snr)
            self.progress.setValue(epoch)
            self.metrics.setText(f'ESR: {esr:.6f}    SNR: {snr:.2f} dB')

    def cleanup(self):
        if self.stop_file:
            try: self.stop_file.unlink(missing_ok=True)
            except OSError: pass
        self.stop_file=None
        if self.lock:
            self.lock.unlock(); self.lock=None
        self.set_busy(False)

    def finished(self,code,exit_status):
        self.read_process()
        if self.buffer: self.handle_line(self.buffer); self.buffer=''
        if code==0 and exit_status==QProcess.ExitStatus.NormalExit:
            self.status.setText('Pausado • retome com as mesmas configurações.' if self.paused else 'Treinamento concluído • compare os WAVs.')
        else:
            self.status.setText(f'Falha na engine (código {code}). Consulte o log.')
        self.cleanup()

    def process_error(self,error):
        self.log.appendPlainText(self.process.errorString())
        if error==QProcess.ProcessError.FailedToStart:
            self.status.setText('Não foi possível iniciar a engine.')
            self.cleanup()

    def play(self,filename):
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            return
        path=Path(self.out.text()).expanduser().resolve()/filename
        if not path.is_file():
            QMessageBox.information(self,'Áudio','Conclua um treinamento para gerar os WAVs.'); return
        self.media.stop(); self.media.setSource(QUrl.fromLocalFile(str(path))); self.media.play()

    def open_folder(self):
        path=Path(self.out.text()).expanduser().resolve()
        if path.is_dir(): QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def closeEvent(self,event):
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            self.request_stop()
            QMessageBox.information(self,'Treinamento em execução','Aguarde a pausa segura antes de fechar.')
            event.ignore()
        else:
            self.media.stop(); event.accept()


def main():
    app=QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    w=Window(); w.show()
    return app.exec()


if __name__=='__main__':
    raise SystemExit(main())
