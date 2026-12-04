"""Nonblocking capture tools dialog."""
import json
import math
import sys
from pathlib import Path
from PySide6.QtCore import QProcess, QUrl, Qt, QRectF
from PySide6.QtGui import QDesktopServices, QPainter, QColor, QPen
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QWidget,
    QLineEdit,QPushButton,QComboBox,QSpinBox,QLabel,QFileDialog,QPlainTextEdit,QMessageBox)

from runtime_paths import ROOT, worker_command
FIELDS={
    'generate':[('folder','Pasta de captura','dir')],
    'measure':[('dry','WAV de medição original','wav'),('wet','WAV processado','wav'),
               ('manifest','Manifesto da captura','json'),('output','Salvar relatório','savejson')],
    'render':[('model','Modelo best.pt','pt'),('dry','WAV de entrada','wav'),('output','Salvar WAV neural','savewav')],
    'compare':[('reference','Relatório do equipamento','json'),('model','Relatório neural','json'),
               ('output','Salvar comparação','savejson')],
    'export':[('model','Modelo best.pt','pt'),('output','Salvar modelo Silver','savesnm')],
    'parametric':[('manifest','Manifesto de capturas','json'),('output','Pasta de treinamento','dir')],
    'parametric_demo':[('folder','Pasta vazia da demonstração','dir')],
    'dynamics':[('dry','Entrada treino','wav'),('wet','Saída treino','wav'),('val_dry','Entrada validação independente','wav'),('val_wet','Saída validação independente','wav'),('output','Pasta de treinamento','dir')],
    'dynamics_demo':[('folder','Pasta vazia da demonstração','dir')],
    'level_match':[('reference','WAV de referência','wav'),('prediction','WAV do modelo','wav'),('output','Salvar cópia RMS equivalente','savewav')]
}
LABELS=['Gerar sinais','Medir equipamento / modelo','Processar WAV com modelo','Comparar relatórios','Exportar modelo VST3','Treinar Drive paramétrico','Gerar demo paramétrica','Treinar LSTM / GRU','Gerar demo dinâmica','Comparação A/B — RMS equivalente']


class CapturePlot(QWidget):
    def __init__(self):
        super().__init__()
        self.rows=[]
        self.kind='response'
        self.setMinimumHeight(200)

    def paintEvent(self,event):
        import math
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor('#151a20'))
        rect=QRectF(65,28,max(1,self.width()-85),max(1,self.height()-56))
        p.setPen(QColor('#c3cbd5'))
        rows=[r for r in self.rows if r.get('kind')==self.kind]
        if not rows:
            p.drawText(rect,Qt.AlignmentFlag.AlignCenter,'Abra um relatório para visualizar a curva.')
            return
        series=[]
        for key,color,label in [('gain_db','#91c4b8','Ganho'),('reference_gain_db','#91c4b8','Referência'),
                                ('model_gain_db','#c7cfd8','Modelo')]:
            vals=[]
            for r in rows:
                v=r.get(key)
                if isinstance(v,(int,float)) and math.isfinite(v):
                    x=math.log10(r['frequency_hz']) if self.kind=='response' else r['level_dbfs_peak']
                    vals.append((x,v if self.kind=='response' else v+r['level_dbfs_peak']))
            if vals: series.append((sorted(vals),color,label))
        if not series: return
        xmin,xmax=min(x for vs,_,_ in series for x,y in vs),max(x for vs,_,_ in series for x,y in vs)
        ymin,ymax=min(y for vs,_,_ in series for x,y in vs),max(y for vs,_,_ in series for x,y in vs)
        pad=max(1,(ymax-ymin)*.1)
        ymin-=pad;ymax+=pad
        for i in range(5):
            y=rect.top()+rect.height()*i/4
            p.setPen(QColor('#35404b'));p.drawLine(int(rect.left()),int(y),int(rect.right()),int(y))
            p.setPen(QColor('#c3cbd5'));p.drawText(4,int(y+4),f'{ymax-(ymax-ymin)*i/4:.1f} dB')
        for i,(vals,color,label) in enumerate(series):
            p.setPen(QPen(QColor(color),2))
            p.drawText(65+i*100,17,label)
            pts=[(rect.left()+rect.width()*(x-xmin)/max(xmax-xmin,1e-9),
                  rect.top()+rect.height()*(ymax-y)/(ymax-ymin)) for x,y in vals]
            for a,b in zip(pts,pts[1:]):p.drawLine(int(a[0]),int(a[1]),int(b[0]),int(b[1]))
            for x,y in pts:p.drawEllipse(QRectF(x-2,y-2,4,4))
        p.setPen(QColor('#c3cbd5'))
        axis='20 Hz → 20 kHz (log)' if self.kind=='response' else 'Entrada -42 → -3 dBFS pico'
        p.drawText(QRectF(rect.left(),rect.bottom()+5,rect.width(),20),Qt.AlignmentFlag.AlignCenter,axis)


class CaptureDialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setWindowTitle('Silver Neural Capture | v1.0.0 preview')
        self.resize(830,690)
        self.process=QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_log)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.error)
        self.report_path=None
        self.edits={}
        layout=QVBoxLayout(self)
        layout.addWidget(QLabel('CAPTURE / MEASUREMENT LAB'))
        self.mode=QComboBox();self.mode.addItems(LABELS);layout.addWidget(self.mode)
        self.form=QFormLayout();layout.addLayout(self.form)
        self.seconds=QSpinBox();self.seconds.setRange(10,300);self.seconds.setValue(60)
        self.delay=QLineEdit();self.delay.setPlaceholderText('Automático; ou atraso inteiro em amostras')
        self.start=QPushButton('EXECUTAR');self.start.clicked.connect(self.launch);layout.addWidget(self.start)
        buttons=QHBoxLayout()
        self.open_report=QPushButton('Abrir relatório JSON');self.open_report.clicked.connect(self.browse_report)
        buttons.addWidget(self.open_report)
        self.curve=QComboBox();self.curve.addItems(['Resposta fundamental','Curva de transferência'])
        self.curve.currentIndexChanged.connect(self.change_curve);buttons.addWidget(self.curve)
        layout.addLayout(buttons)
        self.plot=CapturePlot();layout.addWidget(self.plot)
        self.status=QLabel('Pronto');layout.addWidget(self.status)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(1000);layout.addWidget(self.log,1)
        self.mode.currentIndexChanged.connect(self.rebuild)
        self.rebuild()

    def rebuild(self,*_):
        # Preserve reusable widgets by creating fresh spin/line controls after removing rows.
        while self.form.rowCount():self.form.removeRow(0)
        self.edits={}
        mode=list(FIELDS)[self.mode.currentIndex()]
        self.fields=FIELDS[mode]
        for key,label,kind in self.fields:
            row=QWidget();box=QHBoxLayout(row);box.setContentsMargins(0,0,0,0)
            edit=QLineEdit();self.edits[key]=edit
            b=QPushButton('…');b.setMaximumWidth(40)
            b.clicked.connect(lambda checked=False,e=edit,k=kind:self.browse(e,k))
            box.addWidget(edit,1);box.addWidget(b)
            self.form.addRow(label,row)
        self.seconds=QSpinBox();self.seconds.setRange(10,300);self.seconds.setValue(60)
        self.delay=QLineEdit();self.delay.setPlaceholderText('Automático (vazio) ou atraso inteiro')
        if mode=='generate':self.form.addRow('Duração de treino (s)',self.seconds)
        if mode=='measure':self.form.addRow('Atraso em amostras',self.delay)
        if mode=='render':
            self.drive=QSpinBox();self.drive.setRange(0,100);self.drive.setValue(50)
            self.form.addRow('Drive (%)',self.drive)
        if mode in ('parametric','dynamics'):
            self.epochs=QSpinBox();self.epochs.setRange(1,10000);self.epochs.setValue(30)
            self.form.addRow('Épocas totais',self.epochs)
        if mode=='dynamics':
            self.arch=QComboBox();self.arch.addItems(['lstm8','gru8'])
            self.form.addRow('Arquitetura recorrente',self.arch)

    def browse(self,edit,kind):
        if kind=='dir':path=QFileDialog.getExistingDirectory(self,'Pasta')
        elif kind.startswith('save'):
            ext=kind[4:]
            path,_=QFileDialog.getSaveFileName(self,'Salvar arquivo','','Arquivo (*.'+ext+')')
            if path and not Path(path).suffix:path+='.'+ext
        else:path,_=QFileDialog.getOpenFileName(self,'Selecionar arquivo','','Arquivo (*.'+kind+')')
        if path:edit.setText(path)

    def launch(self):
        if self.process.state()!=QProcess.ProcessState.NotRunning:return
        mode=list(FIELDS)[self.mode.currentIndex()]
        if not all(v.text().strip() for v in self.edits.values()):
            QMessageBox.warning(self,'Captura','Preencha todos os caminhos.');return
        paths={k:str(Path(v.text()).expanduser().resolve()) for k,v in self.edits.items()}
        try:
            for key,_,kind in self.fields:
                path=Path(paths[key])
                if kind in ('wav','json','pt') and not path.is_file():raise ValueError('Arquivo não encontrado: '+str(path))
                if kind.startswith('save') and path.exists():raise ValueError('Escolha um novo arquivo de saída.')
            args=[str(ROOT/'capture_audio.py'),mode]
            if mode=='generate':args += [paths['folder'],'--seconds',str(self.seconds.value())]
            elif mode=='measure':
                args += [paths['dry'],paths['wet'],paths['manifest'],'--output',paths['output']]
                if self.delay.text().strip():args+=['--delay',str(int(self.delay.text()))]
            elif mode=='render':args += [paths['model'],paths['dry'],paths['output'],'--drive',str(self.drive.value()/100)]
            elif mode=='compare':args += [paths['reference'],paths['model'],'--output',paths['output']]
            elif mode=='export':args=[str(ROOT/'export_model.py'),paths['model'],paths['output']]
            elif mode=='parametric':args=[str(ROOT/'train_parametric.py'),paths['manifest'],'--output',paths['output'],'--epochs',str(self.epochs.value())]
            elif mode=='parametric_demo':args=[str(ROOT/'demo_parametric.py'),paths['folder']]
            elif mode=='dynamics':args=[str(ROOT/'train_dynamics.py'),paths['dry'],paths['wet'],paths['val_dry'],paths['val_wet'],'--output',paths['output'],'--epochs',str(self.epochs.value()),'--model',self.arch.currentText()]
            elif mode=='level_match':args=[str(ROOT/'match_audio.py'),paths['reference'],paths['prediction'],paths['output']]
            else:args=[str(ROOT/'demo_dynamics.py'),paths['folder']]
        except (ValueError,OSError) as exc:
            QMessageBox.warning(self,'Captura',str(exc));return
        self.report_path=paths.get('output') if mode in ('measure','compare') else None
        self.log.clear();self.start.setEnabled(False);self.mode.setEnabled(False)
        self.status.setText('Executando análise...')
        self.process.setWorkingDirectory(str(ROOT))
        program,arguments=worker_command(args)
        self.process.start(program,arguments)

    def read_log(self):
        self.log.appendPlainText(bytes(self.process.readAllStandardOutput()).decode('utf-8',errors='replace'))

    def finished(self,code,status):
        self.read_log();self.start.setEnabled(True);self.mode.setEnabled(True)
        if code==0 and status==QProcess.ExitStatus.NormalExit:
            self.status.setText('Concluído')
            if self.report_path:self.load_report(self.report_path)
        else:self.status.setText('Falha — consulte o log.')

    def error(self,error):
        if error==QProcess.ProcessError.FailedToStart:
            self.start.setEnabled(True);self.mode.setEnabled(True)
            self.status.setText(self.process.errorString())

    def browse_report(self):
        path,_=QFileDialog.getOpenFileName(self,'Relatório','','JSON (*.json)')
        if path:self.load_report(path)

    def load_report(self,path):
        try:
            obj=json.loads(Path(path).read_text(encoding='utf-8'))
            rows=obj['rows']
            if not isinstance(rows,list) or not rows or not all(isinstance(r,dict) and r.get('kind') in ('response','level')
                    and isinstance(r.get('frequency_hz'),(int,float)) and math.isfinite(r['frequency_hz']) and r['frequency_hz']>0
                    and isinstance(r.get('level_dbfs_peak'),(int,float)) and math.isfinite(r['level_dbfs_peak']) for r in rows):
                raise ValueError('Relatório incompatível.')
            self.plot.rows=rows;self.plot.update()
            self.log.appendPlainText(json.dumps(obj,ensure_ascii=False,indent=2))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            QMessageBox.warning(self,'Relatório',str(exc))

    def change_curve(self,index):
        self.plot.kind='response' if index==0 else 'level';self.plot.update()

    def reject(self):
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            QMessageBox.information(self,'Captura','Aguarde o término do processo.');return
        super().reject()

    def closeEvent(self,event):
        if self.process.state()!=QProcess.ProcessState.NotRunning:
            event.ignore();return
        super().closeEvent(event)
