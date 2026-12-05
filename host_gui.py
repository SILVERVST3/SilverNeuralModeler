"""GUI for the native, isolated offline VST3 capture host."""
import argparse
import json
import math
import tempfile
from pathlib import Path
from PySide6.QtCore import QProcess, QTimer, QUrl, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QWidget,QLineEdit,
    QPushButton,QComboBox,QCheckBox,QSpinBox,QDoubleSpinBox,QLabel,QFileDialog,
    QPlainTextEdit,QTableWidget,QTableWidgetItem,QHeaderView,QMessageBox,QInputDialog)
from runtime_paths import ROOT, DATA, worker_command
from capture_gui import CapturePlot

class HostDialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setWindowTitle('Silver Plugin Modeler — Host Lab 0.12')
        self.resize(950,720)
        self.process=QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_log)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.timer=QTimer(self);self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.timed_out)
        self.operation=None;self.temp=None;self.result_path=None;self.raw=bytearray()
        self.selected_bundle=None;self.inspected_class=None;self.parameters=[];self.widgets=[]
        self.last_folder=None;self.expired=False
        layout=QVBoxLayout(self);form=QFormLayout();layout.addLayout(form)
        self.host=QLineEdit(str(ROOT/'SilverPluginHost.exe'))
        self.bundle=QLineEdit()
        self.folder=QLineEdit(str(DATA/'captures'/'vst3-test'))
        self.add_path(form,'Host EXE',self.host,'exe')
        self.add_path(form,'Plugin VST3',self.bundle,'vst3')
        self.add_path(form,'Nova pasta da captura',self.folder,'folder')
        self.found=QComboBox();form.addRow('Plugins encontrados',self.found)
        self.scan=QPushButton('Localizar VST3 nas pastas padrão');form.addRow(self.scan)
        self.scan.clicked.connect(self.scan_plugins)
        self.found.activated.connect(lambda i:self.bundle.setText(str(self.found.itemData(i) or '')))
        self.authorized=QCheckBox('Tenho autorização para carregar e analisar este plugin.')
        form.addRow(self.authorized)
        self.inspect=QPushButton('Identificar plugin');form.addRow(self.inspect)
        self.classes=QComboBox();form.addRow('Classe de efeito',self.classes)
        self.read_params=QPushButton('Ler parâmetros');form.addRow(self.read_params)
        self.seconds=QSpinBox();self.seconds.setRange(10,177);self.seconds.setValue(60)
        form.addRow('Duração do treino (s)',self.seconds)
        self.analyze=QCheckBox('Auto Analyzer — linearidade, repetibilidade e memória')
        self.analyze.setChecked(True);form.addRow(self.analyze)
        self.sweep_control=QComboBox();form.addRow('Controle A para captura paramétrica',self.sweep_control)
        self.sweep_second=QComboBox();self.sweep_second.addItem('Nenhum — captura de um controle',None)
        form.addRow('Controle B (opcional)',self.sweep_second)
        self.train_epochs=QSpinBox();self.train_epochs.setRange(1,200);self.train_epochs.setValue(20)
        form.addRow('Épocas iniciais por candidato',self.train_epochs)
        self.refine_rounds=QSpinBox();self.refine_rounds.setRange(1,3);self.refine_rounds.setValue(3)
        form.addRow('Ciclos máximos de refinamento',self.refine_rounds)
        self.prefer_fir=QCheckBox('Priorizar DSP IIR/FIR em capturas lineares fixas')
        self.prefer_fir.setChecked(True);form.addRow(self.prefer_fir)
        self.prefer_hybrid=QCheckBox('Testar MLP + FIR em capturas não lineares')
        self.prefer_hybrid.setChecked(True);form.addRow(self.prefer_hybrid)
        self.inspect.clicked.connect(self.inspect_plugin)
        self.read_params.clicked.connect(self.inspect_parameters)
        self.bundle.textChanged.connect(self.invalidate)
        self.host.textChanged.connect(self.invalidate)
        self.classes.currentIndexChanged.connect(self.clear_parameters)
        self.table=QTableWidget(0,4)
        self.table.setHorizontalHeaderLabels(['Aplicar','Parâmetro','Valor atual','Novo valor 0–1'])
        self.table.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table,2)
        self.status=QLabel('Selecione o host EXE e um efeito VST3.');self.status.setWordWrap(True)
        layout.addWidget(self.status)
        row=QHBoxLayout();layout.addLayout(row)
        self.start=QPushButton('CAPTURAR E MEDIR');self.start.clicked.connect(self.start_capture);row.addWidget(self.start)
        self.sweep_button=QPushButton('CAPTURA PARAMÉTRICA');self.sweep_button.clicked.connect(self.start_sweep);row.addWidget(self.sweep_button)
        self.auto_train_button=QPushButton('AUTO TRAINER');self.auto_train_button.clicked.connect(self.start_training);row.addWidget(self.auto_train_button)
        self.project_button=QPushButton('GERAR PROJETO VST3');self.project_button.clicked.connect(self.start_project);row.addWidget(self.project_button)
        self.validate_button=QPushButton('VALIDAR VST3');self.validate_button.clicked.connect(self.start_validation);row.addWidget(self.validate_button)
        self.open=QPushButton('Abrir pasta da captura');self.open.setEnabled(False);row.addWidget(self.open)
        self.open.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_folder))) if self.last_folder else None)
        self.curve=QComboBox();self.curve.addItems(['Resposta em frequência','Curva de ganho / nível'])
        layout.addWidget(self.curve);self.plot=CapturePlot();layout.addWidget(self.plot,1)
        self.curve.currentIndexChanged.connect(self.change_plot)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(1000);layout.addWidget(self.log,1)
        self.controls=[self.host,self.bundle,self.folder,self.found,self.scan,self.authorized,self.inspect,self.classes,self.read_params,self.seconds,self.analyze,self.sweep_control,self.sweep_second,self.table,self.start,self.sweep_button,self.train_epochs,self.refine_rounds,self.auto_train_button,self.project_button,self.validate_button,self.prefer_fir,self.prefer_hybrid]
        self.buttons=[]

    def add_path(self,form,label,edit,kind):
        row=QWidget();box=QHBoxLayout(row);box.setContentsMargins(0,0,0,0)
        b=QPushButton('Selecionar');box.addWidget(edit,1);box.addWidget(b)
        def browse():
            if kind=='folder':
                parent=QFileDialog.getExistingDirectory(self,'Pasta pai')
                if parent:
                    import uuid
                    edit.setText(str(Path(parent)/('capture-'+uuid.uuid4().hex[:8])))
            elif kind=='vst3':
                file,_=QFileDialog.getOpenFileName(self,'Selecionar arquivo VST3','','VST3 (*.vst3)')
                if not file:
                    file=QFileDialog.getExistingDirectory(self,'Ou selecione a pasta .vst3')
                if file:edit.setText(file)
            else:
                file,_=QFileDialog.getOpenFileName(self,'Selecionar host','','Executável (*.exe)')
                if file:edit.setText(file)
        b.clicked.connect(browse);form.addRow(label,row)
        if not hasattr(self,'browse_buttons'):self.browse_buttons=[]
        self.browse_buttons.append(b)

    def invalidate(self):
        self.selected_bundle=None;self.authorized.setChecked(False)
        self.classes.clear();self.clear_parameters()

    def clear_parameters(self):
        self.inspected_class=None;self.parameters=[];self.widgets=[]
        self.table.setRowCount(0);self.sweep_control.clear();self.sweep_second.clear();self.sweep_second.addItem('Nenhum — captura de um controle',None)

    def paths(self):
        host=Path(self.host.text()).expanduser().resolve()
        bundle=Path(self.bundle.text()).expanduser().resolve()
        if not self.authorized.isChecked():raise ValueError('Confirme a autorização primeiro.')
        if not host.is_file() or host.suffix.lower()!='.exe':raise ValueError('Selecione SilverPluginHost.exe.')
        if not bundle.exists() or bundle.suffix.lower()!='.vst3':raise ValueError('Selecione um VST3 válido.')
        return host,bundle

    def launch(self,op,program,args,timeout_ms=0):
        if self.operation:return
        self.operation=op;self.raw.clear();self.expired=False
        for w in self.controls+self.browse_buttons:w.setEnabled(False)
        self.status.setText('Executando '+op+'…');self.log.clear()
        self.process.setWorkingDirectory(str(ROOT))
        self.process.start(str(program),list(map(str,args)))
        if timeout_ms:self.timer.start(timeout_ms)

    def scan_plugins(self):
        program,args=worker_command([str(ROOT/'host_capture.py'),'scan'])
        self.launch('scan',program,args,60000)

    def inspect_plugin(self):
        try:
            host,bundle=self.paths()
            self.classes.clear();self.clear_parameters()
            self.temp=tempfile.TemporaryDirectory(prefix='silver-host-')
            self.result_path=Path(self.temp.name)/'classes.json'
            self.launch('inspect',host,['inspect',bundle,self.result_path],60000)
        except (OSError,ValueError) as e:self.status.setText(str(e))

    def inspect_parameters(self):
        try:
            host,bundle=self.paths()
            idx=self.classes.currentData()
            if self.selected_bundle!=str(bundle) or idx is None:raise ValueError('Identifique uma classe de efeito primeiro.')
            self.clear_parameters()
            self.temp=tempfile.TemporaryDirectory(prefix='silver-host-')
            self.result_path=Path(self.temp.name)/'parameters.json'
            self.launch('parameters',host,['parameters',bundle,self.result_path,idx],60000)
        except (OSError,ValueError) as e:self.status.setText(str(e))

    def load_parameters(self,rows):
        self.table.setRowCount(len(rows));self.parameters=[];self.widgets=[];self.sweep_control.clear();self.sweep_second.clear();self.sweep_second.addItem('Nenhum — captura de um controle',None)
        for i,p in enumerate(rows):
            idx=int(p['index']);value=float(p['normalized'])
            if not math.isfinite(value) or not 0<=value<=1:raise ValueError('Valor de parâmetro inválido.')
            check=QCheckBox();spin=QDoubleSpinBox();spin.setRange(0,1);spin.setDecimals(5);spin.setSingleStep(.01);spin.setValue(value)
            enabled=bool(p['automatable']);check.setEnabled(enabled);spin.setEnabled(enabled)
            self.table.setCellWidget(i,0,check)
            for col,txt in ((1,str(p['name'])),(2,str(p['text']))):
                item=QTableWidgetItem(txt);item.setFlags(item.flags()&~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(i,col,item)
            self.table.setCellWidget(i,3,spin)
            self.parameters.append(idx);self.widgets.append((check,spin))
            if enabled and not p.get('discrete',False):
                self.sweep_control.addItem(str(p['name']),idx);self.sweep_second.addItem(str(p['name']),idx)

    def selected_settings(self):
        return [(idx,spin.value()) for idx,(check,spin) in zip(self.parameters,self.widgets) if check.isChecked() and check.isEnabled()]

    def start_capture(self):
        try:
            host,bundle=self.paths();idx=self.classes.currentData()
            if self.selected_bundle!=str(bundle) or idx is None or self.inspected_class!=idx:
                raise ValueError('Leia os parâmetros da classe selecionada primeiro.')
            folder=Path(self.folder.text()).expanduser().resolve()
            if folder.exists():raise ValueError('Escolha uma pasta nova para não sobrescrever dados.')
            args=[str(ROOT/'host_capture.py'),'capture',str(host),str(bundle),str(folder),
                  '--class-index',str(idx),'--seconds',str(self.seconds.value()),'--authorized']
            if self.analyze.isChecked():args.append('--analyze')
            for k,v in self.selected_settings():args+=['--param',f'{k}={v:.8g}']
            self.last_folder=folder;self.open.setEnabled(False)
            self.plot.rows=[];self.plot.update()
            program,args=worker_command(args)
            # Python supervisor owns its child timeouts; do not kill it mid-capture.
            self.launch('capture',program,args)
        except (OSError,ValueError) as e:self.status.setText(str(e))

    def start_sweep(self):
        try:
            host,bundle=self.paths();idx=self.classes.currentData();control=self.sweep_control.currentData()
            if self.selected_bundle!=str(bundle) or idx is None or self.inspected_class!=idx or control is None:
                raise ValueError('Leia os parâmetros e selecione um controle contínuo.')
            folder=Path(self.folder.text()).expanduser().resolve()
            if folder.exists():raise ValueError('Escolha uma pasta nova para não sobrescrever dados.')
            second=self.sweep_second.currentData()
            if second==control:raise ValueError('Selecione dois controles distintos.')
            dual=second is not None
            args=[str(ROOT/'host_capture.py'),'sweep-two' if dual else 'sweep',str(host),str(bundle),str(folder),
                  '--class-index',str(idx),'--seconds',str(self.seconds.value()),'--authorized']
            args+=['--controls',str(control),str(second)] if dual else ['--control',str(control)]
            for k,v in self.selected_settings():
                if k==control or k==second:raise ValueError('Desmarque a alteração fixa do controle escolhido para a varredura.')
                args+=['--param',f'{k}={v:.8g}']
            self.last_folder=folder;self.open.setEnabled(False)
            self.plot.rows=[];self.plot.update()
            program,args=worker_command(args)
            self.launch('multi_sweep' if dual else 'sweep',program,args)
        except (OSError,ValueError) as e:self.status.setText(str(e))

    def start_training(self):
        if self.operation:return
        chosen=QFileDialog.getExistingDirectory(self,'Selecionar captura concluída',str(self.last_folder or DATA))
        if not chosen:return
        folder=Path(chosen).resolve()
        if not ((folder/'capture_run.json').is_file() or (folder/'captures.json').is_file() or (folder/'multi_captures.json').is_file()):
            self.status.setText('Selecione uma pasta de captura completa.');return
        answer=QMessageBox.question(self,'Verificação da captura',
            'Confirma autorização para modelar este áudio e que verificou o alinhamento e as configurações do plugin?')
        if answer!=QMessageBox.StandardButton.Yes:return
        import uuid
        dest=folder/('auto-train-'+uuid.uuid4().hex[:8])
        args=[str(ROOT/'auto_refine.py'),str(folder),str(dest),
              '--epochs',str(self.train_epochs.value()),'--rounds',str(self.refine_rounds.value()),'--alignment-confirmed']
        if self.prefer_fir.isChecked():args.append('--prefer-linear-dsp')
        if self.prefer_hybrid.isChecked():args.append('--prefer-hybrid')
        program,args=worker_command(args)
        self.last_folder=dest;self.open.setEnabled(False)
        self.launch('training',program,args)

    def start_project(self):
        if self.operation:return
        folder=QFileDialog.getExistingDirectory(self,'Selecionar resultado do refinamento',str(self.last_folder or DATA))
        if not folder:return
        try:
            root=Path(folder)
            report=json.loads((root/'refinement_report.json').read_text(encoding='utf-8'))
            name,ok=QInputDialog.getText(self,'Identidade própria','Nome do novo plugin:',text='Silver Custom Effect')
            if not ok:return
            code,ok=QInputDialog.getText(self,'Identificador VST3','Código único de 4 caracteres (vazio = gerar):')
            if not ok:return
            parent=QFileDialog.getExistingDirectory(self,'Pasta pai do novo projeto')
            if not parent:return
            question='Confirma autorização para exportar os pesos e o projeto derivado? Não serão enviados ao GitHub automaticamente.'
            experimental=report.get('quality_target_met') is not True
            if experimental:question+=' A meta não foi atingida. Exportar somente como experimental?'
            if QMessageBox.question(self,'Exportação autorizada',question)!=QMessageBox.StandardButton.Yes:return
            import uuid
            dest=Path(parent)/('SilverGenerated-'+uuid.uuid4().hex[:8])
            args=[str(ROOT/'project_generator.py'),str(root),str(dest),'--name',name,'--authorized']
            if code.strip():args+=['--code',code.strip()]
            if experimental:args.append('--experimental')
            program,args=worker_command(args)
            self.last_folder=dest;self.open.setEnabled(False)
            self.launch('project',program,args)
        except (OSError,ValueError,KeyError,TypeError) as e:self.status.setText(str(e))

    def start_validation(self):
        if self.operation:return
        try:
            host,original=self.paths()
            if self.selected_bundle!=str(original) or self.inspected_class!=self.classes.currentData() or self.inspected_class is None:
                raise ValueError('Identifique e leia os parâmetros do plugin original primeiro.')
            generated=QFileDialog.getExistingDirectory(self,'Selecione o bundle .vst3 compilado')
            if not generated:return
            if Path(generated).suffix.lower()!='.vst3':raise ValueError('Selecione a pasta .vst3, não sua pasta pai.')
            dry,_=QFileDialog.getOpenFileName(self,'Áudio novo, fora do treinamento','','WAV (*.wav)')
            if not dry:return
            run=QFileDialog.getExistingDirectory(self,'Resultado do Auto Refinement para verificar hashes')
            if not run:return
            text,ok=QInputDialog.getText(self,'Parâmetros do gerado','Índices=valores normalizados separados por espaços (vazio = padrão):')
            if not ok:return
            from host_capture import setting
            generated_params=[setting(p) for p in text.split()]
            parent=QFileDialog.getExistingDirectory(self,'Pasta pai dos resultados')
            if not parent:return
            if QMessageBox.question(self,'Validação local','Confirma autorização para ambos os efeitos, áudio independente e alinhamento/latência revisados?')!=QMessageBox.StandardButton.Yes:return
            import uuid
            dest=Path(parent)/('validation-'+uuid.uuid4().hex[:8])
            args=[str(ROOT/'final_validator.py'),str(host),str(original),generated,dry,str(dest),
                  '--original-index',str(self.inspected_class),'--training-run',run,'--authorized','--alignment-confirmed']
            for k,v in self.selected_settings():args+=['--original-param',f'{k}={v:.8g}']
            for k,v in generated_params:args+=['--generated-param',f'{k}={v:.8g}']
            program,args=worker_command(args)
            self.last_folder=dest;self.open.setEnabled(False)
            self.launch('validation',program,args)
        except (OSError,ValueError,TypeError,RuntimeError,argparse.ArgumentTypeError) as e:self.status.setText(str(e))

    def change_plot(self,index):
        self.plot.kind='response' if index==0 else 'level';self.plot.update()

    def read_log(self):
        data=bytes(self.process.readAllStandardOutput())
        if len(self.raw)+len(data)<=4*1024*1024:self.raw.extend(data)
        if data:self.log.appendPlainText(data.decode('utf-8',errors='replace').rstrip())

    def timed_out(self):
        if self.operation:self.expired=True;self.process.kill()

    def process_error(self,error):
        if error==QProcess.ProcessError.FailedToStart and self.operation:
            self.finish_ui('Não foi possível iniciar o executável.')

    def finished(self,code,exit_status):
        self.read_log();op=self.operation
        if not op:return
        if self.expired or code or exit_status!=QProcess.ExitStatus.NormalExit:
            self.finish_ui('Tempo limite excedido.' if self.expired else 'Falha no worker; veja o log.')
            return
        try:
            if op=='scan':
                rows=json.loads(self.raw.decode('utf-8'));self.found.clear()
                for p in rows:self.found.addItem(Path(p).name,p)
                message=f'{len(rows)} plugins encontrados (sem carregar os binários).'
            elif op=='inspect':
                report=json.loads(self.result_path.read_text(encoding='utf-8-sig'))
                self.classes.clear()
                for c in report['classes']:
                    if not c['instrument']:self.classes.addItem(c['name'],c['index'])
                self.selected_bundle=str(Path(self.bundle.text()).expanduser().resolve())
                message=f'{self.classes.count()} classes de efeito encontradas. Leia os parâmetros.'
            elif op=='parameters':
                report=json.loads(self.result_path.read_text(encoding='utf-8-sig'))
                self.load_parameters(report['parameters']);self.inspected_class=self.classes.currentData()
                message=f'{len(self.parameters)} parâmetros. Marque somente os que deseja alterar.'
            elif op=='validation':
                r=json.loads((self.last_folder/'final_validation.json').read_text(encoding='utf-8'))
                message=f"Validação compilada: ESR {r['metrics']['esr']:.5g} | SNR {r['metrics']['snr_db']:.2f} dB | {'meta atingida neste áudio' if r['quality_target_met'] else 'meta não atingida'}"
            elif op=='project':
                r=json.loads((self.last_folder/'ValidationReport.json').read_text(encoding='utf-8'))
                message=f"Projeto gerado: {r['product_name']} | código {r['plugin_code']} | {'experimental' if r['experimental'] else 'meta de seleção atingida'} | compile pelo GitHub Actions."
            elif op=='training':
                r=json.loads((self.last_folder/'refinement_report.json').read_text(encoding='utf-8'))
                status='meta atingida' if r['quality_target_met'] else 'meta NÃO atingida; candidato experimental'
                detail=f"{r['selected_taps']} coeficientes" if r['selected_model']=='fir1024' else f"ciclo {r['selected_round']}"
                if r['selected_model']=='dual_mlp':detail=f"Dois controles | época {r['selected_epoch']}"
                if r['selected_model']=='mlp_fir':detail=f"MLP + FIR {r['selected_taps']} coeficientes"
                if r['selected_model']=='iir6':detail=f"IIR ordem {r['selected_order']}"
                message=f"Modelagem: {r['selected_model']} | {detail} | ESR {r['worst_validation_esr']:.5g} | {status} | {r['exported_model']}"
            elif op=='multi_sweep':
                r=json.loads((self.last_folder/'multi_sweep_report.json').read_text(encoding='utf-8'))
                message=f"Captura de dois controles: {r['training_count']} posições de treino e {r['validation_count']} de validação. Alertas de alinhamento: {r['alignment_warnings']}. Verifique antes de treinar."
            elif op=='sweep':
                report=json.loads((self.last_folder/'sweep_report.json').read_text(encoding='utf-8'))
                message=f"Captura paramétrica: {report['training_count']} posições de treino, {report['validation_count']} de validação. Manifesto captures.json. Alertas de alinhamento: {report['alignment_warnings']}. Verifique antes de treinar no Capture Lab."
            else:
                report=json.loads((self.last_folder/'measurement_report.json').read_text(encoding='utf-8'))
                self.plot.rows=report['rows'];self.plot.update()
                message=f"Captura concluída: {len(report['rows'])} medições. Latência declarada: {report['delay_samples']} amostras. Verifique o alinhamento antes de treinar."
                analysis=self.last_folder/'analysis'/'analyzer_report.json'
                if analysis.is_file():
                    a=json.loads(analysis.read_text(encoding='utf-8'))
                    message+=' | Auto Analyzer: '+a['classification']+' | Candidatos: '+', '.join(a['recommended_candidates'])
        except (OSError,ValueError,KeyError,TypeError) as e:message='Relatório inválido: '+str(e)
        self.finish_ui(message)

    def finish_ui(self,message):
        self.timer.stop()
        if self.temp:self.temp.cleanup();self.temp=None
        self.operation=None
        for w in self.controls+self.browse_buttons:w.setEnabled(True)
        self.open.setEnabled(bool(self.last_folder and self.last_folder.is_dir()))
        self.status.setText(message)

    def closeEvent(self,event):
        if self.operation:
            self.status.setText('Aguarde a operação atual terminar; workers possuem limites de tempo.')
            event.ignore()
        else:super().closeEvent(event)
