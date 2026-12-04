# Silver Neural Modeler v0.3.0 — GUI (prévia)
 
No Windows: extraia a branch develop/phase3-silver-gui. Execute instalar.bat, depois instalar_gui.bat e SilverNeuralModeler.bat. Se já possui .venv na pasta, basta instalar_gui.bat. Requer Python 3.10 x64; não é um EXE autônomo.
 
Selecione entrada e saída mono WAV 48 kHz e uma pasta nova para os modelos. CPU é o padrão conforme benchmark. Ajuste épocas, passos, lote, threads e arquitetura. Inicie o treinamento. O gráfico mostra ESR em dB (menor é melhor); os indicadores mostram ESR linear e SNR. A interface recebe eventos da engine em processo separado, sem bloquear a janela. O log mostra mensagens e falhas.
 
Pausar solicita parada cooperativa após a época atual (ou antes da primeira). Somente épocas concluídas ficam no checkpoint; se pausar antes da primeira, não haverá checkpoint para retomar. Para retomar selecione os mesmos WAVs/pasta/configuração e aumente o total de épocas. A interface reexibe o histórico ao retomar. Não execute o CLI simultaneamente na mesma pasta: o bloqueio protege instâncias GUI, não o CLI. Não há parada forçada na interface.
 
A/B: após treinamento concluído, use os botões de referência e modelo, ou abra a pasta e compare os WAVs na DAW. Os botões usam o backend Qt Multimedia; a reprodução de WAV float depende do sistema. Caso falhe, abra os WAVs na DAW. Não há comutação A/B sincronizada, compensação de volume, medidor de GPU ou biblioteca de modelos nesta prévia. Áudio reproduzido com volume inicial de 35%. Os resultados de uma execução anterior podem permanecer na pasta após pausa; verifique a data antes de avaliar.
 
Os limites da Etapa 2 permanecem: mono 48 kHz, modelos compactos, atraso inteiro, validação do mesmo par, sem exportação VST3. THD e captura avançada pendentes. O teste automatizado de GUI é offscreen e não substitui inspeção visual e áudio no Windows real.
