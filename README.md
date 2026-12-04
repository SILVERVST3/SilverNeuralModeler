# Silver Neural Modeler — Fase 1 / v0.1.0

Benchmark de treinamento supervisionado de áudio para Windows x64. Alvo: RX 580 8 GB, Core i5-12400, 16 GB RAM. Não é ainda um capturador de equipamentos ou plugin VST3.

## Execução
1. Instale Python 3.10 x64 (https://www.python.org/downloads/) com o launcher `py` e o driver Radeon compatível com sua GPU (https://www.amd.com/en/support/download/drivers.html).
2. Extraia o ZIP para uma pasta gravável. Abra `instalar.bat` (não precisa executar como administrador). Instala dependências em `.venv`, isoladas do Python global; requer internet.
3. Abra `testar.bat`. O programa testa CPU e DirectML, selecionando automaticamente a Radeon RX 580 quando identificada pelo nome. Caso haja mais de um adaptador sem identificação inequívoca, o relatório registra os nomes e solicita `--adapter N`.
4. Envie `benchmark_result.json`. Mesmo com falha do DirectML, o teste CPU continua; o código de saída será 1 para indicar que algum backend/modelo falhou.
5. Se a instalação DirectML não funcionar, use `instalar_cpu.bat` e `testar_cpu.bat` para um teste separado, com relatório `benchmark_cpu.json`.

Para parâmetros adicionais, abra cmd na pasta:

```
testar.bat --adapter 1
testar.bat --backend cpu --threads 12
testar.bat --batch 32 --steps 300
testar.bat --model tcn
```

Use `--adapter` somente depois de verificar a lista de adaptadores. Configuração padrão: batch 16, blocos de 1024 amostras, 100 atualizações, 5 de aquecimento, 6 threads, FP32, 48 kHz. Intervalos: batch 1–64; comprimento 64–4096; passos 1–10000; warmup 0–100; threads 1–64. Não execute durante mixagem ou gravação. Comece com os parâmetros padrão e monitore temperatura e GPU no Gerenciador de Tarefas. Não há telemetria, alteração de drivers ou configurações de overclock.

## Metodologia
- Redes MLP causal (353 parâmetros) e TCN causal (1409 parâmetros), janela de nove amostras.
- Sinais sintéticos de múltiplos tons e ruído, alvo de saturação não linear com memória curta. Não há arquivos externos nem captura de um dispositivo real.
- Oito batches repetidos, validação em sinal separado por semente; mesma inicialização e entradas na CPU e GPU. Aquecimento seguido de reinicialização do modelo e Adam.
- Cronometragem por passo inclui forward, backward, atualização Adam e leituras sincronizantes de perda/peso; exclui preparação de dados, aquecimento e validação. Trata-se de throughput de treinamento em dados residentes, não latência de inferência VST3.
- MSE, ESR e SNR de validação (menor ESR e maior SNR são melhores); RMSE de previsões entre dispositivos; razão de velocidade CPU/GPU. Avisos de fallback são registrados, mas o DirectML pode executar alguns operadores na CPU; o teste não comprova que toda operação ocorreu na GPU.
- Critérios: passos sem exceção e pesos finitos, melhoria na validação, comparação de desempenho e precisão. Não se presume que GPU seja mais rápida. Repetir 3 vezes para decisões de desempenho. Não é teste prolongado de estabilidade.
- A saída de diagnóstico de sucesso significa execução sem exceção; a chave `improved` indica separadamente se o modelo aprendeu.

## Compatibilidade e limites
DirectML está em manutenção e o pacote escolhido usa PyTorch 2.3.1; não atualizar torch de forma independente. A instalação Windows, as operações em RX 580 e o tempo real VST3 ainda precisam ser validados. O benchmark local foi executado em Linux CPU com PyTorch 2.10, não no computador alvo. Consulte https://learn.microsoft.com/en-us/windows/ai/directml/gpu-pytorch-windows e https://github.com/microsoft/DirectML.

Próximas fases: WAV pareados e alinhamento, engine e checkpoints, interface Qt, captura e validação de áudio real, exportação e inferência C++/JUCE, modelagem paramétrica. LSTM/GRU ficam para testes posteriores de compatibilidade.

## Etapa 2 (branch de desenvolvimento)
Consulte [ETAPA2.md](ETAPA2.md) para instalação, treinamento com WAV, checkpoints e análise A/B. A validação Windows/DirectML da nova engine ainda está pendente.

## Etapa 3 — interface Silver (prévia)
Veja [ETAPA3.md](ETAPA3.md). Execute instalar_gui.bat e SilverNeuralModeler.bat após instalar o ambiente Python. A engine roda em subprocesso e salva checkpoints por época.

## Etapa 4 — Capture Lab (prévia)
Veja [ETAPA4.md](ETAPA4.md) para gerar sinais de treinamento/medição, caracterizar ganho e THD, renderizar um modelo offline e comparar relatórios. Captura física continua manual via DAW.

## Etapa 5 — Silver Neural Player VST3 (prévia)
Veja [ETAPA5.md](ETAPA5.md). Exporte best.pt para .snm via Capture Lab; compile o Player em C++/JUCE ou baixe o artefato Windows do workflow após sucesso. O plugin suporta sessões de 48 kHz, mono e estéreo. Testes de paridade e build configurados; validação DAW pendente.

## Etapa 6 — engine compartilhada (prévia)
Veja [ETAPA6.md](ETAPA6.md) para integração C++, kernel AVX2 com fallback, benchmark de instâncias estéreo e biblioteca local de modelos do Player. Nenhum outro repositório Silver foi alterado.

## Etapa 7 — Drive paramétrico (prévia)
Veja [ETAPA7.md](ETAPA7.md). Capture múltiplas posições, treine Drive MLP, exporte .snm e utilize o novo controle Drive no VST3. Validação em posições intermediárias não treinadas. Compressores e múltiplos controles ficam para próxima evolução.

## Etapa 8 — consolidação (prévia)
Veja [ETAPA8.md](ETAPA8.md) para suporte multi-rate do Player, latência compensada, proteção DC/clip e validação pluginval. O treinamento permanece mono 48 kHz.

## Etapa 9 — Silver Neural Dynamics (prévia)
Veja [ETAPA9.md](ETAPA9.md) para LSTM/GRU, treinamento recorrente, exportação e inferência stateful. O treino usa CPU e WAVs independentes; fidelidade de compressores e validação em DAW ainda pendentes.

## Etapa 10 — distribuição Windows 1.0.0-preview
Veja [ETAPA10.md](ETAPA10.md) para pacote experimental CPU-only, VST3 opcional, modelos sintéticos, instalação e preservação de projetos. Artefato disponível somente após validação de build e instalação. Não assinado; revisão de licenças pendente.

## Etapa 11 — áudio 1.0.1-preview
Veja [ETAPA11.md](ETAPA11.md): Auto Level RMS vinculado, comparação A/B com cópia de ganho equivalente e correção do exportador empacotado. Oversampling neural permanece pendente.

## Etapa 12A — oversampling neural (experimental offline)
Veja [ETAPA12.md](ETAPA12.md): treino MLP/TCN com capturas nativas a 96/192 kHz, renderização offline e benchmark de aliasing. A etapa 12B habilita exportação SNM e reprodução na taxa nativa 48/96/192 kHz para MLP/TCN, com atraso comum compensado e testes de aliasing em C++. Demais arquiteturas permanecem a 48 kHz.

## Etapa 13A — redes multiparamétricas offline (prévia)
Veja [ETAPA13.md](ETAPA13.md): MultiMLP de 2–4 controles, capturas nativas, treino/validação/teste separados, retomada e renderização offline. A etapa 13B acrescenta exportação SILVERN2 e Player com quatro slots de automação, nomes de controles no painel e preservação de SILVERN1.

## Etapa 14A — Neural Dynamics Advanced (prévia offline)
Veja [ETAPA14.md](ETAPA14.md): LSTM/GRU condicionadas, treinamento em sequências contínuas, saída por ganho, avaliação de envelope e teste independente. A etapa 14B acrescenta SILVERN2 (arquiteturas 7/8), inferência C++ com os quatro slots existentes e medições de dinâmica.

## Etapa 15A — Silver Hybrid Engine (prévia offline)
Veja [ETAPA15.md](ETAPA15.md): FIR calibrado + MLP residual, treino CPU, comparação DSP puro/híbrido e teste independente. Exportação e Player previstos na 15B.
