# Etapa 12A — laboratório de oversampling neural (prévia)

A etapa 12A preserva os fluxos de 48 kHz e habilita treino MLP/TCN e renderização offline de capturas mono WAV nativas a 96 ou 192 kHz. A taxa é gravada no checkpoint e nos WAV de validação. Não se deve converter capturas de 48 kHz e tratá-las como referência nativa em taxa elevada: aliases já presentes não podem ser removidos retroativamente.

## Uso experimental
Capture o dispositivo autorizado em uma sessão de 96/192 kHz, sem normalização independente. Mantenha os parâmetros fixos e use atraso verificado em amostras na taxa selecionada.

```bat
.venv\Scripts\python.exe train_audio.py dry96.wav wet96.wav --sample-rate 96000 --output runs\mlp96 --model mlp --backend cpu --delay 0
.venv\Scripts\python.exe capture_audio.py render runs\mlp96\best.pt dry96.wav rendered96.wav
.venv\Scripts\python.exe aliasing_lab.py --output aliasing_report.json
```

O atraso 0 é apenas exemplo: use o valor real; a janela de busca --max-delay também é expressa em amostras. Janela de contexto de 9 amostras e comprimento de blocos permanecem fixos em amostras, portanto representam períodos menores em taxas maiores. Redes novas precisam ser treinadas e validadas separadamente. O benchmark usa uma saturação analítica tanh, estímulo coerente de 7 kHz, FIR Kaiser para decimação e referência analítica a 768 kHz. Mede componentes espúrios em banda e erro em relação à referência, não a qualidade de uma rede treinada.

## Gate para 12B
- Testar taxa nativa, retomada, render e bloqueio de exportação incompatível.
- Validar aliasing e fidelidade em capturas e redes treinadas reais, em tons variados e áudio independente.
- Definir formato SNM versionado ou compatível com taxa explícita, nunca executar pesos 48 kHz em 96/192 kHz sem novo treino.
- Implementar resampling causal de entrada e saída, compensação de latência fixa ou negociação segura fora do callback, sem alocação/locks em áudio e preservar sessões antigas.
- Medir CPU, latência, paridade Python/C++, resposta em frequência, transientes e pluginval antes de publicar.

Ainda não há oversampling em tempo real no Player, suporte de taxa elevada na GUI, exportação SNM em 96/192 kHz, treino recorrente em alta taxa ou integração com o Analyzer. Não alterar o Player na etapa 12A. O modo offline usa Python/CPU como referência; nenhum novo requisito de GPU.

## Etapa 12B — Player em taxa nativa (prévia)
O campo de taxa já existente no cabeçalho SILVERN1 agora aceita 96/192 kHz exclusivamente para MLP/TCN. Os pesos, códigos de arquitetura e cabeçalhos de 48 kHz permanecem idênticos. Players antigos recusam modelos de taxa elevada. A exportação normal por export_model.py aceita checkpoints nativos; não converta pesos 48 kHz mudando o cabeçalho.

O Player prepara três configurações de FIR fora do callback, seleciona a taxa pelo modelo e usa o mesmo atraso para todos os modelos na mesma sessão, inclusive dry/bypass, para permitir troca de taxa sem renegociar latência. Isso adiciona latência também aos modelos antigos em sessão de 48 kHz; não é uma atualização de latência zero. Kernels Blackman de raio 128 nas taxas elevadas; o caminho 48 kHz conserva os filtros existentes. A troca de modelo reinicia o estado wet (pode causar transiente); não troque durante reprodução crítica. Não há alocações de filtros no callback. O caminho de taxa igual evita FIR, mas conserva o atraso comum.

Testes: pares host/modelo em cinco taxas de host, identidade e alinhamento, troca de taxa, aliasing com tanh analítico implementado como MLP exata, paridade PyTorch/C++ e benchmark estéreo por bloco 128. O benchmark registra overruns sem prometer desempenho em hardware alvo. A GUI do Player mostra a taxa do modelo; a GUI de treino em alta taxa, captura real, qualidade de modelos treinados e testes DAW continuam pendentes. Não houve integração com Analyzer.

### Correção da validação 12B
O primeiro CI compilou a engine, mas engine_high_rate retornou NaN no cálculo de espúrios: 48000 * 48000 ultrapassa INT32_MAX. A medição agora ajusta as componentes coerentes em double e calcula a energia residual diretamente, sem subtração de energias próximas. Os limites de aprovação de redução de espúrios continuam inalterados. Nova execução de CI e validação VST3 são obrigatórias antes da integração.
