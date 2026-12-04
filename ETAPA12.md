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
