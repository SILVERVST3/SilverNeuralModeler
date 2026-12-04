# Silver Neural Capture — v0.4.0 (prévia)
 
Abra SilverNeuralModeler.bat e clique em CAPTURE LAB. A janela executa os comandos em subprocesso. Não precisa instalar dependências adicionais além das etapas 2/3. A CLI continua disponível.
 
## Fluxo
1. Gere sinais numa pasta nova: measurement.wav (27 segmentos de teste e sweep), training.wav (sinal independente, duração escolhida mais marcador), capture_manifest.json.
2. Na DAW em mono/48 kHz, passe ambos os WAVs pelo dispositivo com controles fixos. Exporte a saída de cada um separadamente, preferencialmente WAV float32, sem normalização, mudanças de nível, efeitos posteriores ou reamostragem. Preserve o marcador e os intervalos; deixe margem no fim. Comece com volume de monitoração e ganho físico baixos; tons contínuos podem ser altos. Níveis são digitais dBFS de pico, não dBu; calibre a interface e proteja monitores/equipamentos.
3. Treine com training.wav e a saída correspondente usando a interface principal. Use pasta de modelo nova.
4. No Capture Lab, meça a saída do equipamento usando measurement.wav original, WAV processado e manifesto. O atraso inteiro é estimado pelo marcador; informe manualmente se a estimativa for ambígua.
5. Renderize measurement.wav com best.pt do modelo treinado para outro WAV.
6. Meça esse WAV neural com o mesmo original/manifesto; use atraso manual 0, pois o render mantém a linha temporal.
7. Compare os dois relatórios JSON. O gráfico mostra resposta fundamental absoluta (ganho) e curva de transferência de nível de entrada/saída fundamental. THD, THD+N e harmônicos aparecem no relatório.
 
## CLI
```bat
.venv\Scripts\python.exe capture_audio.py generate captures\session1 --seconds 60
.venv\Scripts\python.exe capture_audio.py measure captures\session1\measurement.wav equipamento.wav captures\session1\capture_manifest.json --output equipamento.json
.venv\Scripts\python.exe capture_audio.py render runs\first\best.pt captures\session1\measurement.wav modelo.wav
.venv\Scripts\python.exe capture_audio.py measure captures\session1\measurement.wav modelo.wav captures\session1\capture_manifest.json --delay 0 --output modelo.json
.venv\Scripts\python.exe capture_audio.py compare equipamento.json modelo.json --output comparacao.json
```
 
## Método
18 tons de 20 Hz–20 kHz a -24 dBFS pico e 9 níveis de -42 a -3 dBFS pico a 1 kHz. Cada tom dura 1 s, com janela central de 0,5 s e silêncio entre tons. O sweep logarítmico de 4 s é gerado para inspeção adicional, não utilizado na estimativa da resposta. A resposta é obtida dos tons discretos (fundamental de saída / entrada); não é uma medição linear de impulso para sistemas não lineares. THD inclui harmônicos de ordem 2–10 abaixo de Nyquist; quando nenhum harmônico é mensurável, o valor é null. THD+N é o RMS residual após remover fundamental e DC, relativo à fundamental, sem ponderação. Harmônicos em dBc. Curva de transferência é fundamental de saída versus nível de entrada, não curva instantânea amostra a amostra. Near-full-scale é contagem de amostras próximas a ±1, não prova de clipping. Relatórios medem fidelidade em condições específicas, não garantem equivalência perceptual.
 
Limites: captura manual via DAW, sem ASIO/reamp automático; mono 48 kHz; atraso inteiro constante, sem correção de drift; janela estacionária; sem compensação/calibração analógica automática. O modelo segue limitado ao campo de 9 amostras. O arquivo de medida fica separado do treino; não o use como dado de treinamento. Não normalize os arquivos. Validação real de hardware e inspeção visual continuam necessárias.
