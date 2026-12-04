# Etapa 14A — Silver Neural Dynamics Advanced (offline)

MultiLSTM8 e MultiGRU8 condicionadas a 2–4 controles normalizados e áudio mono 48 kHz. A entrada inclui amostra, magnitude absoluta e controles; saída é ganho multiplicativo causal 0–2 aplicado à amostra. Isso preserva polaridade e silêncio, mas não modela distorção aditiva, EQ, lookahead não causal, overshoot garantido ou makeup acima de +6,02 dB. Não é um limitador de segurança. Redes antigas preservadas.

Treinamento CPU TBPTT com estados contínuos por lane, warmup sem gradientes, clipping de gradientes, checkpoints e retomada. Cada lane mantém captura e controles fixos por época. Janela de gradiente padrão 2048 amostras (~42,7 ms) e warmup 24000 (~500 ms) não comprovam aprendizado de releases longos. Aumente comprimento/warmup e diversidade de estímulos, respeitando duração das capturas. Estados começam zerados na renderização e avaliação; grave pré-roll coerente.

```bat
.venv\Scripts\python.exe demo_advanced_dynamics.py captures\dynamics4 --seconds 4
.venv\Scripts\python.exe train_advanced_dynamics.py train captures\dynamics4\captures.json --output runs\dynamics4 --model multi_gru8
.venv\Scripts\python.exe train_advanced_dynamics.py render runs\dynamics4\best.pt captures\dynamics4\dry_19.wav render.wav --values 0.375 0.625 0.625 0.375
```

Manifesto da etapa 13: todas combinações extremas no treino e posições interiores distintas para validação e teste. Demo sintética: Threshold -30 a -12 dBFS, Ratio 2:1 a 10:1, Attack 1–20 ms, Release 30–300 ms. Valores normalizados 0–1; attack/release exponenciais. Alternância de nível, transientes e silêncio; não é captura de plugin real. Use material independente entre papéis, capturas autorizadas, níveis absolutos e delay verificado. Relatório ESR, SNR, erro médio de envelope em janelas 10 ms não silenciosas e teste reservado. Métricas não medem diretamente constantes de tempo; medir curvas e tempos de ataque/release separadamente antes de alegar fidelidade.

Etapa 14B: exportação e inferência C++ com controles, testes de paridade e CPU, medições de curva e transientes. Por enquanto exportador rejeita os novos modelos; Player, GUI desktop e Analyzer não alterados. Automação variável e dinâmica estéreo acoplada pendentes. CI tem smoke tests de continuidade, controles, treino/retomada, render e bloqueio de exportação; não é certificação de qualidade de captura.

## Etapa 14B — exportação e execução em tempo real
SILVERN2 arquitetura 7 (MultiLSTM8) e 8 (MultiGRU8), 2–4 controles, nativamente 48 kHz. Layout de pesos PyTorch: input, recurrent, biases e head; contagem gates*(12+n)+9. O Player reutiliza os quatro slots de automação da etapa 13, os nomes do arquivo e o adaptador de taxa com interpolação de controles, sem alteração de IDs. Inferência recorrente contínua por canal, ganho limitado 0–2, sem lookahead; taxas de host diferentes usam conversão para 48 kHz. Testes de paridade em todas as contagens e benchmark estéreo. Não é limiter brickwall nem emulação de distorção/sidechain estéreo; fidelidade depende do treinamento e da captura.

### Medição dinâmica offline
```bat
.venv\Scripts\python.exe dynamics_probe.py generate probe.wav
.venv\Scripts\python.exe dynamics_probe.py compare referencia_alinhada.wav modelo_alinhado.wav --output dynamics_probe.json
.venv\Scripts\python.exe dynamics_probe.py demo runs\dynamics4\best.pt probe_demo --values 0.375 0.625 0.625 0.375
```
A demo usa a referência matemática e ordem dos quatro controles da demo 14A. Para capturas reais, renderize o mesmo probe em referência/modelo com parâmetros iguais e compense a latência verificada sem normalizar. Sinal de magnitude constante com polaridade alternada, patamares de 2 segundos; mede curva de ganho estacionária em seis níveis e primeira passagem por 63,2% da excursão observada em dB (média causal 1 ms). Não equivale necessariamente à constante de tempo de detector ou aos valores dos knobs. Retorna null quando excursão inferior a 0,5 dB ou cruzamento ausente; não atribui precisão quando a resposta não é mensurável. Testes verificam comportamento do compressor sintético, não a fidelidade de pesos treinados. Uso em DAW, automação rápida, estéreo acoplado, treinamento GUI e capturas reais continuam pendentes.
