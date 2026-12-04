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
