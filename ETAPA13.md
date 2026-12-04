# Etapa 13A — modelagem multiparamétrica offline

Nova MultiMLP causal: 2–4 controles normalizados, 9 amostras de entrada, camada tanh de 32 unidades. Treino CPU em WAVs mono nativos a 48/96/192 kHz. Não substitui DriveMLP nem modifica Player ou formato SNM. Cada controle tem nome e posição explícita no manifesto; posição não representa necessariamente unidade física.

## Fluxo experimental
```bat
.venv\Scripts\python.exe demo_multi.py captures\multi_demo
.venv\Scripts\python.exe train_multi.py train captures\multi_demo\captures.json --output runs\multi_demo
.venv\Scripts\python.exe train_multi.py render runs\multi_demo\best.pt captures\multi_demo\dry_11.wav teste.wav --values 0.375 0.625
```

Manifesto: controls (lista ordenada de nomes), sample_rate, captures (lista de objetos com values, role, dry, wet, delay opcional em amostras). Todas as combinações de extremos são obrigatórias no treino (4, 8 ou 16 para 2, 3 ou 4 controles), mas não suficientes para garantir interpolação. Acrescente posições intermediárias e áudio diversificado; reserve combinações interiores distintas para validation e test. Arquivos independentes entre papéis, hashes verificam duplicatas exatas mas não sobreposição parcial. Não normalize dry/wet independentemente. Use software/equipamentos autorizados.

A melhor época é escolhida por ESR médio de validação; relatório inclui ESR pior caso, métricas por combinação e teste reservado. Não use o teste para ajustar hiperparâmetros, ou reserve novo teste. Retomada exige mesmo manifesto e configurações; --resume --epochs N com N maior. --stop-file permite parar entre épocas. Treino em posições fixas; automação rápida, memória longa, EQ estreito e dinâmica complexa não validados. Contexto físico diminui em taxas elevadas. A demo é saturação matemática com Drive e Output, não captura real.

## Etapa 13B
Formato de exportação versionado com nomes e valores dos controles, inferência C++ e GUI/automação VST3, testes de paridade e desempenho, captura real. O exportador atual deve rejeitar MultiMLP até 13B. Nenhuma integração com Analyzer nesta fase.

## Etapa 13B — exportação e Player
Formato SILVERN2: cabeçalho little-endian 8s + quatro uint32 (arquitetura 6, taxa, número de pesos, número de controles); 4 campos UTF-8 de 257 bytes preenchidos com zero; pesos float32. Suporta 2–4 controles e 48/96/192 kHz. Os formatos SILVERN1 anteriores continuam aceitos sem alteração; Players antigos rejeitam SILVERN2. Nomes são exibidos na interface; a DAW utiliza IDs fixos neuralP1–4 e nomes Neural P1–4, para estabilidade de automação. Valores normalizados 0–100%, padrão 50%; ordem do manifesto é a ordem dos slots. Não há mapeamento de unidades físicas; os slots preservam valores ao trocar modelos, portanto confira posições após a troca. Suavização 20 ms e interpolação de controles no clock nativo. Treino estático não comprova fidelidade em automação rápida. Modelo carregado e parâmetros são salvos no estado da sessão. O exportador CLI existente aceita MultiMLP; interface de treino/worker empacotado de MultiMLP permanece pendente. Testes de paridade das três contagens foram acrescentados; validação com DAW e áudio real ainda necessária.
