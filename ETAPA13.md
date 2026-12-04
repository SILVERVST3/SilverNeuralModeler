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
