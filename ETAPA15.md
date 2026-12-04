# Etapa 15A — Silver Hybrid Engine (offline)

Primeiro protótipo híbrido: FIR causal calibrado de 2–257 coeficientes seguido de Multi-layer Perceptron residual (353 pesos, contexto 9). Saída z + N(z) - N(0), onde z é saída FIR e N é a rede. A inicialização do head em zero começa no DSP puro. A correção de silêncio não remove uma cauda legítima do FIR. Não é separação única do circuito original; assume topologia filtro → não linearidade de memória curta. EQ de baixa frequência com cauda longa, filtros IIR estreitos, dinâmica longa, não linearidade antes do filtro, controles variáveis e estéreo acoplado ainda não cobertos.

## Fluxo

```bat
.venv\Scripts\python.exe demo_hybrid.py captures\hybrid
.venv\Scripts\python.exe train_hybrid.py train captures\hybrid\captures.json --output runs\hybrid
.venv\Scripts\python.exe train_hybrid.py render runs\hybrid\best.pt captures\hybrid\test_dry.wav hybrid.wav
```

Manifesto: sample_rate=48000, captures com quatro papéis calibration/train/validation/test, dry/wet WAV mono nativos, delay explícito (apenas transporte, não remova atraso de grupo do filtro). Arquivos distintos e independentes entre papéis; hashes só detectam duplicação exata. Máximo 60 s por captura neste protótipo em memória. Calibração broadband com pico seco <= 0,05, abaixo do regime não linear; confirme linearidade em mais de um nível, pois pico baixo sozinho não garante. Ajuste por mínimos quadrados causais regularizados e rejeição de ESR > 0,05 ou norma L1 > 32. FIR é BIBO estável, mas isso não garante fidelidade. Treino CPU, validação separada, checkpoint por época e retomada; teste reservado não deve orientar hiperparâmetros. Relatório compara DSP puro e híbrido no mesmo teste independente. Demo sintética FIR + tanh, sem alegação de equivalência a plugin comercial.

## Gate 15B

Exportar FIR + pesos com versão explícita, inferência C++ e paridade offline/real-time, estado por canal, benchmark de CPU e comparar também contra rede pura em igualdade de condições. Não afirmar economia de CPU sem medir. O exportador atual rejeita híbrido; Player, GUI e Analyzer não foram alterados. Capturas reais e teste em DAW pendentes.
