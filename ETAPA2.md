# Silver Neural Modeler v0.2.0 — engine de áudio real (prévia)
 
CPU é o padrão: no teste anterior, o i5-12400 foi cerca de 11,35x mais rápido no MLP e 8,34x no TCN. DirectML continua disponível. A opção auto compara dez passos aquecidos no lote escolhido; é uma estimativa, não garantia de desempenho durante todo o treino.

## Instalação Windows
Baixe a branch develop/phase2-real-audio e extraia em pasta própria. Execute instalar.bat (se ainda não existe .venv), depois instalar_etapa2.bat. A versão CPU-only pode ser usada manualmente: .venv-cpu/Scripts/python.exe -m pip install -r requirements-audio.txt e use esse Python nos comandos abaixo.

## Primeiro teste, sem equipamento real
Abra cmd na pasta do projeto:
```bat
.venv\Scripts\python.exe demo_audio.py
treinar.bat demo\input.wav demo\target.wav --output runs\demo --epochs 20
.venv\Scripts\python.exe compare_audio.py runs\demo\validation_target.wav runs\demo\validation_model.wav --output runs\demo\comparison.json
```

## Capture seu primeiro saturador
Crie um sinal variado (ruído, transientes, tons e música com permissão de uso). Exporte a entrada seca e a saída processada do mesmo trecho da DAW, ambos WAV mono 48 kHz, preferencialmente 32-bit float ou 24-bit PCM. Mantenha o ganho e os controles fixos, desative normalização independente e efeitos posteriores. Use preferencialmente dezenas de segundos a alguns minutos de material variado; inclua informação útil nos últimos 20%. Não use capturas de software sem autorização adequada.

```bat
treinar.bat input.wav target.wav --model mlp --backend cpu --output runs\saturador --epochs 30
```
Use --delay 137 para informar 137 amostras de atraso do target sobre input (negativo se target adianta). A estimativa automática por correlação usa os primeiros 20 s e rejeita sinais silenciosos/ambíguos. Não corrige atraso fracionário, drift ou mudanças temporais; confira manualmente. --max-delay 4800 é 100 ms. Não treine pares desalinhados.

Retomada (mesmos parâmetros, WAVs e pasta; épocas totais):
```bat
treinar.bat input.wav target.wav --model mlp --backend cpu --output runs\saturador --epochs 60 --resume
```
Para GPU use --backend dml ou --backend auto. Para TCN use --model tcn e uma pasta nova. Para comparar 6 e 12 threads ou lotes maiores, execute o benchmark existente separadamente:
```bat
testar.bat --threads 12 --batch 32 --length 2048 --steps 300
```
O benchmark sobrescreve benchmark_result.json; salve os relatórios com nomes diferentes após cada execução.

## Resultados
- checkpoint.pt: pesos e Adam para retomar ao fim da última época concluída.
- best.pt: pesos da melhor época por ESR de validação. Formato PyTorch, ainda não é VST3 nem ONNX.
- training_report.json: métricas, atraso, configuração, histórico.
- validation_model.wav e validation_target.wav: comparação A/B da região reservada, sem normalização nem clipping.
- compare_audio.py: ESR, SNR, RMS e diferença de energia em sete bandas. THD com tons calibrados ainda pendente; diferença espectral de música não equivale a THD.

## Limitações
Prévia mono 48 kHz, redes compactas com campo de 9 amostras. Não representa compressores com memória longa. A validação usa os últimos 20% do mesmo par, sem sobreposição de contexto; para prova de generalização serão necessários novos arquivos independentes. Checkpoints apenas por época, sem retomada intraépoca. Não execute dois treinos na mesma pasta. Ainda não há GUI ou exportação C++/VST3. GPU e Windows precisam de teste real nesta nova etapa. Não publique suas capturas ou arquivos treinados sem verificar direitos e conteúdo.

Testes CPU: instale pytest no ambiente e execute `python -m pytest -q` usando o Python desse ambiente.
