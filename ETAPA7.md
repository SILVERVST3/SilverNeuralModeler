# Silver Neural Modeler v0.7.0 — Drive paramétrico (prévia)

Primeiro modelo condicionado: Drive MLP, 385 parâmetros, 9 amostras de contexto, mono 48 kHz. Drive normalizado 0–1, exibido no VST3 como 0–100%. É a posição física/lógica do controle capturado, não um ganho em dB. Os modelos fixos antigos continuam compatíveis e ignoram Drive. O controle é suavizado em 20 ms; treinamento usa posições fixas, portanto automação rápida não foi validada.

## Demonstração
No Capture Lab selecione Gerar demo paramétrica, pasta vazia; depois Treinar Drive paramétrico, captures.json gerado, pasta nova e épocas. A interface usa CPU e mostra o log; não tem pausa/retomada paramétrica nesta prévia. CLI oferece retomada e GPU explícita.
```bat
.venv\Scripts\python.exe demo_parametric.py captures\drive_demo
.venv\Scripts\python.exe train_parametric.py captures\drive_demo\captures.json --output runs\drive_demo --epochs 30
.venv\Scripts\python.exe export_model.py runs\drive_demo\best.pt drive_demo.snm
```
Abra o .snm no Player v0.7.0 e altere Drive. O arquivo tem 1560 bytes; arquitetura 3 do formato SILVERN1. Players antigos não carregam arquitetura 3.

## Captura real
Capture WAVs mono 48 kHz em pelo menos três posições de Drive, incluindo mínimo (0), máximo (1) e intermediária. Recomendamos cinco posições: 0, .25, .5, .75, 1. Reserve posições não treinadas (ex.: .375 e .875) com áudio seco independente para validação. Mantenha todos os outros controles fixos, níveis de entrada variados, sem normalização independente. Use apenas dispositivos/softwares com autorização de captura. Arquivos devem conter sinal de alinhamento broadband ou atraso inteiro conhecido. Registre a posição real do knob, não o volume de saída.

Exemplo de captures.json (caminhos relativos ao manifesto):
```json
{"captures":[
 {"drive":0,"role":"train","dry":"dry.wav","wet":"wet_0.wav"},
 {"drive":0.5,"role":"train","dry":"dry.wav","wet":"wet_50.wav"},
 {"drive":1,"role":"train","dry":"dry.wav","wet":"wet_100.wav"},
 {"drive":0.25,"role":"validation","dry":"independent.wav","wet":"wet_25.wav"}
]}
```
O campo opcional delay representa atraso inteiro da saída em amostras. Validação rejeita hashes de WAVs idênticos aos de treino, mas não detecta toda duplicação parcial; confirme a independência da gravação. A validação é usada na seleção da melhor época; uma terceira gravação reservada para teste final é recomendada.

## Retomar / renderizar
```bat
.venv\Scripts\python.exe train_parametric.py captures\drive_demo\captures.json --output runs\drive_demo --epochs 60 --resume
.venv\Scripts\python.exe capture_audio.py render runs\drive_demo\best.pt teste.wav resultado.wav --drive 0.375
```
Mesmo manifesto, arquivos e parâmetros de treino para retomada. Use --backend dml para tentar DirectML; CPU padrão, GPU não validada para o novo modelo. Render offline aceita Drive fixo. parametric_report.json informa ESR médio e métricas por captura de validação; valores não são garantia de fidelidade perceptual. Compare os resultados no Capture Lab em diversas posições.

## Limites e validação
Modelo de memória curta destinado a saturação, não a compressores com attack/release. Threshold, Ratio, EQ paramétrico, múltiplos controles, redes recorrentes e comportamento durante automação rápida ficam para evolução. Sem novas taxas de amostragem, sem AAX. Testes Python, exportação e paridade C++ com Drive variável configurados no CI. Teste físico de DAW e capturas reais continuam indispensáveis. Não há alteração de outros repositórios.
