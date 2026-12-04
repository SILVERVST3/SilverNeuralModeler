# Silver Neural Dynamics v0.9.0 — prévia

## Redes recorrentes
LSTM8 (361 parâmetros, 1464 bytes SNM) e GRU8 (273 parâmetros, 1112 bytes SNM). Estado independente por canal, contínuo entre buffers e zerado ao inicializar/trocar modelo. O modelo trabalha em 48 kHz; adaptador da etapa 8 converte taxas da sessão quando necessário. Sem alocação ou locks no loop de inferência. Compatibilidade com as três arquiteturas anteriores preservada; players anteriores rejeitam as arquiteturas 4/5.

Treinamento CPU com sequências contíguas por lane, aquecimento sem gradientes, propagação truncada (TBPTT), clipping de norma de gradiente e validação em WAVs independentes com estado contínuo. O estado é destacado entre atualizações; a janela de gradiente padrão é 1024 amostras (21,3 ms), não um limite rígido de memória de inferência. Para releases longos experimente --length 4096, --warmup 24000 e capturas maiores. A capacidade de aprender constantes de tempo longas ainda precisa ser demonstrada.

## Demonstração
Capture Lab > Gerar demo dinâmica > pasta vazia. Em Treinar LSTM / GRU selecione os quatro WAVs, arquitetura e épocas. Selecione uma pasta de saída nova. A GUI usa CPU e log; CLI permite configurar comprimento, warmup, lote, threads e retomada. Se alinhamento automático falhar use CLI com atraso inteiro conhecido.
```bat
.venv\Scripts\python.exe demo_dynamics.py captures\dynamics_demo
.venv\Scripts\python.exe train_dynamics.py captures\dynamics_demo\train_dry.wav captures\dynamics_demo\train_wet.wav captures\dynamics_demo\validation_dry.wav captures\dynamics_demo\validation_wet.wav --model lstm8 --output runs\lstm_demo --delay 0 --val-delay 0
.venv\Scripts\python.exe export_model.py runs\lstm_demo\best.pt lstm_demo.snm
```
O compressor sintético tem envelope de ataque 5 ms e release 60 ms, não reproduz um compressor comercial. A demonstração serve para avaliar o fluxo, não certifica fidelidade. Consulte dynamics_report.json e renderize o modelo no Capture Lab para comparar com a referência. Use outro diretório para GRU8. Para retomar, mesmos argumentos e --resume com total maior de épocas.

## Capturas reais
Grave pares mono 48 kHz com níveis variados, ataques, sustentação, pausas e recuperação de ganho. Mantenha os controles do equipamento fixos; preserve níveis absolutos, use alinhamento confiável e não normalize separadamente. Reserve um par com áudio independente para validação e outro para teste final. Hashes iguais entre arquivos são rejeitados, mas isso não detecta duplicação parcial. Use arquivos suficientemente longos para warmup + steps*length. Capture somente equipamentos e softwares autorizados. Inicialize o dispositivo e a rede em condições comparáveis.

## Validação
CI verifica paridade PyTorch/C++ em 8192 amostras de cada arquitetura, teste escalar/SIMD, continuidade de render, treino/retomada e benchmark. Corrigido download do pluginval: v1.0.4, checksum SHA-256 fixado conforme registro publicado de pacote Chocolatey; se arquivo diferir, CI falha. O gate pluginval nível 5 continua obrigatório, sem testes gráficos. A versão 0.8.0 compilou, mas o download do validador falhou por 404.

## Limites
LSTM/GRU ainda não validados na RX 580; treino recorrente CPU apenas. Não há automação neural de threshold, ratio, attack/release, modelagem multicanal acoplada, oversampling da rede, ganho automático, instalador independente ou integração com outros repositórios. A latência é a do adaptador de taxa; o estado recorrente pode produzir cauda superior à declaração aproximada do Player e requer teste real. Não há garantia de precisão perceptual, estabilidade de uma captura ou desempenho em DAW até validação. Evite troca de modelo em reprodução e inicie com monitoração baixa.
