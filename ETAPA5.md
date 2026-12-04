# Silver Neural Player — v0.5.0 (prévia)

Plugin VST3 Windows x64 em C++17/JUCE 8.0.6, sem Python, DirectML ou GPU na DAW. A engine interpreta modelos compactos MLP e TCN já treinados, com histórico independente por canal. Não há AAX nem RTNeural nesta prévia.

## Exportar
No Modeler, abra CAPTURE LAB > Exportar modelo VST3, selecione best.pt e salve um novo arquivo .snm. Alternativamente:
```bat
.venv\Scripts\python.exe export_model.py runs\first\best.pt meu_modelo.snm
```
O formato binário SILVERN1 inclui arquitetura, sample rate, quantidade e pesos float32 little-endian. Aceita somente as duas arquiteturas originais (353 ou 1409 parâmetros), 48 kHz e contexto de 8 amostras. Não importa formatos NAM, ONNX ou checkpoints diretamente na DAW. Use apenas checkpoints confiáveis.

## Compilar / instalar
GitHub Actions > Silver Neural Player VST3 > execução bem-sucedida > Artifacts > Silver-Neural-Player-Windows-x64. Extraia o ZIP e copie o bundle completo Silver Neural Player.vst3 para C:\Program Files\Common Files\VST3 (pode exigir elevação). Não copie somente o binário interno. Reescaneie plugins em uma DAW compatível com VST3. Pro Tools nativamente exige AAX; use um host VST3 compatível ou outra DAW.
Build local requer Visual Studio 2022 C++, CMake, Git e internet:
```bat
cmake -S player -B build-player -A x64
cmake --build build-player --config Release --target SilverNeuralPlayer_VST3 --parallel 2
```
O CMake baixa JUCE 8.0.6. Antes de distribuir, verifique as condições de licença JUCE aplicáveis ao projeto.

## Uso
Sessão de 48 kHz, instância mono ou estéreo. LOAD MODEL carrega .snm. Input e Output ±24 dB; Mix 0–100%; Bypass; indicadores de pico dBFS. A mistura dry/wet é linear, ganhos e mix suavizados em 20 ms. Sem modelo ou em sample rate diferente, passa áudio seco em ganho unitário. O host salva parâmetros e pesos no estado do plugin, sem depender da localização do arquivo. Comece com monitoração baixa: não há limitador e modelos podem apresentar DC, ganho excessivo ou distorção. Evite trocar modelos durante reprodução; a troca reinicia histórico e pode gerar clique. Não representa um compressor de memória longa.

## Testes e limites
Engine sem alocação dinâmica, bloqueio ou acesso a arquivo no loop de áudio; publicação de modelo via triple buffer, mutex apenas no produtor não-RT. TCN reutiliza resultados da primeira convolução. C++ escalar otimizado pelo compilador: AVX2 explícito, medição de CPU e validação pluginval/DAW ainda pendentes. Testes de paridade com 8192 amostras por arquitetura, tolerância absoluta 3e-5, além de rejeição de modelo inválido; teste de exportação no workflow Python. A execução CI não substitui teste de sessão real. Ainda não existe biblioteca/presets de modelos ou suporte a sample rates diferentes de 48 kHz. A etapa 4 permanece sujeita a confirmação do CI e captura real.
