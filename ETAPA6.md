# Silver Neural Engine — v0.6.0 (prévia)

## Integração C++ independente de JUCE
A biblioteca estática CMake Silver::NeuralEngine e o cabeçalho player/NeuralEngine.h são a interface inicial compartilhável. Não modificamos SilverConsole nem outros repositórios. Fixe um commit da biblioteca antes de integrá-la a outro plugin. Licença/distribuição ainda devem ser definidas pelo proprietário do projeto.

```cmake
add_subdirectory(path/to/SilverNeuralModeler/player/engine silver_neural_engine_build)
target_link_libraries(MyPlugin PRIVATE Silver::NeuralEngine)
```

```cpp
#include "NeuralEngine.h"
// Controle: preparar fora do callback, carregar bytes limitados, validar.
silver::Model model;
if (!silver::decode(bytes, size, model)) { /* rejeitar arquivo */ }
silver::Channel left, right;
left.reset(model);
right.reset(model);
// Áudio: processar cada canal com estado independente.
float y = left.process(x, model);
```

O exemplo não cobre concorrência: não altere Model ou Channel enquanto a thread de áudio estiver usando-os. O Player já implementa publicação via triple buffer; outros hosts precisam de mecanismo equivalente. Resete estados ao trocar modelo ou iniciar processamento. O chamador é responsável por ganho, bypass, proteção de saída e sample rate. Apenas MLP/TCN de 48 kHz, formato SILVERN1 inalterado. Não há conversão de taxa de amostragem.

## AVX2
O kernel longo de produto escalar da TCN utiliza AVX2 quando o hardware e SO permitem; fallback escalar se indisponível. O arquivo SIMD é compilado separadamente para evitar exigir AVX2 do restante do binário. MLP e convolução curta permanecem escalares; não presumimos ganho de performance para redes pequenas. O i5-12400 suporta AVX2, mas execute o teste real para verificar o ambiente. A seleção é feita na criação do estado, fora do callback. Desabilite com -DSILVER_ENABLE_AVX2=OFF ou configure channel.dot= silver::selectDot(false) antes do processamento. Pequenas diferenças de arredondamento são esperadas; teste de tolerância 3e-5.

## Benchmark no Windows
Requer Visual Studio 2022 C++, CMake e Git. A engine isolada não requer JUCE ou Python.
```bat
cmake -S player -B build-engine -A x64 -DSILVER_BUILD_PLUGIN=OFF
cmake --build build-engine --config Release
ctest --test-dir build-engine -C Release --output-on-failure
build-engine\Release\neural_performance.exe 128 > engine_performance.csv
```
O CSV mede 1, 8, 16 e 32 instâncias estéreo em sequência numa thread, blocos de 128 amostras, 48 kHz (prazo de 2,667 ms). Compara kernel escalar e AVX2 quando disponível. Registra mediana aproximada, máximo e violações do prazo. Os pesos e sinais são sintéticos e reproduzíveis; não há processamento de DAW, resampling ou trabalho de GUI. Não equivale ao consumo de CPU em uma sessão real e não indica automaticamente número máximo seguro de canais. Repita em seu i5-12400 com o computador ocioso. No modo MLP o rótulo AVX2 indica seleção do backend, não execução vetorial do MLP.

## Biblioteca no Player
LIBRARY seleciona uma pasta local e lista até 512 arquivos .snm de tamanho aceitável, sem recursão. A seleção carrega e valida o modelo; falha preserva o modelo atual. A pasta não é persistida entre editores e não há banco de dados de presets. O estado da sessão continua guardando os pesos e parâmetros. Evite trocar modelos durante reprodução.

## Validação e limites
O workflow Windows compila os testes independentes, verifica paridade com PyTorch, compara SIMD e scalar, publica CSV de desempenho e compila o bundle VST3 se as etapas anteriores passarem. Os testes não equivalem à certificação pluginval nem ao teste físico no i5-12400. Não há AAX, suporte a outras taxas de amostragem ou integração efetiva em outros plugins nesta versão.
