# Silver Neural Suite v0.8.0 — consolidação (prévia)

## Player multi-rate
Os modelos SILVERN1 existentes continuam em 48 kHz. A nova camada RateAdapter converte sessões de 44.1, 88.2, 96 e 192 kHz para o domínio de 48 kHz do modelo e de volta, com FIR windowed-sinc, fases racionais e estado por canal. A sessão de 48 kHz não usa conversão. Taxas não suportadas passam sinal seco. Não há oversampling da não linearidade; a conversão não elimina aliasing criado dentro do modelo. Em taxas altas, o caminho wet fica limitado à banda útil do modelo e dos filtros de conversão.

Latência declarada ao host (em amostras): 44.1 kHz 96; 48 kHz 0; 88.2 kHz 142; 96 kHz 150; 192 kHz 250. O caminho seco e o bypass mantêm o atraso declarado para alinhamento. A troca de modelo conserva o relógio e o atraso seco, mas reinicia o histórico neural; pode gerar transiente, não troque durante reprodução. A latência e resposta real precisam de validação no host.

## Proteção
DC Block (10 Hz, primeira ordem) e Wet Safety Clip (limite de pico de amostra ±1 após ganho de saída, somente no wet). Ambos opcionais, desligados por padrão para preservar sessões anteriores. O clip é um hard clip, não é limitador true peak e não protege o sinal seco. Não substitui monitoração segura. Não há compensação automática de loudness/ganho nesta prévia.

## Testes
Teste C++ independente cobre cinco taxas, atraso do dry, troca de modelo, rejeição de taxa desconhecida, resposta de tom de 1 kHz, atenuação de 30 kHz em 96 kHz e rejeição de DC. A CI Windows executa os testes C++, paridade PyTorch, build VST3 e pluginval nível 5 (sem GUI). O artefato VST3 é publicado se o job completar. pluginval verifica comportamento de host, não qualidade de áudio ou modelos reais. Validação específica com modelos carregados, automação e desempenho no i5-12400 permanece necessária.

## Pendências antes de v1.0
Oversampling efetivo de modelos treinados adequadamente; ganho automático; LSTM/GRU e múltiplos controles; instalador autônomo; integração experimental com SilverConsole; teste em DAW real; política de licença/distribuição. Nenhum outro repositório foi modificado.
