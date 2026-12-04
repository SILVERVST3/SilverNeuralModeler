# Silver Neural Suite 1.0.0-preview — distribuição experimental
 
## Instalação
No GitHub Actions, abra a execução aprovada do workflow Silver Neural Player VST3 e baixe o artefato Silver-Neural-Suite-1.0.0-preview-Windows-x64. Extraia o ZIP, confira SHA256.txt e execute o instalador EXE. Ele não é assinado digitalmente; use somente o artefato do repositório confiável. Windows x64, instalação administrativa. Feche a DAW antes de atualizar. Não é uma distribuição pública definitiva.
 
O instalador inclui Modeler/Capture Lab (MLP, TCN, Drive, LSTM e GRU), runtime Python e dependências CPU empacotadas com PyInstaller onedir, Player VST3 opcional, documentação, e dois modelos treinados em sinais sintéticos (MLP e Drive MLP) em Examples. Não exige instalação separada de Python ou acesso à internet durante a instalação. A compilação precisa de internet. O aplicativo usa um executável console para permitir logs dos subprocessos, portanto uma janela de console pode aparecer. Não há AAX. O Pro Tools não carrega VST3 nativamente.
 
O pacote inicial é CPU-only por decisão de compatibilidade com o ambiente Windows/DirectML. No instalador a seleção de backend apresenta CPU; a versão fonte continua permitindo DirectML para modelos suportados. O VST3 usa CPU e AVX2 quando disponível. Nenhuma alteração é feita nos drivers AMD.
 
## Pastas
- Aplicativo: Program Files\SilverVST3\Silver Neural Suite
- VST3 opcional: Common Files\VST3\Silver Neural Player.vst3
- Projetos padrão: %LOCALAPPDATA%\SilverVST3\Silver Neural Suite\Projects
- Examples: pasta de instalação, somente leitura para usuários comuns. Copie os exemplos para uma pasta própria se desejar organizá-los.
 
Use uma pasta externa para capturas, checkpoints e modelos próprios. O desinstalador remove os arquivos instalados, não apaga a pasta de projetos; não guarde dados pessoais dentro da instalação. Faça backup de sessões/modelos antes de atualizar. O VST3 mantém a identidade e os formatos anteriores; preservação de sessões antigas em DAW real ainda precisa ser verificada.
 
## Build
O workflow valida engine e VST3 (pluginval nível 5, sem GUI), publica o VST3 separado, cria o executável com PyInstaller e compila Inno Setup. O pacote é testado com GUI offscreen, subprocessos de treinamento paramétrico/recorrente, exportação e renderização, instalação e desinstalação silenciosas e preservação de um arquivo marcador em Projects. O instalador é publicado somente após aprovação desses passos. A versão da Inno Setup depende do runner quando já instalada; build não é bit a bit reproduzível.
 
## Limitações
Não é uma versão comercial ou estável 1.0. Revisão de licenças de terceiros (especialmente JUCE/Qt) e assinatura de código ainda pendentes. A pasta Docs/ThirdParty reúne avisos disponíveis nas dependências Python, sem constituir auditoria completa. A fidelidade dos modelos reais e desempenho no computador alvo precisam de testes. Oversampling neural efetivo, ganho automático, múltiplos controles e integração com SilverConsole permanecem pendentes. Nenhum outro repositório foi alterado.
