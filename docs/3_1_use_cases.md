# 3.1 Casos de Uso — Classificador de Letras

```mermaid
%% Diagrama de Casos de Uso
usecaseDiagram
  actor "Preparador de Dados" as Prep
  actor "Avaliador de Modelos" as Eval
  actor "Consumidor de Predicao" as Cons
  actor "Ops/Entrega" as Ops
  rectangle "Pipeline de Lyrics ML" {
    usecase "Organizar corpus\nversionado" as UC1
    usecase "Treinar e comparar\nmodelos" as UC2
    usecase "Selecionar e publicar\nartefatos" as UC3
    usecase "Realizar inferencia\n(local ou API)" as UC4
  }
  Prep --> UC1
  Eval --> UC2
  Ops --> UC3
  Cons --> UC4
  UC1 ..> UC2 : dataset valido
  UC2 ..> UC3 : modelo escolhido
  UC3 ..> UC4 : artefatos disponiveis
```

## UC1 — Organizar corpus versionado

**Atores**: Preparador de Dados, repositório de armazenamento (ex.: bucket S3 ou diretório versionado).  
**Descrição**: a pessoa coleta planilhas, valida esquema (`texto`, `rotulo`), remove duplicatas e sobe o arquivo limpo para `data/processed/` com versão (`corpus_v2025-11-01.xlsx`).  
**Pré-condições**: acesso ao dataset bruto, padrão de nomenclatura acordado.  
**Fluxo Principal**: upload → validação de colunas → registro de metadados (fonte, data, responsável).  
**Exceções**: arquivo corrompido, classes raras (alerta no README), ausência de consentimento dos dados.  
**Pós-condições**: dataset versionado, caminho registrado em `config.yaml`.  
**Variantes**: armazenamento externo (DVC, Git LFS); se o storage ficar indisponível, o treinamento falha.

## UC2 — Treinar e comparar modelos

**Atores**: Avaliador de Modelos, script `scripts/train.py`, biblioteca scikit-learn/xgboost.  
**Descrição**: executa o pipeline com configurações definidas, gera métricas (Accuracy, F1-macro, matriz de confusão) e relatório de ranking.  
**Pré-condições**: dataset válido, dependências instaladas (`pip install -r requirements.txt`).  
**Fluxo Principal**: pré-processamento → extração de features → treino e cross-validation → seleção pelo maior F1-macro → exportação de relatórios.  
**Exceções**: parâmetro inválido (ex.: `ngram_range` mal formatado), classe com poucas amostras (emitir aviso), modelo indisponível (ex.: `xgboost` não instalado).  
**Variantes**: ajuste de hiperparâmetros, substituição de TF-IDF por embeddings, uso de grid search.

## UC3 — Selecionar e publicar artefatos

**Atores**: Ops/Entrega, storage de artefatos (diretório `artifacts/`, repositório corporativo).  
**Descrição**: após a escolha do melhor modelo, empacota `model.joblib`, `metadata.json`, `report.txt`, `last_run_confusion_matrix.png` e registra a versão em `VERSION`.  
**Pré-condições**: modelo escolhido e validado.  
**Fluxo Principal**: copiar artefatos para pasta de publicação → atualizar tabela de versões → opcionalmente expor via API (definir `MODEL_DIR`).  
**Exceções**: espaço insuficiente, perda de metadados, conflito de versão.  
**Variantes**: gerar pacote wheel/conda; publicar em registry interno.

## UC4 — Realizar inferência (local ou API)

**Atores**: Consumidor de Predição, componente `LyricsClassifier`, serviço FastAPI opcional.  
**Descrição**: cliente prepara uma lista de letras e recebe classes/probabilidades. Pode rodar localmente (carregando o artefato) ou remotamente (POST `/predict`).  
**Pré-condições**: artefato disponível, versão documentada.  
**Fluxo Principal**: cliente envia textos → componente normaliza → pipeline executa → devolve rótulos e scores.  
**Exceções**: artefato ausente, formato inválido, timeout de API.  
**Variantes**: throttling de requests, pré-validação de idioma, execução batch vs. streaming.
