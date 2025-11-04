# 3.2 Diagramas de Sequência

## A) Treinar, Avaliar e Publicar

```mermaid
sequenceDiagram
  participant Prep as Data Engineer
  participant Loader as CorpusLoader
  participant Pre as TextPreprocessor
  participant Vec as FeatureExtractor
  participant Trainer as ModelTrainer
  participant Repo as Artefact Registry

  Prep->>Loader: load_table(dataset_path)
  Loader-->>Prep: dataframe[text,label]
  Prep->>Pre: apply_series(series, cfg.preprocess)
  Pre-->>Prep: texto normalizado
  Prep->>Vec: make_vectorizer(cfg.features)
  Prep->>Trainer: train_and_select(cfg)
  Trainer-->>Prep: metrics + leaderboard + confusion_matrix
  Prep->>Repo: publicar model.joblib + metadata.json + report.txt
  Repo-->>Prep: versao registrada (VERSION, timestamp)
```

## B) Inferência Local e Remota

```mermaid
sequenceDiagram
  participant Cliente as Cliente
  participant Comp as LyricsClassifier (local)
  participant API as FastAPI Service

  rect rgb(230,230,230)
    Note right of Cliente: Variante B1 — Consumo Local
    Cliente->>Comp: carregar artefatos
    Cliente->>Comp: predict(texts)
    Comp-->>Cliente: lista de {label, proba}
  end

  rect rgb(230,230,230)
    Note right of API: Variante B2 — Consumo Remoto
    Cliente->>API: POST /predict {texts}
    API->>Comp: predict(texts) (interno)
    Comp-->>API: resultado
    API-->>Cliente: resposta JSON
  end
```
