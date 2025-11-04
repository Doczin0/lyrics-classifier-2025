# 3.1 Diagrama de Classes — Visão Lógica

```mermaid
classDiagram
  class TrainConfig {
    +dataset_path: str
    +text_column: str
    +label_column: str
    +lowercase: bool
    +strip_accents: str
    +remove_punctuation: bool
    +remove_stopwords: bool
    +stopwords_path: str?
    +lemmatize: bool
    +use_tfidf: bool
    +ngram_range: tuple
    +models: list[str]
    +__post_init__()
  }

  class CorpusLoader {
    +load_table(path) DataFrame
    +select_columns(df, text_col, label_col) DataFrame
  }

  class TextPreprocessor {
    +normalize_text(s, **opts) str
    +apply_series(series, **opts) Series
  }

  class FeatureExtractor {
    +make_vectorizer(**opts) Vectorizer
  }

  class ModelFactory {
    +make_model(name) Estimator
  }

  class ModelTrainer {
    +train_and_select(cfg) dict
  }

  class MetricsReport {
    +leaderboard: list
    +confusion_matrix_png: str
    +metadata: dict
  }

  class LyricsClassifier {
    -model
    -metadata
    +__init__(artifact_dir)
    +predict(texts) dict
    +labels() list[str]
  }

  TrainConfig --> ModelTrainer
  CorpusLoader --> ModelTrainer
  TextPreprocessor --> ModelTrainer
  FeatureExtractor --> ModelTrainer
  ModelFactory --> ModelTrainer
  ModelTrainer --> MetricsReport
  MetricsReport --> LyricsClassifier
```

## Justificativa das Fronteiras

- **TrainConfig** encapsula parâmetros declarativos, permitindo validar e compartilhar configurações entre CLI, notebooks e pipelines.
- **CorpusLoader** trata I/O e seleção de colunas; mantém o restante desacoplado de formatos externos.
- **TextPreprocessor** concentra normalização (lowercase, acentos, stopwords, lematização), deixando o vetor independente.
- **FeatureExtractor** e **ModelFactory** permitem trocar TF-IDF ou algoritmos sem alterar `ModelTrainer`.
- **ModelTrainer** orquestra pré-processamento, treino, validação cruzada, seleção do melhor modelo e geração de artefatos.
- **MetricsReport** representa os artefatos exportados (JSON, matriz de confusão, ranking), facilitando consumo por outras camadas.
- **LyricsClassifier** é o componente de inferência (local/API) que carrega `model.joblib` + `metadata.json` e expõe `predict`.
