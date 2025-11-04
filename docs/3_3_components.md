# 3.3 Diagrama de Componentes e Interfaces

```mermaid
flowchart LR
  subgraph Artefato["Componente de Modelo (artefacts/)"]
    M[(model.joblib)]
    J[(metadata.json)]
    R[(report.txt)]
    CM[(last_run_confusion_matrix.png)]
  end

  subgraph Biblioteca["Biblioteca lyrics_classifier"]
    PKG[lyrics_classifier.component\nLyricsClassifier]
    PRE[preprocess\n(normalize_text, apply_series)]
    MODEL[models.make_model]
    TRAIN[trainer.train_and_select]
    SERV[service.FastAPI app]
  end

  subgraph API["Serviço FastAPI opcional"]
    HTTP{{POST /predict\nBody: {texts: list[str]}\nResp: {predictions: [...]}}}
  end

  Cliente[Consumidor (CLI, App, ETL)] -->|import| PKG
  Cliente -->|HTTP JSON| HTTP
  PKG -->|load| M
  PKG -->|ler| J
  TRAIN -->|gera| Artefato
  SERV -->|usa| PKG
  HTTP -->|delegar| SERV
```

## Contratos e Interfaces

- **Artefatos locais**: diretório `lyrics_cls_<timestamp>/` com `model.joblib`, `metadata.json`, `report.txt`, `VERSION`.
- **Componente Python** (`LyricsClassifier`):
  - `__init__(artifact_dir: str|Path)`
  - `predict(texts: list[str]) -> {"predictions": [...]}` (inclui probabilidades quando disponíveis).
- **Serviço FastAPI** (`lyrics_classifier.service:app`):
  - `POST /predict`  
    - Request: `{"texts": ["string", ...]}`  
    - Response: `{"predictions": [{"label": "...", "proba": {"classe": score, ...}}, ...]}`
- **Metadados** (`metadata.json`):
  - `model_name`, `metrics`, `labels`, `vectorizer`, `preprocessing`, `leaderboard`, `export_time_utc`.
- **Integração**:
  - Local: importar `LyricsClassifier` e apontar `artifact_dir`.
  - Remota: definir `MODEL_DIR`, subir `uvicorn lyrics_classifier.service:app`, consumir via HTTP.
