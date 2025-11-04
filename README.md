# Lyrics ML Pipeline

Projeto academico para treinar, avaliar e publicar um classificador de letras de musica, com consumo local (`model.joblib`) ou remoto (API FastAPI opcional). O codigo esta organizado como pacote Python (`src/lyrics_classifier`), scripts de linha de comando e documentacao complementar em `docs/`.

## Integrantes do Grupo

- **Davi Henri Grecco (24111463)** — Lider tecnico / Engenharia de dados e deploy  
- **Felipe de Marttino Troiano (24111807)** — Modelagem estatistica e avaliacao  
- **Felipe Moreira Amorim (24111659)** — Engenharia de features e pesquisa de NLP  
- **Kayo Dick Ferreira (24111424)** — Documentacao, API e garantia de reproducibilidade

## Visao Geral

- Ingestao de dados a partir de planilha (`.xlsx` ou `.csv`) com letras e rotulos.
- Pipeline de preprocessamento configuravel (minusculas, remocao de acentos, pontuacao, stopwords e lematizacao opcional com spaCy).
- Extracao de features BoW/TF-IDF (configuravel via `config.yaml`).
- Treinamento de multiplos modelos (Naive Bayes, Regressao Logistica, Linear SVM calibrado, Random Forest, XGBoost opcional) com selecao automatica pelo **F1-macro**.
- Exportacao de artefatos (`model.joblib`, `metadata.json`, `report.txt`, `last_run_confusion_matrix.png`) versionados por timestamp.
- Componente reutilizavel (`LyricsClassifier`) e servico FastAPI (`lyrics_classifier.service:app`).

## Requisitos Rapidos

```
python -m venv .venv
.venv\Scripts\activate          # PowerShell
pip install -r requirements.txt
```

Dependencias opcionais:

- `spacy` + `pt_core_news_sm` (para lematizacao quando `lemmatize: true`):
  ```
  pip install spacy
  python -m spacy download pt_core_news_sm
  ```

## Dataset

- Defina o caminho em `config.yaml` (chave `dataset_path`) ou passe `--dataset` nos scripts.
- Colunas esperadas: `musica` (texto) e `genero` (rotulo). O loader aceita aliases (`texto`, `lyrics`, `label`, etc.).

## Configuracao (`config.yaml`)

Campos principais:

- **Dados**: `dataset_path`, `text_column`, `label_column`
- **Preprocessamento**: `lowercase`, `strip_accents`, `remove_punctuation`, `remove_stopwords`, `lemmatize`, `stopwords_path`
- **Features**: `use_tfidf`, `ngram_range`, `max_features`, `min_df`, `max_df`
- **Modelos**: lista `models` (Naive Bayes, LogReg, Linear SVM, Random Forest, XGBoost opcional)
- **Validacao**: `test_size`, `cv_folds`, `random_state`
- **Exportacao**: `export_dir`, `export_name`, `save_onnx` (placeholder)

Se `stopwords_path` nao for informado, uma lista padrao em portugues (sem acento) e aplicada quando `remove_stopwords: true`. Caso `lemmatize: true`, o spaCy sera carregado automaticamente; se o modelo nao estiver disponivel, o pipeline continua sem lematizacao.

## Fluxo de Treinamento

```
python scripts/train.py --config config.yaml
```

Saidas geradas:

- `artifacts/lyrics_cls_<timestamp>/model.joblib`
- `artifacts/lyrics_cls_<timestamp>/metadata.json` (config + metricas + ranking)
- `artifacts/lyrics_cls_<timestamp>/report.txt`
- `artifacts/last_run_confusion_matrix.png`

O script imprime, ao final, um resumo JSON com o diretorio exportado, modelo selecionado e metricas principais.

## Inferencia Local


```
python scripts/predict.py --artifact_dir artifacts/lyrics_cls_<timestamp> ^
  --texts "exemplo de letra romantica" "batida forte batom no copo"
```

Resposta:

```json
{
  "predictions": [
    {"label": "BOSSA NOVA", "proba": {"BOSSA NOVA": 0.81, "...": 0.19}},
    ...
  ]
}
```

## Servico FastAPI (opcional)

```
set MODEL_DIR=artifacts\lyrics_cls_<timestamp>
uvicorn lyrics_classifier.service:app --app-dir src --host 0.0.0.0 --port 8000
```

Requisicao de exemplo:

```bash
curl -X POST http://localhost:8000/predict ^
     -H "Content-Type: application/json" ^
     -d "{\"texts\": [\"violao e por do sol\", \"no baile ela desce\"]}"
```

## Reprodutibilidade

- Use `config.yaml` versionado para repetir o pipeline com os mesmos parametros.
- Armazene datasets em `data/` (sugestao: `data/raw/` e `data/processed/`).
- Cada treinamento gera uma pasta com timestamp; registre a versao utilizada no PDF/README.
- Para API, defina `MODEL_DIR` e execute `uvicorn` conforme mostrado acima.

## Estrutura de Pastas

```
scripts/              # CLI de treino e inferencia
src/lyrics_classifier # componente, modelos e servico FastAPI
docs/                 # diagramas e orientacoes de entrega
artifacts/            # modelos exportados (timestamp)
config.yaml           # configuracao do pipeline
requirements.txt
VERSION
```

## Testes Rapidos

1. `python scripts/train.py --config config.yaml`
2. `python scripts/predict.py --artifact_dir artifacts/lyrics_cls_<timestamp> --texts "..."`

## Tabela de Versoes

| Versao | Data       | Descricao                                                      | Responsavel |
|--------|------------|----------------------------------------------------------------|-------------|
| 0.1.0  | 2025-11-04 | Estrutura inicial do pipeline, baselines Naive Bayes e CLI     | Davi Henri Grecco |
| 0.1.1  | 2025-11-04 | Expansao de preprocessamento, Random Forest e tuning de models | Felipe Moreira Amorim |
| 0.1.2  | 2025-11-04 | Servico FastAPI, documentacao, checklist de entrega            | Kayo Dick Ferreira |
| 0.1.3  | 2025-11-04 | Revisao de metricas, leaderboard e avaliacao final             | Felipe de Marttino Troiano |
| 0.2.0  | 2025-11-04 | Consolidacao geral, testes do servico e empacotamento final    | Davi Henri Grecco |

