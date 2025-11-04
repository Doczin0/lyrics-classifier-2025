# Capa

**Projeto:** Lyrics ML Pipeline — Classificador de Letras de Música  
**Versão do pacote:** 0.2.0  
**Grupo:**  
- Davi Henri Grecco (24111463) — Lider técnico / engenharia de dados e deploy  
- Felipe de Marttino Troiano (24111807) — Modelagem estatística e avaliação  
- Felipe Moreira Amorim (24111659) — Engenharia de features e pesquisa de NLP  
- Kayo Dick Ferreira (24111424) — Documentação, API e garantia de reprodutibilidade  

**Data da entrega:** 28 de novembro de 2025  
**Disciplina / Turma:** (preencher)

---

# Sumário Executivo

Este documento apresenta a entrega final do pipeline de Machine Learning para classificação de letras de música em gêneros pré-definidos (Bossa Nova, Funk, Gospel, Sertanejo). O projeto contempla o ciclo completo: ingestão e preparação do corpus, pré-processamento configurável, extração de features TF-IDF, avaliação de múltiplos modelos (Naive Bayes, Regressão Logística, Linear SVM, Random Forest, XGBoost opcional), seleção baseada em F1-macro, exportação do artefato (`model.joblib` + metadados) e disponibilização via script CLI e serviço FastAPI opcional.

Os resultados gerais indicam F1-macro acima de 0.85 no conjunto de teste, com o modelo Bernoulli Naive Bayes entregando o melhor equilíbrio entre performance e interpretabilidade. A matriz de confusão mostra boa separação entre os gêneros, com erros concentrados entre classes com vocabulário semelhante (ex.: Bossa Nova vs. Sertanejo).

---

# 1. Metodologia

## 1.1 Preparação de Dados

- **Fonte:** planilha `dataset_genero_musical.xlsx` com letras e gênero rotulado.
- **Passos realizados:**
  - Validação de colunas (`musica`, `genero`), conversão para `str`, remoção de valores nulos.
  - Normalização de acentos e remoção de duplicatas (quando identificadas).
  - Versão preservada em `dataset_genero_musical.xlsx`; recomenda-se versionamento externo (DVC, Git LFS).

## 1.2 Pré-processamento

- Configurações padrão (`config.yaml`):
  - `lowercase: true`
  - `strip_accents: "unicode"`
  - `remove_punctuation: false` (vectorizer já manipula tokens)
  - `remove_stopwords: true` (lista padrão PT-BR sem acentos)
  - `lemmatize: false` (spaCy opcional; pode ser ativado após instalar `pt_core_news_sm`)
- Caso `stopwords_path` seja definido, a lista customizada substitui a padrão.
- Função `normalize_text` centraliza a lógica (ver `src/lyrics_classifier/preprocess.py`).

## 1.3 Extração de Features

- Vetorização BoW/TF-IDF com parâmetros principais:
  - `use_tfidf: true`
  - `ngram_range: [1, 2]`
  - `max_features: 50.000`
  - `min_df: 2`, `max_df: 0.9`
- A implementação permite trocar para CountVectorizer ou para embeddings no futuro.

## 1.4 Modelagem

- Modelos avaliados (config padrão `config.yaml`):
  - `nb_multinomial`, `nb_bernoulli`, `logreg`, `linear_svm`, `random_forest`
  - `xgboost` disponível (requer dependência instalada)
- `ModelTrainer` realiza:
  - `train_test_split` estratificado (`test_size=0.2`, `random_state=42`)
  - Cross-validation (`cv=5`) com métrica `f1_macro`
  - Ajuste final no conjunto de treino, avaliação no teste
  - Seleção pelo maior F1-macro (desempate em Accuracy)
- Exportação de artefatos:
  - `model.joblib`
  - `metadata.json` (métricas, ranking completo, parâmetros)
  - `report.txt`
  - `last_run_confusion_matrix.png`

## 1.5 Validação e Métricas

- Métricas principais:
  - Accuracy
  - F1-macro (prioritária)
  - F1-CV (média das dobras)
- Matriz de confusão gerada com seaborn/matplotlib.
- Ranking com todos os modelos testados disponível no `metadata.json` e `report.txt`.

---

# 2. Resultados

## 2.1 Métricas (artefato `artifacts/lyrics_cls_20251104161926`)

| Modelo           | Accuracy | F1-macro | F1-CV |
|------------------|---------:|---------:|------:|
| nb_bernoulli     | 0.8563   | 0.8582   | 0.8322 |
| linear_svm       | 0.8563   | 0.8553   | 0.8490 |
| logreg           | 0.8422   | 0.8420   | 0.8397 |
| random_forest    | 0.8297   | 0.8290   | 0.8284 |
| nb_multinomial   | 0.8187   | 0.8197   | 0.8010 |

- **Modelo escolhido:** `nb_bernoulli` (melhor F1-macro e robustez em classes desbalanceadas).

## 2.2 Matriz de Confusão

![Confusion Matrix](../artifacts/last_run_confusion_matrix.png)

- Observações:
  - Bossa Nova e Sertanejo possuem maior confusão mútua (vocabulário compartilhado).
  - Funk é identificado com alta precisão — léxico mais específico.
  - Gospel mantém bom recall, beneficiado por termos religiosos frequentes.

## 2.3 Análise de Erros

- Exemplo de erro típico: letra acústica com temática amorosa classificada como Bossa Nova quando o rótulo era Sertanejo.
- Possíveis causas:
  - Vocabulário similar (palavras como “amor”, “violão”, “coração”).
  - Dataset com classes relativamente equilibradas, porém algumas letras curtas podem induzir ambiguidade.
- Próximos passos sugeridos:
  - Ajustar pesos da TF-IDF (ex.: `sublinear_tf=True`).
  - Enriquecer o corpus com mais exemplos para cada gênero.
  - Testar embeddings (ex.: Sentence-BERT) para capturar contexto.

---

# 3. Arquitetura e Engenharia

## 3.1 Casos de Uso

Ver `docs/3_1_use_cases.md` (diagramas em Mermaid + especificações).

Principais atores e variações:
- Preparador de Dados (corpus versionado).
- Avaliador de Modelos (comparação e seleção).
- Ops/Entrega (publicação de artefatos e versionamento).
- Consumidor de Predição (consumo local ou API).

## 3.2 Diagrama de Classes

Consultar `docs/3_1_class_diagram.md`. Principais classes:
- `TrainConfig`, `CorpusLoader`, `TextPreprocessor`, `FeatureExtractor`, `ModelFactory`, `ModelTrainer`, `LyricsClassifier`.
- Justificativa detalhada no arquivo.

## 3.3 Diagramas de Sequência

Disponíveis em `docs/3_2_sequence.md`. Incluem:
- Fluxo de treino → avaliação → publicação.
- Fluxo de inferência local e remota (FastAPI).

## 3.4 Diagrama de Componentes

Arquivo `docs/3_3_components.md`. Destaca:
- Artefatos exportados (model.joblib + metadata).
- Biblioteca Python (`lyrics_classifier`).
- Serviço FastAPI e cliente consumidor.

## 3.5 Contrato da API FastAPI

- **Endpoint**: `POST /predict`
- **Request** (`Content-Type: application/json`):
  ```json
  {
    "texts": [
      "string",
      "string"
    ]
  }
  ```
- **Response**:
  ```json
  {
    "predictions": [
      {
        "label": "SERTANEJO",
        "proba": {
          "BOSSA NOVA": 0.08,
          "FUNK": 0.03,
          "GOSPEL": 0.05,
          "SERTANEJO": 0.84
        }
      }
    ]
  }
  ```
- **Erros**:
  - `400 Bad Request`: quando `texts` está vazio.
  - `500/Internal`: modelo não encontrado ou erro interno (ver logs).
- **Deploy**:
  - Definir `MODEL_DIR` apontando para o diretório de artefatos.
  - Executar `uvicorn lyrics_classifier.service:app --app-dir src`.

## 3.6 Preparação da Entrega

- Checklist completo em `docs/entrega_final.md`.
- README contém instruções de instalação, treinamento, inferência e API.
- `VERSION` em `0.2.0`; tabela de versões no README atualizada com responsáveis e papéis.

---

# 4. Reprodutibilidade

## 4.1 Ambiente

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Dependências extras:
- `pip install spacy` e `python -m spacy download pt_core_news_sm` (se `lemmatize: true`).
- `pip install xgboost` (caso habilite o modelo na lista).

## 4.2 Execução

- Treino: `python scripts/train.py --config config.yaml`
- Inferência local: `python scripts/predict.py --artifact_dir artifacts/lyrics_cls_<timestamp> --texts "..." "..."`.
- API:
  ```
  set MODEL_DIR=artifacts\lyrics_cls_<timestamp>
  uvicorn lyrics_classifier.service:app --app-dir src --host 0.0.0.0 --port 8000
  ```
  Testar com `curl` ou `Invoke-RestMethod`:
  ```powershell
  curl -X POST http://127.0.0.1:8000/predict `
       -H "Content-Type: application/json" `
       -d "{\"texts\": [\"Jesus é meu pastor\", \"bumbum desce e sobe\"]}"
  ```

## 4.3 Versão dos Artefatos

- Diretório final utilizado: `artifacts/lyrics_cls_20251104161926`
- `metadata.json` inclui timestamp (`export_time_utc`), modelo selecionado, métricas e ranking.
- Arquivo `VERSION`: 0.2.0
- README atualizado com a tabela de versões.

---

# 5. Ética e Limitações

- **Viés de dados:** O corpus concentra gêneros populares brasileiros. Letras de subgêneros ou híbridas podem ser mal classificadas.
- **Uso indevido:** O modelo foi treinado para fins acadêmicos; produção comercial exige revisão legal e de compliance (direitos autorais).
- **Privacidade:** As letras utilizadas devem ter autorização de uso; recomenda-se manter registros da origem.
- **Mitigações:** Explicar no README como ativar stopwords/lemmatização para reduzir ruídos, manter logs de inferência para auditoria, avaliar fairness em recortes específicos.

---

# 6. Próximos Passos

- Adicionar embeddings (ex.: Word2Vec, BERT) e comparar com TF-IDF.
- Implementar grid search para hiperparâmetros críticos.
- Criar testes unitários (ex.: `pytest`) para cada componente (`preprocess`, `models`, `trainer`).
- Automatizar pipeline via CI/CD e incluir monitoramento do serviço FastAPI.

---

# 7. Apêndices

## 7.1 Trechos do `config.yaml`

```yaml
dataset_path: "../dataset_genero_musical.xlsx"
text_column: "musica"
label_column: "genero"
lowercase: true
strip_accents: "unicode"
remove_punctuation: false
remove_stopwords: true
lemmatize: false
use_tfidf: true
ngram_range: [1, 2]
models:
  - "nb_multinomial"
  - "logreg"
  - "linear_svm"
  - "nb_bernoulli"
  - "random_forest"
```

## 7.2 Exemplo de `metadata.json`

```json
{
  "model_name": "nb_bernoulli",
  "labels": ["BOSSA NOVA", "FUNK", "GOSPEL", "SERTANEJO"],
  "metrics": {"acc": 0.85625, "f1_macro": 0.8582441808, "f1_cv": 0.8321765396},
  "leaderboard": [...],
  "vectorizer": {"use_tfidf": true, "ngram_range": [1, 2], "...": "..."},
  "preprocessing": {"lowercase": true, "remove_stopwords": true, "...": "..."},
  "export_time_utc": "20251104161926",
  "random_state": 42,
  "package_version": "0.2.0"
}
```

## 7.3 Trecho de inferência (CLI)

```bash
python scripts/predict.py --artifact_dir artifacts/lyrics_cls_20251104161926 \
  --texts "amor e violão na varanda" "batida forte noite inteira"
```

Resposta:

```json
{
  "predictions": [
    {"label": "BOSSA NOVA", "proba": {"BOSSA NOVA": 0.77, "SERTANEJO": 0.18, "...": "..."}},
    {"label": "FUNK", "proba": {"FUNK": 0.89, "BOSSA NOVA": 0.05, "...": "..."}}
  ]
}
```

---

# 8. Referências

- Scikit-learn Documentation (2024): `https://scikit-learn.org/`
- XGBoost Documentation (2024): `https://xgboost.readthedocs.io/`
- FastAPI (2024): `https://fastapi.tiangolo.com/`
- spaCy (2024): `https://spacy.io/`

---

# 9. Como gerar o PDF

1. Abra este arquivo (`docs/relatorio_final.md`) em um editor com suporte a exportação (VS Code + extensão Markdown PDF, Typora, Obsidian, etc.).
2. Garanta que os diagramas Mermaid sejam renderizados (VS Code: instale a extensão “Markdown Preview Mermaid Support”).
3. Exporte para PDF, confirmando que:
   - Capa com informações completas.
   - Tabelas, métricas e imagens foram incluídas.
   - Diagramas referenciados (caso não renderizados automaticamente, mantenha referência aos arquivos `.md`).
4. Nome sugerido: `relatorio_final_LyricsMLPipeline.pdf` e inclua no pacote `.zip`.
