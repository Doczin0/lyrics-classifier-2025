from __future__ import annotations
import json, os, hashlib, datetime
import numpy as np
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, FunctionTransformer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from .corpus_loader import load_table, select_columns
from .preprocess import apply_series
from .features import make_vectorizer
from .models import make_model


def _to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix

@dataclass
class TrainConfig:
    dataset_path: str
    text_column: str
    label_column: str
    lowercase: bool=True
    strip_accents: str | None="unicode"
    remove_punctuation: bool=False
    remove_stopwords: bool=False
    stopwords_path: str | None=None
    lemmatize: bool=False
    use_tfidf: bool=True
    ngram_range: tuple=(1,2)
    max_features: int=50000
    min_df: float|int=2
    max_df: float|int=0.9
    models: List[str]=None
    test_size: float=0.2
    cv_folds: int=5
    random_state: int=42
    export_dir: str="../artifacts"
    export_name: str="lyrics_cls"
    save_onnx: bool=False

    def __post_init__(self):
        if isinstance(self.ngram_range, list):
            self.ngram_range = tuple(self.ngram_range)
        if self.models is None:
            self.models = []
        else:
            self.models = list(self.models)
        if self.stopwords_path is not None:
            self.stopwords_path = str(self.stopwords_path)

def train_and_select(cfg: TrainConfig):
    df0 = load_table(cfg.dataset_path)
    df = select_columns(df0, cfg.text_column, cfg.label_column)
    df["text"] = apply_series(
        df["text"],
        lowercase=cfg.lowercase,
        strip_accents=cfg.strip_accents,
        remove_punctuation=cfg.remove_punctuation,
        remove_stopwords=cfg.remove_stopwords,
        stopwords_path=cfg.stopwords_path,
        lemmatize=cfg.lemmatize,
    )

    X = df["text"].values
    y_raw = df["label"].values
    le = LabelEncoder().fit(y_raw)
    y = le.transform(y_raw)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y)

    results = []
    if not cfg.models:
        raise ValueError("Nenhum modelo fornecido em TrainConfig.models.")
    vec = make_vectorizer(cfg.use_tfidf, cfg.ngram_range, cfg.max_features, cfg.min_df, cfg.max_df, cfg.strip_accents)

    for name in cfg.models:
        model = make_model(name)
        steps = [("vec", vec)]
        if getattr(model, "_requires_dense", False):
            steps.append(("to_dense", FunctionTransformer(_to_dense, accept_sparse=True, validate=False)))
        steps.append(("clf", model))
        pipe = Pipeline(steps)
        # Cross-validated F1-macro on the train split
        f1_cv = cross_val_score(pipe, X_tr, y_tr, cv=cfg.cv_folds, scoring="f1_macro").mean()
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        f1m = f1_score(y_te, y_pred, average="macro")
        results.append({"model": name, "acc": acc, "f1_macro": f1m, "f1_cv": f1_cv, "pipe": pipe})

    # Choose by f1_macro then acc
    results_sorted = sorted(results, key=lambda r: (r["f1_macro"], r["acc"]), reverse=True)
    best = results_sorted[0]

    # Confusion matrix
    cm = confusion_matrix(y_te, best["pipe"].predict(X_te))
    labels = list(le.classes_)

    # Plot confusion matrix
    fig = plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix - {best['model']}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    cm_path = Path(cfg.export_dir) / "last_run_confusion_matrix.png"
    cm_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(cm_path)
    plt.close(fig)

    # Export artifact
    version = datetime.datetime.utcnow().strftime("%Y%m%d%H%M%S")
    exp_dir = Path(cfg.export_dir) / f"{cfg.export_name}_{version}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    model_path = exp_dir / "model.joblib"
    joblib.dump(best["pipe"], model_path)

    meta = {
        "model_name": best["model"],
        "labels": labels,
        "label_encoder": {"classes_": labels},
        "metrics": {k: float(best[k]) for k in ["acc", "f1_macro", "f1_cv"]},
        "confusion_matrix_png": str(cm_path),
        "leaderboard": [
            {
                "model": r["model"],
                "acc": float(r["acc"]),
                "f1_macro": float(r["f1_macro"]),
                "f1_cv": float(r["f1_cv"]),
            }
            for r in results_sorted
        ],
        "vectorizer": {
            "use_tfidf": cfg.use_tfidf,
            "ngram_range": cfg.ngram_range,
            "max_features": cfg.max_features,
            "min_df": cfg.min_df,
            "max_df": cfg.max_df,
        },
        "preprocessing": {
            "lowercase": cfg.lowercase,
            "strip_accents": cfg.strip_accents,
            "remove_punctuation": cfg.remove_punctuation,
            "remove_stopwords": cfg.remove_stopwords,
            "stopwords_path": cfg.stopwords_path,
            "lemmatize": cfg.lemmatize,
        },
        "dataset_path": cfg.dataset_path,
        "export_time_utc": version,
        "random_state": cfg.random_state,
        "cv_folds": cfg.cv_folds,
        "test_size": cfg.test_size,
        "package_version": "0.1.0"
    }
    with open(exp_dir / "metadata.json","w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # Simple text report
    report_txt = []
    report_txt.append("Model leaderboard (sorted by F1-macro):")
    for r in results_sorted:
        report_txt.append(f"- {r['model']}: F1={r['f1_macro']:.4f} | Acc={r['acc']:.4f} | F1-CV={r['f1_cv']:.4f}")
    report_txt.append(f"\nSelected: {best['model']}")
    (exp_dir / "report.txt").write_text("\n".join(report_txt), encoding="utf-8")

    return {
        "export_dir": str(exp_dir),
        "selected_model": best["model"],
        "metrics": meta["metrics"],
        "labels": labels,
        "confusion_matrix_png": str(cm_path),
    }
