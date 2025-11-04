from __future__ import annotations
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import os

from .component import LyricsClassifier

ARTIFACT_DIR = os.getenv("MODEL_DIR", "artifacts/latest")

app = FastAPI(title="Lyrics Classifier API", version="0.1.0")

class PredictIn(BaseModel):
    texts: list[str]

@app.on_event("startup")
def _load_model():
    global classifier
    model_dir = Path(ARTIFACT_DIR)
    if not model_dir.exists():
        # Try to select most recent export
        root = Path("artifacts")
        if root.exists():
            subs = sorted([p for p in root.iterdir() if p.is_dir()], reverse=True)
            if subs:
                model_dir = subs[0]
    if not model_dir.exists():
        raise RuntimeError("No model artifacts found. Train a model first.")
    app.state.classifier = LyricsClassifier(model_dir)

@app.post("/predict")
def predict(payload: PredictIn):
    if not payload.texts:
        raise HTTPException(400, "texts cannot be empty")
    clf = app.state.classifier
    return clf.predict(payload.texts)
