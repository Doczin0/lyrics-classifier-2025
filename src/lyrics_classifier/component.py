from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
from typing import List, Dict

class LyricsClassifier:
    def __init__(self, artifact_dir: str | Path):
        artifact_dir = Path(artifact_dir)
        self.model = joblib.load(artifact_dir / "model.joblib")
        # metadata is optional
        self.metadata = None
        mpath = artifact_dir / "metadata.json"
        if mpath.exists():
            import json
            self.metadata = json.loads(mpath.read_text(encoding="utf-8"))

    def predict(self, texts: List[str]) -> Dict:
        proba = None
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(texts)
        preds = self.model.predict(texts)
        labels = self.labels()
        out = []
        for i, p in enumerate(preds):
            label = labels[p] if isinstance(p, (int, np.integer)) else p
            item = {"label": label}
            if proba is not None:
                item["proba"] = {labels[j]: float(proba[i, j]) for j in range(len(labels))}
            out.append(item)
        return {"predictions": out}

    def labels(self) -> List[str]:
        if self.metadata and "labels" in self.metadata:
            return list(self.metadata["labels"])
        # Try to infer from model classes_
        if hasattr(self.model, "classes_"):
            return list(self.model.classes_)
        return []
