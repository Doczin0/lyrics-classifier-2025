from __future__ import annotations
import pandas as pd
from pathlib import Path

def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    elif path.suffix.lower() in [".csv", ".tsv"]:
        sep = "," if path.suffix.lower()==".csv" else "\t"
        df = pd.read_csv(path, sep=sep)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return df

def select_columns(df: pd.DataFrame, text_col: str, label_col: str) -> pd.DataFrame:
    # Try common fallbacks if exact names missing
    candidates_text = [text_col, "texto", "lyrics", "lyric", "text"]
    candidates_label = [label_col, "classe", "class", "label", "category", "genero", "gênero"]
    tcol = next((c for c in candidates_text if c in df.columns), None)
    lcol = next((c for c in candidates_label if c in df.columns), None)
    if tcol is None or lcol is None:
        raise KeyError(f"Could not infer text/label columns. Got columns: {list(df.columns)}")
    out = df[[tcol, lcol]].dropna().rename(columns={tcol:"text", lcol:"label"})
    out["text"] = out["text"].astype(str)
    out["label"] = out["label"].astype(str)
    return out
