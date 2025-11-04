from __future__ import annotations
import os
import re
import unicodedata
from pathlib import Path
from functools import lru_cache

# Conjunto básico (sem acentos porque normalizamos o texto)
DEFAULT_STOPWORDS = {
    "a","ao","aos","as","com","como","da","das","de","do","dos","e","em","entre",
    "era","eram","essa","esse","esta","estao","este","eu","ha","isso","isto","ja",
    "la","lhe","lhes","mais","mas","me","mesmo","mesma","mesmos","minha","muito",
    "na","nas","nao","nem","nos","nossa","nossas","nosso","nossos","o","os","ou",
    "para","pela","pelas","pelo","pelos","pois","por","porque","pra","qual","quando",
    "que","quem","se","sem","ser","seu","seus","sua","suas","tambem","te","tem",
    "tinha","todas","todos","tu","um","uma","umas","uns","vai","vou","voce","vocês"
}

_LEMMATIZER = None  # cache spaCy model or False when indisponível

def _load_spacy_model():
    global _LEMMATIZER
    if _LEMMATIZER is False:
        return None
    if _LEMMATIZER is None:
        try:
            import spacy
            model_name = os.getenv("SPACY_MODEL_PT", "pt_core_news_sm")
            _LEMMATIZER = spacy.load(model_name)
        except Exception:
            _LEMMATIZER = False
            return None
    return _LEMMATIZER

@lru_cache(maxsize=4)
def _get_stopwords(path: str | None) -> set[str]:
    if path:
        content = Path(path).read_text(encoding="utf-8")
        tokens = [line.strip() for line in content.splitlines() if line.strip() and not line.startswith("#")]
        return set(tokens)
    return set(DEFAULT_STOPWORDS)

def normalize_text(s: str,
                   lowercase: bool=True,
                   strip_accents: str | None="unicode",
                   remove_punctuation: bool=False,
                   remove_stopwords: bool=False,
                   stopwords_path: str | None=None,
                   lemmatize: bool=False) -> str:
    if not isinstance(s, str):
        s = str(s)
    if lowercase:
        s = s.lower()
    if strip_accents in ("unicode", "ascii"):
        s = unicodedata.normalize("NFKD", s)
        if strip_accents == "ascii":
            s = s.encode("ascii", "ignore").decode("ascii")
        else:
            s = "".join(ch for ch in s if not unicodedata.combining(ch))
    if remove_punctuation:
        s = re.sub(r"[^\w\s]", " ", s)
    # Colapsar espaços iniciais antes de etapas subsequentes
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return s
    if lemmatize:
        nlp = _load_spacy_model()
        if nlp:
            doc = nlp(s)
            s = " ".join(tok.lemma_ for tok in doc)
    if remove_stopwords:
        stopwords = _get_stopwords(stopwords_path)
        tokens = [tok for tok in s.split() if tok not in stopwords]
        s = " ".join(tokens)
    return s

def apply_series(series,
                 lowercase=True,
                 strip_accents="unicode",
                 remove_punctuation=False,
                 remove_stopwords=False,
                 stopwords_path=None,
                 lemmatize=False):
    return series.map(lambda x: normalize_text(x,
                                               lowercase=lowercase,
                                               strip_accents=strip_accents,
                                               remove_punctuation=remove_punctuation,
                                               remove_stopwords=remove_stopwords,
                                               stopwords_path=stopwords_path,
                                               lemmatize=lemmatize))
