from __future__ import annotations
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

def make_vectorizer(use_tfidf: bool=True,
                    ngram_range=(1,2),
                    max_features: int | None=50000,
                    min_df: int | float=2,
                    max_df: int | float=0.9,
                    strip_accents="unicode"):
    Vec = TfidfVectorizer if use_tfidf else CountVectorizer
    return Vec(analyzer="word",
               ngram_range=ngram_range,
               max_features=max_features,
               min_df=min_df,
               max_df=max_df,
               strip_accents=strip_accents)
