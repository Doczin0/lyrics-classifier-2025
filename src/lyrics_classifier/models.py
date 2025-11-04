from __future__ import annotations
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


def make_model(name: str):
    name = name.lower()
    if name == "nb_multinomial":
        return MultinomialNB()
    if name == "nb_bernoulli":
        return BernoulliNB()
    if name == "logreg":
        # baseline robusto para features esparsas
        return LogisticRegression(max_iter=300)
    if name == "linear_svm":
        # Linear SVM calibrado para oferecer probabilidades
        svm = LinearSVC()
        return CalibratedClassifierCV(estimator=svm, method="sigmoid", cv=3)
    if name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            random_state=42,
        )
        setattr(model, "_requires_dense", True)
        return model
    if name == "xgboost":
        if XGBClassifier is None:
            raise ImportError("xgboost não está instalado. Execute `pip install xgboost`.")
        return XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            n_estimators=400,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {name}")
