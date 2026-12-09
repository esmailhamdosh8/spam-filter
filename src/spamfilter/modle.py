from __future__ import annotations

import re

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

_URL = re.compile(r"(?:https?://|www\.)\S+")
_CURRENCY = re.compile(r"[£$€]")
_LONG_NUMBER = re.compile(r"\d{5,}")


def normalize_text(text) -> str:
    text = text.lower()
    text = _URL.sub(" urltoken ", text)
    text = _CURRENCY.sub(" moneytoken ", text)
    text = _LONG_NUMBER.sub(" longnumbertoken ", text)
    return text


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=normalize_text,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )


def build_candidates(random_state=42) -> dict:
    return {
        "naive_bayes": Pipeline(
            [("tfidf", make_vectorizer()), ("clf", MultinomialNB(alpha=0.1))]
        ),
        "logistic_regression": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        C=10, class_weight="balanced", max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "linear_svm": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, class_weight="balanced", random_state=random_state),
                        cv=3,
                    ),
                ),
            ]
        ),
    }
