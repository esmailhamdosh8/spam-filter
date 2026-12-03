"""The text-to-number step and the candidate classifiers.

Every candidate is a scikit-learn ``Pipeline`` with two named steps:

* ``tfidf`` - turns a message into a vector of word weights;
* ``clf``   - the classifier that reads that vector.

Keeping both in ONE object means whatever you save and load later includes the
exact same text processing used in training. There is no way to forget it.
"""

from __future__ import annotations

import re

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# A message is called spam when its spam probability is at least this value.
DEFAULT_THRESHOLD = 0.5

_URL = re.compile(r"(?:https?://|www\.)\S+")
_CURRENCY = re.compile(r"[£$€]")
_LONG_NUMBER = re.compile(r"\d{5,}")


def normalize_text(text: str) -> str:
    """Lowercase and replace three kinds of "always different" strings by one token each.

    Spam is full of phone numbers, short codes, prices and links. Each particular
    number is rare, so a model cannot learn from it, but "this message contains a
    long number" is a strong signal. Replacing them with a shared token lets the
    model learn that general pattern:

    * links                -> ``urltoken``
    * ``£`` ``$`` ``€``    -> ``moneytoken``
    * digit runs of 5+     -> ``longnumbertoken`` (phone numbers, premium codes)

    The function is defined at module level (not as a lambda) so a saved model
    can be loaded again later.
    """
    text = text.lower()
    text = _URL.sub(" urltoken ", text)
    text = _CURRENCY.sub(" moneytoken ", text)
    text = _LONG_NUMBER.sub(" longnumbertoken ", text)
    return text


def make_vectorizer() -> TfidfVectorizer:
    """TF-IDF with single words and word pairs.

    * ``ngram_range=(1, 2)``  keeps pairs such as "call now" or "free entry".
    * ``min_df=2``            ignores words seen in only one message (noise, typos).
    * ``sublinear_tf=True``   repeating a word 10 times does not count 10 times more.
    """
    return TfidfVectorizer(
        preprocessor=normalize_text,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )


def build_candidates(random_state: int = 42) -> dict[str, Pipeline]:
    """Fresh, untrained pipelines to compare. All of them can output a probability.

    * naive_bayes          - the classic text baseline, very fast.
    * logistic_regression  - a linear model; its weights show which words matter.
    * linear_svm           - often the strongest linear text model. A plain SVM has
                             no probability, so it is wrapped in a calibrator that
                             learns to convert its score into one.
    ``class_weight="balanced"`` makes mistakes on the rarer class (spam) cost more.
    """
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
