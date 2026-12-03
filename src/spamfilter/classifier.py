"""The class the website (or any other program) should use.

    from spamfilter import SpamFilter

    sf = SpamFilter.load()                 # once, when your app starts
    sf.predict("WINNER! Claim your prize now")
    # {'label': 'spam', 'is_spam': True, 'spam_probability': 0.9731}

Keep the interface small and stable: pass text in, get plain Python dicts out
(easy to turn into JSON). Everything about scikit-learn stays inside this file.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Iterable

import joblib
import sklearn

from .model import DEFAULT_THRESHOLD
from .paths import DEFAULT_MODEL_PATH, MODEL_ENV_VAR

SUPPORTED_BUNDLE_FORMAT = 1


class SpamFilter:
    """A loaded spam model with a simple predict interface.

    Loading is slow-ish (it reads a file), predicting is fast. Create ONE
    ``SpamFilter`` when your application starts and reuse it for every request.
    It only reads its own data when predicting, so sharing it between threads
    is fine.
    """

    #: Longest accepted message. Longer input raises ValueError (your app decides what to do).
    MAX_CHARS = 5000

    def __init__(self, pipeline, threshold: float = DEFAULT_THRESHOLD, info: dict | None = None):
        if list(pipeline.classes_) != [0, 1]:
            raise ValueError("pipeline must be trained on classes [0 (ham), 1 (spam)]")
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1 (exclusive)")
        self._pipeline = pipeline
        self.threshold = threshold
        self.info = info or {}

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "SpamFilter":
        """Load a model saved by ``spamfilter.train``.

        Where it looks, in order: the ``path`` argument, the ``SPAMFILTER_MODEL``
        environment variable, then ``models/spam_filter.joblib`` in the project.

        Only load model files you created yourself: joblib files can run code
        when opened, exactly like pickle files.
        """
        model_path = Path(path or os.environ.get(MODEL_ENV_VAR) or DEFAULT_MODEL_PATH)
        if not model_path.exists():
            raise FileNotFoundError(
                f"No trained model at {model_path}. Train one first:\n"
                "    python -m spamfilter.train"
            )

        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict) or "pipeline" not in bundle:
            raise ValueError(f"{model_path} is not a spamfilter model file")
        if bundle.get("format_version") != SUPPORTED_BUNDLE_FORMAT:
            raise ValueError(
                f"Unsupported model format {bundle.get('format_version')!r}; "
                "retrain with the current code."
            )
        trained_with = bundle.get("sklearn_version")
        if trained_with != sklearn.__version__:
            warnings.warn(
                f"Model was trained with scikit-learn {trained_with} but "
                f"{sklearn.__version__} is installed. Results may differ or loading may "
                "fail; retraining with the installed version avoids this.",
                stacklevel=2,
            )

        info = {
            "model_name": bundle.get("model_name"),
            "trained_at": bundle.get("trained_at"),
            "sklearn_version": trained_with,
            "metrics": bundle.get("metrics"),
        }
        return cls(bundle["pipeline"], threshold=bundle.get("threshold", DEFAULT_THRESHOLD),
                   info=info)

    # --------------------------------------------------------------- predicting
    def predict(self, text: str) -> dict:
        """Classify one message. Returns ``{"label", "is_spam", "spam_probability"}``."""
        return self.predict_many([text])[0]

    def predict_many(self, texts: Iterable[str]) -> list[dict]:
        """Classify several messages in one call (faster than a loop of ``predict``)."""
        texts = list(texts)
        for text in texts:
            self._validate(text)
        if not texts:
            return []
        probabilities = self._pipeline.predict_proba(texts)[:, 1]
        results = []
        for p in probabilities:
            is_spam = bool(p >= self.threshold)
            results.append({
                "label": "spam" if is_spam else "ham",
                "is_spam": is_spam,
                "spam_probability": round(float(p), 4),
            })
        return results

    def _validate(self, text) -> None:
        if not isinstance(text, str):
            raise ValueError(f"text must be a string, got {type(text).__name__}")
        if not text.strip():
            raise ValueError("text must not be empty")
        if len(text) > self.MAX_CHARS:
            raise ValueError(f"text is too long ({len(text)} > {self.MAX_CHARS} characters)")
