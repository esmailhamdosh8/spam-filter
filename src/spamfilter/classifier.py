
from __future__ import annotations

from pathlib import Path
import joblib



class SpamFilter:
    MAX_CHARS = 5000
    def __init__(self, pipeline, threshold, info=None):
        if list(pipeline.classes_) != [0, 1]:
            raise ValueError("pipeline must be trained on classes [0 (ham), 1 (spam)]")
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1 (exclusive)")
        self._pipeline = pipeline
        self.threshold = threshold
        self.info = info or {}

    @classmethod
    def load(cls, path=None) -> "SpamFilter":
        model_path = Path(path)
        if not model_path.is_file():
            raise FileNotFoundError(f"No trained model at {model_path}.\n Train one first: python -m spamfilter.train")

        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict) or "pipeline" not in bundle:
            raise ValueError(f"{model_path} is not a spamfilter model file")

        info = {
            "model_name": bundle.get("model_name"),
            "metrics": bundle.get("metrics"),
        }
        return cls(bundle["pipeline"], threshold=bundle["threshold"], info=info)

    def predict(self, text) -> dict:
        return self.predict_many([text])[0]

    def predict_many(self, texts) -> list[dict]:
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
