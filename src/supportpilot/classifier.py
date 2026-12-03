"""Intent-classifier inference wrapper used by the agent, the app and Lambda.

Backends (config ``serving.intent_source``):
  local    – fine-tuned DistilBERT in models/intent_classifier (falls back to baseline)
  hub      – same model pulled from the Hugging Face Hub (serving.hub_model_id)
  lambda   – HTTP call to the AWS Lambda Function URL in env INTENT_API_URL
  baseline – TF-IDF + Logistic Regression joblib
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from supportpilot.config import p


@dataclass
class Prediction:
    intent: str
    confidence: float
    top_k: list[tuple[str, float]]
    backend: str


class TransformerClassifier:
    backend = "distilbert"

    def __init__(self, model_dir: str, max_length: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.max_length = max_length

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            enc = self.tok(texts, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
            return self.torch.softmax(self.model(**enc).logits, dim=-1).numpy()


class BaselineClassifier:
    backend = "tfidf_logreg"

    def __init__(self, path: str | Path):
        import joblib

        from supportpilot.baseline import aligned_proba

        bundle = joblib.load(path)
        self.model, self.labels = bundle["model"], bundle["labels"]
        self._aligned = aligned_proba

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self._aligned(self.model, texts, self.labels)


class LambdaClassifier:
    backend = "aws_lambda"

    def __init__(self, url: str):
        self.url = url

    def predict(self, text: str, k: int = 3) -> Prediction:
        req = urllib.request.Request(self.url, data=json.dumps({"text": text, "top_k": k}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.loads(r.read())
        return Prediction(d["intent"], float(d["confidence"]), [tuple(x) for x in d["top_k"]], self.backend)


class IntentClassifier:
    """Uniform ``predict(text) -> Prediction`` over every backend."""

    def __init__(self, cfg: dict, source: str | None = None):
        source = source or os.environ.get("INTENT_SOURCE") or cfg["serving"]["intent_source"]
        self.impl = None
        if source == "lambda":
            url = os.environ.get("INTENT_API_URL")
            if not url:
                raise RuntimeError("INTENT_API_URL is not set")
            self.impl = LambdaClassifier(url)
        elif source == "hub":
            self.impl = TransformerClassifier(cfg["serving"]["hub_model_id"], cfg["transformer"]["max_length"])
        elif source == "local" and (p(cfg, "models_dir") / "intent_classifier" / "config.json").exists():
            self.impl = TransformerClassifier(str(p(cfg, "models_dir") / "intent_classifier"),
                                              cfg["transformer"]["max_length"])
        if self.impl is None:  # baseline or fallback
            path = p(cfg, "models_dir") / "baseline" / "tfidf_logreg.joblib"
            if not path.exists():
                raise FileNotFoundError("No classifier found. Run `python -m supportpilot baseline` (or train).")
            self.impl = BaselineClassifier(path)
        self.backend = self.impl.backend

    def predict(self, text: str, k: int = 3) -> Prediction:
        if isinstance(self.impl, LambdaClassifier):
            return self.impl.predict(text, k)
        probs = self.impl.predict_proba([text])[0]
        order = np.argsort(-probs)[:k]
        top = [(self.impl.labels[i], float(probs[i])) for i in order]
        return Prediction(top[0][0], top[0][1], top, self.backend)
