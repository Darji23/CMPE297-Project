"""Alternative #1: classical baseline – TF-IDF (word 1-2 grams) + Logistic Regression.

Cheap (trains in seconds on CPU), interpretable and a strong reference point.
Also used as the app's offline fallback classifier (the joblib file is ~few MB,
so it can be committed to git and served anywhere for free).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from supportpilot import tracking
from supportpilot.config import ensure_dir, p
from supportpilot.data import load_splits
from supportpilot.metrics import classification_metrics, save_predictions


def build_pipeline(cfg: dict) -> Pipeline:
    b = cfg["baseline"]
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=tuple(b["ngram_range"]), max_features=b["max_features"],
                                      sublinear_tf=True, min_df=1, lowercase=True)),
            ("clf", LogisticRegression(C=b["C"], max_iter=3000, random_state=cfg["project"]["seed"])),
        ]
    )


def aligned_proba(model: Pipeline, texts, labels: list[str]) -> np.ndarray:
    """predict_proba with columns ordered like ``labels`` (zeros for unseen classes)."""
    raw = model.predict_proba(list(texts))
    out = np.zeros((raw.shape[0], len(labels)), dtype=np.float64)
    col = {c: i for i, c in enumerate(labels)}
    for j, c in enumerate(model.classes_):
        out[:, col[c]] = raw[:, j]
    return out


def model_path(cfg: dict) -> Path:
    return p(cfg, "models_dir") / "baseline" / "tfidf_logreg.joblib"


def load_baseline(cfg: dict):
    bundle = joblib.load(model_path(cfg))
    return bundle["model"], bundle["labels"]


def learning_curve(cfg: dict, train, val, labels, fractions=(0.1, 0.25, 0.5, 1.0)) -> list[dict]:
    rows = []
    for frac in fractions:
        sub = train.sample(frac=frac, random_state=cfg["project"]["seed"]) if frac < 1 else train
        m = build_pipeline(cfg).fit(sub["text"], sub["label"])
        f1 = f1_score(val["label"], m.predict(val["text"]), average="macro")
        rows.append({"fraction": frac, "n_train": len(sub), "val_macro_f1": float(f1)})
    return rows


def run(cfg: dict, use_augmented: bool | None = None) -> dict:
    splits, labels = load_splits(cfg)
    use_augmented = cfg["augmentation"]["enabled"] if use_augmented is None else use_augmented
    train = splits["train_aug"] if use_augmented and "train_aug" in splits else splits["train"]
    tag = "baseline" if use_augmented else "baseline_noaug"

    with tracking.run(tag, cfg, tags={"model_family": "tfidf_logreg", "augmented": str(use_augmented)}) as mlf:
        model = build_pipeline(cfg).fit(train["text"], train["label"])
        results = {"model": tag, "train_rows": len(train)}
        for split in ("val", "test"):
            df = splits[split]
            probs = aligned_proba(model, df["text"], labels)
            results[split] = classification_metrics(df["label"].tolist(), probs, labels)
            save_predictions(p(cfg, "reports_dir") / "predictions" / f"{tag}_{split}", df["text"], df["label"], probs, labels)

        results["learning_curve"] = learning_curve(cfg, splits["train"], splits["val"], labels)
        tracking.log_metrics(mlf, {"val": results["val"], "test": results["test"]})

        out = ensure_dir(model_path(cfg).parent)
        if tag == "baseline":
            joblib.dump({"model": model, "labels": labels}, model_path(cfg), compress=3)
        if mlf is not None and tag == "baseline":
            try:
                import mlflow.sklearn

                mlflow_kwargs = {"registered_model_name": "supportpilot-baseline"}
                mlflow.sklearn.log_model(model, "model", **mlflow_kwargs)
            except Exception as e:  # registry is optional; never fail training because of it
                print(f"[baseline] MLflow model logging skipped: {e}")
        tracking.save_json(results, p(cfg, "reports_dir") / "metrics" / f"{tag}.json")
        print(f"[{tag}] val macro-F1={results['val']['macro_f1']:.4f}  test macro-F1={results['test']['macro_f1']:.4f}  -> {out}")
    return results
