"""Main model: fine-tune DistilBERT for 77-way intent classification.

Design choices (explained in detail in the notebook, section "Why these choices"):
* Model        : distilbert-base-uncased – 40% smaller / 60% faster than BERT-base
                 while keeping ~97% of its accuracy (Sanh et al., 2019). Fits a free
                 Colab T4 and serves on a CPU-only Streamlit Cloud instance.
* Head         : linear layer over the [CLS] representation -> 77 logits -> softmax.
* Loss         : cross-entropy with label smoothing 0.1 (better calibrated
                 confidences, which the escalation policy relies on).
* Activation   : GELU inside the transformer (pre-trained, fixed); softmax at the output.
* Normalisation: LayerNorm inside the transformer; WordPiece lower-casing on input.
* Optimiser    : AdamW + linear warm-up/decay schedule, weight decay 0.01.
* Regularisation: dropout 0.1 (pre-trained default), early stopping on val macro-F1.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
from pathlib import Path

import numpy as np
import torch

from supportpilot import tracking
from supportpilot.config import ensure_dir, p, set_seed
from supportpilot.data import load_splits
from supportpilot.metrics import classification_metrics, save_predictions


class IntentDataset(torch.utils.data.Dataset):
    def __init__(self, encodings: dict, labels: list[int] | None = None):
        self.enc, self.labels = encodings, labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


def _training_args(**kwargs):
    """Build TrainingArguments while staying compatible with transformers 4.4x and 5.x
    (some argument names changed between versions)."""
    from transformers import TrainingArguments

    fields = {f.name for f in dataclasses.fields(TrainingArguments)} or set(
        inspect.signature(TrainingArguments.__init__).parameters
    )
    if "eval_strategy" not in fields and "evaluation_strategy" in fields:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    import transformers

    if "warmup_ratio" not in fields or int(transformers.__version__.split(".")[0]) >= 5:
        # transformers 5.x: warmup_steps accepts a float in [0, 1) as a ratio
        kwargs["warmup_steps"] = kwargs.pop("warmup_ratio")
    if "logging_dir" in kwargs:
        if kwargs["logging_dir"]:
            os.environ["TENSORBOARD_LOGGING_DIR"] = kwargs["logging_dir"]
        if "logging_dir" not in fields or not kwargs["logging_dir"] or int(transformers.__version__.split(".")[0]) >= 5:
            kwargs.pop("logging_dir")
    return TrainingArguments(**{k: v for k, v in kwargs.items() if k in fields or k == "warmup_steps"})


def _compute_metrics(eval_pred):
    from sklearn.metrics import accuracy_score, f1_score

    logits, y = eval_pred
    pred = np.asarray(logits).argmax(-1)
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def train_model(cfg: dict, train_df, val_df, labels: list[str], out_dir: Path, hp: dict | None = None,
                tb_dir: Path | None = None, early_stopping: bool = True):
    """Fine-tune and return (trainer, tokenizer). ``hp`` overrides transformer.* hyper-parameters."""
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
    )

    t = {**cfg["transformer"], **(hp or {})}
    set_seed(cfg["project"]["seed"])
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label = {i: lab for lab, i in label2id.items()}

    tok = AutoTokenizer.from_pretrained(t["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        t["model_name"], num_labels=len(labels), id2label=id2label, label2id=label2id,
        ignore_mismatched_sizes=True,  # new 77-way head even if the checkpoint already has a head
    )

    def encode(df):
        enc = tok(df["text"].tolist(), truncation=True, max_length=t["max_length"])
        return IntentDataset(dict(enc), [label2id[y] for y in df["label"]])

    use_fp16 = torch.cuda.is_available() if t.get("fp16", "auto") == "auto" else bool(t["fp16"])
    args = _training_args(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=t["epochs"],
        per_device_train_batch_size=int(t["batch_size"]),
        per_device_eval_batch_size=int(t["batch_size"]) * 2,
        learning_rate=float(t["learning_rate"]),
        weight_decay=float(t["weight_decay"]),
        warmup_ratio=float(t["warmup_ratio"]),
        label_smoothing_factor=float(t["label_smoothing"]),
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        report_to=["tensorboard"] if tb_dir else [],
        logging_dir=str(tb_dir) if tb_dir else None,
        seed=cfg["project"]["seed"],
        fp16=use_fp16,
        disable_tqdm=False,
    )
    callbacks = [EarlyStoppingCallback(early_stopping_patience=t["early_stopping_patience"])] if early_stopping else []
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=encode(train_df),
        eval_dataset=encode(val_df),
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=_compute_metrics,
        callbacks=callbacks,
    )
    trainer.train()
    return trainer, tok


@torch.no_grad()
def predict_proba(model, tok, texts: list[str], max_length: int = 64, batch_size: int = 64,
                  return_embeddings: bool = False):
    device = next(model.parameters()).device
    model.eval()
    probs, embs = [], []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i : i + batch_size], truncation=True, max_length=max_length, padding=True,
                    return_tensors="pt").to(device)
        out = model(**batch, output_hidden_states=return_embeddings)
        probs.append(torch.softmax(out.logits.float(), dim=-1).cpu().numpy())
        if return_embeddings:
            embs.append(out.hidden_states[-1][:, 0, :].float().cpu().numpy())  # [CLS] vector
    probs = np.concatenate(probs) if probs else np.zeros((0, model.config.num_labels))
    if return_embeddings:
        return probs, np.concatenate(embs)
    return probs


def run(cfg: dict, use_augmented: bool | None = None) -> dict:
    splits, labels = load_splits(cfg)
    use_augmented = cfg["augmentation"]["enabled"] if use_augmented is None else use_augmented
    train = splits["train_aug"] if use_augmented and "train_aug" in splits else splits["train"]
    n = cfg["transformer"].get("max_train_samples")
    if n:
        train = train.sample(n=min(n, len(train)), random_state=cfg["project"]["seed"])
    tag = "distilbert" if use_augmented else "distilbert_noaug"

    out_dir = ensure_dir(p(cfg, "models_dir") / ("intent_classifier" if tag == "distilbert" else tag))
    tb_dir = ensure_dir(p(cfg, "reports_dir") / "tensorboard" / tag)
    reports = p(cfg, "reports_dir")
    ensure_dir(reports / "predictions")

    with tracking.run(tag, cfg, tags={"model_family": "distilbert", "augmented": str(use_augmented)}) as mlf:
        trainer, tok = train_model(cfg, train, splits["val"], labels, out_dir, tb_dir=tb_dir)
        model = trainer.model
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        (out_dir / "labels.json").write_text(json.dumps(labels))

        results = {"model": tag, "train_rows": len(train),
                   "hyperparameters": {k: cfg["transformer"][k] for k in (
                       "model_name", "max_length", "epochs", "batch_size", "learning_rate", "weight_decay",
                       "warmup_ratio", "label_smoothing")}}
        max_len = cfg["transformer"]["max_length"]
        for split in ("val", "test"):
            df = splits[split]
            if split == "val":
                probs, emb = predict_proba(model, tok, df["text"].tolist(), max_len, return_embeddings=True)
                np.save(reports / "predictions" / f"{tag}_val_embeddings.npy", emb[:3000].astype(np.float32))
            else:
                probs = predict_proba(model, tok, df["text"].tolist(), max_len)
            results[split] = classification_metrics(df["label"].tolist(), probs, labels)
            save_predictions(reports / "predictions" / f"{tag}_{split}", df["text"], df["label"], probs, labels)

        tracking.save_json({"log_history": trainer.state.log_history},
                           reports / "metrics" / f"{tag}_history.json")
        tracking.save_json(results, reports / "metrics" / f"{tag}.json")
        tracking.log_metrics(mlf, {"val": results["val"], "test": results["test"]})
        tracking.log_artifacts(mlf, tb_dir, "tensorboard")
        if mlf is not None and cfg["transformer"].get("register_model") and tag == "distilbert":
            try:
                import mlflow.transformers

                mlflow.transformers.log_model(
                    transformers_model={"model": model, "tokenizer": tok},
                    artifact_path="model",
                    task="text-classification",
                    registered_model_name="supportpilot-intent-distilbert",
                )
            except Exception as e:
                print(f"[train] MLflow model registration skipped: {e}")
        # remove checkpoints (best model already saved at out_dir)
        import shutil

        shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
        print(f"[{tag}] val macro-F1={results['val']['macro_f1']:.4f}  test macro-F1={results['test']['macro_f1']:.4f}")
    return results
