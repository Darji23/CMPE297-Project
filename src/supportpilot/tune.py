"""Hyper-parameter tuning with Optuna (TPE sampler + median pruning).

To stay inside a free Colab session the sweep trains on a stratified subset
(``tuning.subset_size``) for ``tuning.epochs`` epochs and maximises validation
macro-F1. The best parameters are written to reports/metrics/tuning.json and
can be applied to the full run with:

    python -m supportpilot train --use-best-params
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from sklearn.model_selection import train_test_split

from supportpilot import tracking
from supportpilot.config import p
from supportpilot.data import load_splits


def run(cfg: dict) -> dict:
    import optuna

    from supportpilot.train import train_model

    splits, labels = load_splits(cfg)
    tcfg = cfg["tuning"]
    train = splits["train"]
    if tcfg["subset_size"] and tcfg["subset_size"] < len(train):
        train, _ = train_test_split(train, train_size=tcfg["subset_size"], stratify=train["label"],
                                    random_state=cfg["project"]["seed"])
    space = tcfg["search_space"]

    def objective(trial: optuna.Trial) -> float:
        hp = {
            "learning_rate": trial.suggest_float("learning_rate", *space["learning_rate"], log=True),
            "batch_size": trial.suggest_categorical("batch_size", space["batch_size"]),
            "weight_decay": trial.suggest_float("weight_decay", *space["weight_decay"]),
            "label_smoothing": trial.suggest_float("label_smoothing", *space["label_smoothing"]),
            "epochs": tcfg["epochs"],
        }
        with tempfile.TemporaryDirectory() as tmp, tracking.run(f"tune_trial_{trial.number}", None,
                                                                tags={"stage": "tuning"}) as mlf:
            trainer, _ = train_model(cfg, train, splits["val"], labels, Path(tmp), hp=hp, early_stopping=False)
            score = trainer.evaluate()["eval_macro_f1"]
            if mlf is not None:
                mlf.log_params(hp)
                mlf.log_metric("val_macro_f1", score)
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["project"]["seed"]),
                                study_name="distilbert-banking77")
    study.optimize(objective, n_trials=tcfg["n_trials"])

    trials = [
        {"number": t.number, "value": t.value, **t.params}
        for t in study.trials
        if t.value is not None
    ]
    result = {"best_value": study.best_value, "best_params": study.best_params, "trials": trials}
    tracking.save_json(result, p(cfg, "reports_dir") / "metrics" / "tuning.json")
    print(f"[tune] best val macro-F1={study.best_value:.4f}  params={json.dumps(study.best_params)}")
    return result


def best_params(cfg: dict) -> dict:
    path = p(cfg, "reports_dir") / "metrics" / "tuning.json"
    if not path.exists():
        raise FileNotFoundError("Run `python -m supportpilot tune` first.")
    return json.loads(path.read_text())["best_params"]
