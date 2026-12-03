"""Evaluation & visualisation stage.

Reads every prediction file produced by the training stages
(reports/predictions/<model>_test.*), and produces:
  * reports/figures/*.png            – all metric visualisations
  * reports/metrics/model_comparison.{csv,md}
  * reports/tensorboard/evaluation   – the same figures + scalars in TensorBoard
  * an MLflow run "evaluation" with every figure attached
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from supportpilot import tracking
from supportpilot import visualize as viz
from supportpilot.config import ensure_dir, p
from supportpilot.data import load_splits
from supportpilot.metrics import classification_metrics, load_predictions, per_class_report

MODEL_ORDER = ["baseline_noaug", "baseline", "zeroshot_llm", "distilbert_noaug", "distilbert"]
PRETTY = {
    "baseline_noaug": "TF-IDF+LR (no aug)",
    "baseline": "TF-IDF+LR",
    "zeroshot_llm": "Zero-shot LLM",
    "distilbert_noaug": "DistilBERT (no aug)",
    "distilbert": "DistilBERT (fine-tuned)",
}


def _tb_writer(cfg):
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(str(ensure_dir(p(cfg, "reports_dir") / "tensorboard" / "evaluation")))
    except Exception:
        return None


def run(cfg: dict) -> pd.DataFrame:
    reports = p(cfg, "reports_dir")
    figs = ensure_dir(reports / "figures")
    pred_dir = reports / "predictions"
    splits, labels = load_splits(cfg)
    writer = _tb_writer(cfg)
    figures = {}

    # ---- EDA
    figures["eda_class_distribution"] = viz.class_distribution(splits["train"], figs / "eda_class_distribution.png")
    figures["eda_text_length"] = viz.text_length(
        {k: v for k, v in splits.items() if k in ("train", "val", "test")}, figs / "eda_text_length.png")

    # ---- per-model figures
    rows = []
    for model in MODEL_ORDER:
        if not (pred_dir / f"{model}_test.csv").exists():
            continue
        df, probs = load_predictions(pred_dir / f"{model}_test")
        m = classification_metrics(df["true"].tolist(), probs, labels)
        rows.append({"model": PRETTY[model], "key": model, **m})
        if model in ("baseline", "distilbert", "zeroshot_llm"):
            name = PRETTY[model]
            figures[f"confusion_{model}"] = viz.confusion(df, labels, name, figs / f"confusion_{model}.png")
            figures[f"top_confusions_{model}"] = viz.top_confusions(df, name, path=figs / f"top_confusions_{model}.png")
            rep = per_class_report(df["true"], df["pred"], labels)
            rep.to_csv(reports / "metrics" / f"per_class_{model}.csv", index=False)
            figures[f"per_class_f1_{model}"] = viz.per_class_f1(rep, name, figs / f"per_class_f1_{model}.png")
            if model != "zeroshot_llm":  # zero-shot gives no real probability distribution
                figures[f"pr_{model}"] = viz.pr_curves(df, probs, labels, name, path=figs / f"pr_curves_{model}.png")
                figures[f"reliability_{model}"] = viz.reliability(df, name, path=figs / f"reliability_{model}.png")
                figures[f"selective_{model}"] = viz.selective_prediction(df, name, figs / f"selective_prediction_{model}.png")
            df[df["true"] != df["pred"]].sort_values("confidence", ascending=False).head(50).to_csv(
                reports / "metrics" / f"errors_{model}.csv", index=False)

    table = pd.DataFrame(rows)
    if not table.empty:
        cols = ["model", "accuracy", "macro_f1", "weighted_f1", "top3_accuracy", "ece", "log_loss", "n"]
        table[cols].to_csv(reports / "metrics" / "model_comparison.csv", index=False)
        (reports / "metrics" / "model_comparison.md").write_text(table[cols].round(4).to_markdown(index=False)
                                                                if _has_tabulate() else table[cols].round(4).to_string())
        figures["model_comparison"] = viz.model_comparison(table, figs / "model_comparison.png")
        abl = [{"variant": r["model"], "macro_f1": r["macro_f1"]} for r in rows if r["key"] != "zeroshot_llm"]
        if len(abl) > 1:
            figures["ablation_augmentation"] = viz.ablation_bars(abl, "macro_f1", "Ablation: augmentation × model family",
                                                                 figs / "ablation_augmentation.png")

    # ---- training artefacts
    hist = reports / "metrics" / "distilbert_history.json"
    if hist.exists():
        figures["training_curves"] = viz.training_curves(json.loads(hist.read_text())["log_history"],
                                                         figs / "training_curves.png")
    base = reports / "metrics" / "baseline.json"
    if base.exists() and "learning_curve" in json.loads(base.read_text()):
        figures["learning_curve"] = viz.learning_curve(json.loads(base.read_text())["learning_curve"],
                                                       figs / "learning_curve_baseline.png")
    tuning = reports / "metrics" / "tuning.json"
    if tuning.exists():
        figures["tuning_history"] = viz.tuning_history(json.loads(tuning.read_text())["trials"], figs / "tuning_history.png")
    emb = pred_dir / "distilbert_val_embeddings.npy"
    if emb.exists():
        e = np.load(emb)
        figures["tsne"] = viz.tsne(e, splits["val"]["label"].tolist()[: len(e)], "validation set", figs / "tsne_distilbert.png")

    # ---- dashboards: TensorBoard + MLflow
    if writer is not None:
        for name, fig in figures.items():
            writer.add_figure(name, fig)
        for r in rows:
            for k in ("accuracy", "macro_f1", "top3_accuracy", "ece"):
                writer.add_scalar(f"test/{k}/{r['key']}", r[k])
        writer.close()
    with tracking.run("evaluation", None, tags={"stage": "evaluation"}) as mlf:
        for r in rows:
            tracking.log_metrics(mlf, {k: r[k] for k in ("accuracy", "macro_f1", "top3_accuracy", "ece")}, prefix=f"{r['key']}.")
        tracking.log_artifacts(mlf, figs, "figures")
        tracking.log_artifacts(mlf, reports / "metrics", "metrics")

    import matplotlib.pyplot as plt

    plt.close("all")
    print(f"[evaluate] {len(figures)} figures -> {figs}")
    if not table.empty:
        print(table[["model", "accuracy", "macro_f1", "top3_accuracy", "ece"]].round(4).to_string(index=False))
    return table


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False
