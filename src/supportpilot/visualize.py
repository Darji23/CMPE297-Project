"""All plotting functions (matplotlib only, so it runs everywhere, incl. headless servers).

Every function takes data + an output path and returns the matplotlib Figure,
so the same figure can be saved to reports/figures, logged to TensorBoard
(``SummaryWriter.add_figure``) and logged to MLflow.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve  # noqa: E402

PALETTE = ["#2563eb", "#f97316", "#16a34a", "#dc2626", "#9333ea", "#0891b2", "#ca8a04"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def _save(fig, path: Path | None):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    return fig


def short(label: str, n: int = 28) -> str:
    return label if len(label) <= n else label[: n - 1] + "…"


# ------------------------------------------------------------------------------------- EDA
def class_distribution(df: pd.DataFrame, path=None):
    counts = df["label"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, 12))
    ax.barh([short(i) for i in counts.index], counts.values, color=PALETTE[0])
    ax.axvline(counts.mean(), color=PALETTE[3], ls="--", label=f"mean = {counts.mean():.0f}")
    ax.set_title(f"Examples per intent (train split, {len(counts)} intents)")
    ax.set_xlabel("examples")
    ax.tick_params(axis="y", labelsize=6)
    ax.legend()
    return _save(fig, path)


def text_length(splits: dict[str, pd.DataFrame], path=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (name, df) in enumerate(splits.items()):
        ax.hist(df["text"].str.split().str.len(), bins=40, alpha=0.5, density=True, label=name, color=PALETTE[i])
    ax.set_title("Query length distribution (words)")
    ax.set_xlabel("words per query")
    ax.set_ylabel("density")
    ax.legend()
    return _save(fig, path)


# ---------------------------------------------------------------------------- training
def training_curves(log_history: list[dict], path=None):
    train = [(h["step"], h["loss"]) for h in log_history if "loss" in h and "step" in h]
    evals = [h for h in log_history if "eval_loss" in h]
    lrs = [(h["step"], h["learning_rate"]) for h in log_history if "learning_rate" in h]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    if train:
        s, l_ = zip(*train, strict=True)
        axes[0].plot(s, l_, color=PALETTE[0], label="train loss")
    if evals:
        axes[0].plot([e["step"] for e in evals], [e["eval_loss"] for e in evals], "o-", color=PALETTE[1], label="val loss")
        axes[1].plot([e["epoch"] for e in evals], [e["eval_macro_f1"] for e in evals], "o-", color=PALETTE[2], label="val macro-F1")
        axes[1].plot([e["epoch"] for e in evals], [e["eval_accuracy"] for e in evals], "s--", color=PALETTE[4], label="val accuracy")
    axes[0].set(title="Loss (cross-entropy w/ label smoothing)", xlabel="step")
    axes[1].set(title="Validation metrics per epoch", xlabel="epoch")
    if lrs:
        s, lr = zip(*lrs, strict=True)
        axes[2].plot(s, lr, color=PALETTE[5])
    axes[2].set(title="Learning-rate schedule (linear warm-up/decay)", xlabel="step")
    for a in axes[:2]:
        a.legend()
    return _save(fig, path)


def learning_curve(rows: list[dict], path=None):
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["n_train"], df["val_macro_f1"], "o-", color=PALETTE[0])
    for _, r in df.iterrows():
        ax.annotate(f"{r.val_macro_f1:.3f}", (r.n_train, r.val_macro_f1), textcoords="offset points", xytext=(0, 6), ha="center")
    ax.set(title="Learning curve – TF-IDF baseline", xlabel="training examples", ylabel="val macro-F1")
    return _save(fig, path)


# ------------------------------------------------------------------------ classification
def confusion(df: pd.DataFrame, labels: list[str], title: str, path=None):
    cm = confusion_matrix(df["true"], df["pred"], labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([short(lab, 22) for lab in labels], rotation=90, fontsize=5)
    ax.set_yticklabels([short(lab, 22) for lab in labels], fontsize=5)
    ax.grid(False)
    ax.set(title=f"Row-normalised confusion matrix – {title}", xlabel="predicted", ylabel="true")
    fig.colorbar(im, fraction=0.03)
    return _save(fig, path)


def top_confusions(df: pd.DataFrame, title: str, k: int = 15, path=None):
    wrong = df[df["true"] != df["pred"]]
    pairs = (wrong.groupby(["true", "pred"]).size().sort_values(ascending=False).head(k))
    fig, ax = plt.subplots(figsize=(9, 5))
    names = [f"{short(t, 26)} → {short(p_, 26)}" for t, p_ in pairs.index]
    ax.barh(names[::-1], pairs.values[::-1], color=PALETTE[3])
    ax.set(title=f"Most frequent confusions (true → predicted) – {title}", xlabel="test errors")
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, path)


def per_class_f1(report: pd.DataFrame, title: str, path=None):
    report = report.sort_values("f1")
    fig, ax = plt.subplots(figsize=(8, 12))
    colors = [PALETTE[3] if f < 0.8 else PALETTE[0] for f in report["f1"]]
    ax.barh([short(lab) for lab in report["label"]], report["f1"], color=colors)
    ax.axvline(report["f1"].mean(), color="k", ls="--", label=f"macro-F1 = {report['f1'].mean():.3f}")
    ax.set(title=f"Per-intent F1 – {title} (red = F1 < 0.8)", xlabel="F1", xlim=(0, 1.02))
    ax.tick_params(axis="y", labelsize=6)
    ax.legend(loc="lower right")
    return _save(fig, path)


def pr_curves(df: pd.DataFrame, probs: np.ndarray, labels: list[str], title: str, n_worst: int = 5, path=None):
    idx = {lab: i for i, lab in enumerate(labels)}
    y = np.zeros_like(probs)
    y[np.arange(len(df)), [idx[t] for t in df["true"]]] = 1
    fig, ax = plt.subplots(figsize=(7, 5))
    prec, rec, _ = precision_recall_curve(y.ravel(), probs.ravel())
    ap = average_precision_score(y, probs, average="micro")
    ax.plot(rec, prec, color="k", lw=2, label=f"micro-average (AP={ap:.3f})")
    per_ap = {lab: average_precision_score(y[:, i], probs[:, i]) for i, lab in enumerate(labels) if y[:, i].sum() > 0}
    for c, lab in enumerate(sorted(per_ap, key=per_ap.get)[:n_worst]):
        i = idx[lab]
        pr, rc, _ = precision_recall_curve(y[:, i], probs[:, i])
        ax.plot(rc, pr, color=PALETTE[c % len(PALETTE)], alpha=0.8, label=f"{short(lab, 30)} (AP={per_ap[lab]:.2f})")
    ax.set(title=f"Precision–recall: micro-avg + {n_worst} hardest intents – {title}", xlabel="recall", ylabel="precision")
    ax.legend(fontsize=7, loc="lower left")
    return _save(fig, path)


def reliability(df: pd.DataFrame, title: str, n_bins: int = 10, path=None):
    conf = df["confidence"].to_numpy()
    correct = (df["true"] == df["pred"]).to_numpy().astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    mids, accs, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            mids.append(conf[m].mean())
            accs.append(correct[m].mean())
            counts.append(m.sum())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot([0, 1], [0, 1], "k--", label="perfect calibration")
    axes[0].plot(mids, accs, "o-", color=PALETTE[0], label="model")
    axes[0].set(title=f"Reliability diagram – {title}", xlabel="confidence", ylabel="accuracy")
    axes[0].legend()
    axes[1].hist(conf[correct == 1], bins=20, alpha=0.6, color=PALETTE[2], label="correct")
    axes[1].hist(conf[correct == 0], bins=20, alpha=0.6, color=PALETTE[3], label="wrong")
    axes[1].set(title="Confidence: correct vs wrong predictions", xlabel="max softmax probability")
    axes[1].legend()
    return _save(fig, path)


def selective_prediction(df: pd.DataFrame, title: str, path=None):
    """Accuracy vs. coverage when low-confidence queries are escalated to a human.
    Directly motivates the agent's escalation threshold."""
    conf = df["confidence"].to_numpy()
    correct = (df["true"] == df["pred"]).to_numpy()
    th = np.linspace(0, 0.95, 40)
    cov = [(conf >= t).mean() for t in th]
    acc = [correct[conf >= t].mean() if (conf >= t).any() else np.nan for t in th]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(th, acc, color=PALETTE[0], label="accuracy on auto-handled queries")
    ax.plot(th, cov, color=PALETTE[1], label="coverage (share auto-handled)")
    ax.set(title=f"Escalation threshold trade-off – {title}", xlabel="confidence threshold", ylim=(0, 1.02))
    ax.legend()
    return _save(fig, path)


def model_comparison(table: pd.DataFrame, path=None):
    metrics = [m for m in ["accuracy", "macro_f1", "top3_accuracy", "ece"] if m in table.columns]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(table)
    x = np.arange(len(metrics))
    for i, (_, row) in enumerate(table.iterrows()):
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=row["model"], color=PALETTE[i % len(PALETTE)])
        ax.bar_label(bars, fmt="%.3f", fontsize=7)
    ax.set_xticks(x + width * (len(table) - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.set(title="Model comparison on the held-out test set (ECE: lower is better)", ylim=(0, 1.1))
    ax.legend(fontsize=8)
    return _save(fig, path)


def tsne(emb: np.ndarray, labels_text: list[str], title: str, path=None, n_highlight: int = 10):
    from sklearn.manifold import TSNE

    xy = TSNE(n_components=2, random_state=42, init="pca", perplexity=min(30, len(emb) - 1)).fit_transform(emb)
    lab = pd.Series(labels_text)
    top = lab.value_counts().index[:n_highlight]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(xy[:, 0], xy[:, 1], s=4, color="#cbd5e1", label="other intents")
    cmap = plt.get_cmap("tab10")
    for i, t in enumerate(top):
        m = (lab == t).to_numpy()
        ax.scatter(xy[m, 0], xy[m, 1], s=8, color=cmap(i), label=short(t, 30))
    ax.set(title=f"t-SNE of fine-tuned [CLS] embeddings – {title}")
    ax.legend(fontsize=7, markerscale=2, loc="best")
    ax.grid(False)
    return _save(fig, path)


def tuning_history(trials: list[dict], path=None):
    df = pd.DataFrame(trials).sort_values("number")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(df["number"], df["value"], "o", color=PALETTE[0], label="trial")
    axes[0].plot(df["number"], df["value"].cummax(), "-", color=PALETTE[3], label="best so far")
    axes[0].set(title="Optuna optimisation history", xlabel="trial", ylabel="val macro-F1")
    axes[0].legend()
    sc = axes[1].scatter(df["learning_rate"], df["value"], c=df["batch_size"], cmap="viridis", s=60)
    axes[1].set_xscale("log")
    axes[1].set(title="Learning rate vs score (colour = batch size)", xlabel="learning rate", ylabel="val macro-F1")
    fig.colorbar(sc, ax=axes[1])
    return _save(fig, path)


def ablation_bars(rows: list[dict], metric: str, title: str, path=None):
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(df["variant"], df[metric], color=PALETTE[: len(df)])
    ax.bar_label(bars, fmt="%.3f")
    ax.set(title=title, ylabel=metric)
    ax.tick_params(axis="x", labelsize=8)
    return _save(fig, path)


# ---------------------------------------------------------------------- RAG / agent eval
def judge_scores(df: pd.DataFrame, path=None):
    cols = [c for c in ["faithfulness", "relevance", "completeness"] if c in df.columns]
    variants = df["variant"].unique()
    fig, axes = plt.subplots(1, len(cols), figsize=(4.5 * len(cols), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, cols, strict=True):
        for i, v in enumerate(variants):
            counts = df[df["variant"] == v][col].value_counts().reindex(range(1, 6), fill_value=0)
            ax.bar(np.arange(1, 6) + (i - (len(variants) - 1) / 2) * 0.35, counts.values, 0.35,
                   label=v, color=PALETTE[i])
        ax.set(title=f"LLM-judge {col} (1–5)", xlabel="score")
    axes[0].set_ylabel("answers")
    axes[0].legend()
    return _save(fig, path)


def latency_breakdown(df: pd.DataFrame, path=None):
    steps = [c for c in df.columns if c.startswith("latency_")]
    means = df[steps].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh([s.replace("latency_", "") for s in means.index], means.values, color=PALETTE[5])
    ax.set(title="Mean latency per agent step (ms)", xlabel="ms")
    return _save(fig, path)


def retrieval_hits(rows: list[dict], path=None):
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (v, g) in enumerate(df.groupby("variant")):
        ax.plot(g["k"], g["hit_rate"], "o-", label=v, color=PALETTE[i])
    ax.set(title="Retrieval hit@k (gold help article in top-k)", xlabel="k", ylabel="hit rate", ylim=(0, 1.02))
    ax.legend()
    return _save(fig, path)


def drift_panel(ref: pd.DataFrame, cur: pd.DataFrame, path=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(ref["confidence"], bins=20, alpha=0.6, density=True, label="reference (test set)", color=PALETTE[0])
    axes[0].hist(cur["confidence"], bins=20, alpha=0.6, density=True, label="production", color=PALETTE[1])
    axes[0].set(title="Classifier confidence", xlabel="confidence")
    axes[0].legend()
    axes[1].hist(ref["text"].str.split().str.len(), bins=20, alpha=0.6, density=True, color=PALETTE[0])
    axes[1].hist(cur["text"].str.split().str.len(), bins=20, alpha=0.6, density=True, color=PALETTE[1])
    axes[1].set(title="Query length (words)")
    top = ref["pred"].value_counts(normalize=True).head(15)
    cur_share = cur["pred"].value_counts(normalize=True).reindex(top.index, fill_value=0)
    x = np.arange(len(top))
    axes[2].bar(x - 0.2, top.values, 0.4, label="reference", color=PALETTE[0])
    axes[2].bar(x + 0.2, cur_share.values, 0.4, label="production", color=PALETTE[1])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([short(t, 18) for t in top.index], rotation=75, fontsize=6)
    axes[2].set(title="Predicted-intent share (top 15)")
    return _save(fig, path)
