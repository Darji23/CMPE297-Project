"""Generates notebooks/SupportPilot_End2End.ipynb (keeps the notebook source reviewable in git).

    python notebooks/build_notebook.py
"""

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# SupportPilot — Multi-Agent RAG Assistant for Banking Customer Support
**CMPE 297 – Final Project** · **Team:** Abhishek Darji, Aniket Anil Naik

<a href="https://colab.research.google.com/github/<YOUR_GITHUB_USERNAME>/CMPE297-Project/blob/main/notebooks/SupportPilot_End2End.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

This notebook is the **runnable, end-to-end record** of the project: it re-trains every model, evaluates it,
visualises all metrics and runs the multi-agent RAG workflow. All heavy logic lives in the `supportpilot`
Python package (`src/supportpilot/`) so that *the same code* runs in this notebook, in the command-line
pipeline and in the deployed Streamlit app — a core MLOps principle (no notebook-only code paths).

| | |
|---|---|
| **Runtime** | Colab → *Runtime ▸ Change runtime type ▸ T4 GPU* (free). Total ≈ 35–45 min. |
| **Cost** | < $1 – free Colab GPU, Fireworks pay-per-token LLMs (whole notebook ≈ $0.40), open-source libraries. |
| **Secrets** | `FIREWORKS_API_KEY` in Colab ▸ 🔑 Secrets. |

### Contents
1. Problem, inputs/outputs, key metrics
2. Setup
3. Data: acquisition, validation, EDA
4. Splitting & augmentation
5. Alternative 1 — TF-IDF + Logistic Regression baseline
6. Alternative 2 — zero-shot frontier LLM
7. Main model — fine-tuned DistilBERT (**why these choices**: loss, activation, normalisation, optimiser…)
8. Hyper-parameter tuning (Optuna)
9. Evaluation & metric visualisation
10. RAG + multi-agent workflow (multimodal)
11. Auto-evaluation: LLM-as-a-judge, retrieval metrics, ablations
12. Monitoring & drift
13. Deployment & MLOps summary
14. Results summary, failure analysis, conclusions
""")

md("""
## 1. Problem statement

Banks receive thousands of support messages a day. Most are repetitive (*"where is my card?"*, *"why was I charged?"*)
but must be routed correctly and answered **accurately** — an invented fee or timeline is worse than no answer.

**Goal:** an assistant that (1) understands the customer's intent, (2) retrieves the right help-centre article,
(3) writes a grounded answer, (4) checks its own answer, and (5) hands off to a human when unsure.

| | Description |
|---|---|
| **Input** | Free-text customer message (+ optional screenshot) |
| **Output** | Intent label (1 of 77) + confidence, grounded answer with cited sources, judge scores, escalation flag |
| **Classifier metrics** | macro-F1 (primary), accuracy, top-3 accuracy, ECE (calibration), log-loss, per-class F1 |
| **RAG metrics** | retrieval hit@k, MRR |
| **Agent metrics** | LLM-judge faithfulness / relevance / completeness (1–5), faithful-answer rate, escalation rate, latency, LLM calls/query |
""")

md("## 2. Setup")
code("""
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/<YOUR_GITHUB_USERNAME>/CMPE297-Project.git"   # <- update after pushing

if IN_COLAB:
    if not os.path.exists("CMPE297-Project"):
        subprocess.run(["git", "clone", REPO_URL], check=True)
    os.chdir("CMPE297-Project")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"], check=True)
    from google.colab import userdata
    try:
        os.environ["FIREWORKS_API_KEY"] = userdata.get("FIREWORKS_API_KEY")
    except Exception:
        print("No FIREWORKS_API_KEY secret found – LLM steps will use the offline mock provider.")
else:
    if os.path.basename(os.getcwd()) == "notebooks":
        os.chdir("..")
sys.path.insert(0, "src")
print("cwd:", os.getcwd())
""")
code("""
import json, pandas as pd, numpy as np, torch
from IPython.display import Image, display, Markdown
from supportpilot.config import load_config, set_seed

LLM_PROVIDER = "fireworks" if os.environ.get("FIREWORKS_API_KEY") else "mock"
cfg = load_config(overrides=[f"llm.provider={LLM_PROVIDER}"])
set_seed(cfg["project"]["seed"])
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)")
print("LLM provider:", LLM_PROVIDER)
if LLM_PROVIDER != "mock":
    from supportpilot.llm import check
    print(json.dumps(check(cfg), indent=2))   # verifies key + models, costs < $0.001

def show(name, width=900):
    path = f"reports/figures/{name}"
    if os.path.exists(path):
        display(Image(path, width=width))
    else:
        print("missing:", path)
""")

md("""
## 3. Data

**Dataset:** [Banking77](https://arxiv.org/abs/2003.04807) (Casanueva et al., 2020, PolyAI, CC-BY-4.0) —
13,083 real-style online-banking customer queries, each labelled with one of **77 fine-grained intents**.
Official split: 10,003 train / 3,080 test. We download the authors' original CSVs.

**Knowledge base:** `data/kb/help_center.yaml` — 77 help-centre articles (one per intent) that we wrote for a
**fictional** bank. All fees/limits are invented for the demo.

**Validation checks** (`supportpilot.data.validate`): schema, nulls, length bounds, number of labels = 77,
duplicates, class imbalance ratio. **Cleaning:** whitespace normalisation, length filter, de-duplication,
**train/test leakage removal** (exact-match texts present in test are dropped from train).
**Versioning:** `data/processed/manifest.json` stores the SHA-256 of every split, committed to git.
""")
code("""
from supportpilot.data import prepare, load_splits
summary = prepare(cfg)
print(json.dumps(summary["rows"], indent=2))
pd.DataFrame(summary["validation"])
""")
code("""
splits, labels = load_splits(cfg)
display(splits["train"].sample(8, random_state=1))
print(f"{len(labels)} intents")
""")
md("""
### Exploratory data analysis
* The class distribution is mildly imbalanced (≈35–160 examples per intent) → we report **macro-F1** so small
  intents count as much as large ones.
* Queries are short (median ≈ 10 words, 99th percentile < 40) → `max_length = 64` word-pieces loses nothing
  and keeps training fast.
""")
code("""
from supportpilot import visualize as viz
viz.class_distribution(splits["train"], "reports/figures/eda_class_distribution.png")
viz.text_length({k: splits[k] for k in ("train", "val", "test")}, "reports/figures/eda_text_length.png")
show("eda_class_distribution.png", 700); show("eda_text_length.png")
print(splits["train"]["text"].str.split().str.len().describe())
""")

md("""
## 4. Dataset split & augmentation

| Split | Source | Use |
|---|---|---|
| **train** | official train minus 10% | fitting |
| **val** | 10% of official train, **stratified by intent** | early stopping, model selection, Optuna |
| **test** | official test (untouched) | final reported numbers only |

The test set is never used for any decision (no tuning, no threshold choice) to keep the reported numbers unbiased.

**Augmentation (training split only)** — EDA-style (Wei & Zou, 2019): synonym replacement, random deletion,
random swap (p = 0.1 each), one synthetic copy per sentence. Rationale: only ~100 examples per class and many
near-duplicate intents; light lexical noise discourages memorising surface tokens. We **ablate** it
(models trained with and without `train_aug`) instead of assuming it helps.
""")
code("""
aug = splits["train_aug"]
display(aug[aug["is_augmented"]].head(8))
print(len(splits["train"]), "->", len(aug), "training rows after augmentation")
""")

md("""
## 5. Alternative 1 — TF-IDF + Logistic Regression

Word uni+bi-gram TF-IDF (sublinear TF) + multinomial logistic regression (C = 10). Trains in seconds on CPU,
interpretable, and doubles as the app's tiny offline fallback model. We train it with and without augmentation
and compute a learning curve.
""")
code("""
from supportpilot import baseline
b_aug = baseline.run(cfg)
b_noaug = baseline.run(cfg, use_augmented=False)
pd.DataFrame({"baseline (aug)": b_aug["test"], "baseline (no aug)": b_noaug["test"]}).round(4)
""")

md("""
## 6. Alternative 2 — zero-shot frontier LLM

Can a frontier open-weight LLM (served by Fireworks) classify intents with **no training**?
We give it the 77 label names and ask for JSON. Run on a 300-query test sample (≈ $0.10;
responses are cached on disk, so re-running costs nothing).
""")
code("""
from supportpilot import zeroshot
z = zeroshot.run(cfg)
z["test"]
""")

md("""
## 7. Main model — fine-tuned DistilBERT

### Why these choices
| Choice | What we used | Why |
|---|---|---|
| **Architecture** | `distilbert-base-uncased` (66M params) + linear classification head | Knowledge-distilled BERT: ~97% of BERT-base accuracy, 40% smaller, 60% faster (Sanh et al., 2019). Fits a free T4 and serves on a CPU-only Streamlit Cloud instance; CPU inference ≈ 10–20 ms. |
| **Alternatives considered** | BERT-base, RoBERTa-base, sentence-embedding + LR, LLM zero-shot | BERT/RoBERTa: ~1 pt better on Banking77 in the literature but 2× slower/larger. LLM zero-shot: no training but expensive per query and weaker on fine-grained labels (see §6). |
| **Loss function** | Cross-entropy with **label smoothing ε = 0.1** | Standard for single-label multi-class. Smoothing reduces over-confidence, giving better-calibrated probabilities — important because the agent escalates when confidence is low. |
| **Output activation** | Softmax over 77 logits | Produces a probability distribution (mutually exclusive intents). |
| **Hidden activation** | GELU (inside the pretrained transformer) | Fixed by pre-training; smooth non-linearity standard in BERT-family models. |
| **Normalisation** | LayerNorm (pretrained) + WordPiece lower-casing; minimal text cleaning | LayerNorm stabilises training of deep transformers; we keep punctuation because "?" carries intent signal. |
| **Optimiser** | AdamW, lr 5e-5, weight decay 0.01 | AdamW decouples weight decay from the adaptive update — the standard for fine-tuning transformers. |
| **LR schedule** | Linear warm-up (10% of steps) then linear decay | Warm-up avoids destroying pretrained weights with large early updates. |
| **Regularisation** | Dropout 0.1 (pretrained default), early stopping (patience 2) on **val macro-F1** | Small dataset → over-fitting risk; we select the checkpoint by the metric we report. |
| **Batch size / epochs** | 32 / up to 4 | Fits T4 memory; Banking77 converges in 3–4 epochs. Tuned in §8. |
| **Max sequence length** | 64 word-pieces | >99% of queries are shorter (§3) – longer adds compute with no information. |
| **Precision** | fp16 mixed precision on GPU | ~2× faster on T4 with no accuracy loss. |
| **Class imbalance** | No re-weighting | Imbalance ratio is mild (~4.5×); macro-F1 is monitored to catch weak classes. |

Training curves are written to **TensorBoard** (`reports/tensorboard/distilbert`) and the run, parameters,
metrics and model are logged to **MLflow** (model registry: `supportpilot-intent-distilbert`).
""")
code("""
from supportpilot import train
USE_TUNED = os.path.exists("reports/metrics/tuning.json")   # set True after running §8 to retrain with best params
if USE_TUNED:
    from supportpilot.tune import best_params
    cfg["transformer"].update(best_params(cfg)); print("tuned params:", best_params(cfg))
d = train.run(cfg)
pd.DataFrame({"val": d["val"], "test": d["test"]}).round(4)
""")
code("""
# Ablation: same model without augmentation (≈ 8 min on T4). Skip if short on time.
RUN_NOAUG_ABLATION = True
if RUN_NOAUG_ABLATION:
    d_noaug = train.run(cfg, use_augmented=False)
""")
code("""
%load_ext tensorboard
%tensorboard --logdir reports/tensorboard
""")

md("""
## 8. Hyper-parameter tuning (Optuna)

TPE sampler, 8 trials, each trained for 2 epochs on a 3,000-example stratified subset, objective = **val macro-F1**.
Search space: learning rate [1e-5, 1e-4] (log), batch size {16, 32, 64}, weight decay [0, 0.1], label smoothing [0, 0.2].
After the sweep, re-run §7 — it picks up `reports/metrics/tuning.json` automatically.
""")
code("""
from supportpilot import tune
t = tune.run(cfg)
pd.DataFrame(t["trials"]).sort_values("value", ascending=False).round(5)
""")

md("""
## 9. Evaluation & metric visualisation

All numbers below are on the **held-out test set** (3,080 queries).
""")
code("""
from supportpilot import evaluate
table = evaluate.run(cfg)
table[["model", "accuracy", "macro_f1", "weighted_f1", "top3_accuracy", "ece", "log_loss"]].round(4)
""")
code("show('model_comparison.png'); show('ablation_augmentation.png', 650)")
md("**Training dynamics** — train/val loss, val macro-F1 per epoch and the warm-up/decay LR schedule.")
code("show('training_curves.png', 1100)")
md("**Learning curve (baseline)** — how much would more labelled data help?")
code("show('learning_curve_baseline.png', 550)")
md("**Per-intent F1** — which intents are hard? (red = F1 < 0.8)")
code("show('per_class_f1_distilbert.png', 700)")
md("**Confusion matrix** (row-normalised) and the most frequent confusions.")
code("show('confusion_distilbert.png', 1000); show('top_confusions_distilbert.png')")
md("**Precision–recall curves** — micro-average and the 5 hardest intents.")
code("show('pr_curves_distilbert.png', 700)")
md("""
**Calibration** — is the confidence trustworthy? (ECE = expected calibration error.)
**Selective prediction** — accuracy on auto-handled queries vs. coverage as the escalation threshold increases.
This plot is how we chose `agents.escalate_below_confidence` (on the *validation* set in practice).
""")
code("show('reliability_distilbert.png', 1000); show('selective_prediction_distilbert.png', 650)")
md("**t-SNE of the fine-tuned [CLS] embeddings** — intents form tight clusters; overlapping clusters match the confusion pairs.")
code("show('tsne_distilbert.png', 800)")
md("**Hyper-parameter search**")
code("show('tuning_history.png', 1000)")
md("### Error analysis — highest-confidence mistakes")
code("pd.read_csv('reports/metrics/errors_distilbert.csv').head(15)")

md("""
## 10. RAG + multi-agent workflow (multimodal)

```
text (+ screenshot) ─► VisionAgent ─► IntentAgent ─► RetrieverAgent ─► ResponderAgent ─► JudgeAgent ─► Policy
                       (LLM vision)   (DistilBERT)   (MiniLM + intent   (GLM-5.3-Flash,   (MiniMax-M3.1,   (regenerate /
                                                      boost, top-3)      grounded+cited)   1–5 scores)      escalate)
```
* **Retrieval:** `all-MiniLM-L6-v2` sentence embeddings, cosine similarity, paragraph chunks, one chunk per article,
  +0.25 score boost for the article of the predicted intent (hybrid "intent-aware" retrieval).
* **LLMs:** served by Fireworks AI (OpenAI-compatible API); models are set per role in `configs/config.yaml`.
* **Responder:** strict system prompt — answer only from the articles, cite titles, never invent fees, never ask for PINs.
* **Judge:** a *different* model from the responder (reduces self-preference bias, Zheng et al., 2023), temperature 0, JSON output.
* **Policy:** regenerate once with the judge's feedback if faithfulness < 3; escalate to a human if classifier confidence < 0.40 or the answer is still unfaithful.
* **AgentOps:** every step is a traced span (latency, tokens, cache hits) → `logs/traces.jsonl`.
""")
code("""
from supportpilot.agents import SupportPilot
pilot = SupportPilot(cfg)
for q in ["My card still hasn't arrived and it's been 9 days",
          "I was charged a fee for taking out cash, why?",
          "can I get a mortgage with you?"]:
    r = pilot.answer(q)
    display(Markdown(f"**Q:** {q}  \\n**Intent:** `{r.intent}` ({r.confidence:.2f}) · **escalated:** {r.escalated} · "
                     f"**judge:** {r.scores}  \\n**Sources:** {[s['title'] for s in r.sources]}\\n\\n{r.answer}"))
    display(pd.DataFrame(r.spans)[["name", "latency_ms"]].T)
""")

md("""
## 11. Auto-evaluation of the RAG / agent system

1. **Retrieval** (whole-test-set sample, no LLM): hit@k and MRR, semantic-only vs intent-boosted.
2. **End-to-end** (30 queries × 2 variants): LLM-as-a-judge faithfulness, relevance, completeness;
   faithful-answer rate; escalation & regeneration rates; latency per agent; LLM calls/query.
   **Ablation:** full RAG pipeline vs. the same LLM without retrieval.
""")
code("""
from supportpilot import rag_eval
re_ = rag_eval.run(cfg)
display(pd.DataFrame(re_["retrieval"]).T.round(4))
if "agent" in re_: display(pd.DataFrame(re_["agent"]).T.round(3))
""")
code("""
show('rag_retrieval_hit_at_k.png', 550); show('rag_judge_scores.png', 1100)
show('rag_ablation_faithfulness.png', 550); show('rag_latency_breakdown.png', 650)
""")
code("pd.read_csv('reports/metrics/rag_eval_per_query.csv')[['variant','query','pred_intent','faithfulness','relevance','judge_reasoning']].head(10)")

md("""
## 12. Monitoring & drift

We simulate production traffic (held-out queries + 20% out-of-domain questions such as *"can I get a mortgage?"*)
and compare it with the reference window (test-set predictions): KS test on confidence, PSI on query length,
Jensen–Shannon distance on predicted intents, low-confidence and escalation rates. Low-confidence production
queries are exported for relabelling (**active-learning loop** → retrain).
""")
code("""
from supportpilot import monitoring
monitoring.simulate(cfg, n=300)
rep = monitoring.report(cfg)
display(Image("reports/monitoring/drift_panel.png", width=1100))
""")

md("""
## 13. Deployment & MLOps summary

| Lifecycle stage | Implementation (all free tier) |
|---|---|
| Data versioning & validation | `supportpilot data` → SHA-256 manifest in git, schema/content checks |
| Experiment tracking & registry | MLflow (local SQLite or DagsHub), registered models `supportpilot-baseline`, `supportpilot-intent-distilbert` |
| Dashboards | TensorBoard (training + evaluation figures), MLflow UI, Streamlit metrics tabs |
| Testing | ruff + pytest (mock LLM, offline) |
| Pipeline | `make pipeline`: data → baselines → train → zero-shot → evaluate → RAG auto-eval → monitor → gate; deploy only after the gate passes |
| Model registry & serving | `supportpilot hub-upload`: gated release to the Hugging Face Hub (model card, tag); Streamlit Community Cloud serves the pinned revision |
| Monitoring | Prediction logs (app `logs/traces.jsonl`), drift report, live judge scores |
| AgentOps | Per-step traces, token/latency metering, response cache, rate limiting, judge-gated regeneration and escalation |

Run the quality gate (the same check we run before every deploy):
""")
code("!python -m supportpilot gate")

md("""
## 14. Results summary & conclusions

> Fill in after the final run (numbers come from `reports/metrics/*.json`).

| Model | Test accuracy | Test macro-F1 | ECE |
|---|---|---|---|
| TF-IDF + LR | … | … | … |
| Zero-shot LLM (n=300) | … | … | – |
| DistilBERT fine-tuned | … | … | … |

| RAG variant | Faithfulness | Relevance | Escalation rate |
|---|---|---|---|
| LLM only | … | … | … |
| RAG + agents | … | … | … |

**Failure modes observed:** (e.g. confusions between `card_arrival` and `card_delivery_estimate`; out-of-domain
questions; multi-intent messages) …

**Future work:** active learning from low-confidence production queries; multi-intent detection; streaming responses;
Amazon Bedrock (Knowledge Bases + Guardrails) for a managed production version.
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}}
out = Path(__file__).with_name("SupportPilot_End2End.ipynb")
nbf.write(nb, out)
print("wrote", out)
