# SupportPilot 💬 — Multi-Agent RAG Assistant for Banking Customer Support

**CMPE 297 Final Project** · **Team:** Abhishek Darji · Aniket Anil Naik

SupportPilot answers banking-support questions for a **fictional bank**. It works in several steps, each handled by its own agent:
1. **classifies** the customer's intent (1 of 77) with a fine-tuned **DistilBERT**,
2. **retrieves** the right help-centre articles (**RAG**),
3. **answers** with a frontier open-weight LLM served by **Fireworks AI** (GLM-5.3-Flash),
4. **checks its own answer** with an **LLM-as-a-judge** from a different model family (MiniMax-M3.1-Flash), and
5. **escalates to a human** when unsure.

It also accepts screenshots (multimodal). The full MLOps lifecycle runs on free tiers plus less than $1 of Fireworks credits: data versioning, MLflow, TensorBoard, Optuna, automated tests with a quality gate, gated model releases to the Hugging Face Hub, a public Streamlit Cloud deployment and drift monitoring.

| Deliverable | Link |
|---|---|
| 🚀 Live demo app | https://cmpe297-project-kt6kuyubzr9ffrkxjdvaac.streamlit.app/ |
| 🤗 Model card (Hugging Face Hub) | https://huggingface.co/AbhishekDarji/supportpilot-intent-distilbert |
| 🎬 15-min presentation video | `<VIDEO_LINK>` |
| 📊 Slide deck | [Click Here]([presentation/SupportPilot_Presentation.pptx](https://docs.google.com/presentation/d/1g-sTJE9G-icS4ZiWdECdw3jbOJzco9jr/edit?usp=sharing&ouid=112596860923378988724&rtpof=true&sd=true)) |
| 📝 Report | [docs/report/REPORT.md](docs/report/REPORT.md) |

---

## 1. Problem, inputs, outputs, metrics

| | |
|---|---|
| **Input** | Customer message (text) + optional screenshot |
| **Output** | Intent + confidence, grounded answer with cited articles, judge scores, escalation flag, agent trace |
| **Classifier metrics** | **macro-F1** (primary), accuracy, top-3 accuracy, ECE (calibration), log-loss, per-class F1 |
| **RAG metrics** | hit@k, MRR |
| **Agent metrics** | judge faithfulness / relevance / completeness (1–5), faithful-answer rate, escalation rate, latency, LLM calls per query |

## 2. Architecture

```
text (+ image) ─► VisionAgent ─► IntentAgent ─► RetrieverAgent ─► ResponderAgent ─► JudgeAgent ─► Policy
                  (LLM vision)    (DistilBERT)   (MiniLM + intent   (GLM-5.3-Flash,   (MiniMax-M3.1,  (regenerate /
                                                  boost, top-3)      grounded)         1–5 scores)     escalate)
```
Details: [docs/architecture.md](docs/architecture.md)

## 3. Results

All numbers come from `reports/metrics/`. Classifier results are on the held-out Banking77 test set (3,079 queries after de-duplication).

**Intent classification**

| Model | Accuracy | Macro-F1 | Top-3 acc. | ECE ↓ |
|---|---|---|---|---|
| TF-IDF + LR (no augmentation) | 0.890 | 0.890 | 0.968 | 0.172 |
| TF-IDF + LR | 0.892 | 0.892 | 0.967 | 0.120 |
| Zero-shot LLM, GLM-5.3-Flash (n = 300) | 0.810 | 0.760 | – | – |
| DistilBERT (no augmentation) | 0.923 | 0.923 | 0.980 | 0.098 |
| **DistilBERT fine-tuned** | **0.932** | **0.932** | **0.982** | **0.063** |

- Fine-tuning beats the TF-IDF baseline by **+4.1 macro-F1 points** and zero-shot prompting by **+17 points**.
- EDA augmentation helps both model families. For DistilBERT it adds +0.9 macro-F1 and lowers ECE from 0.098 to 0.063, so its confidence is better calibrated.
- The Optuna sweep (8 trials) picked a learning rate of 6.8e-5, batch size 16, weight decay 0.03 and label smoothing 0.10.

**Retrieval (RAG)**

| Retriever | Hit@3 | MRR |
|---|---|---|
| Semantic only (MiniLM) | 0.839 | 0.740 |
| **Intent-boosted** | **0.965** | **0.943** |

**End-to-end agent, LLM-as-a-judge** (60 test queries; judge: MiniMax-M3.1-Flash; scores 1–5)

| Variant | Faithfulness | Relevance | Completeness | Faithful-answer rate (≥ 4) | Escalation rate |
|---|---|---|---|---|---|
| LLM only (no RAG) | 2.37 | 4.18 | 3.05 | 5 % | 58 % |
| **RAG + agents** | **4.98** | **4.93** | **4.57** | **100 %** | **2 %** |

Without retrieval the LLM gives relevant-sounding answers but invents fees and timelines (faithfulness 2.37). Grounding it in the help-centre articles raises faithfulness to 4.98. Intent accuracy inside the agent pipeline was 95 %.

**Monitoring.** We replayed 300 simulated production requests, 20 % of them out-of-domain. The drift report correctly raised two alerts:
- confidence drift (KS p < 0.01)
- the low-confidence rate rising from 1.9 % to 12 %

The low-confidence queries are exported for relabelling.

**Cost.** All LLM calls together cost **$0.09** of Fireworks credits (zero-shot: $0.04). Cached re-runs cost $0.

All figures are in [reports/figures/](reports/figures/). Dashboards: `make tensorboard`, `make mlflow`, and the app's *Model metrics* tab.

---

## 4. How to run it (step by step)

**Cost:** about $0.09 of Fireworks credits for all LLM calls in our full run (zero-shot ≈ $0.04); everything else uses free tiers. Spending is metered per call and capped by `llm.budget_usd` (default $3) in [configs/config.yaml](configs/config.yaml); `python -m supportpilot llm-check` shows the total so far.

### 4.0 Prerequisites
- Python 3.10–3.13, git
- A **Fireworks AI API key** (https://fireworks.ai/account/api-keys).
- For deployment only: free accounts on **Hugging Face** (huggingface.co) and **Streamlit Community Cloud** (share.streamlit.io), and this repo pushed to GitHub.

### 4.1 Local setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
cp .env.example .env   # then paste your FIREWORKS_API_KEY into .env
pytest                  # offline tests with a mock LLM, about 1 minute
python -m supportpilot llm-check   # confirms the key and that each model exists (< $0.001)
```

### 4.2 Run the pipeline
| Step | Command | Where | Time |
|---|---|---|---|
| Data | `python -m supportpilot data` | laptop | < 1 min |
| Baselines | `make baseline` | laptop | 1–2 min |
| Zero-shot LLM | `python -m supportpilot zeroshot` | laptop | about 5 min (300 calls, ≈ $0.10) |
| Hyperparameter sweep | `python -m supportpilot tune` | **Colab T4** | about 15 min |
| Fine-tune DistilBERT | `python -m supportpilot train --use-best-params` and `python -m supportpilot train --no-aug` | **Colab T4** | about 10 min each |
| Evaluate and plot | `python -m supportpilot evaluate` | anywhere | 1–2 min |
| RAG/agent auto-eval | `python -m supportpilot rag-eval` | laptop | about 10 min (≈ 300 calls, ≈ $0.25) |
| Monitoring | `make simulate monitor` | laptop | < 1 min |
| Quality gate | `python -m supportpilot gate` | anywhere | seconds |

The easiest path is to run **the whole notebook in Colab** with a T4 GPU and your `FIREWORKS_API_KEY` stored under Colab ▸ Secrets. Then download `models/intent_classifier/` and `reports/` back into the repo.

**Models:** set per role (responder / judge / vision) under `providers.fireworks` in [configs/config.yaml](configs/config.yaml). If `llm-check` reports a model as unavailable (Fireworks retires models over time), it prints currently listed alternatives; paste one in and add its price. Every response is cached in `.cache/llm/`, so re-runs are free. Switching to another provider (GitHub Models, Gemini, Groq) is one line: `llm.provider`.

### 4.3 Demo app (local)
```bash
python -m streamlit run app/streamlit_app.py
```
(`python -m` makes sure the venv's Streamlit is used, not a globally installed one.)

### 4.4 Deployment: Hugging Face Hub + Streamlit Community Cloud ($0)

```
models/intent_classifier ──hub-upload (gated)──► Hugging Face Hub  (model registry: versioned commits, tags, model card)
                                                        │
GitHub repo ──────────────────────────────► Streamlit Community Cloud  (public app; downloads the tagged model at startup)
```

**Step 1 – release the model to the Hugging Face Hub.** Create a free account at huggingface.co, then go to Settings ▸ Access Tokens and create a token with **Write** permission.
```bash
hf auth login
python -m supportpilot hub-upload --repo <hf-username>/supportpilot-intent-distilbert
```
`hub-upload` first runs the quality gate and refuses to release if any metric is below its threshold. It then:
- writes a model card with the test metrics, hyperparameters, data hash and git commit;
- uploads the model as one Hub commit;
- tags it `v<date-time>`;
- records the release in `reports/metrics/releases.json`.

To test the released model locally:
```bash
INTENT_SOURCE=hub HF_MODEL_ID=<hf-username>/supportpilot-intent-distilbert python -m supportpilot ask "my card has not arrived"
```

**Step 2 – deploy the app on Streamlit Community Cloud.**
1. Push this repo to GitHub (public).
2. On share.streamlit.io, choose **Create app** ▸ *Deploy a public app from GitHub*, select the repo and branch `main`, and set the main file to `app/streamlit_app.py`.
3. Under **Advanced settings**, set Python to 3.11. Then add these **Secrets**:
   ```toml
   FIREWORKS_API_KEY = "..."
   INTENT_SOURCE = "hub"
   HF_MODEL_ID = "<hf-username>/supportpilot-intent-distilbert"
   HF_MODEL_REVISION = "<tag printed by hub-upload>"   # optional: pins the exact release
   ```
4. Click **Deploy**. The first start takes a few minutes while it installs PyTorch and downloads the model. The sidebar then shows `Intent classifier backend: distilbert (Hugging Face Hub)`.

**Releasing a new model version:** retrain, run `hub-upload` again, then change `HF_MODEL_REVISION` in the app's secrets to the new tag. To roll back, set it to the previous tag.

*Optional alternative:* `aws/` contains a Dockerfile and scripts that deploy the same classifier as an AWS Lambda API (S3 + ECR + Lambda). We don't use it for our deployment; it is kept as a documented production alternative.

### 4.5 Tests and quality gate
- `make lint test` runs ruff and the offline test suite (mock LLM, no API key needed).
- `python -m supportpilot gate` checks the saved metrics against the thresholds in `configs/config.yaml` (classifier macro-F1, retrieval hit@3, judge faithfulness) and exits with an error if any is below its threshold. `hub-upload` runs it automatically before every release.
- `make pipeline` runs every stage in order: data → baselines → train → zero-shot → evaluate → RAG eval → simulate → monitor → gate.

---

## 5. Repository structure
```
├── app/streamlit_app.py        demo app (chat, agent trace, metrics, monitoring tabs)
├── aws/                        optional: AWS Lambda serving alternative (not used for our deployment)
├── configs/config.yaml         single source of truth for all hyperparameters
├── data/kb/help_center.yaml    77 help-centre articles (fictional bank)
├── data/processed/             versioned splits + manifest.json (SHA-256)
├── docs/                       scoping, architecture, data/model cards, MLOps checklist, report
├── models/baseline/            TF-IDF model (committed; DistilBERT kept out of git)
├── notebooks/                  end-to-end Colab notebook (+ generator script)
├── presentation/               slide deck + video link
├── reports/                    figures, metrics, TensorBoard logs, monitoring
├── src/supportpilot/           the package: data, augment, baseline, train, tune, evaluate,
│                               visualize, metrics, llm, rag, agents, classifier, rag_eval,
│                               monitoring, tracking, hub, cli
├── tests/                      unit + offline end-to-end tests (mock LLM)
```

## 6. Tech stack and cost
| Layer | Tool | Cost |
|---|---|---|
| LLMs | Fireworks AI serverless (GLM-5.3-Flash responder + vision, MiniMax-M3.1-Flash judge); GitHub Models / Gemini / Groq interchangeable | < $1 |
| Training | Hugging Face Transformers on a Colab T4 | $0 |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | $0 |
| Tracking | MLflow (SQLite or DagsHub), TensorBoard, Optuna | $0 |
| Testing | pytest + ruff + metric quality gate | $0 |
| Model registry & serving | Hugging Face Hub (versioned, tagged releases) + Streamlit Community Cloud | $0 |

## 7. Team
| Member | Main contributions |
|---|---|
| Abhishek Darji | data pipeline, EDA, baselines, DistilBERT fine-tuning, Optuna, metric visualisations, notebook |
| Aniket Anil Naik | knowledge base, RAG, multi-agent workflow, LLM-judge evaluation, Streamlit app, Hugging Face + Streamlit Cloud deployment, tests, monitoring |

Full breakdown: [docs/contributions.md](docs/contributions.md)

*Banking77 © PolyAI, CC-BY-4.0. "SupportPilot Demo Bank" and all its policies are fictional.*
