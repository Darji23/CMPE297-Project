# MLOps artefact checklist

Maps the practices from *Machine Learning Engineering in Action* (Ben Wilson, Manning) and the
Made-With-ML MLOps course to concrete artefacts in this repository.

| Practice | Book chapter / MWML lesson | Where in this repo |
|---|---|---|
| Problem scoping, success metrics, risks | ch. 3–4 Planning & scoping, communication | `docs/project_scoping.md` |
| Research & alternatives | ch. 5 Experimentation: planning & researching | notebook §5–7, `docs/project_scoping.md` §4 |
| Testing & evaluating prototypes | ch. 6 Experimentation: testing & evaluating | `baseline.py`, `zeroshot.py`, `evaluate.py`, ablations |
| Prototype → MVP, MLflow tracking | ch. 7–8 Moving to MVP, finalising with MLflow | `tracking.py`, `mlflow.db`, registered models |
| Modular code, no notebook-only logic | ch. 9 Modularity for ML | `src/supportpilot/*` package, notebook only calls it |
| Coding standards | ch. 10 Standards of coding | ruff config in `pyproject.toml`, type hints, docstrings |
| Model measurement | ch. 11 Model measurement | `metrics.py` (macro-F1, top-3, ECE, log-loss), `visualize.py`, `reports/figures` |
| Holding on to gains: drift & retraining | ch. 12 Holding on to your gains | `monitoring.py`, `reports/monitoring/`, low-confidence export → retrain |
| Production code | ch. 14 Writing production code | `classifier.py` (one interface over local / Hub / baseline backends, automatic fallback), `hub.py` (gated release) |
| Quality & acceptance testing | ch. 15 Quality & acceptance testing | `tests/` (data, metrics, RAG, agents, pipeline), quality gate `supportpilot gate` |
| Production infrastructure: artefact mgmt, serving | ch. 16 Production infrastructure | Hugging Face Hub as versioned model registry (commit + tag + model card per release), MLflow registry for experiments, Streamlit Community Cloud serving a pinned model revision |
| Data validation & versioning | MWML: Data, Versioning | `data.py` validation + SHA-256 `manifest.json` |
| Experiment tracking | MWML: Experiment tracking | MLflow runs per stage, params/metrics/artefacts |
| Hyper-parameter tuning | MWML: Tuning | `tune.py` (Optuna TPE) + `tuning_history.png` |
| Evaluation (slices, calibration) | MWML: Evaluation | per-class F1, confusion pairs, reliability, selective prediction |
| Serving | MWML: Serving | Streamlit Cloud app loading the tagged Hub model (`INTENT_SOURCE=hub`) |
| Testing code/data/models | MWML: Testing | `tests/*` (pytest), `make lint test` |
| Pipeline automation & release gating | MWML: CI/CD | `make pipeline` (all stages in order), `supportpilot hub-upload` refuses to release when `gate` fails |
| Monitoring | MWML: Monitoring | `monitoring.py`, per-request traces in `logs/traces.jsonl`, drift report |
| Reproducibility | MWML: Reproducibility | single `configs/config.yaml`, seeds, `requirements*.txt`, Dockerfile |
| Documentation | MWML: Documentation | README, model card, data card, notebook |

## LLMOps / AgentOps additions
| Practice | Where |
|---|---|
| Prompt versioning | prompts are constants in `agents.py`, versioned in git |
| Offline auto-evaluation | `rag_eval.py` – LLM-as-a-judge, hit@k, MRR, ablations |
| Online evaluation | judge runs on every live request; scores logged in traces |
| Guardrails | grounded prompt, judge-gated regeneration, escalation policy, no-PII prompt rules |
| Tracing | per-agent spans with latency/tokens → `logs/traces.jsonl`, app "Agent trace" panel |
| Cost control | response cache, per-call USD metering, hard `budget_usd` cap, rate limiter, `llm-check` before spending |
| Provider portability | any OpenAI-compatible endpoint (Fireworks default; GitHub Models, Gemini, Groq, mock) |
