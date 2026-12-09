# How SupportPilot works

```
 Customer message (+ optional screenshot)
        │
        ▼
 ┌──────────────┐  image → text (LLM vision, optional)
 │ VisionAgent  │
 └──────┬───────┘
        ▼
 ┌──────────────┐  77-way intent + confidence
 │ IntentAgent  │  fine-tuned DistilBERT  (released on the Hugging Face Hub)
 └──────┬───────┘
        ▼
 ┌──────────────┐  top-3 help articles, MiniLM embeddings
 │RetrieverAgent│  + boost for the predicted intent's article
 └──────┬───────┘
        ▼
 ┌──────────────┐  grounded answer with citations
 │ResponderAgent│  GLM-5.3-Flash (Fireworks)        
 └──────┬───────┘
        ▼
 ┌──────────────┐  faithfulness / relevance / completeness (1-5)
 │  JudgeAgent  │  MiniMax-M3.1-Flash (different family = less self-bias)
 └──────┬───────┘
        ▼
 ┌──────────────┐  regenerate once if unfaithful;
 │    Policy    │  escalate to a human if confidence < 0.40 or still unfaithful
 └──────────────┘
```

## MLOps lifecycle

```
 Banking77 CSVs ─► data (validate · clean · de-leak · split · augment · SHA-256 manifest)
                     │
                     ├─► baseline (TF-IDF+LR) ─┐
                     ├─► zero-shot LLM ────────┤
                     └─► Optuna ─► DistilBERT ─┤──► evaluate (figures, TensorBoard, MLflow)
                                               │
                     RAG + agents ─► rag-eval (LLM-as-judge, hit@k, ablations)
                                               │
                                    quality gate ──► release to Hugging Face Hub (tagged) ──► Streamlit Cloud app
                                                              │
                                    monitor (drift, escalation, live judge) ◄── production logs
                                               │
                                    low-confidence queries ─► relabel ─► retrain  (active learning loop)
```

Near-zero cost: Colab T4 for training, Fireworks pay-per-token LLMs (< $1 total), pytest + quality gate for testing,
MLflow + TensorBoard locally, Hugging Face Hub as the model registry, Streamlit Community Cloud for the public app.
