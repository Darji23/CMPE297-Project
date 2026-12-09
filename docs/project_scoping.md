# Project scoping & design document

*(ML Engineering in Action, ch. 3–4: planning, scoping, communication. Fill in / adjust in your own words.)*

## 1. Business problem
A digital bank's support team receives a high volume of repetitive questions. Customers wait for answers;
agents spend time on questions already answered in the help centre. **Wrong** automated answers (invented fees,
wrong timelines) create complaints and regulatory risk.

## 2. Objective & success criteria
| Objective | Metric | Target |
|---|---|---|
| Route each message to the correct intent | test macro-F1 | ≥ 0.90 |
| Retrieve the right help article | hit@3 | ≥ 0.90 |
| Answer only with verified information | LLM-judge faithfulness (1–5) | ≥ 4.0 mean |
| Hand off when unsure | accuracy on auto-handled queries at the chosen threshold | ≥ 0.97 |
| Be cheap | LLM + infra cost | < $1 total (Fireworks credits; everything else free tier) |
| Be fast | end-to-end latency | < 5 s per answer |

## 3. Scope
**In:** English text queries about 77 everyday banking intents; optional screenshot; one fictional bank's help centre.
**Out:** account actions (payments, freezes), authentication, multi-turn memory, languages other than English.

## 4. Approach & alternatives considered
| Option | Pros | Cons | Decision |
|---|---|---|---|
| Rules / keywords | simple | brittle, 77 classes | rejected |
| TF-IDF + LR | fast, cheap | weaker semantics | **baseline** |
| Zero-shot LLM classification | no training | per-query cost, rate limits, weaker on fine-grained labels | **compared** |
| Fine-tuned DistilBERT | accurate, ~15 ms CPU | needs GPU to train | **chosen** classifier |
| LLM answer without retrieval | simple | hallucinated policies | **ablation** |
| RAG + judge + escalation | grounded, self-checking | more calls | **chosen** |
| Amazon Bedrock (KB + Agents + Guardrails) | fully managed LLMOps | not free | documented as production path |

## 5. Risks & mitigations
| Risk | Mitigation |
|---|---|
| Hallucinated fees/policies | strict grounded prompt, judge-gated regeneration, escalation |
| LLM spend | per-call cost metering, response cache, hard budget cap (`llm.budget_usd`), cheap serverless models |
| Over-confident classifier | label smoothing, calibration (ECE) monitoring, confidence threshold |
| Data drift / new intents | drift report, low-confidence export → relabel → retrain |
| Sensitive data in prompts | prompt forbids asking for PINs/codes; vision prompt does not repeat card numbers; fictional bank |
| Plagiarism | all code and text written by the team |

## 6. Timeline (2 people)
| Week | Abhishek Darji | Aniket Anil Naik |
|---|---|---|
| 1 | data pipeline, EDA, baselines | knowledge base, retriever, LLM client |
| 2 | DistilBERT fine-tuning, Optuna, metric visualisations | agents, LLM-judge, RAG evaluation, Streamlit app |
| 3 | notebook documentation, report (methods/results) | Hugging Face + Streamlit Cloud deployment, tests, monitoring |
| 3 | **together:** slide deck, 15-min video, final README |
