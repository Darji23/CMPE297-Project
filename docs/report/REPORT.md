# SupportPilot: A Self-Evaluating Multi-Agent RAG Assistant for Banking Customer Support

**Abhishek Darji, Aniket Anil Naik** — CMPE 297, San José State University

> Draft skeleton. Replace every `[…]` with your final numbers and rewrite the text in your own words before submitting.

## Abstract (≤ 300 words)
Customer-support assistants must both understand what a customer wants and answer without inventing policies.
We present SupportPilot, a multi-step, multi-agent system that combines a fine-tuned intent classifier with
retrieval-augmented generation (RAG) and automatic answer evaluation. A DistilBERT model fine-tuned on the
Banking77 dataset (77 intents) routes each message; an intent-aware retriever selects help-centre articles
from a knowledge base for a fictional bank; a frontier open-weight LLM served by Fireworks AI writes a grounded,
cited answer; and a second LLM acting as a judge scores faithfulness, relevance and completeness, triggering
regeneration or escalation to a human when needed. An optional vision step turns screenshots into text.
We compare the fine-tuned classifier against a TF-IDF baseline and zero-shot LLM classification, tune it
with Optuna and analyse calibration to choose the escalation threshold. The fine-tuned model reaches […] macro-F1
on the held-out test set versus […] for TF-IDF and […] for zero-shot. Intent-aware retrieval achieves hit@3 of
[…], and RAG raises judged faithfulness from […] to […] compared with the same LLM without retrieval. The whole
lifecycle — data validation and versioning, experiment tracking, automated tests with a metric quality gate, gated model
releases to the Hugging Face Hub, a public Streamlit deployment and drift monitoring — runs on free tiers plus under one dollar of LLM credits.

## 1. Introduction
[Problem; why accuracy *and* faithfulness matter in banking; why a single LLM prompt is not enough
(cost, hallucination, no confidence signal); our contributions as a bullet list; summary of results.]

## 2. Related work
* **Intent detection.** Banking77 was introduced by Casanueva et al. (2020) with dual sentence encoders (USE, ConveRT);
  fine-tuned BERT-family models are the standard strong baseline (Devlin et al., 2019). DistilBERT (Sanh et al., 2019)
  distils BERT into a smaller, faster model. [Compare to reported Banking77 accuracies.]
* **Data augmentation for text.** EDA (Wei & Zou, 2019) shows simple lexical operations help small datasets.
* **Retrieval-augmented generation.** Lewis et al. (2020) combine a retriever with a generator to ground outputs;
  Sentence-BERT (Reimers & Gurevych, 2019) provides efficient sentence embeddings used for dense retrieval.
* **LLM-as-a-judge and RAG evaluation.** Zheng et al. (2023) study LLM judges and their biases (e.g. self-preference);
  RAGAS (Es et al., 2023) defines faithfulness/relevance metrics for RAG without references.
* **Calibration & selective prediction.** Guo et al. (2017) show modern networks are over-confident; label smoothing
  (Müller et al., 2019) improves calibration; abstaining below a confidence threshold trades coverage for accuracy.
* **Hyper-parameter optimisation.** Optuna (Akiba et al., 2019) with the TPE sampler.
* **How we differ:** [we combine a cheap specialised classifier with an LLM, use the classifier both for routing and
  for retrieval boosting, and gate answers with an independent judge – all on free infrastructure.]

## 3. Data
[Banking77 statistics, our split table, cleaning and leakage removal, augmentation, knowledge base construction.
Include `eda_class_distribution.png` and `eda_text_length.png`. See `docs/data_card.md`.]

## 4. Methods
4.1 System architecture (figure from `docs/architecture.md`).
4.2 Intent classifier: baselines, DistilBERT, design choices table (loss, activation, normalisation, optimiser,
schedule, regularisation), Optuna search space.
4.3 Retrieval: chunking, embeddings, intent boost.
4.4 Agents & policy: prompts, judge, regeneration, escalation threshold choice.
4.5 Multimodal input: vision step.
4.6 MLOps / AgentOps: tracking, testing, quality gate, deployment, monitoring, tracing, cost control.

## 5. Experiments and results
5.1 Classifier comparison (table + `model_comparison.png`).
5.2 Ablation: augmentation (`ablation_augmentation.png`).
5.3 Tuning (`tuning_history.png`) and training dynamics (`training_curves.png`).
5.4 Per-class analysis, confusion pairs, PR curves, t-SNE.
5.5 Calibration and escalation threshold (`reliability_*.png`, `selective_prediction_*.png`).
5.6 Retrieval: hit@k, MRR, intent boost ablation (`rag_retrieval_hit_at_k.png`).
5.7 End-to-end agent evaluation: judge scores, RAG vs no-RAG, latency, LLM calls (`rag_*.png`).
5.8 Monitoring under simulated drift (`drift_panel.png`).
5.9 Failure modes with examples (`errors_distilbert.csv`, low-judge answers from `rag_eval_per_query.csv`).

## 6. Conclusion
[Key findings; lessons learned; limitations (fictional KB, judge bias, small LLM eval sample);
future work: active learning loop, multi-intent, Amazon Bedrock Knowledge Bases + Guardrails, human evaluation.]

## References
* Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
* Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). Efficient intent detection with dual sentence encoders. *NLP4ConvAI Workshop, ACL*.
* Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL*.
* Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). RAGAS: Automated evaluation of retrieval augmented generation. *arXiv:2309.15217*.
* Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
* Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS*.
* Müller, R., Kornblith, S., & Hinton, G. (2019). When does label smoothing help? *NeurIPS*.
* Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP*.
* Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT. *arXiv:1910.01108*.
* Wei, J., & Zou, K. (2019). EDA: Easy data augmentation techniques for boosting performance on text classification tasks. *EMNLP*.
* Wilson, B. (2022). *Machine Learning Engineering in Action*. Manning.
* Zheng, L., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS Datasets and Benchmarks*.
