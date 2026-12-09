# Model card — SupportPilot intent classifier

| | |
|---|---|
| Model | `distilbert-base-uncased` fine-tuned for 77-way sequence classification |
| Registry | Hugging Face Hub `<hf-username>/supportpilot-intent-distilbert` (tagged releases); MLflow `supportpilot-intent-distilbert` for experiments; fallback `supportpilot-baseline` (TF-IDF + LR) |
| Owners | Abhishek Darji, Aniket Anil Naik |
| Intended use | Routing English banking-support messages to one of 77 intents inside the SupportPilot agent; demo / education |
| Not intended for | Real customer decisions without human review; other languages; non-banking domains |
| Input | Text, ≤ 64 word-pieces (longer text is truncated) |
| Output | Probability distribution over 77 intents (softmax) |
| Training data | Banking77 train split (+ EDA augmentation), see `data_card.md` |
| Training setup | AdamW, lr 5e-5 (or Optuna best), batch 32, ≤ 4 epochs, warm-up 10 %, weight decay 0.01, label smoothing 0.1, early stopping on val macro-F1, fp16 on T4 |
| Serving | Released to the Hugging Face Hub (tagged revision, model card generated from the metrics); served by the Streamlit Community Cloud app on CPU |

## Evaluation (held-out test set, 3,079 queries)

| Metric | TF-IDF + LR | DistilBERT |
|---|---|---|
| Accuracy | 0.892 | **0.932** |
| Macro-F1 | 0.892 | **0.932** |
| Top-3 accuracy | 0.967 | **0.982** |
| ECE (lower is better) | 0.120 | **0.063** |

## Known failure modes
* Near-synonymous intents (delivery estimate vs. arrival; pending vs. failed transfer).
* Out-of-domain questions are forced into one of the 77 intents → mitigated by the confidence threshold and escalation.
* Multi-intent messages ("card lost AND want refund") → only one intent predicted.

## Ethical considerations
The knowledge base describes a fictional bank; generated answers must not be presented as real financial advice.
The agent never requests PINs, passwords or one-time codes, and escalates uncertain cases to humans.
