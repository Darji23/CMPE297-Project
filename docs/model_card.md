# Model card — SupportPilot intent classifier

| | |
|---|---|
| Model | `distilbert-base-uncased` fine-tuned for 77-way sequence classification |
| Registry name | MLflow `supportpilot-intent-distilbert` (fallback: `supportpilot-baseline`, TF-IDF + LR) |
| Owners | Abhishek Darji, Aniket Anil Naik |
| Intended use | Routing English banking-support messages to one of 77 intents inside the SupportPilot agent; demo / education |
| Not intended for | Real customer decisions without human review; other languages; non-banking domains |
| Input | Text, ≤ 64 word-pieces (longer text is truncated) |
| Output | Probability distribution over 77 intents (softmax) |
| Training data | Banking77 train split (+ EDA augmentation), see `data_card.md` |
| Training setup | AdamW, lr 5e-5 (or Optuna best), batch 32, ≤ 4 epochs, warm-up 10 %, weight decay 0.01, label smoothing 0.1, early stopping on val macro-F1, fp16 on T4 |
| Serving | AWS Lambda container (CPU, 3 GB) behind a Function URL; local / HF Hub in the Streamlit app |

## Evaluation (held-out test set, 3,080 queries)
> Fill from `reports/metrics/model_comparison.csv` after the final run.

| Metric | TF-IDF + LR | DistilBERT |
|---|---|---|
| Accuracy | | |
| Macro-F1 | | |
| Top-3 accuracy | | |
| ECE | | |

## Known failure modes
* Near-synonymous intents (delivery estimate vs. arrival; pending vs. failed transfer).
* Out-of-domain questions are forced into one of the 77 intents → mitigated by the confidence threshold and escalation.
* Multi-intent messages ("card lost AND want refund") → only one intent predicted.

## Ethical considerations
The knowledge base describes a fictional bank; generated answers must not be presented as real financial advice.
The agent never requests PINs, passwords or one-time codes, and escalates uncertain cases to humans.
