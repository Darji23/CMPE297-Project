# Data card

## Banking77 (intent classification)
| | |
|---|---|
| Source | Casanueva et al. 2020, *Efficient Intent Detection with Dual Sentence Encoders* (PolyAI). CSVs from github.com/PolyAI-LDN/task-specific-datasets |
| License | CC-BY-4.0 |
| Content | 13,083 English online-banking customer queries, 77 intents (single label) |
| Official split | 10,003 train / 3,080 test (40 per intent in test) |
| Our split | train 90% / val 10% (stratified, seed 42) of official train; official test untouched |
| Preprocessing | whitespace normalisation; length filter 3–512 chars; de-duplication; removal of train rows that also appear in test (leakage) |
| Augmentation | EDA (synonym replacement, random deletion, random swap; p=0.1; 1 copy per example), **train only** |
| Versioning | `data/processed/manifest.json` – SHA-256 + row counts for every split, committed to git; its hash is written into each Hugging Face model release |
| Known limitations | single domain (one neobank style), English only, short single-intent queries, some near-duplicate intents (e.g. `card_arrival` vs `card_delivery_estimate`), no real out-of-domain examples |
| Personal data | none (queries are anonymised/synthetic in style) |

## Help-centre knowledge base
| | |
|---|---|
| File | `data/kb/help_center.yaml` |
| Content | 77 short articles (one per intent) for **SupportPilot Demo Bank, a fictional bank** |
| Authors | written by the project team for this project; all fees, limits and timelines are invented |
| Chunking | paragraph-level, title-prefixed (≈150 chunks) |
