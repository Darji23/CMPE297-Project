"""Model release to the Hugging Face Hub (our model registry + serving source).

    python -m supportpilot hub-upload --repo <hf-username>/supportpilot-intent-distilbert

What it does:
1. refuses to release unless the quality gate passes (``--force`` to override);
2. writes a model card (README.md) with the current test metrics, training
   config and data hash, so the Hub page documents exactly what was released;
3. uploads models/intent_classifier/ as one commit whose message carries the
   git commit and macro-F1, and tags it ``v<YYYYMMDD-HHMM>``;
4. records the release in reports/metrics/releases.json.

The Streamlit app then serves the model with INTENT_SOURCE=hub and
HF_MODEL_ID=<repo> (optionally HF_MODEL_REVISION=<tag> to pin a release).
Authentication: ``hf auth login`` once, or env HF_TOKEN (a *write* token).
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone

from supportpilot.config import ROOT, p
from supportpilot.tracking import save_json

CARD = """---
language: en
license: apache-2.0
library_name: transformers
pipeline_tag: text-classification
base_model: distilbert-base-uncased
datasets:
- PolyAI/banking77
tags:
- intent-classification
- banking
- cmpe297
metrics:
- accuracy
- f1
---

# SupportPilot intent classifier (DistilBERT, Banking77)

Fine-tuned `distilbert-base-uncased` that routes English banking-support messages to one of
**77 intents**. It is the intent agent of SupportPilot, a multi-agent RAG assistant built for the
CMPE 297 course project by **Abhishek Darji and Aniket Anil Naik**.

## Test-set results (Banking77 test, n = {n})

| Metric | Value |
|---|---|
| Accuracy | {accuracy:.4f} |
| Macro-F1 | {macro_f1:.4f} |
| Top-3 accuracy | {top3_accuracy:.4f} |
| Expected calibration error | {ece:.4f} |

## Training
* Data: Banking77 train split (90 %) + EDA augmentation; 10 % stratified validation split
* Loss: cross-entropy with label smoothing {label_smoothing}
* Optimiser: AdamW, lr {learning_rate}, weight decay {weight_decay}, batch {batch_size}, linear warm-up {warmup_ratio}
* Max sequence length: {max_length} word-pieces; early stopping on validation macro-F1
* Data version (SHA-256 of train.csv): `{data_sha}`
* Code version (git): `{git_sha}`

## Usage
```python
from transformers import pipeline
clf = pipeline("text-classification", model="{repo}", top_k=3)
clf("my card still hasn't arrived")
```

## Limitations
Single-intent, English, banking domain only. Out-of-domain questions are still mapped to one of the
77 intents, so downstream use should apply a confidence threshold (SupportPilot escalates below 0.40).
"""


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def upload(cfg: dict, repo: str, private: bool = False, force: bool = False) -> dict:
    from huggingface_hub import HfApi

    model_dir = p(cfg, "models_dir") / "intent_classifier"
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError("models/intent_classifier not found – run `python -m supportpilot train` first.")
    metrics_file = p(cfg, "reports_dir") / "metrics" / "distilbert.json"
    if not metrics_file.exists():
        raise FileNotFoundError("reports/metrics/distilbert.json not found – train and evaluate first.")
    test = json.loads(metrics_file.read_text())["test"]

    if not force:
        from supportpilot.cli import _gate

        if _gate(cfg) != 0:
            raise SystemExit("[hub] quality gate failed – not releasing (use --force to override)")

    manifest = p(cfg, "processed_dir") / "manifest.json"
    data_sha = (json.loads(manifest.read_text())["files"].get("train.csv", {}).get("sha256", "unknown")[:12]
                if manifest.exists() else "unknown")
    git_sha = _git_sha()
    t = dict(cfg["transformer"])
    if "hyperparameters" in json.loads(metrics_file.read_text()):  # recorded by train.run
        t.update(json.loads(metrics_file.read_text())["hyperparameters"])
    elif (p(cfg, "reports_dir") / "metrics" / "tuning.json").exists():  # trained with --use-best-params
        t.update(json.loads((p(cfg, "reports_dir") / "metrics" / "tuning.json").read_text())["best_params"])
    t["learning_rate"] = f"{float(t['learning_rate']):.2e}"
    t["weight_decay"] = f"{float(t['weight_decay']):.3f}"
    t["label_smoothing"] = f"{float(t['label_smoothing']):.2f}"
    (model_dir / "README.md").write_text(CARD.format(repo=repo, data_sha=data_sha, git_sha=git_sha, **t, **test))

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    msg = f"release: git {git_sha}, test macro-F1 {test['macro_f1']:.4f}"
    commit = api.upload_folder(repo_id=repo, folder_path=str(model_dir), commit_message=msg,
                               ignore_patterns=["checkpoints/*"])
    tag = "v" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    api.create_tag(repo, tag=tag, revision=commit.oid, tag_message=msg)

    release = {"repo": repo, "tag": tag, "commit": commit.oid, "url": f"https://huggingface.co/{repo}",
               "git_sha": git_sha, "data_sha": data_sha, "test_macro_f1": test["macro_f1"],
               "released_at": datetime.now(timezone.utc).isoformat()}
    path = p(cfg, "reports_dir") / "metrics" / "releases.json"
    history = json.loads(path.read_text()) if path.exists() else []
    save_json(history + [release], path)
    print(f"[hub] released {repo}@{tag}  ->  {release['url']}")
    print(f"[hub] serve it with:  INTENT_SOURCE=hub HF_MODEL_ID={repo} HF_MODEL_REVISION={tag}")
    return release
