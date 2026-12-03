"""Alternative #2: zero-shot intent classification with a frontier LLM (no training).

Shows what a prompt-only approach achieves versus fine-tuning. Runs on a small
random test sample (``evaluation.zero_shot_samples``) to stay inside the
LLM budget; responses are cached so re-runs are free.
"""

from __future__ import annotations

import difflib

import numpy as np

from supportpilot import tracking
from supportpilot.config import p
from supportpilot.data import load_splits
from supportpilot.llm import LLMClient, parse_json
from supportpilot.metrics import classification_metrics, save_predictions

SYSTEM = """You classify banking customer-support messages into exactly one intent label.
Return ONLY JSON: {"intent": "<label>"} where <label> is copied exactly from INTENT_OPTIONS."""


def classify(llm: LLMClient, text: str, labels: list[str]) -> str:
    user = f"INTENT_OPTIONS: {','.join(labels)}\n\nMESSAGE: {text}"
    r = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                 json_mode=True, temperature=0.0, max_tokens=30)
    guess = str(parse_json(r.text).get("intent", "")).strip()
    if guess in labels:
        return guess
    close = difflib.get_close_matches(guess, labels, n=1, cutoff=0.0)
    return close[0] if close else labels[0]


def run(cfg: dict, llm: LLMClient | None = None) -> dict:
    splits, labels = load_splits(cfg)
    n = cfg["evaluation"]["zero_shot_samples"]
    test = splits["test"].sample(n=min(n, len(splits["test"])), random_state=cfg["project"]["seed"])
    llm = llm or LLMClient(cfg)
    idx = {lab: i for i, lab in enumerate(labels)}
    probs = np.zeros((len(test), len(labels)))
    for row, text in enumerate(test["text"]):
        probs[row, idx[classify(llm, text, labels)]] = 1.0
        if (row + 1) % 10 == 0:
            print(f"[zeroshot] {row + 1}/{len(test)}")
    with tracking.run("zeroshot_llm", cfg, tags={"model_family": "llm_zero_shot"}) as mlf:
        metrics = classification_metrics(test["label"].tolist(), probs, labels)
        save_predictions(p(cfg, "reports_dir") / "predictions" / "zeroshot_llm_test", test["text"], test["label"], probs, labels)
        results = {"model": "zeroshot_llm", "llm_model": llm.models["responder"], "test": metrics,
                   "llm_usage": llm.usage.as_dict()}
        tracking.log_metrics(mlf, {"test": metrics})
        tracking.save_json(results, p(cfg, "reports_dir") / "metrics" / "zeroshot_llm.json")
    print(f"[zeroshot] n={len(test)} accuracy={metrics['accuracy']:.3f} macro-F1={metrics['macro_f1']:.3f}  "
          f"LLM cost=${llm.usage.cost_usd:.4f} (total spent: ${llm.total_spend():.4f})")
    return results
