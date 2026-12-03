"""Shared fixtures: an isolated config (tmp dirs, mock LLM, TF-IDF embeddings, no MLflow)
and a small synthetic Banking77-like dataset built from the knowledge base."""

from __future__ import annotations

import os
import random

import pandas as pd
import pytest

from supportpilot.config import load_config
from supportpilot.rag import load_articles

os.environ["SUPPORTPILOT_DISABLE_MLFLOW"] = "1"
os.environ.pop("SUPPORTPILOT_LLM_PROVIDER", None)

INTENTS = ["card_arrival", "lost_or_stolen_card", "exchange_rate", "cash_withdrawal_charge",
           "verify_my_identity", "transfer_timing", "Refund_not_showing_up", "reverted_card_payment?"]
TEMPLATES = ["{x}", "hi, {x}", "question: {x}", "{x} please help", "can you tell me about {x}", "{x}?",
             "i need info: {x}", "urgent - {x}", "hello there {x}", "{x} thanks", "quick one, {x}",
             "{x} asap", "regarding {x}", "help with {x}", "about {x} again", "{x} today",
             "{x} in the app", "still {x}", "so {x}", "ok {x}", "{x} now", "please, {x}", "hey {x}", "{x}!!"]


def synthetic_split(cfg_kb: str, seed: int, n_templates: int) -> pd.DataFrame:
    rng = random.Random(seed)
    arts = {a["intent"]: a for a in load_articles(cfg_kb)}
    rows = []
    for intent in INTENTS:
        a = arts[intent]
        words = a["body"].split()
        for t in TEMPLATES[:n_templates]:
            start = rng.randrange(0, max(1, len(words) - 8))
            phrase = f"{a['title'].lower()} {' '.join(words[start:start + 6]).lower()}"
            rows.append({"text": t.format(x=phrase), "category": intent})
    return pd.DataFrame(rows)


@pytest.fixture()
def cfg(tmp_path):
    c = load_config(overrides=[
        "llm.provider=mock", "rag.embedder=tfidf", f"data.expected_num_labels={len(INTENTS)}",
        "evaluation.zero_shot_samples=6", "evaluation.rag_eval_samples=3",
    ])
    for key in ("raw_dir", "processed_dir", "models_dir", "reports_dir", "logs_dir", "cache_dir"):
        c["paths"][key] = str(tmp_path / key)
    return c


@pytest.fixture()
def prepared(cfg):
    from supportpilot.data import prepare

    train = synthetic_split(cfg["paths"]["kb_file"], 1, 24)
    test = synthetic_split(cfg["paths"]["kb_file"], 2, 8)
    test["text"] = test["text"] + " (test)"
    prepare(cfg, train, test)
    return cfg
