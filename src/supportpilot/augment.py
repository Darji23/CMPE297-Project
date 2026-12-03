"""Text data augmentation (training split only – never val/test).

We use an EDA-style augmenter (Wei & Zou, 2019): random swap, random deletion
and synonym replacement. It is free, offline and deterministic given a seed.
Synonyms come from NLTK WordNet when it is installed; otherwise a small
banking-domain synonym table is used so the pipeline never needs a download.

Why augment at all? Banking77 has only ~100 examples per intent and many
intents are near-paraphrases of each other (e.g. ``card_arrival`` vs
``card_delivery_estimate``). Light lexical noise makes the classifier rely on
meaning rather than on exact surface tokens. The ablation in the notebook
(train vs train_aug) measures whether this actually helps.
"""

from __future__ import annotations

import random

import pandas as pd

_DOMAIN_SYNONYMS = {
    "card": ["debit card", "bank card"],
    "money": ["funds", "cash"],
    "account": ["bank account", "profile"],
    "transfer": ["payment", "transaction"],
    "payment": ["transaction", "charge"],
    "refund": ["reimbursement", "money back"],
    "cancel": ["stop", "call off"],
    "lost": ["misplaced", "missing"],
    "stolen": ["taken", "robbed"],
    "fee": ["charge", "cost"],
    "charged": ["billed"],
    "why": ["how come"],
    "help": ["assist", "support"],
    "need": ["want", "require"],
    "get": ["obtain", "receive"],
    "app": ["application"],
    "pending": ["processing", "not completed"],
    "declined": ["rejected", "refused"],
    "arrive": ["come", "show up"],
    "change": ["update", "modify"],
    "phone": ["mobile", "cell phone"],
    "atm": ["cash machine"],
    "wrong": ["incorrect"],
    "verify": ["confirm", "validate"],
}

_STOP = {"i", "my", "a", "an", "the", "to", "is", "it", "do", "can", "of", "in", "on", "for", "me", "you"}


def _wordnet_synonyms(word: str) -> list[str]:
    try:
        from nltk.corpus import wordnet

        syns = {
            lemma.name().replace("_", " ").lower()
            for syn in wordnet.synsets(word)
            for lemma in syn.lemmas()
        }
        syns.discard(word)
        return sorted(syns)[:5]
    except Exception:
        return []


def synonyms(word: str) -> list[str]:
    w = word.lower()
    return _DOMAIN_SYNONYMS.get(w) or _wordnet_synonyms(w)


def eda(text: str, rng: random.Random, p_swap=0.1, p_delete=0.1, p_synonym=0.1) -> str:
    words = text.split()
    if len(words) < 3:
        return text
    # synonym replacement
    new = []
    for w in words:
        core = w.strip("?!.,").lower()
        if core not in _STOP and rng.random() < p_synonym:
            cands = synonyms(core)
            if cands:
                new.append(rng.choice(cands))
                continue
        new.append(w)
    words = new
    # random deletion (always keep at least 2 words)
    kept = [w for w in words if rng.random() >= p_delete]
    words = kept if len(kept) >= 2 else words
    # random swap
    n_swaps = max(1, int(p_swap * len(words))) if rng.random() < 0.5 else 0
    for _ in range(n_swaps):
        i, j = rng.randrange(len(words)), rng.randrange(len(words))
        words[i], words[j] = words[j], words[i]
    return " ".join(words)


def augment_dataframe(df: pd.DataFrame, aug_cfg: dict, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for text, label in zip(df["text"], df["label"], strict=True):
        for _ in range(aug_cfg.get("n_aug_per_example", 1)):
            new = eda(text, rng, aug_cfg["p_swap"], aug_cfg["p_delete"], aug_cfg["p_synonym"])
            if new != text:
                rows.append({"text": new, "label": label, "is_augmented": True})
    orig = df.assign(is_augmented=False)
    aug = pd.DataFrame(rows, columns=["text", "label", "is_augmented"])
    out = pd.concat([orig, aug], ignore_index=True).drop_duplicates(subset=["text"])
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
