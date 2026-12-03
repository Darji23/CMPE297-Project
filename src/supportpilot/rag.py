"""Retrieval-Augmented Generation: knowledge base + retriever.

Knowledge base: data/kb/help_center.yaml – one help-centre article per
Banking77 intent, written for a *fictional* bank ("SupportPilot Demo Bank").

Chunking : paragraph-level chunks, each prefixed with its article title so a
           chunk is self-describing.
Embedding: sentence-transformers/all-MiniLM-L6-v2 (384-d, fast on CPU, free).
           "tfidf" is an offline fallback used in tests.
Index    : 77 articles -> a few hundred chunks, so an exact in-memory cosine
           search with NumPy is both simplest and fastest (FAISS/Chroma would
           only pay off at ~100k+ chunks).
Hybrid   : the classifier's predicted intent adds ``intent_boost`` to chunks of
           the matching article ("intent-aware retrieval"); the ablation in
           rag_eval.py measures its effect.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass
class Chunk:
    id: str
    intent: str
    title: str
    text: str
    score: float = 0.0


def normalise_intent(label: str) -> str:
    return label.lower().replace("?", "").strip()


def load_articles(path: str | Path) -> list[dict]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return data["articles"]


def chunk_articles(articles: list[dict]) -> list[Chunk]:
    chunks = []
    for a in articles:
        paras = [x.strip() for x in str(a["body"]).split("\n\n") if x.strip()]
        for i, para in enumerate(paras):
            chunks.append(Chunk(id=f"{normalise_intent(a['intent'])}#{i}", intent=normalise_intent(a["intent"]),
                                title=a["title"], text=f"{a['title']}. {para}"))
    return chunks


class Embedder:
    def __init__(self, name: str):
        self.name = name
        if name == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self._model = None
        else:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(name, device="cpu")

    def fit(self, texts: list[str]):
        if self._model is None:
            self._vec.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            m = self._vec.transform(texts).toarray().astype(np.float32)
        else:
            m = self._model.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.clip(norms, 1e-12, None)


class Retriever:
    def __init__(self, kb_path: str | Path, embedder: str = "tfidf"):
        self.articles = load_articles(kb_path)
        self.chunks = chunk_articles(self.articles)
        self.embedder = Embedder(embedder).fit([c.text for c in self.chunks])
        self.matrix = self.embedder.encode([c.text for c in self.chunks])
        self.intents = sorted({c.intent for c in self.chunks})

    @classmethod
    def from_config(cls, cfg: dict, embedder: str | None = None) -> Retriever:
        return cls(cfg["paths"]["kb_file"], embedder or cfg["rag"]["embedder"])

    def search(self, query: str, top_k: int = 3, predicted_intent: str | None = None,
               intent_boost: float = 0.0, per_article: bool = True) -> list[Chunk]:
        q = self.embedder.encode([query])[0]
        scores = self.matrix @ q
        if predicted_intent and intent_boost:
            target = normalise_intent(predicted_intent)
            scores = scores + intent_boost * np.array([c.intent == target for c in self.chunks], dtype=np.float32)
        order = np.argsort(-scores)
        out, seen = [], set()
        for i in order:
            c = self.chunks[i]
            if per_article and c.intent in seen:
                continue  # diversify: best chunk per article
            seen.add(c.intent)
            out.append(Chunk(**{**c.__dict__, "score": float(scores[i])}))
            if len(out) == top_k:
                break
        return out

    def article(self, intent: str) -> dict | None:
        t = normalise_intent(intent)
        return next((a for a in self.articles if normalise_intent(a["intent"]) == t), None)
