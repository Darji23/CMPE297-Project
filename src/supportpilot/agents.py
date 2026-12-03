"""Multi-agent, multi-step support workflow (plain Python orchestration).

    customer text (+ optional screenshot)
        │
        ▼
  [VisionAgent]     image -> text description           (multimodal, optional, LLM)
        │
        ▼
  [IntentAgent]     77-way intent + confidence          (fine-tuned DistilBERT)
        │
        ▼
  [RetrieverAgent]  top-k help articles, intent-boosted (RAG, MiniLM embeddings)
        │
        ▼
  [ResponderAgent]  grounded answer with citations      (frontier open-weight LLM, Fireworks)
        │
        ▼
  [JudgeAgent]      faithfulness/relevance/completeness (LLM-as-a-judge, 1-5)
        │
        ▼
  [Policy]          regenerate once if unfaithful; escalate to a human when the
                    classifier is unsure or the judge still rejects the answer.

Every step is recorded as a span (name, latency, inputs/outputs, tokens) – the
"AgentOps" trace – written to logs/traces.jsonl and shown in the app.
"""

from __future__ import annotations

import base64
import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from supportpilot.classifier import IntentClassifier
from supportpilot.config import ensure_dir, p
from supportpilot.llm import LLMClient, parse_json
from supportpilot.rag import Retriever

RESPONDER_SYSTEM = """You are SupportPilot, the virtual assistant of SupportPilot Demo Bank (a fictional bank).
Answer the customer's question using ONLY the help-centre articles provided.
Rules:
- Be concise (max ~120 words), friendly and practical; use short steps when helpful.
- Cite the article titles you used in square brackets, e.g. [Card delivery times].
- If the articles do not contain the answer, say so and offer to connect the customer with a human agent.
- Never invent fees, limits, timelines or policies that are not in the articles.
- Never ask for full card numbers, PINs, passwords or one-time codes."""

RESPONDER_NO_RAG_SYSTEM = """You are SupportPilot, the virtual assistant of SupportPilot Demo Bank (a fictional bank).
Answer the customer's question concisely (max ~120 words), friendly and practical."""

JUDGE_SYSTEM = """You are a strict evaluator of customer-support answers.
Given the CUSTOMER QUESTION, the REFERENCE ARTICLES and the ANSWER, rate the answer on 1-5 integer scales:
- faithfulness: every factual claim (fees, limits, timelines, steps) is supported by the reference articles (5 = fully supported, 1 = mostly invented)
- relevance: the answer addresses what the customer actually asked (5 = directly, 1 = off-topic)
- completeness: the answer gives the customer what they need to resolve the issue (5 = complete, 1 = missing key steps)
Return ONLY a JSON object: {"faithfulness": int, "relevance": int, "completeness": int, "reasoning": "<one sentence>"}"""

VISION_SYSTEM = """You help a bank's support assistant. Describe the attached screenshot or photo in 1-3 sentences,
focusing on any error message, transaction, amount, status or app screen shown. Do not repeat card numbers or personal data."""


@dataclass
class Span:
    name: str
    latency_ms: float
    detail: dict = field(default_factory=dict)


@dataclass
class AgentResult:
    request_id: str
    query: str
    answer: str
    intent: str
    confidence: float
    top_intents: list
    sources: list
    scores: dict
    escalated: bool
    escalation_reason: str | None
    regenerated: bool
    image_description: str | None
    spans: list
    usage: dict
    timestamp: str

    def to_dict(self) -> dict:
        return asdict(self)


class SupportPilot:
    def __init__(self, cfg: dict, classifier: IntentClassifier | None = None, retriever: Retriever | None = None,
                 llm: LLMClient | None = None, log_traces: bool = True):
        self.cfg = cfg
        self.classifier = classifier or IntentClassifier(cfg)
        self.retriever = retriever or Retriever.from_config(cfg)
        self.llm = llm or LLMClient(cfg)
        self.log_traces = log_traces

    # ------------------------------------------------------------------ helpers
    @contextmanager
    def _span(self, spans: list, name: str):
        detail: dict = {}
        t0 = time.perf_counter()
        yield detail
        spans.append(Span(name, round((time.perf_counter() - t0) * 1000, 1), detail))

    @staticmethod
    def _context(articles: list[dict]) -> str:
        return "\n\n".join(f"[Article: {a['title']}]\n{a['body'].strip()}" for a in articles)

    # ------------------------------------------------------------------ agents
    def vision_agent(self, image_bytes: bytes, mime: str = "image/png") -> tuple[str, dict]:
        b64 = base64.b64encode(image_bytes).decode()
        msgs = [
            {"role": "system", "content": VISION_SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": "Describe this image for the support assistant."},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ]},
        ]
        r = self.llm.chat(msgs, role="vision", max_tokens=150)
        return r.text.strip(), {"tokens": r.prompt_tokens + r.completion_tokens, "cached": r.cached}

    def responder_agent(self, query: str, articles: list[dict], use_rag: bool = True, feedback: str | None = None):
        if use_rag:
            user = f"Help-centre articles:\n{self._context(articles)}\n\nCustomer question: {query}"
            if feedback:
                user += f"\n\nA reviewer rejected your previous answer: {feedback}\nWrite a corrected answer that only uses the articles."
            msgs = [{"role": "system", "content": RESPONDER_SYSTEM}, {"role": "user", "content": user}]
        else:
            msgs = [{"role": "system", "content": RESPONDER_NO_RAG_SYSTEM}, {"role": "user", "content": query}]
        r = self.llm.chat(msgs, role="responder")
        return r.text.strip(), {"tokens": r.prompt_tokens + r.completion_tokens, "cached": r.cached, "model": r.model}

    def judge_agent(self, query: str, articles: list[dict], answer: str) -> tuple[dict, dict]:
        user = (f"CUSTOMER QUESTION:\n{query}\n\nREFERENCE ARTICLES:\n{self._context(articles)}\n\n"
                f"ANSWER:\n{answer}")
        r = self.llm.chat([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
                          role="judge", json_mode=True, temperature=0.0, max_tokens=200)
        d = parse_json(r.text)
        scores = {}
        for k in ("faithfulness", "relevance", "completeness"):
            try:
                scores[k] = int(max(1, min(5, round(float(d.get(k, 0))))))
            except (TypeError, ValueError):
                scores[k] = None
        scores["reasoning"] = str(d.get("reasoning", ""))[:300]
        return scores, {"tokens": r.prompt_tokens + r.completion_tokens, "cached": r.cached, "model": r.model}

    # ------------------------------------------------------------------ workflow
    def answer(self, query: str, image_bytes: bytes | None = None, image_mime: str = "image/png",
               use_rag: bool = True, use_intent_boost: bool | None = None, judge: bool = True) -> AgentResult:
        spans: list[Span] = []
        a_cfg, r_cfg = self.cfg["agents"], self.cfg["rag"]
        use_intent_boost = r_cfg["use_intent_boost"] if use_intent_boost is None else use_intent_boost
        calls_before, cost_before = self.llm.usage.calls, self.llm.usage.cost_usd
        image_description = None

        if image_bytes:
            with self._span(spans, "vision_agent") as d:
                image_description, meta = self.vision_agent(image_bytes, image_mime)
                d.update(meta, description=image_description)
        full_query = query if not image_description else f"{query}\n(Attached image shows: {image_description})"

        with self._span(spans, "intent_agent") as d:
            pred = self.classifier.predict(full_query)
            d.update(intent=pred.intent, confidence=round(pred.confidence, 4), backend=pred.backend)

        articles: list[dict] = []
        sources: list[dict] = []
        if use_rag:
            with self._span(spans, "retriever_agent") as d:
                hits = self.retriever.search(full_query, r_cfg["top_k"], pred.intent,
                                             r_cfg["intent_boost"] if use_intent_boost else 0.0)
                articles = [self.retriever.article(h.intent) for h in hits]
                articles = [a for a in articles if a]
                sources = [{"intent": h.intent, "title": h.title, "score": round(h.score, 4)} for h in hits]
                d.update(sources=sources)

        with self._span(spans, "responder_agent") as d:
            answer, meta = self.responder_agent(full_query, articles, use_rag)
            d.update(meta)

        scores: dict = {}
        regenerated = False
        if judge and use_rag:
            with self._span(spans, "judge_agent") as d:
                scores, meta = self.judge_agent(full_query, articles, answer)
                d.update(meta, scores=scores)
            faith = scores.get("faithfulness") or 0
            if faith < a_cfg["escalate_below_judge"] and a_cfg["max_regenerations"] > 0:
                with self._span(spans, "responder_agent_retry") as d:
                    answer, meta = self.responder_agent(full_query, articles, True, scores.get("reasoning"))
                    d.update(meta)
                with self._span(spans, "judge_agent_retry") as d:
                    scores, meta = self.judge_agent(full_query, articles, answer)
                    d.update(meta, scores=scores)
                regenerated = True
        elif judge and not use_rag:
            # judge the no-RAG answer against the gold articles for a fair ablation
            gold = [self.retriever.article(pred.intent)] if self.retriever.article(pred.intent) else []
            with self._span(spans, "judge_agent") as d:
                scores, meta = self.judge_agent(full_query, gold, answer)
                d.update(meta, scores=scores)

        escalated, reason = False, None
        if pred.confidence < a_cfg["escalate_below_confidence"]:
            escalated, reason = True, f"low intent confidence ({pred.confidence:.2f})"
        elif scores and (scores.get("faithfulness") or 0) < a_cfg["escalate_below_judge"]:
            escalated, reason = True, f"judge faithfulness {scores.get('faithfulness')}"
        if escalated:
            answer += ("\n\n_I've also flagged this conversation for a human support specialist, "
                       "who will follow up to make sure your issue is fully resolved._")

        result = AgentResult(
            request_id=uuid.uuid4().hex[:12],
            query=query,
            answer=answer,
            intent=pred.intent,
            confidence=pred.confidence,
            top_intents=pred.top_k,
            sources=sources,
            scores=scores,
            escalated=escalated,
            escalation_reason=reason,
            regenerated=regenerated,
            image_description=image_description,
            spans=[asdict(s) for s in spans],
            usage={"llm_calls": self.llm.usage.calls - calls_before,
                   "cost_usd": round(self.llm.usage.cost_usd - cost_before, 6),
                   "total_latency_ms": round(sum(s.latency_ms for s in spans), 1)},
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        if self.log_traces:
            self._log(result)
        return result

    def _log(self, r: AgentResult):
        logs = ensure_dir(p(self.cfg, "logs_dir"))
        with open(logs / "traces.jsonl", "a") as f:
            f.write(json.dumps(r.to_dict(), default=str) + "\n")
