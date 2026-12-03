"""LLM access through any OpenAI-compatible endpoint.

Default provider: **Fireworks AI** (https://fireworks.ai) – serverless open-weight
frontier models, pay-per-token. The project's whole LLM workload (zero-shot
baseline + RAG/agent evaluation + demo) costs well under $1 of credits.

Other providers use the same code path: GitHub Models (free tier), Gemini,
Groq. ``provider: mock`` returns deterministic fake answers for tests/CI.

Each provider block in configs/config.yaml defines its own models per role
(responder / judge / vision), rate limit, token budget and prices.

Cost/limit controls (LLMOps):
* on-disk response cache: an identical request makes no API call on re-runs
* client-side rate limiting + exponential back-off on HTTP 429
* every call metered (tokens, latency, USD cost) for AgentOps reporting
* hard spending cap: ``llm.budget_usd`` across all runs (spend.json in the cache dir)
* reasoning models: hidden ``<think>`` blocks are stripped; an empty answer cut off by
  the token limit is retried once with a larger limit
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from supportpilot.config import p

ROLES = ("responder", "judge", "vision")


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    cost_usd: float = 0.0


@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    by_model: dict = field(default_factory=dict)

    def add(self, r: LLMResponse):
        self.calls += 1
        self.cached_calls += int(r.cached)
        if not r.cached:
            self.prompt_tokens += r.prompt_tokens
            self.completion_tokens += r.completion_tokens
            self.cost_usd += r.cost_usd
        self.by_model[r.model] = self.by_model.get(r.model, 0) + 1

    def as_dict(self) -> dict:
        return {"calls": self.calls, "cached": self.cached_calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "cost_usd": round(self.cost_usd, 5),
                "by_model": self.by_model}


_THINK = re.compile(r"<think>.*?</think>", flags=re.S)


def strip_reasoning(text: str) -> str:
    text = _THINK.sub("", text or "")
    if "<think>" in text:  # unterminated reasoning block (cut off by the token limit)
        text = text.split("<think>")[0]
    return text.strip()


class LLMClient:
    def __init__(self, cfg: dict, provider: str | None = None):
        self.provider = provider or os.environ.get("SUPPORTPILOT_LLM_PROVIDER") or cfg["llm"]["provider"]
        if self.provider not in cfg["providers"]:
            raise ValueError(f"Unknown LLM provider {self.provider!r}; choose from {list(cfg['providers'])}")
        # provider block overrides the generic llm settings
        self.cfg = {**cfg["llm"], **cfg["providers"][self.provider]}
        self.models = {r: self.cfg[f"{r}_model"] for r in ROLES}
        self.cache_dir = p(cfg, "cache_dir") / "llm"
        self.usage = Usage()
        self._last_call = 0.0
        self._client = None
        if self.provider != "mock":
            from openai import OpenAI

            key = os.environ.get(self.cfg["api_key_env"])
            if not key:
                raise RuntimeError(
                    f"Environment variable {self.cfg['api_key_env']} is not set (needed for provider "
                    f"'{self.provider}'). Put it in .env or use --set llm.provider=mock."
                )
            self._client = OpenAI(base_url=self.cfg["base_url"], api_key=key, max_retries=0, timeout=120)

    # ------------------------------------------------------------------ public API
    def chat(self, messages: list[dict], model: str | None = None, role: str = "responder",
             json_mode: bool = False, temperature: float | None = None,
             max_tokens: int | None = None) -> LLMResponse:
        model = model or self.models[role]
        temperature = self.cfg["temperature"] if temperature is None else temperature
        max_tokens = max(max_tokens or 0, self.cfg["max_tokens"])  # leave room for hidden reasoning
        key = self._cache_key(self.provider, model, messages, json_mode, temperature)

        if self.cfg.get("cache") and (hit := self._cache_get(key)) is not None:
            r = LLMResponse(**{**hit, "cached": True, "latency_ms": 0.0, "cost_usd": 0.0})
            self.usage.add(r)
            return r

        if self.provider == "mock":
            r = self._mock(messages, model, json_mode)
        else:
            self._check_budget()
            r = self._call(messages, model, json_mode, temperature, max_tokens)
            self._record_spend(r.cost_usd)
            if self.cfg.get("cache"):
                self._cache_put(key, r)
        self.usage.add(r)
        return r

    def price(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        pin, pout = self.cfg.get("prices", {}).get(model, self.cfg.get("default_price", [0.0, 0.0]))
        return (prompt_tokens * pin + completion_tokens * pout) / 1e6

    def total_spend(self) -> float:
        f = self.cache_dir / "spend.json"
        return json.loads(f.read_text()).get(self.provider, 0.0) if f.exists() else 0.0

    # ------------------------------------------------------------------ internals
    def _check_budget(self):
        budget = self.cfg.get("budget_usd")
        if budget is not None and self.total_spend() >= budget:
            raise BudgetExceeded(
                f"LLM budget reached: ${self.total_spend():.3f} spent on '{self.provider}' "
                f"(llm.budget_usd={budget}). Raise the limit in configs/config.yaml if intended.")

    def _record_spend(self, usd: float):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        f = self.cache_dir / "spend.json"
        d = json.loads(f.read_text()) if f.exists() else {}
        d[self.provider] = round(d.get(self.provider, 0.0) + usd, 6)
        f.write_text(json.dumps(d, indent=2))

    def _call(self, messages, model, json_mode, temperature, max_tokens) -> LLMResponse:
        from openai import APIStatusError, RateLimitError

        kwargs = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.cfg.get("extra_body"):
            kwargs["extra_body"] = self.cfg["extra_body"]
        delay, grew = 5.0, False
        pt = ct = 0
        for attempt in range(self.cfg["max_retries"] + 1):
            wait = self.cfg["min_seconds_between_calls"] - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            t0 = time.time()
            self._last_call = t0
            try:
                resp = self._client.chat.completions.create(**kwargs)
            except RateLimitError:
                if attempt == self.cfg["max_retries"]:
                    raise
                print(f"[llm] rate limited, retrying in {delay:.0f}s")
                time.sleep(delay)
                delay *= 2
                continue
            except APIStatusError as e:
                if e.status_code == 400 and "response_format" in kwargs:
                    kwargs.pop("response_format")  # model doesn't support JSON mode -> prompt-only JSON
                    continue
                if e.status_code == 400 and "extra_body" in kwargs:
                    kwargs.pop("extra_body")
                    continue
                raise
            usage = resp.usage
            pt += getattr(usage, "prompt_tokens", 0) or 0
            ct += getattr(usage, "completion_tokens", 0) or 0
            choice = resp.choices[0]
            text = strip_reasoning(choice.message.content or "")
            if not text and choice.finish_reason == "length" and not grew:
                kwargs["max_tokens"] = max_tokens * 3  # reasoning used up the budget; retry once
                grew = True
                continue
            return LLMResponse(text=text, model=model, prompt_tokens=pt, completion_tokens=ct,
                               latency_ms=(time.time() - t0) * 1000, cost_usd=self.price(model, pt, ct))
        raise RuntimeError(f"LLM call to {model} failed after {self.cfg['max_retries']} retries")

    def _mock(self, messages, model, json_mode) -> LLMResponse:
        """Deterministic offline stand-in used by tests and `--set llm.provider=mock`."""
        last = messages[-1]["content"]
        if isinstance(last, list):  # multimodal message
            if any(part.get("type") == "image_url" for part in last):
                return LLMResponse(text="(mock) Screenshot of the banking app showing a declined card payment.",
                                   model=f"mock:{model}", latency_ms=1.0)
            last = " ".join(part.get("text", "") for part in last)
        if json_mode and "faithfulness" in messages[0]["content"].lower():
            text = json.dumps({"faithfulness": 4, "relevance": 4, "completeness": 4,
                               "reasoning": "mock judge"})
        elif json_mode:
            m = re.search(r"INTENT_OPTIONS:\s*(\S+)", last)
            text = json.dumps({"intent": (m.group(1).split(",")[0] if m else "unknown")})
        else:
            ctx = re.findall(r"\[Article: ([^\]]+)\]\n(.+)", last)
            text = (f"(mock) Based on '{ctx[0][0]}': {ctx[0][1][:200]}" if ctx
                    else "(mock) I'm not sure about that – let me connect you with a human agent.")
        return LLMResponse(text=text, model=f"mock:{model}", prompt_tokens=len(last) // 4,
                           completion_tokens=len(text) // 4, latency_ms=1.0)

    def _cache_key(self, *parts) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()

    def _cache_get(self, key: str):
        f = self.cache_dir / f"{key}.json"
        if f.exists():
            d = json.loads(f.read_text())
            return {k: d[k] for k in ("text", "model", "prompt_tokens", "completion_tokens")}
        return None

    def _cache_put(self, key: str, r: LLMResponse):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / f"{key}.json").write_text(json.dumps(r.__dict__))


def check(cfg: dict, provider: str | None = None) -> dict:
    """Verify credentials + that every configured model exists and answers (costs < $0.001)."""
    llm = LLMClient(cfg, provider)
    llm.cfg["cache"] = False  # always hit the real endpoint
    report = {"provider": llm.provider, "spent_so_far_usd": round(llm.total_spend(), 4), "models": {}}
    if llm._client is not None:
        try:
            available = {m.id for m in llm._client.models.list()}
            report["models_listed"] = len(available)
        except Exception as e:  # some providers don't expose /models
            available, report["models_listed"] = None, f"unavailable ({type(e).__name__})"
    else:
        available = None
    for role, model in llm.models.items():
        entry = {"model": model}
        if available is not None:
            entry["listed"] = model in available
        try:
            msg = [{"role": "user", "content": "Reply with the single word OK."}]
            if role == "vision":
                # 1x1 PNG
                png = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=")
                msg = [{"role": "user", "content": [
                    {"type": "text", "text": "Reply with the single word OK."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}]}]
            r = llm.chat(msg, role=role, temperature=0.0)
            entry.update(ok=True, reply=r.text[:40], latency_ms=round(r.latency_ms), cost_usd=round(r.cost_usd, 6))
        except Exception as e:
            entry.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
        report["models"][role] = entry
    if available:
        report["suggestions"] = sorted(m for m in available if any(
            k in m for k in ("flash", "mini", "instruct", "vl", "oss")))[:25]
    return report


def parse_json(text: str) -> dict:
    """Robust JSON extraction (models sometimes wrap JSON in ``` fences or add reasoning)."""
    text = strip_reasoning(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def cache_size(cfg: dict) -> int:
    d = Path(p(cfg, "cache_dir")) / "llm"
    return len(list(d.glob("*.json"))) if d.exists() else 0
