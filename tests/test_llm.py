import json

import pytest

from supportpilot.llm import BudgetExceeded, LLMClient, parse_json, strip_reasoning


def test_strip_reasoning():
    assert strip_reasoning("<think>long chain</think>\nHello") == "Hello"
    assert strip_reasoning("Answer <think>cut off") == "Answer"
    assert parse_json('<think>hmm</think>```json\n{"intent": "card_arrival"}\n```') == {"intent": "card_arrival"}


def test_provider_settings_override_generic(cfg):
    cfg["providers"]["mock"]["max_tokens"] = 999
    llm = LLMClient(cfg)
    assert llm.provider == "mock" and llm.cfg["max_tokens"] == 999
    assert llm.models == {"responder": "mock-responder", "judge": "mock-judge", "vision": "mock-vision"}


def test_fireworks_config_is_complete(cfg):
    fw = cfg["providers"]["fireworks"]
    assert fw["base_url"].startswith("https://api.fireworks.ai")
    for role in ("responder", "judge", "vision"):
        assert fw[f"{role}_model"] in fw["prices"]


def test_price_and_budget(cfg, monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "test-key-not-real")
    llm = LLMClient(cfg, provider="fireworks")
    m = llm.models["responder"]
    pin, pout = cfg["providers"]["fireworks"]["prices"][m]
    assert llm.price(m, 1_000_000, 1_000_000) == pytest.approx(pin + pout)
    llm._record_spend(10.0)  # pretend we already spent more than the cap
    assert json.loads((llm.cache_dir / "spend.json").read_text())["fireworks"] == 10.0
    with pytest.raises(BudgetExceeded):
        llm.chat([{"role": "user", "content": "hi"}])  # blocked before any network call
