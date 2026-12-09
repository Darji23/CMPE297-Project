"""Hugging Face release + Hub serving path (HfApi is mocked: no network, no token)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from supportpilot.classifier import IntentClassifier


def test_hub_source_requires_model_id(cfg, monkeypatch):
    monkeypatch.delenv("HF_MODEL_ID", raising=False)
    with pytest.raises(RuntimeError, match="HF_MODEL_ID"):
        IntentClassifier(cfg, source="hub")


def test_hub_upload_writes_card_tags_and_records_release(prepared, monkeypatch):
    pytest.importorskip("huggingface_hub")
    import huggingface_hub

    from supportpilot import hub

    cfg = prepared
    model_dir = Path(cfg["paths"]["models_dir"]) / "intent_classifier"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}")
    metrics = {"test": {"accuracy": 0.93, "macro_f1": 0.93, "top3_accuracy": 0.98, "ece": 0.06, "n": 3079}}
    mdir = Path(cfg["paths"]["reports_dir"]) / "metrics"
    mdir.mkdir(parents=True)
    (mdir / "distilbert.json").write_text(json.dumps(metrics))

    calls = {}

    class FakeApi:
        def create_repo(self, repo, **kw):
            calls["repo"] = repo

        def upload_folder(self, **kw):
            calls["upload"] = kw
            return SimpleNamespace(oid="abc123")

        def create_tag(self, repo, tag, revision, tag_message):
            calls["tag"] = (tag, revision)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    rel = hub.upload(cfg, "someone/supportpilot-intent-distilbert", force=True)

    card = (model_dir / "README.md").read_text()
    assert "Macro-F1 | 0.9300" in card and "someone/supportpilot-intent-distilbert" in card
    assert calls["repo"] == "someone/supportpilot-intent-distilbert"
    assert calls["tag"][1] == "abc123" and rel["tag"].startswith("v")
    assert "macro-F1 0.9300" in calls["upload"]["commit_message"]
    assert json.loads((mdir / "releases.json").read_text())[0]["commit"] == "abc123"


def test_hub_upload_blocked_by_quality_gate(prepared, monkeypatch):
    pytest.importorskip("huggingface_hub")
    from supportpilot import hub

    cfg = prepared
    model_dir = Path(cfg["paths"]["models_dir"]) / "intent_classifier"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text("{}")
    mdir = Path(cfg["paths"]["reports_dir"]) / "metrics"
    mdir.mkdir(parents=True)
    bad = {"test": {"accuracy": 0.5, "macro_f1": 0.5, "top3_accuracy": 0.6, "ece": 0.3, "n": 10}}
    (mdir / "distilbert.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="quality gate failed"):
        hub.upload(cfg, "someone/x")
