"""End-to-end smoke tests with the TF-IDF classifier and the mock LLM (no network, no GPU)."""

import json
from pathlib import Path

from supportpilot import baseline, evaluate, monitoring, rag_eval, zeroshot
from supportpilot.agents import SupportPilot
from supportpilot.cli import _gate
from supportpilot.llm import LLMClient


def test_full_offline_pipeline(prepared):
    cfg = prepared
    res = baseline.run(cfg)
    assert res["test"]["macro_f1"] > 0.5
    assert Path(cfg["paths"]["models_dir"], "baseline", "tfidf_logreg.joblib").exists()

    zeroshot.run(cfg, llm=LLMClient(cfg))
    table = evaluate.run(cfg)
    assert {"TF-IDF+LR", "Zero-shot LLM"} <= set(table["model"])
    figs = Path(cfg["paths"]["reports_dir"], "figures")
    for f in ("model_comparison.png", "confusion_baseline.png", "reliability_baseline.png",
              "per_class_f1_baseline.png", "learning_curve_baseline.png", "eda_class_distribution.png"):
        assert (figs / f).exists(), f

    out = rag_eval.run(cfg, llm=LLMClient(cfg))
    assert "intent-boosted" in out["retrieval"]
    assert out["agent"]["RAG + agents"]["faithfulness"] == 4.0
    assert (figs / "rag_judge_scores.png").exists()

    monitoring.simulate(cfg, n=40)
    rep = monitoring.report(cfg)
    assert rep["n_production"] == 40
    assert _gate(cfg) in (0, 1)
    assert json.loads(Path(cfg["paths"]["reports_dir"], "metrics", "rag_eval.json").read_text())


def test_agent_workflow_and_trace(prepared):
    cfg = prepared
    baseline.run(cfg)
    pilot = SupportPilot(cfg, llm=LLMClient(cfg))
    r = pilot.answer("my new card has not arrived yet card delivery")
    assert r.intent and 0 <= r.confidence <= 1
    assert r.sources and r.scores["faithfulness"] == 4
    names = [s["name"] for s in r.spans]
    assert names == ["intent_agent", "retriever_agent", "responder_agent", "judge_agent"]
    assert Path(cfg["paths"]["logs_dir"], "traces.jsonl").exists()

    # multimodal path + no-RAG ablation path
    r2 = pilot.answer("what is this?", image_bytes=b"\x89PNG fake", use_rag=False)
    assert r2.image_description and r2.spans[0]["name"] == "vision_agent" and not r2.sources


def test_low_confidence_escalates(prepared):
    cfg = prepared
    baseline.run(cfg)
    cfg["agents"]["escalate_below_confidence"] = 1.01  # force escalation
    r = SupportPilot(cfg, llm=LLMClient(cfg), log_traces=False).answer("hello")
    assert r.escalated and "confidence" in r.escalation_reason
