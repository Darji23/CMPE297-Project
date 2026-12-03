"""Auto-evaluation of the RAG + multi-agent system (LLMOps / AgentOps).

Two levels:
1. Retrieval eval (no LLM, cheap, whole test set):
   hit@k and MRR – is the gold help article (article of the true intent) in the
   top-k? Variants: semantic-only vs intent-boosted retrieval.
2. End-to-end agent eval (LLM, small sample):
   LLM-as-a-judge scores (faithfulness / relevance / completeness, 1-5),
   faithful-answer rate, escalation rate, regeneration rate, latency per agent
   step and LLM calls per query. Ablation: full RAG pipeline vs. no-RAG LLM.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from supportpilot import tracking
from supportpilot import visualize as viz
from supportpilot.agents import SupportPilot
from supportpilot.classifier import IntentClassifier
from supportpilot.config import ensure_dir, p
from supportpilot.data import load_splits
from supportpilot.llm import LLMClient
from supportpilot.rag import Retriever, normalise_intent


def retrieval_eval(cfg: dict, retriever: Retriever, classifier: IntentClassifier, test: pd.DataFrame,
                   max_k: int = 5) -> tuple[list[dict], dict]:
    rows, summary = [], {}
    preds = [classifier.predict(t).intent for t in test["text"]]
    for variant, boost in (("semantic only", 0.0), ("intent-boosted", cfg["rag"]["intent_boost"])):
        ranks = []
        for text, gold, pred in zip(test["text"], test["label"], preds, strict=True):
            hits = retriever.search(text, max_k, pred, boost)
            ids = [h.intent for h in hits]
            g = normalise_intent(gold)
            ranks.append(ids.index(g) + 1 if g in ids else None)
        for k in range(1, max_k + 1):
            rows.append({"variant": variant, "k": k, "hit_rate": float(np.mean([r is not None and r <= k for r in ranks]))})
        summary[variant] = {
            f"hit@{cfg['rag']['top_k']}": float(np.mean([r is not None and r <= cfg["rag"]["top_k"] for r in ranks])),
            "mrr": float(np.mean([1.0 / r if r else 0.0 for r in ranks])),
        }
    return rows, summary


def agent_eval(cfg: dict, pilot: SupportPilot, sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, (text, gold) in enumerate(zip(sample["text"], sample["label"], strict=True)):
        for variant, use_rag in (("RAG + agents", True), ("LLM only (no RAG)", False)):
            r = pilot.answer(text, use_rag=use_rag)
            row = {
                "variant": variant, "query": text, "gold_intent": gold, "pred_intent": r.intent,
                "intent_correct": normalise_intent(r.intent) == normalise_intent(gold),
                "confidence": r.confidence, "escalated": r.escalated, "regenerated": r.regenerated,
                "gold_in_sources": normalise_intent(gold) in [s["intent"] for s in r.sources],
                "llm_calls": r.usage["llm_calls"], "cost_usd": r.usage.get("cost_usd", 0.0), "answer": r.answer,
                **{k: r.scores.get(k) for k in ("faithfulness", "relevance", "completeness")},
                "judge_reasoning": r.scores.get("reasoning"),
            }
            for s in r.spans:
                row[f"latency_{s['name']}"] = s["latency_ms"]
            rows.append(row)
        print(f"[rag-eval] {i + 1}/{len(sample)}")
    df = pd.DataFrame(rows)
    for col in ("faithfulness", "relevance", "completeness"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for v, g in df.groupby("variant"):
        out[v] = {
            "n": int(len(g)),
            "faithfulness": float(g["faithfulness"].mean()),
            "relevance": float(g["relevance"].mean()),
            "completeness": float(g["completeness"].mean()),
            "faithful_rate": float((g["faithfulness"] >= 4).mean()),
            "escalation_rate": float(g["escalated"].mean()),
            "regeneration_rate": float(g["regenerated"].mean()),
            "intent_accuracy": float(g["intent_correct"].mean()),
            "llm_calls_per_query": float(g["llm_calls"].mean()),
            "cost_usd_per_query": float(g["cost_usd"].mean()),
            "mean_latency_ms": float(g[[c for c in g.columns if c.startswith("latency_")]].sum(axis=1).mean()),
        }
    return out


def run(cfg: dict, llm: LLMClient | None = None, skip_llm: bool = False) -> dict:
    splits, _ = load_splits(cfg)
    reports = p(cfg, "reports_dir")
    figs = ensure_dir(reports / "figures")
    test = splits["test"]
    classifier = IntentClassifier(cfg)
    retriever = Retriever.from_config(cfg)

    ret_sample = test.sample(n=min(1000, len(test)), random_state=cfg["project"]["seed"])
    ret_rows, ret_summary = retrieval_eval(cfg, retriever, classifier, ret_sample)
    viz.retrieval_hits(ret_rows, figs / "rag_retrieval_hit_at_k.png")
    results = {"classifier_backend": classifier.backend, "retrieval": ret_summary}

    if not skip_llm:
        llm = llm or LLMClient(cfg)
        pilot = SupportPilot(cfg, classifier, retriever, llm, log_traces=False)
        sample = test.sample(n=min(cfg["evaluation"]["rag_eval_samples"], len(test)),
                             random_state=cfg["project"]["seed"] + 1)
        df = agent_eval(cfg, pilot, sample)
        df.to_csv(reports / "metrics" / "rag_eval_per_query.csv", index=False)
        results["agent"] = summarise(df)
        results["llm_usage"] = llm.usage.as_dict()
        results["llm_models"] = llm.models
        viz.judge_scores(df, figs / "rag_judge_scores.png")
        viz.latency_breakdown(df[df["variant"] == "RAG + agents"], figs / "rag_latency_breakdown.png")
        abl = [{"variant": v, "faithfulness": s["faithfulness"]} for v, s in results["agent"].items()]
        viz.ablation_bars(abl, "faithfulness", "Ablation: answer faithfulness with vs. without RAG",
                          figs / "rag_ablation_faithfulness.png")

    tracking.save_json(results, reports / "metrics" / "rag_eval.json")  # save before tracking: never lose a paid run
    with tracking.run("rag_eval", cfg, tags={"stage": "rag_eval"}) as mlf:
        tracking.log_metrics(mlf, results.get("agent", {}), prefix="agent.")
        tracking.log_metrics(mlf, ret_summary, prefix="retrieval.")
        tracking.log_artifacts(mlf, figs, "figures")
    import matplotlib.pyplot as plt

    plt.close("all")
    print(f"[rag-eval] retrieval: {ret_summary}")
    if "agent" in results:
        print(f"[rag-eval] LLM cost this run=${llm.usage.cost_usd:.4f} (total spent: ${llm.total_spend():.4f})")
        for v, s in results["agent"].items():
            print(f"[rag-eval] {v}: faithfulness={s['faithfulness']:.2f} relevance={s['relevance']:.2f} "
                  f"escalation={s['escalation_rate']:.2f}")
    return results
