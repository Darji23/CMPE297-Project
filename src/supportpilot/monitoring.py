"""Production monitoring: data drift + prediction drift + quality signals.

Reference window : the classifier's predictions on the held-out test set.
Current window   : production requests logged by the app / Lambda (logs/traces.jsonl).

Checks (thresholds are conventional rules of thumb):
* confidence drift – two-sample Kolmogorov–Smirnov test (alert if p < 0.01)
* input drift      – Population Stability Index of query length (alert if PSI > 0.2)
* prediction drift – Jensen–Shannon distance of predicted-intent distribution (alert if > 0.3)
* low-confidence rate and escalation rate (share of traffic handed to humans)
* mean LLM-judge faithfulness on live traffic (online auto-evaluation)

``simulate`` replays held-out queries plus out-of-domain queries through the
classifier to create a realistic production log for the demo – no LLM calls.
"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from supportpilot import visualize as viz
from supportpilot.classifier import IntentClassifier
from supportpilot.config import ensure_dir, p
from supportpilot.data import load_splits

OUT_OF_DOMAIN = [
    "can I get a mortgage with you",
    "what's the weather tomorrow",
    "do you offer student loans",
    "how do I buy bitcoin in the app",
    "my crypto wallet transfer is missing",
    "can I open a joint business account",
    "what is the interest rate on savings",
    "I want to invest in stocks",
    "how do I apply for a credit card with cashback",
    "can my kid have an account",
    "tell me a joke",
    "is there a branch near me",
]


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-6, None), np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def simulate(cfg: dict, n: int = 300, drift_share: float = 0.2) -> int:
    splits, _ = load_splits(cfg)
    clf = IntentClassifier(cfg)
    rng = random.Random(cfg["project"]["seed"])
    texts = splits["test"].sample(n=int(n * (1 - drift_share)), random_state=7)["text"].tolist()
    texts += [rng.choice(OUT_OF_DOMAIN) for _ in range(int(n * drift_share))]
    rng.shuffle(texts)
    logs = ensure_dir(p(cfg, "logs_dir"))
    thr = cfg["agents"]["escalate_below_confidence"]
    with open(logs / "traces.jsonl", "a") as f:
        for t in texts:
            t0 = time.perf_counter()
            pred = clf.predict(t)
            f.write(json.dumps({
                "request_id": f"sim-{rng.getrandbits(32):08x}", "query": t, "intent": pred.intent,
                "confidence": pred.confidence, "escalated": pred.confidence < thr, "scores": {},
                "usage": {"total_latency_ms": round((time.perf_counter() - t0) * 1000, 1)},
                "timestamp": datetime.now(timezone.utc).isoformat(), "source": "simulation",
            }) + "\n")
    print(f"[monitor] simulated {len(texts)} requests ({drift_share:.0%} out-of-domain) -> {logs / 'traces.jsonl'}")
    return len(texts)


def load_logs(cfg: dict) -> pd.DataFrame:
    path = p(cfg, "logs_dir") / "traces.jsonl"
    if not path.exists():
        raise FileNotFoundError("No production logs yet: use the app or run `python -m supportpilot simulate`.")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    df["text"] = df["query"]
    df["pred"] = df["intent"]
    df["faithfulness"] = df["scores"].map(lambda s: (s or {}).get("faithfulness"))
    return df


def report(cfg: dict) -> dict:
    reports = p(cfg, "reports_dir")
    pred_dir = reports / "predictions"
    ref_file = next((pred_dir / f"{m}_test.csv" for m in ("distilbert", "baseline")
                     if (pred_dir / f"{m}_test.csv").exists()), None)
    if ref_file is None:
        raise FileNotFoundError("No reference predictions – run training/baseline first.")
    ref = pd.read_csv(ref_file)
    cur = load_logs(cfg)
    thr = cfg["agents"]["escalate_below_confidence"]

    ks = ks_2samp(ref["confidence"], cur["confidence"])
    length_psi = psi(ref["text"].str.split().str.len().to_numpy(), cur["text"].str.split().str.len().to_numpy())
    labels = sorted(set(ref["pred"]) | set(cur["pred"]))
    rd = ref["pred"].value_counts(normalize=True).reindex(labels, fill_value=0).to_numpy()
    cd = cur["pred"].value_counts(normalize=True).reindex(labels, fill_value=0).to_numpy()
    js = float(jensenshannon(rd, cd))
    faith = pd.to_numeric(cur["faithfulness"], errors="coerce").dropna()

    result = {
        "reference": ref_file.name,
        "n_reference": int(len(ref)),
        "n_production": int(len(cur)),
        "confidence_ks_stat": float(ks.statistic),
        "confidence_ks_pvalue": float(ks.pvalue),
        "query_length_psi": length_psi,
        "intent_js_distance": js,
        "low_confidence_rate_reference": float((ref["confidence"] < thr).mean()),
        "low_confidence_rate_production": float((cur["confidence"] < thr).mean()),
        "escalation_rate_production": float(cur["escalated"].mean()),
        "live_judge_faithfulness": float(faith.mean()) if len(faith) else None,
    }
    alerts = []
    if result["confidence_ks_pvalue"] < 0.01:
        alerts.append("confidence distribution drifted (KS p<0.01) – possible new/unknown intents")
    if length_psi > 0.2:
        alerts.append(f"query-length PSI {length_psi:.2f} > 0.2")
    if js > 0.3:
        alerts.append(f"intent distribution JS distance {js:.2f} > 0.3")
    if result["low_confidence_rate_production"] > 2 * max(result["low_confidence_rate_reference"], 0.01):
        alerts.append("low-confidence rate more than doubled vs reference – consider active-learning relabelling")
    result["alerts"] = alerts
    result["recommendation"] = ("retrain: label the low-confidence production queries and add them to the training data"
                                if alerts else "no action")

    out = ensure_dir(reports / "monitoring")
    (out / "drift_report.json").write_text(json.dumps(result, indent=2))
    cur[cur["confidence"] < thr][["text", "pred", "confidence"]].to_csv(out / "low_confidence_queries.csv", index=False)
    viz.drift_panel(ref, cur, out / "drift_panel.png")
    import matplotlib.pyplot as plt

    plt.close("all")
    print(json.dumps(result, indent=2))
    return result
