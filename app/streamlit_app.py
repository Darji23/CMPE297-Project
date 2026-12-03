"""SupportPilot – Streamlit demo app.

Run locally:   python -m streamlit run app/streamlit_app.py
Deploy free:   Streamlit Community Cloud (main file: app/streamlit_app.py) or a
               Hugging Face Space. Put FIREWORKS_API_KEY in the app's secrets.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Streamlit secrets -> environment (Streamlit Cloud / HF Spaces)
try:
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ.setdefault(k, v)
except Exception:
    pass

from supportpilot.agents import SupportPilot  # noqa: E402
from supportpilot.config import load_config  # noqa: E402

st.set_page_config(page_title="SupportPilot", page_icon="💬", layout="wide")
CFG = load_config()
REPORTS = Path(CFG["paths"]["reports_dir"])

EXAMPLES = [
    "My card still hasn't arrived, it's been over a week",
    "Why was I charged a fee when I took out cash?",
    "I think someone used my card details online",
    "How long does a transfer to Europe take?",
    "The app keeps rejecting my ID photo",
    "Can I get a mortgage with you?",
]


@st.cache_resource(show_spinner="Loading models (classifier + embeddings)…")
def get_pilot(provider: str) -> SupportPilot:
    from supportpilot.llm import LLMClient

    return SupportPilot(CFG, llm=LLMClient(CFG, provider=provider))


def provider_available(name: str) -> bool:
    if name == "mock":
        return True
    return bool(os.environ.get(CFG["providers"][name]["api_key_env"]))


# ------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("💬 SupportPilot")
    st.caption("Multi-agent RAG assistant for a **fictional** bank · CMPE 297 project")
    providers = [p for p in ("fireworks", "github", "gemini", "groq") if provider_available(p)] + ["mock"]
    provider = st.selectbox("LLM provider", providers, help="'mock' = offline demo without an API key.")
    if provider == "mock":
        st.warning("No API key found – using the offline mock LLM. Add FIREWORKS_API_KEY to .env or app secrets.")
    use_rag = st.toggle("Use RAG (retrieve help articles)", value=True)
    use_judge = st.toggle("LLM-as-judge auto-evaluation", value=True)
    st.divider()
    st.markdown("**Team**: Abhishek Darji · Aniket Anil Naik")

try:
    pilot = get_pilot(provider)
except FileNotFoundError as e:
    st.error(f"{e}\n\nRun `python -m supportpilot data` and `python -m supportpilot baseline` first.")
    st.stop()
st.sidebar.caption(f"Intent classifier backend: `{pilot.classifier.backend}`")
st.sidebar.caption("LLMs: " + " · ".join(f"{r}: `{m.split('/')[-1]}`" for r, m in pilot.llm.models.items()))

tab_chat, tab_metrics, tab_rag, tab_monitor, tab_about = st.tabs(
    ["Assistant", "Model metrics", "RAG / agent evaluation", "Monitoring", "How it works"])

# ---------------------------------------------------------------------------------- chat
with tab_chat:
    st.subheader("Ask a banking support question")
    cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 3].button(ex, key=f"ex{i}", width="stretch"):
            st.session_state["query"] = ex
    query = st.text_area("Your message", key="query", height=90, placeholder="e.g. my card payment was declined twice")
    image = st.file_uploader("Optional: attach a screenshot (multimodal)", type=["png", "jpg", "jpeg"])
    if st.button("Send", type="primary", disabled=not query):
        with st.spinner("Agents working…"):
            img = image.getvalue() if image else None
            res = pilot.answer(query, image_bytes=img, image_mime=image.type if image else "image/png",
                               use_rag=use_rag, judge=use_judge)
        st.session_state["last"] = res

    res = st.session_state.get("last")
    if res:
        left, right = st.columns([3, 2])
        with left:
            st.markdown("#### Answer")
            if res.escalated:
                st.warning(f"Escalated to a human agent – {res.escalation_reason}")
            st.markdown(res.answer)
            if res.image_description:
                st.info(f"🖼️ Vision agent: {res.image_description}")
            if res.sources:
                st.markdown("**Sources:** " + " · ".join(f"{s['title']} ({s['score']:.2f})" for s in res.sources))
        with right:
            st.markdown("#### Intent")
            st.metric("Predicted intent", res.intent.replace("_", " "), f"confidence {res.confidence:.2f}")
            st.dataframe(pd.DataFrame(res.top_intents, columns=["intent", "probability"]), hide_index=True)
            if res.scores:
                st.markdown("#### LLM-judge scores (1–5)")
                c1, c2, c3 = st.columns(3)
                c1.metric("Faithfulness", res.scores.get("faithfulness"))
                c2.metric("Relevance", res.scores.get("relevance"))
                c3.metric("Completeness", res.scores.get("completeness"))
                st.caption(res.scores.get("reasoning", ""))
        with st.expander("Agent trace (AgentOps)", expanded=False):
            spans = pd.DataFrame([{"step": s["name"], "latency_ms": s["latency_ms"]} for s in res.spans])
            st.bar_chart(spans, x="step", y="latency_ms")
            st.json(res.to_dict()["spans"])
            st.caption(f"LLM calls: {res.usage['llm_calls']} · cost ${res.usage.get('cost_usd', 0):.5f} · total latency {res.usage['total_latency_ms']} ms · "
                       f"request id {res.request_id}")


# ------------------------------------------------------------------------------ figures
def show_figures(names: list[tuple[str, str]]):
    for fname, caption in names:
        f = REPORTS / "figures" / fname
        if f.exists():
            st.image(str(f), caption=caption, width="stretch")


with tab_metrics:
    st.subheader("Intent classifier – held-out test set")
    comp = REPORTS / "metrics" / "model_comparison.csv"
    if comp.exists():
        st.dataframe(pd.read_csv(comp).round(4), hide_index=True)
    else:
        st.info("Run the training + `python -m supportpilot evaluate` to populate this tab.")
    show_figures([
        ("model_comparison.png", "Model comparison"),
        ("training_curves.png", "DistilBERT training curves"),
        ("per_class_f1_distilbert.png", "Per-intent F1"),
        ("confusion_distilbert.png", "Confusion matrix"),
        ("top_confusions_distilbert.png", "Most frequent confusions"),
        ("reliability_distilbert.png", "Calibration"),
        ("selective_prediction_distilbert.png", "Escalation threshold trade-off"),
        ("pr_curves_distilbert.png", "Precision-recall curves"),
        ("tsne_distilbert.png", "t-SNE of embeddings"),
        ("tuning_history.png", "Optuna tuning"),
        ("ablation_augmentation.png", "Augmentation ablation"),
    ])

with tab_rag:
    st.subheader("Auto-evaluation of the RAG + multi-agent workflow")
    f = REPORTS / "metrics" / "rag_eval.json"
    if f.exists():
        d = json.loads(f.read_text())
        st.json(d.get("retrieval", {}))
        if "agent" in d:
            st.dataframe(pd.DataFrame(d["agent"]).T.round(3))
    else:
        st.info("Run `python -m supportpilot rag-eval` to populate this tab.")
    show_figures([
        ("rag_retrieval_hit_at_k.png", "Retrieval hit@k"),
        ("rag_judge_scores.png", "LLM-judge score distribution"),
        ("rag_ablation_faithfulness.png", "RAG ablation"),
        ("rag_latency_breakdown.png", "Latency per agent"),
    ])

with tab_monitor:
    st.subheader("Production monitoring & drift")
    f = REPORTS / "monitoring" / "drift_report.json"
    if f.exists():
        d = json.loads(f.read_text())
        for a in d.get("alerts", []):
            st.error(a)
        st.json(d)
        img = REPORTS / "monitoring" / "drift_panel.png"
        if img.exists():
            st.image(str(img), width="stretch")
    else:
        st.info("Run `python -m supportpilot simulate` then `python -m supportpilot monitor`.")

with tab_about:
    st.markdown((ROOT / "docs" / "architecture.md").read_text() if (ROOT / "docs" / "architecture.md").exists()
                else "See README.md")
