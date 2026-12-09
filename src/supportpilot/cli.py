"""Command-line entry point:  python -m supportpilot <command> [--set key=value ...]

Pipeline order (see README / Makefile):
  data -> baseline -> [tune] -> train -> zeroshot -> evaluate -> rag-eval -> gate
  simulate -> monitor          (production monitoring demo)
  ask "question"               (one query through the full agent workflow)
  llm-check                    (verify API key + configured models, prints spend so far)
  hub-upload --repo user/name  (release the fine-tuned model to the Hugging Face Hub)
"""

from __future__ import annotations

import argparse
import json
import sys

from supportpilot.config import load_config


def _gate(cfg: dict) -> int:
    """Quality gate: fail (exit 1) if a model is worse than the configured thresholds."""
    from supportpilot.config import p

    g = cfg["evaluation"]["quality_gate"]
    m = p(cfg, "reports_dir") / "metrics"
    checks = []

    def load(name):
        f = m / f"{name}.json"
        return json.loads(f.read_text()) if f.exists() else None

    if (b := load("baseline")):
        checks.append(("baseline test macro-F1", b["test"]["macro_f1"], g["baseline_macro_f1"]))
    if (d := load("distilbert")):
        checks.append(("distilbert test macro-F1", d["test"]["macro_f1"], g["transformer_macro_f1"]))
    if (r := load("rag_eval")):
        boosted = r["retrieval"].get("intent-boosted", {})
        hit_key = next((k for k in boosted if k.startswith("hit@")), None)
        if hit_key:
            checks.append((f"retrieval {hit_key}", boosted[hit_key], g["retrieval_hit_at_k"]))
        if "agent" in r and "RAG + agents" in r["agent"]:
            checks.append(("judge faithfulness", r["agent"]["RAG + agents"]["faithfulness"], g["judge_faithfulness"]))
    if not checks:
        print("[gate] no metrics found – run the pipeline first")
        return 1
    ok = True
    for name, val, thr in checks:
        status = "PASS" if val >= thr else "FAIL"
        ok &= val >= thr
        print(f"[gate] {status}  {name}: {val:.4f} (threshold {thr})")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="supportpilot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["data", "baseline", "tune", "train", "zeroshot", "evaluate", "rag-eval",
                                        "gate", "simulate", "monitor", "ask", "llm-check", "hub-upload", "all-offline"])
    ap.add_argument("text", nargs="?", help="question for `ask`")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="override config, e.g. --set transformer.epochs=1")
    ap.add_argument("--no-aug", action="store_true", help="train on the non-augmented split (ablation)")
    ap.add_argument("--use-best-params", action="store_true", help="train with the best Optuna parameters")
    ap.add_argument("--skip-llm", action="store_true", help="rag-eval: retrieval metrics only, no LLM calls")
    ap.add_argument("--image", default=None, help="ask: path to a screenshot to attach")
    ap.add_argument("-n", type=int, default=300, help="simulate: number of requests")
    ap.add_argument("--repo", default=None, help="hub-upload: Hugging Face repo id, e.g. user/supportpilot-intent-distilbert")
    ap.add_argument("--private", action="store_true", help="hub-upload: create the Hub repo as private")
    ap.add_argument("--force", action="store_true", help="hub-upload: release even if the quality gate fails")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    aug = False if args.no_aug else None

    if args.command == "data":
        from supportpilot.data import prepare

        prepare(cfg)
    elif args.command == "baseline":
        from supportpilot.baseline import run

        run(cfg, aug)
    elif args.command == "tune":
        from supportpilot.tune import run

        run(cfg)
    elif args.command == "train":
        from supportpilot.train import run

        if args.use_best_params:
            from supportpilot.tune import best_params

            cfg["transformer"].update(best_params(cfg))
            print(f"[train] using tuned params {best_params(cfg)}")
        run(cfg, aug)
    elif args.command == "zeroshot":
        from supportpilot.zeroshot import run

        run(cfg)
    elif args.command == "evaluate":
        from supportpilot.evaluate import run

        run(cfg)
    elif args.command == "rag-eval":
        from supportpilot.rag_eval import run

        run(cfg, skip_llm=args.skip_llm)
    elif args.command == "gate":
        sys.exit(_gate(cfg))
    elif args.command == "simulate":
        from supportpilot.monitoring import simulate

        simulate(cfg, n=args.n)
    elif args.command == "monitor":
        from supportpilot.monitoring import report

        report(cfg)
    elif args.command == "ask":
        from supportpilot.agents import SupportPilot

        if not args.text:
            ap.error("ask needs a question, e.g. ask \"my card hasn't arrived\"")
        img = open(args.image, "rb").read() if args.image else None
        r = SupportPilot(cfg).answer(args.text, image_bytes=img)
        print(f"\nIntent: {r.intent} ({r.confidence:.2f})  escalated={r.escalated} {r.escalation_reason or ''}")
        print(f"Sources: {[s['title'] for s in r.sources]}")
        print(f"Judge: {r.scores}   LLM calls: {r.usage['llm_calls']}  cost: ${r.usage.get('cost_usd', 0):.5f}\n\n{r.answer}\n")
        for s in r.spans:
            print(f"  · {s['name']:<22} {s['latency_ms']:>8.1f} ms")
    elif args.command == "llm-check":
        from supportpilot.llm import check

        print(json.dumps(check(cfg), indent=2))
    elif args.command == "hub-upload":
        from supportpilot.hub import upload

        if not args.repo:
            ap.error("hub-upload needs --repo <hf-username>/<model-name>")
        upload(cfg, args.repo, private=args.private, force=args.force)
    elif args.command == "all-offline":
        # quick end-to-end check without GPU or API keys (smoke test)
        from supportpilot import baseline, data, evaluate, rag_eval

        data.prepare(cfg)
        baseline.run(cfg)
        evaluate.run(cfg)
        rag_eval.run(cfg, skip_llm=True)


if __name__ == "__main__":
    main()
