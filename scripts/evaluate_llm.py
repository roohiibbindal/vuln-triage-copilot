"""Evaluate generated triage reports on held-out test CVEs.

Measured per report:
  - schema validity (first attempt / after one repair attempt) and fallback rate
  - grounding: selected CWE inside the retrieved context, action citations inside the context,
    lexical support of each action by the cited CWE's mitigation text, component found in the description
  - hallucination flag: any CWE id cited that was not in the context
  - CWE choice accuracy against the NVD/CNA label (exact, and lenient = parent/child)
  - answer relevance: cosine similarity between the summary and the CVE description (MiniLM embeddings)
  - latency, prompt/completion tokens, tokens per second
The template baseline (top retrieved CWE, no LLM) is scored on the same CVEs for comparison.

Usage:  python scripts/evaluate_llm.py [--n 25]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from vulntriage.config import get_settings
from vulntriage.data.prepare import load_split, save_json
from vulntriage.inference.pipeline import TriageService
from vulntriage.llm.report import fallback_report, generate_report, grounding_checks
from vulntriage.logging_utils import get_logger

log = get_logger("evaluate_llm")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    args = ap.parse_args()
    s = get_settings()
    svc = TriageService(s, load_llm=True)
    if svc.llm is None:
        raise SystemExit("No LLM backend available; set VT_LLM_BACKEND=transformers or start Ollama.")
    test = load_split(s.paths.processed_dir, "test")
    test = test[test["cwe_ids"].map(len) > 0]
    sample = test.sample(args.n, random_state=7).reset_index(drop=True)
    related = {c: {c, *e.parents} for c, e in svc.catalog.items()}
    for c, e in svc.catalog.items():
        for p in e.parents:
            related.setdefault(p, {p}).add(c)

    items = []
    for i, row in sample.iterrows():
        pred = svc.predict_cvss(row["description"])
        cands = svc.retrieve(row["description"], exclude_ids={row["cve_id"]})["candidates"][:4]
        t0 = time.time()
        out = generate_report(svc.llm, row["description"], pred, cands, s.llm["max_new_tokens"])
        wall = time.time() - t0
        rep, g, u = out["report"], out["grounding"], out["usage"]
        truth = set(row["cwe_ids"])
        lenient = set().union(*(related.get(c, {c}) for c in truth))
        emb = svc.retriever.encoder([rep["summary"], row["description"]])
        tmpl = fallback_report(row["description"], cands)
        cited = {rep["selected_cwe"], *[a["source"].upper() for a in rep["recommended_actions"]]}
        items.append({
            "cve_id": row["cve_id"],
            "generated_by": out["generated_by"],
            "first_attempt_valid": out["generated_by"] == "llm" and u["attempts"] == 1,
            "attempts": u["attempts"],
            "selected_cwe": rep["selected_cwe"],
            "true_cwes": sorted(truth),
            "cwe_exact": rep["selected_cwe"] in truth,
            "cwe_lenient": rep["selected_cwe"] in lenient,
            "template_cwe_exact": tmpl.selected_cwe in truth,
            "true_cwe_in_context": bool(truth & {c["cwe_id"] for c in cands}),
            "hallucinated_cwe": bool(cited - {c["cwe_id"] for c in cands}),
            "selected_cwe_in_context": g["selected_cwe_in_context"],
            "action_sources_in_context": g["action_sources_in_context"],
            "mean_action_support": g["mean_action_support"],
            "component_grounded": g["component_grounded_in_description"],
            "answer_relevance": float(emb[0] @ emb[1]),
            "seconds": round(wall, 2),
            "prompt_tokens": u["prompt_tokens"],
            "completion_tokens": u["completion_tokens"],
            "errors": out["errors"],
            "summary": rep["summary"],
        })
        log.info("%d/%d %s by=%s cwe=%s truth=%s %.1fs", i + 1, len(sample), row["cve_id"], out["generated_by"],
                 rep["selected_cwe"], sorted(truth), wall)

    llm_items = [x for x in items if x["generated_by"] == "llm"]
    m = lambda key, xs=items: float(np.mean([float(x[key]) for x in xs])) if xs else None  # noqa: E731
    summary = {
        "llm_output_rate": len(llm_items) / len(items),
        "first_attempt_valid_rate": m("first_attempt_valid"),
        "fallback_rate": 1 - len(llm_items) / len(items),
        "hallucinated_cwe_rate": m("hallucinated_cwe", llm_items),
        "selected_cwe_in_context_rate": m("selected_cwe_in_context", llm_items),
        "action_sources_in_context": m("action_sources_in_context", llm_items),
        "mean_action_lexical_support": m("mean_action_support", llm_items),
        "component_grounded_rate": m("component_grounded", llm_items),
        "answer_relevance_mean_cosine": m("answer_relevance", llm_items),
        "cwe_exact_accuracy_llm": m("cwe_exact", llm_items),
        "cwe_lenient_accuracy_llm": m("cwe_lenient", llm_items),
        "cwe_exact_accuracy_top1_retrieval": m("template_cwe_exact"),
        "true_cwe_in_context_rate": m("true_cwe_in_context"),
        "latency_s_mean": m("seconds"),
        "latency_s_p90": float(np.percentile([x["seconds"] for x in items], 90)),
        "completion_tokens_mean": m("completion_tokens"),
        "prompt_tokens_mean": m("prompt_tokens"),
        "tokens_per_second": float(sum(x["completion_tokens"] for x in items) / sum(x["seconds"] for x in items)),
        "cost_usd": 0.0,
    }
    save_json({"n": len(items), "backend": svc.llm.name, "model": svc.llm.model, "summary": summary, "items": items},
              s.paths.results_dir / "llm_eval.json")
    for k, v in summary.items():
        log.info("%-36s %s", k, round(v, 4) if isinstance(v, float) else v)


if __name__ == "__main__":
    main()
