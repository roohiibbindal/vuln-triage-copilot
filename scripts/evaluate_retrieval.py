"""Evaluate CWE retrieval on held-out test CVEs whose NVD/CNA CWE label is known.

Ground truth: the CVE's labelled CWE ids. "Lenient" also accepts a direct
parent/child of a labelled CWE (NVD often maps to a more general CWE than the
best-fitting one). Compared methods: BM25, dense, two hybrid fusions, cross-encoder
rerank, historical-CVE kNN vote, a supervised classifier, and RRF combinations of them.

Usage:  python scripts/evaluate_retrieval.py [--n 400]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from vulntriage.config import get_settings
from vulntriage.data.cwe import load_catalog
from vulntriage.data.prepare import load_split, save_json
from vulntriage.logging_utils import get_logger
from vulntriage.rag.cwe_classifier import CweClassifier
from vulntriage.rag.retriever import load_retriever, rrf

log = get_logger("evaluate_retrieval")
KS = (1, 3, 5, 10)


def related(catalog) -> dict[str, set[str]]:
    rel: dict[str, set[str]] = {c: {c} for c in catalog}
    for cid, e in catalog.items():
        for p in e.parents:
            rel.setdefault(cid, {cid}).add(p)
            rel.setdefault(p, {p}).add(cid)
    return rel


def score_rankings(rankings: list[list[str]], truths: list[set[str]], rel: dict[str, set[str]]) -> dict:
    out: dict[str, float] = {}
    for k in KS:
        out[f"recall@{k}"] = float(np.mean([bool(set(r[:k]) & t) for r, t in zip(rankings, truths)]))
    lenient = [set().union(*(rel.get(c, {c}) for c in t)) for t in truths]
    out["lenient_recall@5"] = float(np.mean([bool(set(r[:5]) & t) for r, t in zip(rankings, lenient)]))
    out["context_precision@5"] = float(np.mean([len(set(r[:5]) & t) / max(1, len(r[:5])) for r, t in zip(rankings, lenient)]))
    rr = []
    for r, t in zip(rankings, truths):
        rank = next((i + 1 for i, c in enumerate(r[:10]) if c in t), None)
        rr.append(1 / rank if rank else 0.0)
    out["mrr@10"] = float(np.mean(rr))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int)
    args = ap.parse_args()
    s = get_settings()
    cfg = s.rag
    n = args.n or cfg["eval_queries"]
    catalog = load_catalog(s.paths.raw_dir)
    rel = related(catalog)

    test = load_split(s.paths.processed_dir, "test")
    test = test[test["cwe_ids"].map(lambda xs: len(xs) > 0 and any(c in catalog for c in xs))]
    q = test.sample(min(n, len(test)), random_state=s.data["random_seed"]).reset_index(drop=True)
    truths = [set(c for c in xs if c in catalog) for xs in q["cwe_ids"]]
    log.info("%d evaluation queries (%d distinct true CWEs)", len(q), len(set().union(*truths)))

    retr = load_retriever(catalog, s.paths.models_dir / "rag", reranker_model=cfg["reranker_model"])
    N = cfg["candidates_per_retriever"]
    clf = CweClassifier.load(s.paths.models_dir / "cwe_classifier.joblib")
    sup_all = [[c for c, _ in r] for r in clf.rank(q["description"].tolist(), k=10)]
    runs: dict[str, list[list[str]]] = {m: [] for m in
        ("bm25", "dense", "hybrid_weighted", "hybrid_rrf", "hybrid_weighted+rerank", "history_knn_vote",
         "supervised_classifier", "hybrid+knn", "hybrid+rerank+knn", "hybrid+knn+classifier",
         "hybrid+rerank+knn+classifier", "tuned_fusion (served)")}
    fw = retr.fusion_weights
    log.info("fusion weights loaded from models/rag: %s", fw)
    timing: dict[str, list[float]] = {m: [] for m in runs}

    for i, text in enumerate(q["description"]):
        t = time.time(); q_emb = retr.encoder([text]); t_emb = time.time() - t
        t = time.time(); bm = [c for c, _ in retr.bm25_search(text, N)]; timing["bm25"].append(time.time() - t)
        t = time.time(); de = [c for c, _ in retr.dense_search(text, N, q_emb)]; timing["dense"].append(time.time() - t + t_emb)
        t = time.time(); hw = [c for c, _ in retr.hybrid_weighted(text, N, cfg["bm25_weight"], q_emb)]
        timing["hybrid_weighted"].append(time.time() - t + t_emb)
        t = time.time(); hr = [c for c, _ in rrf([bm, de])][:N]; timing["hybrid_rrf"].append(time.time() - t + t_emb)
        t = time.time(); rr = [c for c, _ in retr.rerank(text, hw, cfg["rerank_top_n"])]
        timing["hybrid_weighted+rerank"].append(time.time() - t + timing["hybrid_weighted"][-1])
        t = time.time(); votes, _ = retr.history_vote(text, q_emb=q_emb); kv = [c for c, _ in votes if c in catalog]
        timing["history_knn_vote"].append(time.time() - t + t_emb)
        sup = [c for c in sup_all[i] if c in catalog]
        t = time.time(); clf.rank([text]); t_clf = time.time() - t
        timing["supervised_classifier"].append(t_clf)
        fused = {
            "hybrid+knn": ([hw, kv], timing["hybrid_weighted"][-1] + timing["history_knn_vote"][-1] - t_emb),
            "hybrid+rerank+knn": ([rr, kv], timing["hybrid_weighted+rerank"][-1] + timing["history_knn_vote"][-1] - t_emb),
            "hybrid+knn+classifier": ([hw, kv, sup], timing["hybrid_weighted"][-1] + timing["history_knn_vote"][-1] - t_emb + t_clf),
            "hybrid+rerank+knn+classifier": ([rr, kv, sup], timing["hybrid_weighted+rerank"][-1] + timing["history_knn_vote"][-1] - t_emb + t_clf),
        }
        for name, ranking in zip(list(runs)[:7], (bm, de, hw, hr, rr, kv, sup)):
            runs[name].append(ranking)
        for name, (parts, lat) in fused.items():
            runs[name].append([c for c, _ in rrf(parts)])
            timing[name].append(lat)
        runs["tuned_fusion (served)"].append([c for c, _ in rrf([hw, kv, sup], weights=[fw["catalog"], fw["knn"], fw["classifier"]])])
        timing["tuned_fusion (served)"].append(fused["hybrid+knn+classifier"][1])
        if (i + 1) % 100 == 0:
            log.info("%d/%d queries", i + 1, len(q))

    results = {name: score_rankings(r, truths, rel) | {"mean_latency_ms": round(1000 * float(np.mean(timing[name])), 1)}
               for name, r in runs.items()}

    results["supervised_classifier"]["n_classes"] = len(clf.labels)
    # Share of test queries whose true CWE is outside the classifier's label set (it can never rank them).
    results["supervised_classifier"]["queries_with_unseen_cwe"] = float(np.mean([not (t & clf.labels) for t in truths]))

    save_json({"n_queries": len(q), "split": "test", "config": cfg, "fusion_weights": fw, "results": results},
              s.paths.results_dir / "retrieval_results.json")
    for name, r in results.items():
        log.info("%-24s R@1=%.3f R@5=%.3f MRR=%.3f", name, r["recall@1"], r["recall@5"], r["mrr@10"])


if __name__ == "__main__":
    main()
