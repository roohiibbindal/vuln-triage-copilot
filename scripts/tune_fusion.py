"""Tune the RRF weights (catalog retrieval, historical kNN vote, supervised classifier) on VALIDATION CVEs.

Leakage controls, so the weights never see test data or their own answers:
  * queries are validation CVEs; the test split is not touched;
  * a temporary classifier is fitted on the train split only;
  * every validation CVE is excluded from the kNN history (the index holds train+val).
Writes models/rag/fusion_weights.json, which the retriever loads.

Usage:  python scripts/tune_fusion.py [--n 300]
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from vulntriage.config import get_settings
from vulntriage.data.cwe import load_catalog
from vulntriage.data.prepare import load_split, save_json
from vulntriage.logging_utils import get_logger
from vulntriage.rag.cwe_classifier import CweClassifier
from vulntriage.rag.retriever import load_retriever, rrf

log = get_logger("tune_fusion")


def recall_at(rankings, truths, k: int) -> float:
    return float(np.mean([bool(set(r[:k]) & t) for r, t in zip(rankings, truths)]))


def mrr(rankings, truths) -> float:
    out = []
    for r, t in zip(rankings, truths):
        rank = next((i + 1 for i, c in enumerate(r[:10]) if c in t), None)
        out.append(1 / rank if rank else 0.0)
    return float(np.mean(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    s = get_settings()
    cfg = s.rag
    catalog = load_catalog(s.paths.raw_dir)
    train = load_split(s.paths.processed_dir, "train", labelled_only=False)
    val = load_split(s.paths.processed_dir, "val", labelled_only=False)
    clf = CweClassifier.fit(train, seed=s.data["random_seed"])
    retr = load_retriever(catalog, s.paths.models_dir / "rag")

    q = val[val["cwe_ids"].map(lambda xs: any(c in catalog for c in xs))].sample(args.n, random_state=11).reset_index(drop=True)
    truths = [{c for c in xs if c in catalog} for xs in q["cwe_ids"]]
    val_ids = set(val["cve_id"])
    cat_r, knn_r = [], []
    for text in q["description"]:
        e = retr.encoder([text])
        cat_r.append([c for c, _ in retr.hybrid_weighted(text, cfg["candidates_per_retriever"], cfg["bm25_weight"], e)])
        votes, _ = retr.history_vote(text, q_emb=e, exclude_ids=val_ids)
        knn_r.append([c for c, _ in votes if c in catalog])
    clf_r = [[c for c, _ in r if c in catalog] for r in clf.rank(q["description"].tolist(), k=10)]

    # Objective: recall@4, because the top-4 CWEs are exactly what the LLM receives as context;
    # MRR breaks ties (it rewards putting the right CWE first, which the UI shows first).
    grid = {}
    for wc, wk, wl in itertools.product((0.5, 1.0), (0.5, 1.0, 2.0), (1.0, 2.0, 3.0, 4.0, 6.0)):
        fused = [[c for c, _ in rrf([a, b, c], weights=[wc, wk, wl])] for a, b, c in zip(cat_r, knn_r, clf_r)]
        grid[f"{wc}/{wk}/{wl}"] = {"recall@4": recall_at(fused, truths, 4), "mrr@10": mrr(fused, truths)}
    best = max(grid, key=lambda g: (grid[g]["recall@4"], grid[g]["mrr@10"]))
    wc, wk, wl = map(float, best.split("/"))
    out = {"objective": "max recall@4 (LLM context size), tie-break MRR@10",
           "weights": {"catalog": wc, "knn": wk, "classifier": wl}, "val_best": grid[best],
           "val_equal_weights": grid["1.0/1.0/1.0"],
           "val_classifier_only": {"recall@4": recall_at(clf_r, truths, 4), "mrr@10": mrr(clf_r, truths)},
           "val_catalog_only": {"recall@4": recall_at(cat_r, truths, 4), "mrr@10": mrr(cat_r, truths)},
           "n_queries": len(q), "grid": grid}
    (s.paths.models_dir / "rag" / "fusion_weights.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    save_json(out, s.paths.results_dir / "fusion_tuning.json")
    log.info("best weights catalog/knn/classifier = %s: %s | equal %s | classifier only %s",
             best, grid[best], grid["1.0/1.0/1.0"], out["val_classifier_only"])


if __name__ == "__main__":
    main()
