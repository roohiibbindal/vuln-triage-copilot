"""Hybrid retrieval over two corpora.

1. CWE catalog (chunked weakness descriptions) - BM25 + dense (FAISS) + optional cross-encoder rerank.
2. Historical CVEs (earlier, already-labelled CVEs) - dense kNN; their CWE labels vote for candidates
   and their vectors are shown to the analyst as precedents.

The two CWE rankings are combined with reciprocal-rank fusion.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from vulntriage.data.cwe import CweEntry, build_chunks
from vulntriage.logging_utils import get_logger

log = get_logger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+(?:[\-_.][a-z0-9]+)*")
_STOP = set(
    "a an the of in on for to and or is are be by with via that this which from as at it its can could may "
    "allows allow allowed attacker attackers user users vulnerability vulnerable issue version versions".split()
)


def bm25_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


def rrf(rankings: Iterable[Sequence[str]], k: int = 60, weights: Sequence[float] | None = None) -> list[tuple[str, float]]:
    """Reciprocal-rank fusion: score(d) = sum_i w_i / (k + rank_i(d))."""
    scores: dict[str, float] = defaultdict(float)
    rankings = list(rankings)
    weights = weights or [1.0] * len(rankings)
    for w, ranking in zip(weights, rankings):
        for r, doc in enumerate(ranking):
            scores[doc] += w / (k + r + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


@dataclass
class Hit:
    cwe_id: str
    score: float
    name: str = ""
    chunk: str = ""


class Encoder:
    """Lazy sentence-transformers wrapper (normalised embeddings => inner product = cosine)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    def __call__(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


class CweRetriever:
    def __init__(self, catalog: dict[str, CweEntry], chunks: list[dict], chunk_emb: np.ndarray, encoder: Encoder,
                 history: pd.DataFrame | None = None, history_emb: np.ndarray | None = None, reranker=None,
                 cwe_classifier=None):
        self.catalog = catalog
        self.chunks = chunks
        self.encoder = encoder
        self.bm25 = BM25Okapi([bm25_tokens(c["text"]) for c in chunks])
        self.index = faiss.IndexFlatIP(chunk_emb.shape[1])
        self.index.add(chunk_emb)
        self.history = history
        self.hist_index = None
        if history is not None and history_emb is not None:
            self.hist_index = faiss.IndexFlatIP(history_emb.shape[1])
            self.hist_index.add(history_emb)
        self.reranker = reranker
        self.cwe_classifier = cwe_classifier
        # RRF weights for (catalog, history kNN, classifier); tuned on validation by scripts/tune_fusion.py
        self.fusion_weights = {"catalog": 1.0, "knn": 1.0, "classifier": 1.0}
        self.first_chunk = {c["cwe_id"]: c["text"] for c in reversed(chunks)}  # chunk #0 wins

    # ---- individual retrievers -------------------------------------------------------------
    def _aggregate(self, chunk_idx: np.ndarray, scores: np.ndarray) -> list[tuple[str, float]]:
        best: dict[str, float] = {}
        for i, s in zip(chunk_idx, scores):
            cid = self.chunks[int(i)]["cwe_id"]
            best[cid] = max(best.get(cid, -1e9), float(s))
        return sorted(best.items(), key=lambda kv: -kv[1])

    def bm25_search(self, query: str, n: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(bm25_tokens(query))
        top = np.argsort(scores)[::-1][: n * 4]
        return self._aggregate(top, scores[top])[:n]

    def dense_search(self, query: str, n: int, q_emb: np.ndarray | None = None) -> list[tuple[str, float]]:
        q = self.encoder([query]) if q_emb is None else q_emb.reshape(1, -1)
        scores, idx = self.index.search(q, n * 4)
        return self._aggregate(idx[0], scores[0])[:n]

    def history_vote(self, query: str, n_neighbors: int = 25, q_emb: np.ndarray | None = None,
                     exclude_ids: set[str] | None = None, min_similarity: float = 0.3) -> tuple[list[tuple[str, float]], list[dict]]:
        """Similarity-weighted CWE vote from the nearest historical CVEs, plus the neighbours themselves.

        Neighbours below `min_similarity` (cosine) are ignored: an unrelated nearest neighbour
        should not get a vote just because the history has nothing closer.
        """
        if self.hist_index is None:
            return [], []
        q = self.encoder([query]) if q_emb is None else q_emb.reshape(1, -1)
        k = min(self.hist_index.ntotal, n_neighbors + 5 + (len(exclude_ids) if exclude_ids else 0))
        scores, idx = self.hist_index.search(q, k)
        votes: dict[str, float] = defaultdict(float)
        neighbours = []
        for s, i in zip(scores[0], idx[0]):
            row = self.history.iloc[int(i)]
            if exclude_ids and row["cve_id"] in exclude_ids:
                continue
            if len(neighbours) >= n_neighbors or s < min_similarity:
                break
            neighbours.append({"cve_id": row["cve_id"], "similarity": float(s), "cvss31_vector": row["cvss31_vector"],
                               "cwe_ids": list(row["cwe_ids"]), "description": row["description"][:300]})
            for c in row["cwe_ids"]:
                votes[c] += float(s)
        return sorted(votes.items(), key=lambda kv: -kv[1]), neighbours

    # ---- fused retrieval ---------------------------------------------------------------------
    def hybrid_weighted(self, query: str, n: int, bm25_weight: float, q_emb=None) -> list[tuple[str, float]]:
        bm, de = dict(self.bm25_search(query, n)), dict(self.dense_search(query, n, q_emb))
        ids = list(set(bm) | set(de))
        b = _minmax(np.array([bm.get(i, 0.0) for i in ids]))
        d = _minmax(np.array([de.get(i, min(de.values()) if de else 0.0) for i in ids]))
        fused = bm25_weight * b + (1 - bm25_weight) * d
        return sorted(zip(ids, fused.tolist()), key=lambda kv: -kv[1])[:n]

    def rerank(self, query: str, candidates: Sequence[str], top_n: int) -> list[tuple[str, float]]:
        if self.reranker is None or not candidates:
            return [(c, 0.0) for c in candidates]
        cands = list(candidates)[:top_n]
        scores = self.reranker.predict([(query, self.first_chunk.get(c, c)) for c in cands], show_progress_bar=False)
        reranked = sorted(zip(cands, map(float, scores)), key=lambda kv: -kv[1])
        return reranked + [(c, -1e9) for c in list(candidates)[top_n:]]

    def retrieve(self, query: str, cfg: dict, use_history: bool = True, use_rerank: bool | None = None,
                 use_classifier: bool | None = None, exclude_ids: set[str] | None = None) -> tuple[list[Hit], list[dict]]:
        """Fuse up to three CWE rankings with RRF: catalog retrieval, historical kNN vote, supervised classifier."""
        n = cfg["candidates_per_retriever"]
        use_rerank = cfg.get("use_rerank", False) if use_rerank is None else use_rerank
        use_classifier = cfg.get("use_classifier", True) if use_classifier is None else use_classifier
        q_emb = self.encoder([query])
        catalog_rank = [c for c, _ in self.hybrid_weighted(query, n, cfg["bm25_weight"], q_emb)]
        if use_rerank:
            catalog_rank = [c for c, _ in self.rerank(query, catalog_rank, cfg["rerank_top_n"])]
        rankings, weights = [catalog_rank], [self.fusion_weights["catalog"]]
        neighbours: list[dict] = []
        if use_history and self.hist_index is not None:
            votes, neighbours = self.history_vote(query, q_emb=q_emb, exclude_ids=exclude_ids)
            rankings.append([c for c, _ in votes if c in self.catalog])
            weights.append(self.fusion_weights["knn"])
        if use_classifier and self.cwe_classifier is not None:
            rankings.append([c for c, _ in self.cwe_classifier.rank([query], k=10)[0] if c in self.catalog])
            weights.append(self.fusion_weights["classifier"])
        fused = rrf(rankings, weights=weights)
        hits = [
            Hit(cwe_id=c, score=s, name=self.catalog[c].name if c in self.catalog else "", chunk=self.first_chunk.get(c, ""))
            for c, s in fused[: cfg["final_top_k"]]
        ]
        return hits, neighbours[:5]


# ---- persistence -------------------------------------------------------------------------------
def build_and_save(catalog: dict[str, CweEntry], history: pd.DataFrame, encoder: Encoder, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = build_chunks(catalog)
    log.info("embedding %d CWE chunks", len(chunks))
    chunk_emb = encoder([c["text"] for c in chunks])
    log.info("embedding %d historical CVEs", len(history))
    hist_emb = encoder(history["description"].tolist(), batch_size=128)
    (out_dir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    np.save(out_dir / "chunk_emb.npy", chunk_emb)
    np.save(out_dir / "history_emb.npy", hist_emb.astype(np.float16))
    history[["cve_id", "published", "description", "cvss31_vector", "cwe_ids"]].to_parquet(out_dir / "history.parquet", index=False)
    (out_dir / "meta.json").write_text(json.dumps({"encoder": encoder.model_name, "n_chunks": len(chunks),
                                                   "n_history": len(history)}), encoding="utf-8")


def load_retriever(catalog: dict[str, CweEntry], index_dir: Path, encoder: Encoder | None = None,
                   reranker_model: str | None = None, classifier_path: Path | None = None) -> CweRetriever:
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    encoder = encoder or Encoder(meta["encoder"])
    chunks = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    history = pd.read_parquet(index_dir / "history.parquet")
    hist_emb = np.load(index_dir / "history_emb.npy").astype(np.float32)
    reranker = None
    if reranker_model:
        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder(reranker_model, device="cpu")
    clf = None
    if classifier_path is not None and classifier_path.exists():
        from vulntriage.rag.cwe_classifier import CweClassifier

        clf = CweClassifier.load(classifier_path)
    retriever = CweRetriever(catalog, chunks, np.load(index_dir / "chunk_emb.npy"), encoder, history, hist_emb, reranker, clf)
    weights_path = index_dir / "fusion_weights.json"
    if weights_path.exists():
        retriever.fusion_weights.update(json.loads(weights_path.read_text(encoding="utf-8"))["weights"])
    return retriever
