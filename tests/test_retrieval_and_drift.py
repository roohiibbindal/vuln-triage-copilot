import numpy as np
import pandas as pd

from vulntriage.data.cwe import CweEntry
from vulntriage.monitoring.drift import psi_categorical, psi_numeric, status
from vulntriage.rag.retriever import CweRetriever, bm25_tokens, rrf


class HashEncoder:
    """Deterministic bag-of-words hashing encoder, so retrieval logic is tested without model downloads."""

    model_name = "hash"

    def __call__(self, texts, batch_size=64):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in bm25_tokens(t):
                out[i, hash(w) % 256] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(norms, 1e-6, None)


def _retriever():
    catalog = {
        "CWE-89": CweEntry("CWE-89", "SQL Injection", "Base", "Stable", "sql query injection database commands"),
        "CWE-79": CweEntry("CWE-79", "Cross-site Scripting", "Base", "Stable", "script injection web page browser html"),
        "CWE-787": CweEntry("CWE-787", "Out-of-bounds Write", "Base", "Stable", "memory buffer write overflow heap"),
    }
    chunks = [{"chunk_id": f"{c}#0", "cwe_id": c, "text": e.overview_text()} for c, e in catalog.items()]
    enc = HashEncoder()
    hist = pd.DataFrame({"cve_id": ["CVE-1", "CVE-2"], "description": ["heap buffer overflow in parser", "sql injection in login"],
                         "cvss31_vector": ["v1", "v2"], "cwe_ids": [["CWE-787"], ["CWE-89"]]})
    return CweRetriever(catalog, chunks, enc([c["text"] for c in chunks]), enc, hist, enc(hist["description"].tolist()))


def test_rrf_rewards_agreement():
    fused = [d for d, _ in rrf([["a", "b", "c"], ["b", "a", "d"]])]
    assert set(fused[:2]) == {"a", "b"} and fused.index("d") > 1


def test_bm25_tokens_drop_stopwords_keep_identifiers():
    assert bm25_tokens("The attacker uses a heap-buffer overflow in libfoo.so") == ["uses", "heap-buffer", "overflow", "libfoo.so"]


def test_hybrid_and_history_retrieval_rank_right_cwe():
    r = _retriever()
    cfg = {"candidates_per_retriever": 3, "bm25_weight": 0.5, "rerank_top_n": 3, "final_top_k": 2}
    hits, neighbours = r.retrieve("heap buffer overflow write in image decoder", cfg, use_rerank=False)
    assert hits[0].cwe_id == "CWE-787"
    assert neighbours[0]["cve_id"] == "CVE-1"
    hits, _ = r.retrieve("sql injection via the id parameter", cfg, use_rerank=False, exclude_ids={"CVE-2"})
    assert hits[0].cwe_id == "CWE-89"


def test_history_vote_excludes_query_cve():
    r = _retriever()
    _, neigh = r.history_vote("sql injection in login", exclude_ids={"CVE-2"})
    assert all(n["cve_id"] != "CVE-2" for n in neigh)


def test_psi_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi_numeric(ref, ref) < 1e-6
    assert psi_numeric(ref, rng.normal(2, 1, 5000)) > 0.5
    assert psi_categorical(list("aab"), list("aab"), ["a", "b"]) < 1e-9
    assert status(0.25, 0.2) == "alert" and status(0.12, 0.2) == "watch" and status(0.01, 0.2) == "stable"
