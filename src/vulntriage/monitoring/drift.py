"""Data / prediction / performance drift checks.

Population Stability Index (PSI) compares a current distribution to the training
reference: PSI = sum((cur - ref) * ln(cur / ref)). Common reading: <0.1 stable,
0.1-0.2 moderate shift, >0.2 significant shift.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

EPS = 1e-4


def psi_from_props(ref: Sequence[float], cur: Sequence[float]) -> float:
    r = np.clip(np.asarray(ref, dtype=float), EPS, None)
    c = np.clip(np.asarray(cur, dtype=float), EPS, None)
    r, c = r / r.sum(), c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / max(1, len(cur))
    return psi_from_props(r, c)


def psi_categorical(ref: Iterable, cur: Iterable, categories: Sequence) -> float:
    r = pd.Series(list(ref)).value_counts(normalize=True).reindex(categories, fill_value=0)
    c = pd.Series(list(cur)).value_counts(normalize=True).reindex(categories, fill_value=0)
    return psi_from_props(r.to_numpy(), c.to_numpy())


def oov_rate(texts: Iterable[str], vocabulary: set[str], tokenizer) -> float:
    """Share of word tokens not present in the training vocabulary."""
    total = unseen = 0
    for t in texts:
        toks = tokenizer(t)
        total += len(toks)
        unseen += sum(1 for w in toks if w not in vocabulary)
    return unseen / total if total else 0.0


def status(psi: float, alert: float) -> str:
    if psi >= alert:
        return "alert"
    if psi >= alert / 2:
        return "watch"
    return "stable"
