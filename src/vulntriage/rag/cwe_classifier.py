"""Supervised CVE -> CWE classifier used as a third ranking signal next to retrieval.

It is strong on frequent CWEs it has seen, but it can only ever predict its training
label set; catalog retrieval covers the long tail and supplies the mitigation text.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier


@dataclass
class CweClassifier:
    vectorizer: TfidfVectorizer
    clf: SGDClassifier
    min_count: int

    @classmethod
    def fit(cls, df: pd.DataFrame, min_count: int = 15, seed: int = 0) -> "CweClassifier":
        df = df[df["cwe_primary"].notna()]
        counts = Counter(df["cwe_primary"])
        df = df[df["cwe_primary"].map(counts) >= min_count]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=80000, sublinear_tf=True)
        clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=30, tol=1e-4, random_state=seed, n_jobs=2)
        clf.fit(vec.fit_transform(df["description"]), df["cwe_primary"])
        return cls(vec, clf, min_count)

    @property
    def labels(self) -> set[str]:
        return set(self.clf.classes_)

    def rank(self, texts: Sequence[str], k: int = 10) -> list[list[tuple[str, float]]]:
        proba = self.clf.predict_proba(self.vectorizer.transform(list(texts)))
        top = np.argsort(proba, axis=1)[:, ::-1][:, :k]
        return [[(self.clf.classes_[j], float(p[j])) for j in row] for row, p in zip(top, proba)]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> "CweClassifier":
        return joblib.load(path)
