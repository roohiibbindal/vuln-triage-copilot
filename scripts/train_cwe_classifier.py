"""Train the supervised CWE classifier on train+val (all CVEs published before the test window).

Usage:  python scripts/train_cwe_classifier.py
"""

from __future__ import annotations

import pandas as pd

from vulntriage.config import get_settings
from vulntriage.data.prepare import load_split
from vulntriage.logging_utils import get_logger
from vulntriage.rag.cwe_classifier import CweClassifier

log = get_logger("train_cwe_classifier")


def main() -> None:
    s = get_settings()
    df = pd.concat([load_split(s.paths.processed_dir, n, labelled_only=False) for n in ("train", "val")], ignore_index=True)
    model = CweClassifier.fit(df, seed=s.data["random_seed"])
    model.save(s.paths.models_dir / "cwe_classifier.joblib")
    log.info("CWE classifier: %d classes from %d rows", len(model.labels), int(df["cwe_primary"].notna().sum()))


if __name__ == "__main__":
    main()
