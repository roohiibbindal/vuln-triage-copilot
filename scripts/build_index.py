"""Build the retrieval indexes: CWE catalog chunks + historical CVE embeddings.

History = labelled train+val CVEs, i.e. only CVEs published before the test window,
so retrieval evaluation on the test split cannot see the future.

Usage:  python scripts/build_index.py
"""

from __future__ import annotations

import pandas as pd

from vulntriage.config import get_settings
from vulntriage.data.cwe import load_catalog
from vulntriage.data.prepare import load_split
from vulntriage.logging_utils import get_logger
from vulntriage.rag.retriever import Encoder, build_and_save

log = get_logger("build_index")


def main() -> None:
    s = get_settings()
    catalog = load_catalog(s.paths.raw_dir)
    history = pd.concat([load_split(s.paths.processed_dir, n) for n in ("train", "val")], ignore_index=True)
    history = history[history["cwe_ids"].map(len) > 0].reset_index(drop=True)
    build_and_save(catalog, history, Encoder(s.rag["embedding_model"]), s.paths.models_dir / "rag")
    log.info("index built: %d CWE entries, %d historical CVEs", len(catalog), len(history))


if __name__ == "__main__":
    main()
