"""Validate the raw NVD download, derive CVSS labels and write temporal splits.

Usage:  python scripts/preprocess.py
Outputs: data/processed/{train,val,test,monitor}.parquet and evaluation/results/data_report.json
"""

from __future__ import annotations

from vulntriage.config import get_settings
from vulntriage.data import kev, nvd
from vulntriage.data.prepare import assign_split, save_json, summarise, validate_and_label, write_splits
from vulntriage.logging_utils import get_logger

log = get_logger("preprocess")


def main() -> None:
    s = get_settings()
    s.paths.ensure()
    rows = nvd.read_cached(s.paths.raw_dir / "nvd")
    if not rows:
        raise SystemExit("No NVD data found. Run: python scripts/download_data.py")
    df, rep = validate_and_label(rows, s.data["min_description_chars"])
    kev_ids = kev.load_kev_ids(s.paths.raw_dir)
    df["in_kev"] = df["cve_id"].isin(kev_ids) | df.get("in_kev_nvd", False)
    df["split"] = assign_split(df["published"], s.data["train_end"], s.data["val_end"], s.data["test_end"])
    write_splits(df, s.paths.processed_dir)
    report = summarise(df, rep)
    save_json(report, s.paths.results_dir / "data_report.json")
    log.info(
        "raw=%d clean=%d labelled=%d; CVSS formula check: %d/%d vectors match NVD's published score",
        rep.n_raw, rep.n_clean, rep.n_with_vector, rep.formula_checked - rep.formula_mismatches, rep.formula_checked,
    )


if __name__ == "__main__":
    main()
