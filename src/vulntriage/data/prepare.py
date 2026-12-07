"""Validate raw NVD rows, derive labels and write temporal train/val/test/monitor splits.

Why a temporal split: the model is used on *newly published* CVEs, so random
splits would leak near-duplicate advisories (same vendor bulletin, consecutive
ids) across train and test and overstate accuracy.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from vulntriage.cvss import METRICS, base_score, parse_vector, severity
from vulntriage.logging_utils import get_logger

log = get_logger(__name__)

SPLITS = ("train", "val", "test", "monitor")
_REJECT_RE = re.compile(r"^\*\*\s*(REJECT|DISPUTED)\b|^Rejected reason:", re.IGNORECASE)


@dataclass
class ValidationReport:
    n_raw: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    n_clean: int = 0
    n_with_vector: int = 0
    formula_mismatches: int = 0
    formula_checked: int = 0
    issues: list[str] = field(default_factory=list)

    def drop(self, reason: str, n: int) -> None:
        if n:
            self.dropped[reason] = self.dropped.get(reason, 0) + int(n)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def validate_and_label(rows: list[dict[str, Any]], min_chars: int) -> tuple[pd.DataFrame, ValidationReport]:
    rep = ValidationReport(n_raw=len(rows))
    df = pd.DataFrame(rows)
    required = {"cve_id", "published", "description", "cvss31_vector"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"raw data missing columns: {missing_cols}")

    before = len(df)
    df = df.drop_duplicates("cve_id", keep="last")
    rep.drop("duplicate_id", before - len(df))

    status_rejected = df["vuln_status"].fillna("").str.lower().eq("rejected")
    text_rejected = df["description"].fillna("").str.match(_REJECT_RE)
    rep.drop("rejected_or_disputed", (status_rejected | text_rejected).sum())
    df = df[~(status_rejected | text_rejected)]

    df["description"] = df["description"].map(clean_text)
    too_short = df["description"].str.len() < min_chars
    rep.drop("description_too_short", too_short.sum())
    df = df[~too_short]

    df["published"] = pd.to_datetime(df["published"], errors="coerce")
    bad_date = df["published"].isna()
    rep.drop("unparseable_date", bad_date.sum())
    df = df[~bad_date]
    rep.n_clean = len(df)

    # Parse vectors; a malformed vector is treated as "no label", not a crash.
    parsed: list[dict[str, str] | None] = []
    for v in df["cvss31_vector"]:
        try:
            parsed.append(parse_vector(v) if isinstance(v, str) else None)
        except ValueError:
            parsed.append(None)
            rep.issues.append(f"malformed vector: {v}")
    for k in METRICS:
        df[k] = [p[k] if p else None for p in parsed]
    df["has_vector"] = [p is not None for p in parsed]
    df["base_score"] = [base_score(p) if p else None for p in parsed]
    df["severity"] = [severity(s) if s is not None else None for s in df["base_score"]]
    rep.n_with_vector = int(df["has_vector"].sum())

    # Check our formula against the score NVD published for the same vector.
    if "cvss31_score_nvd" in df:
        both = df["has_vector"] & df["cvss31_score_nvd"].notna()
        diff = (df.loc[both, "base_score"] - df.loc[both, "cvss31_score_nvd"]).abs() > 1e-6
        rep.formula_checked = int(both.sum())
        rep.formula_mismatches = int(diff.sum())

    df["cwe_primary"] = df["cwe_ids"].map(lambda xs: xs[0] if len(xs) else None)
    return df.reset_index(drop=True), rep


def assign_split(published: pd.Series, train_end: str, val_end: str, test_end: str) -> pd.Series:
    p = published.dt.tz_localize(None) if published.dt.tz is not None else published
    split = pd.Series("monitor", index=p.index)
    split[p < pd.Timestamp(test_end)] = "test"
    split[p < pd.Timestamp(val_end)] = "val"
    split[p < pd.Timestamp(train_end)] = "train"
    return split


def summarise(df: pd.DataFrame, rep: ValidationReport) -> dict[str, Any]:
    labelled = df[df["has_vector"]]
    summary: dict[str, Any] = {
        "validation": rep.__dict__ | {"issues": rep.issues[:20]},
        "rows_per_split": df["split"].value_counts().to_dict(),
        "labelled_rows_per_split": labelled["split"].value_counts().to_dict(),
        "label_source_per_split": labelled.groupby("split")["cvss31_source"].value_counts().unstack(fill_value=0).to_dict("index"),
        "missing_vector_share_per_split": (1 - df.groupby("split")["has_vector"].mean()).round(4).to_dict(),
        "cwe_labelled_share": float(df["cwe_primary"].notna().mean()),
        "n_distinct_cwe": int(df["cwe_primary"].nunique()),
        "kev_rows": int(df["in_kev"].sum()),
        "description_chars": df["description"].str.len().describe().round(1).to_dict(),
        "class_distribution_train": {
            k: labelled.loc[labelled["split"] == "train", k].value_counts(normalize=True).round(4).to_dict() for k in METRICS
        },
        "severity_distribution_per_split": labelled.groupby("split")["severity"].value_counts(normalize=True).round(4).unstack(fill_value=0).to_dict("index"),
    }
    return summary


def write_splits(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = [
        "cve_id", "published", "description", "cvss31_vector", "cvss31_source", "has_vector",
        *METRICS.keys(), "base_score", "severity", "cwe_primary", "cwe_ids", "in_kev", "n_references", "split",
    ]
    for name in SPLITS:
        part = df.loc[df["split"] == name, keep].copy()
        part["cwe_ids"] = part["cwe_ids"].map(list)
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        log.info("%-7s %6d rows (%d labelled)", name, len(part), int(part["has_vector"].sum()))


def load_split(processed_dir: Path, name: str, labelled_only: bool = True) -> pd.DataFrame:
    df = pd.read_parquet(processed_dir / f"{name}.parquet")
    return df[df["has_vector"]].reset_index(drop=True) if labelled_only else df


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
