"""Shared evaluation for any model that outputs per-metric class probabilities."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error

from vulntriage.cvss import METRICS, SEVERITIES, base_score, constrained_cia, severity


def decode(probs: Mapping[str, np.ndarray], constrained: bool = True) -> pd.DataFrame:
    """Argmax per metric -> DataFrame of metric letters, plus derived score and severity.

    constrained=True replaces an all-None C/I/A prediction with the most probable triple
    that has some impact (see cvss.constrained_cia).
    """
    out = pd.DataFrame({k: np.array(METRICS[k])[np.asarray(probs[k]).argmax(1)] for k in METRICS})
    if constrained and len(out):
        cia = constrained_cia(*(np.asarray(probs[k]) for k in ("C", "I", "A")))
        for j, k in enumerate(("C", "I", "A")):
            out[k] = np.array(METRICS[k])[cia[:, j]]
    out["base_score"] = [base_score(r) for r in out[list(METRICS)].to_dict("records")]
    out["severity"] = out["base_score"].map(severity)
    return out


def evaluate(df: pd.DataFrame, probs: Mapping[str, np.ndarray], constrained: bool = True) -> dict:
    """df must hold the true metric columns, base_score and severity."""
    pred = decode(probs, constrained)
    res: dict = {"n": int(len(df)), "per_metric": {}}
    for k in METRICS:
        y, p = df[k].to_numpy(), pred[k].to_numpy()
        res["per_metric"][k] = {
            "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", labels=METRICS[k], zero_division=0)),
            "confusion": confusion_matrix(y, p, labels=METRICS[k]).tolist(),
            "labels": METRICS[k],
        }
    true_vec = df[list(METRICS)].astype(str).agg("/".join, axis=1).to_numpy()
    pred_vec = pred[list(METRICS)].agg("/".join, axis=1).to_numpy()
    sev_y, sev_p = df["severity"].to_numpy(), pred["severity"].to_numpy()
    present = [s for s in SEVERITIES if s in set(sev_y) | set(sev_p)]
    res["exact_vector_match"] = float((true_vec == pred_vec).mean())
    res["mean_metric_accuracy"] = float(np.mean([v["accuracy"] for v in res["per_metric"].values()]))
    res["mean_metric_macro_f1"] = float(np.mean([v["macro_f1"] for v in res["per_metric"].values()]))
    res["base_score_mae"] = float(mean_absolute_error(df["base_score"], pred["base_score"]))
    res["base_score_within_1"] = float((np.abs(df["base_score"].to_numpy() - pred["base_score"].to_numpy()) <= 1.0).mean())
    res["severity_accuracy"] = float(accuracy_score(sev_y, sev_p))
    res["severity_macro_f1"] = float(f1_score(sev_y, sev_p, average="macro", labels=present, zero_division=0))
    res["severity_confusion"] = {"labels": present, "matrix": confusion_matrix(sev_y, sev_p, labels=present).tolist()}
    hi_true = np.isin(sev_y, ["HIGH", "CRITICAL"])
    hi_pred = np.isin(sev_p, ["HIGH", "CRITICAL"])
    res["high_or_critical_recall"] = float(hi_pred[hi_true].mean()) if hi_true.any() else None
    res["high_or_critical_precision"] = float(hi_true[hi_pred].mean()) if hi_pred.any() else None
    res["predicted_zero_score_share"] = float((pred["base_score"] == 0).mean())
    return res


def slice_report(df: pd.DataFrame, probs: Mapping[str, np.ndarray], column: str) -> dict:
    """Evaluate separately for each value of a column (e.g. label source nvd/cna, in_kev)."""
    out = {}
    for value, idx in df.groupby(column).indices.items():
        if len(idx) < 30:
            continue
        sub = {k: np.asarray(v)[idx] for k, v in probs.items()}
        r = evaluate(df.iloc[idx].reset_index(drop=True), sub)
        out[str(value)] = {key: r[key] for key in ("n", "exact_vector_match", "mean_metric_accuracy", "base_score_mae", "severity_accuracy")}
    return out


def headline(res: dict) -> dict:
    keys = ("n", "mean_metric_accuracy", "mean_metric_macro_f1", "exact_vector_match", "base_score_mae",
            "base_score_within_1", "severity_accuracy", "severity_macro_f1", "high_or_critical_recall")
    return {k: res[k] for k in keys}
