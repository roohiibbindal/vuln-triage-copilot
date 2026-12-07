"""Drift and performance-over-time report on the later (val/test/monitor) CVE windows.

Because NVD eventually labels most CVEs, we can monitor *real* performance decay
per quarter, not only input drift. Output: evaluation/results/drift_report.json

Usage:  python scripts/monitor_drift.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vulntriage.config import get_settings
from vulntriage.cvss import METRICS, SEVERITIES
from vulntriage.data.prepare import load_split, save_json
from vulntriage.evaluation import evaluate
from vulntriage.logging_utils import get_logger
from vulntriage.models.classical import ClassicalCvssModel
from vulntriage.monitoring.drift import oov_rate, psi_categorical, psi_numeric, status
from vulntriage.rag.retriever import bm25_tokens

log = get_logger("monitor_drift")


def main() -> None:
    s = get_settings()
    alert = s.monitoring["psi_alert"]
    proc = s.paths.processed_dir
    ref = load_split(proc, "train")
    later = pd.concat([load_split(proc, n, labelled_only=False) for n in ("val", "test", "monitor")], ignore_index=True)
    model = ClassicalCvssModel.load(s.paths.models_dir / "classical_logreg.joblib")

    vocab = set(model.vectorizer.transformer_list[0][1].vocabulary_)
    ref_len = ref["description"].str.len().to_numpy()
    ref_probs = model.predict_proba(ref["description"].sample(min(8000, len(ref)), random_state=0).tolist())
    ref_pred_sev = _pred_severity(ref_probs)

    later["quarter"] = later["published"].dt.tz_localize(None).dt.to_period("Q").astype(str)
    windows = []
    for q, part in later.groupby("quarter"):
        if len(part) < 200:
            continue
        probs = model.predict_proba(part["description"].tolist())
        pred_sev = _pred_severity(probs)
        conf = np.mean([probs[k].max(1) for k in METRICS], axis=0)
        w = {
            "window": q,
            "n": int(len(part)),
            "labelled_share": round(float(part["has_vector"].mean()), 4),
            "psi_description_length": round(psi_numeric(ref_len, part["description"].str.len().to_numpy()), 4),
            "psi_predicted_severity": round(psi_categorical(ref_pred_sev, pred_sev, SEVERITIES), 4),
            "oov_rate": round(oov_rate(part["description"].head(3000), vocab, bm25_tokens), 4),
            "mean_confidence": round(float(conf.mean()), 4),
            "cna_label_share": round(float((part["cvss31_source"] == "cna").mean()), 4),
            # Root-cause probe: the Linux kernel CNA began publishing in Feb 2024 (absent from train).
            "linux_kernel_share": round(float(part["description"].str.startswith("In the Linux kernel").mean()), 4),
        }
        lab = part[part["has_vector"]].reset_index(drop=True)
        if len(lab) >= 100:
            lab_probs = {k: v[part["has_vector"].to_numpy()] for k, v in probs.items()}
            r = evaluate(lab, lab_probs)
            w["label_psi"] = {k: round(psi_categorical(ref[k], lab[k], METRICS[k]), 4) for k in METRICS}
            w["max_label_psi"] = max(w["label_psi"].values())
            w["performance"] = {k: round(r[k], 4) for k in ("mean_metric_accuracy", "exact_vector_match",
                                                            "base_score_mae", "severity_accuracy")}
        w["status"] = status(max(w["psi_description_length"], w["psi_predicted_severity"], w.get("max_label_psi", 0)), alert)
        windows.append(w)
        log.info("%s n=%d status=%s %s", q, w["n"], w["status"], w.get("performance"))

    ref_vocab_rate = oov_rate(ref["description"].head(3000), vocab, bm25_tokens)
    ref_kernel = float(ref["description"].str.startswith("In the Linux kernel").mean())
    save_json({"reference": {"split": "train", "n": len(ref), "oov_rate": round(ref_vocab_rate, 4),
                             "linux_kernel_share": round(ref_kernel, 4)},
               "psi_alert_threshold": alert, "model": "logreg", "windows": windows},
              s.paths.results_dir / "drift_report.json")


def _pred_severity(probs) -> list[str]:
    from vulntriage.evaluation import decode

    return decode(probs)["severity"].tolist()


if __name__ == "__main__":
    main()
