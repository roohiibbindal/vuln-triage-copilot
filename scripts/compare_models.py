"""Compare every trained CVSS model on the same val/test rows and fit the ensemble weight.

Ensemble = w * LogReg + (1 - w) * best transformer (by validation macro-F1); w is chosen on
validation only and then reported once on test. Writes evaluation/results/model_comparison.json
and models/ensemble.json (read by the API).

Usage:  python scripts/compare_models.py
"""

from __future__ import annotations

import json

import numpy as np

from vulntriage.config import get_settings
from vulntriage.cvss import METRICS
from vulntriage.data.prepare import load_split, save_json
from vulntriage.evaluation import evaluate, headline, slice_report
from vulntriage.logging_utils import get_logger
from vulntriage.models.classical import ClassicalCvssModel
from vulntriage.models.transformer import TransformerPredictor
from vulntriage.training.tracking import log_metrics, mlflow_run

log = get_logger("compare_models")


def main() -> None:
    s = get_settings()
    md, proc = s.paths.models_dir, s.paths.processed_dir
    val, test = load_split(proc, "val"), load_split(proc, "test")
    probs: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for name, file in (("logreg", "classical_logreg.joblib"), ("lightgbm", "classical_lightgbm.joblib")):
        if (md / file).exists():
            m = ClassicalCvssModel.load(md / file)
            probs[name] = {"val": m.predict_proba(val["description"].tolist()),
                           "test": m.predict_proba(test["description"].tolist())}
            log.info("scored %s", name)
    for variant in ("frozen", "finetune"):
        cached = {sp: md / "predictions" / f"transformer_{variant}_{sp}.npz" for sp in ("val", "test")}
        if all(p.exists() for p in cached.values()):
            probs[f"transformer_{variant}"] = {sp: dict(np.load(p)) for sp, p in cached.items()}
        elif (md / f"transformer_{variant}" / "model.pt").exists():
            tp = TransformerPredictor(md / f"transformer_{variant}")
            probs[f"transformer_{variant}"] = {"val": tp.predict_proba(val["description"].tolist()),
                                               "test": tp.predict_proba(test["description"].tolist())}
        if f"transformer_{variant}" in probs:
            log.info("scored transformer_%s", variant)

    val_res = {n: evaluate(val, p["val"]) for n, p in probs.items()}
    transformers = [n for n in probs if n.startswith("transformer")]
    ensemble_info = None
    if "logreg" in probs and transformers:
        best_t = max(transformers, key=lambda n: val_res[n]["mean_metric_macro_f1"])
        grid = {}
        for w in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            mix = {k: w * probs["logreg"]["val"][k] + (1 - w) * probs[best_t]["val"][k] for k in METRICS}
            grid[w] = evaluate(val, mix)["mean_metric_macro_f1"]
        w = max(grid, key=grid.get)
        probs["ensemble"] = {sp: {k: w * probs["logreg"][sp][k] + (1 - w) * probs[best_t][sp][k] for k in METRICS}
                             for sp in ("val", "test")}
        val_res["ensemble"] = evaluate(val, probs["ensemble"]["val"])
        ensemble_info = {"transformer": best_t, "weight_logreg": w, "val_grid_macro_f1": grid}
        (md / "ensemble.json").write_text(json.dumps(ensemble_info, indent=2), encoding="utf-8")

    test_res = {n: evaluate(test, p["test"]) for n, p in probs.items()}
    best = max(val_res, key=lambda n: val_res[n]["mean_metric_macro_f1"])
    out = {
        "selection_rule": "highest validation mean per-metric macro-F1",
        "best_model": best,
        "ensemble": ensemble_info,
        "val": {n: headline(r) for n, r in val_res.items()},
        "test": {n: headline(r) for n, r in test_res.items()},
        "test_per_metric_f1": {n: {k: round(r["per_metric"][k]["macro_f1"], 4) for k in METRICS} for n, r in test_res.items()},
        "test_per_metric_accuracy": {n: {k: round(r["per_metric"][k]["accuracy"], 4) for k in METRICS} for n, r in test_res.items()},
        "test_by_label_source": {n: slice_report(test, p["test"], "cvss31_source") for n, p in probs.items()},
        "test_by_kev": {n: slice_report(test, p["test"], "in_kev") for n, p in probs.items()},
        "decoding_ablation_test": {
            n: {"independent_argmax": headline(evaluate(test, p["test"], constrained=False))
                | {"predicted_zero_score_share": evaluate(test, p["test"], constrained=False)["predicted_zero_score_share"]},
                "constrained_cia": headline(test_res[n]) | {"predicted_zero_score_share": test_res[n]["predicted_zero_score_share"]}}
            for n, p in probs.items()
        },
        "best_severity_confusion": test_res[best]["severity_confusion"],
        "best_per_metric_confusion": {k: test_res[best]["per_metric"][k] for k in METRICS},
    }
    save_json(out, s.paths.results_dir / "model_comparison.json")
    with mlflow_run("cvss-comparison", "all-models", {"best_model": best, "ensemble": json.dumps(ensemble_info)}):
        for n, r in test_res.items():
            log_metrics(headline(r), f"test.{n}.")
    for n in test_res:
        log.info("%-22s %s", n, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in headline(test_res[n]).items()}))
    log.info("best (by val): %s", best)


if __name__ == "__main__":
    main()
