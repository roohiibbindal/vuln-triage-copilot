"""Train and compare classical CVSS-metric classifiers.

Models (one classifier per base metric, shared TF-IDF features):
  majority        - predicts the most frequent training class (floor)
  logreg          - logistic regression; C and class_weight tuned by stratified k-fold CV
  lightgbm_chi2   - chi2 feature selection (top-k n-grams) + LightGBM

Usage:  python scripts/train_classical.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from vulntriage.config import get_settings
from vulntriage.cvss import METRICS
from vulntriage.data.prepare import load_split, save_json
from vulntriage.evaluation import decode, evaluate, headline, slice_report
from vulntriage.logging_utils import get_logger
from vulntriage.models.classical import ClassicalCvssModel, build_vectorizer
from vulntriage.training.tracking import log_metrics, mlflow_run

log = get_logger("train_classical")


def tune_logreg(X, y, grid_C, folds, seed, max_rows):
    """Grid-search C x class_weight on a stratified subsample (CPU budget), refit later on all rows."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=min(max_rows, X.shape[0]), replace=False)
    search = GridSearchCV(
        LogisticRegression(max_iter=2000, solver="lbfgs"),
        {"C": grid_C, "class_weight": [None, "balanced"]},
        scoring="f1_macro",
        cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
        n_jobs=2,
    )
    search.fit(X[idx], y[idx])
    return search.best_params_, float(search.best_score_), search.cv_results_


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small subsample for a smoke run")
    args = ap.parse_args()

    s = get_settings()
    cfg, seed = s.classical, s.data["random_seed"]
    proc, res_dir, models_dir = s.paths.processed_dir, s.paths.results_dir, s.paths.models_dir
    train, val, test = (load_split(proc, n) for n in ("train", "val", "test"))
    if args.quick:
        train, val, test = train.sample(3000, random_state=seed), val.head(800), test.head(800)
    log.info("rows train=%d val=%d test=%d", len(train), len(val), len(test))

    t0 = time.time()
    vec = build_vectorizer(cfg["tfidf_word_max_features"], cfg["tfidf_char_max_features"])
    Xtr = vec.fit_transform(train["description"])
    Xva, Xte = vec.transform(val["description"]), vec.transform(test["description"])
    log.info("TF-IDF features: %d (%.0fs)", Xtr.shape[1], time.time() - t0)

    results: dict[str, dict] = {}
    tuning: dict[str, dict] = {}
    models: dict[str, ClassicalCvssModel] = {}

    for name in ("majority", "logreg", "lightgbm_chi2"):
        t0 = time.time()
        model = ClassicalCvssModel(name=name, vectorizer=vec)
        params = {"model": name, "n_train": len(train), "n_features": Xtr.shape[1]}
        with mlflow_run("cvss-classical", name, params):
            for k in METRICS:
                y = train[k].to_numpy()
                if name == "majority":
                    est = DummyClassifier(strategy="most_frequent").fit(Xtr, y)
                elif name == "logreg":
                    best, cv_score, _ = tune_logreg(
                        Xtr, y, cfg["logreg_C_grid"], cfg["cv_folds"], seed, max_rows=4000 if args.quick else 20000
                    )
                    tuning[k] = {"best_params": best, "cv_macro_f1": cv_score}
                    est = LogisticRegression(max_iter=3000, solver="lbfgs", **best).fit(Xtr, y)
                else:
                    est = Pipeline([
                        ("select", SelectKBest(chi2, k=min(4000, Xtr.shape[1]))),
                        ("lgbm", LGBMClassifier(
                            n_estimators=150 if args.quick else 400, learning_rate=0.08, num_leaves=31,
                            min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                            class_weight="balanced", random_state=seed, n_jobs=2, verbose=-1,
                        )),
                    ]).fit(Xtr, y)
                model.estimators[k] = est
                log.info("%s/%s fitted (%.0fs elapsed)", name, k, time.time() - t0)
            train_time = time.time() - t0
            r_val = evaluate(val, model.predict_proba(X=Xva))
            p_te = model.predict_proba(X=Xte)
            r_te = evaluate(test, p_te)
            results[name] = {
                "train_seconds": round(train_time, 1),
                "val": r_val,
                "test": r_te,
                "test_by_label_source": slice_report(test, p_te, "cvss31_source"),
                "test_by_kev": slice_report(test, p_te, "in_kev"),
            }
            log_metrics(headline(r_val), "val.")
            log_metrics(headline(r_te), "test.")
            log.info("%s: val %s", name, json.dumps(headline(r_val)))
        models[name] = model

    suffix = "_quick" if args.quick else ""
    save_json({"tuning": tuning, "models": results}, res_dir / f"classical_results{suffix}.json")

    # Error analysis on the test split with the tuned linear model.
    lr = models["logreg"]
    pred = decode(lr.predict_proba(X=Xte))
    errs = test[["cve_id", "description", "cvss31_vector", "base_score", "severity", "cvss31_source"]].copy()
    errs["pred_vector"] = "CVSS:3.1/" + pred[list(METRICS)].apply(lambda r: "/".join(f"{k}:{r[k]}" for k in METRICS), axis=1)
    errs["pred_score"], errs["pred_severity"] = pred["base_score"].to_numpy(), pred["severity"].to_numpy()
    errs["abs_error"] = (errs["base_score"] - errs["pred_score"]).abs()
    errs.sort_values("abs_error", ascending=False).head(60).to_csv(res_dir / f"classical_worst_errors{suffix}.csv", index=False)

    interp = {k: lr.top_terms(k, n=10) for k in METRICS}
    save_json(interp, res_dir / f"classical_top_terms{suffix}.json")

    if not args.quick:
        lr.save(models_dir / "classical_logreg.joblib")
        models["lightgbm_chi2"].save(models_dir / "classical_lightgbm.joblib")
    log.info("done")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
